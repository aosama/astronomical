//! What an `astro_expert_cache` table does with a family's expert page.
//!
//! A table is one preallocated page per layer whose expert axis holds slots;
//! a streamed page brings experts from the SSD, and the table copies the ones
//! it keeps into its slots. These are the operations the table performs on
//! a page's arrays, so its policy (capacity, demand, eviction) can hold any
//! family's experts: a page of affine projections, a page of NVFP4 or MXFP8
//! stacks, or another layout, each implementing them over its own arrays.
//! Filling slots straight from the pack and handing a layer's slot map to a
//! forward are the table's other two needs, and they are not the page's
//! (issue #2862).

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::ExpertWeightPage;
use super::expert_slot_arrays::{pad_array_to_warm_capacity, write_row_into_slot};

/// Family-owned lazy derived views (such as 1-expert offset-0 fused-MoE views)
/// evaluated and detached in the same GPU synchronization as their parent
/// table page, avoiding a second blocking prewarm evaluation after growth or
/// trimming (issue #2570).
pub trait PreparedExpertPageViews {
    fn append_view_arrays<'views>(&'views self, arrays: &mut Vec<&'views MlxArray>);

    fn commit_evaluated_views(self: Box<Self>) -> Result<(), MlxRuntimeError>;
}

pub trait ExpertSlotPage: ExpertWeightPage + Sized {
    /// Every array the page holds, to evaluate, retain or detach together.
    /// Each has the expert as its first axis.
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>);

    /// Optional lazy derived views to evaluate and detach alongside this
    /// page's own arrays inside `materialize_and_detach_table_weight_batch`.
    fn prepare_derived_views(
        &self,
        _runtime: &MlxRuntime,
    ) -> Result<Option<Box<dyn PreparedExpertPageViews>>, MlxRuntimeError> {
        Ok(None)
    }

    /// The same page over `arrays`, which are given in the order
    /// `append_page_arrays` lists them and keep everything of this page
    /// that is not an array (its format, its bit widths). The table's
    /// operations below are each one step applied to every array, rebuilt
    /// into a page here, so a family describes its layout once.
    fn with_page_arrays(&self, arrays: Vec<MlxArray>) -> Result<Self, MlxRuntimeError>;

    /// Whether an `ExpertSlotFiller` can write this page's slots from
    /// storage: its arrays must hold an expert exactly as the pack stores
    /// it. A page that does not is filled by copying from a streamed page.
    fn can_be_filled_from_storage(&self) -> bool;

    /// A second handle on the same arrays. MLX arrays are shared handles, so
    /// this copies no expert data.
    fn retained_page(&self) -> Result<Self, MlxRuntimeError> {
        let mut retained_arrays = Vec::new();
        for page_array in page_arrays_of(self) {
            retained_arrays.push(page_array.retain()?);
        }
        self.with_page_arrays(retained_arrays)
    }

    /// A table page of `slot_count` zeroed slots, laid out exactly as this
    /// streamed page's experts are, so its slots stay bit-compatible with
    /// every later streamed expert.
    fn zeroed_table_like(
        &self,
        runtime: &MlxRuntime,
        slot_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        let slot_count = expert_axis_index(slot_count)?;
        let mut zeroed_arrays = Vec::new();
        for page_array in page_arrays_of(self) {
            zeroed_arrays.push(pad_array_to_warm_capacity(runtime, page_array, slot_count)?);
        }
        self.with_page_arrays(zeroed_arrays)
    }

    /// Copies the expert at `source_expert_row` of `source` into `slot` of
    /// this table page, touching only that slot. Pages that do not hold
    /// the same arrays are refused.
    fn write_expert_into_slot(
        &mut self,
        runtime: &MlxRuntime,
        source: &Self,
        source_expert_row: usize,
        slot: usize,
    ) -> Result<(), MlxRuntimeError> {
        let source_row = expert_axis_index(source_expert_row)?;
        let slot = expert_axis_index(slot)?;
        let table_arrays = page_arrays_of(self);
        let source_arrays = page_arrays_of(source);
        if table_arrays.len() != source_arrays.len() {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "write expert into slot",
                description: "the streamed page and the table do not hold the same arrays"
                    .to_owned(),
            });
        }
        let mut written_arrays = Vec::with_capacity(table_arrays.len());
        for (table_array, source_array) in table_arrays.into_iter().zip(source_arrays) {
            written_arrays.push(write_row_into_slot(
                runtime,
                table_array,
                source_array,
                source_row,
                slot,
            )?);
        }
        *self = self.with_page_arrays(written_arrays)?;
        Ok(())
    }

    /// A page holding only the experts at `slots`, in that order, gathered
    /// with one take per array; trimming a table keeps its hot experts this
    /// way rather than slot by slot.
    fn gather_slots(&self, runtime: &MlxRuntime, slots: &[usize]) -> Result<Self, MlxRuntimeError> {
        let mut slot_indices = Vec::with_capacity(slots.len());
        for &slot in slots {
            slot_indices.push(u32::try_from(slot).map_err(|_| beyond_the_expert_axis())?);
        }
        let slot_index_array =
            MlxArray::from_u32(&slot_indices, &[expert_axis_index(slots.len())?])?;
        let mut gathered_arrays = Vec::new();
        for page_array in page_arrays_of(self) {
            gathered_arrays.push(runtime.take_axis(page_array, &slot_index_array, 0)?);
        }
        self.with_page_arrays(gathered_arrays)
    }

    /// Extends this table page to `target_slot_count` slots along the leading
    /// expert axis in one bulk concatenation per array instead of looping
    /// slot-by-slot with `write_expert_into_slot` (~18 GPU primitives total vs
    /// ~1,800 for a 100-slot 3-projection quantized table).
    fn extend_table_slots(
        &self,
        runtime: &MlxRuntime,
        target_slot_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        let target_slots_i32 = expert_axis_index(target_slot_count)?;
        let mut extended_arrays = Vec::new();
        for page_array in page_arrays_of(self) {
            let current_slots_i32 = page_array.shape().first().copied().unwrap_or(0);
            if target_slots_i32 < current_slots_i32 {
                return Err(MlxRuntimeError::RuntimeOperation {
                    operation: "extend expert table slots",
                    description: "target slot count is smaller than the existing table".to_owned(),
                });
            }
            if target_slots_i32 == current_slots_i32 {
                extended_arrays.push(page_array.retain()?);
            } else {
                let zero_tail = pad_array_to_warm_capacity(
                    runtime,
                    page_array,
                    target_slots_i32 - current_slots_i32,
                )?;
                extended_arrays.push(runtime.concatenate_axis(&[page_array, &zero_tail], 0)?);
            }
        }
        self.with_page_arrays(extended_arrays)
    }
}

fn page_arrays_of<Page: ExpertSlotPage>(page: &Page) -> Vec<&MlxArray> {
    let mut page_arrays = Vec::new();
    page.append_page_arrays(&mut page_arrays);
    page_arrays
}

fn beyond_the_expert_axis() -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "index a page's experts",
        description: "an expert row or slot is beyond what MLX can index".to_owned(),
    }
}

fn expert_axis_index(row_or_slot: usize) -> Result<i32, MlxRuntimeError> {
    i32::try_from(row_or_slot).map_err(|_| beyond_the_expert_axis())
}
