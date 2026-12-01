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

pub trait ExpertSlotPage: ExpertWeightPage + Sized {
    /// Every array the page holds, to evaluate, retain or detach together.
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>);

    /// A second handle on the same arrays. MLX arrays are shared handles, so
    /// this copies no expert data.
    fn retained_page(&self) -> Result<Self, MlxRuntimeError>;

    /// A table page of `slot_count` zeroed slots, laid out exactly as this
    /// streamed page's experts are, so its slots stay bit-compatible with
    /// every later streamed expert.
    fn zeroed_table_like(
        &self,
        runtime: &MlxRuntime,
        slot_count: usize,
    ) -> Result<Self, MlxRuntimeError>;

    /// Copies the expert at `source_expert_row` of `source` into `slot` of
    /// this table page, touching only that slot.
    fn write_expert_into_slot(
        &mut self,
        runtime: &MlxRuntime,
        source: &Self,
        source_expert_row: usize,
        slot: usize,
    ) -> Result<(), MlxRuntimeError>;

    /// Whether an `ExpertSlotFiller` can write this page's slots from
    /// storage: its arrays must hold an expert exactly as the pack stores
    /// it. A page that does not is filled by copying from a streamed page.
    fn can_be_filled_from_storage(&self) -> bool;

    /// A page holding only the experts at `slots`, in that order, gathered
    /// with one take per array; trimming a table keeps its hot experts this
    /// way rather than slot by slot.
    fn gather_slots(&self, runtime: &MlxRuntime, slots: &[usize]) -> Result<Self, MlxRuntimeError>;
}
