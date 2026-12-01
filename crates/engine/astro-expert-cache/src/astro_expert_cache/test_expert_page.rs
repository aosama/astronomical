//! The expert page the table's own tests hold: three float32 arrays with
//! an expert per row, standing for a family's three projections, so the
//! tests exercise the tables and their policy without any family's layout.

use engine_core::expert_paging::{ExpertSlotPage, ExpertWeightPage};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::AstroExpertCache;
use super::slot_writes::{pad_array_to_warm_capacity, write_row_into_slot};

/// The table type every test of this crate builds.
pub(crate) type TestAstroExpertCache = AstroExpertCache<TestExpertPage>;

#[derive(Debug)]
pub(crate) struct TestExpertPage {
    pub(crate) projections: [MlxArray; 3],
}

impl TestExpertPage {
    /// A page of `expert_count` experts whose three projections are
    /// `values_per_expert` wide and filled with 1.0, 2.0 and 3.0, so a
    /// value read back says which projection it came from.
    pub(crate) fn filled(
        runtime: &MlxRuntime,
        expert_count: usize,
        values_per_expert: usize,
    ) -> Self {
        let shape = [
            i32::try_from(expert_count).expect("the expert count fits i32"),
            i32::try_from(values_per_expert).expect("the projection width fits i32"),
        ];
        let projection_filled_with = |fill: f32| {
            runtime
                .array_from_f32(&vec![fill; expert_count * values_per_expert], &shape)
                .expect("the test projection should be valid")
        };
        Self {
            projections: [
                projection_filled_with(1.0),
                projection_filled_with(2.0),
                projection_filled_with(3.0),
            ],
        }
    }
}

impl ExpertWeightPage for TestExpertPage {
    fn resident_payload_byte_count(&self) -> u64 {
        self.projections
            .iter()
            .map(|projection| u64::try_from(projection.byte_count()).unwrap_or(u64::MAX))
            .sum()
    }
}

impl ExpertSlotPage for TestExpertPage {
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>) {
        arrays.extend(self.projections.iter());
    }

    fn retained_page(&self) -> Result<Self, MlxRuntimeError> {
        let [gate, up, down] = &self.projections;
        Ok(Self {
            projections: [gate.retain()?, up.retain()?, down.retain()?],
        })
    }

    fn zeroed_table_like(
        &self,
        runtime: &MlxRuntime,
        slot_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        let slot_count = i32::try_from(slot_count).expect("the slot count fits i32");
        let [gate, up, down] = &self.projections;
        Ok(Self {
            projections: [
                pad_array_to_warm_capacity(runtime, gate, slot_count)?,
                pad_array_to_warm_capacity(runtime, up, slot_count)?,
                pad_array_to_warm_capacity(runtime, down, slot_count)?,
            ],
        })
    }

    fn write_expert_into_slot(
        &mut self,
        runtime: &MlxRuntime,
        source: &Self,
        source_expert_row: usize,
        slot: usize,
    ) -> Result<(), MlxRuntimeError> {
        let source_row = i32::try_from(source_expert_row).expect("the expert row fits i32");
        let slot = i32::try_from(slot).expect("the slot fits i32");
        for (table_projection, source_projection) in
            self.projections.iter_mut().zip(&source.projections)
        {
            *table_projection = write_row_into_slot(
                runtime,
                table_projection,
                source_projection,
                source_row,
                slot,
            )?;
        }
        Ok(())
    }

    /// A family's filler writes its own pack layout, which this page has none of.
    fn can_be_filled_from_storage(&self) -> bool {
        false
    }

    fn gather_slots(&self, runtime: &MlxRuntime, slots: &[usize]) -> Result<Self, MlxRuntimeError> {
        let slot_indices: Vec<u32> = slots
            .iter()
            .map(|&slot| u32::try_from(slot).expect("the slot fits u32"))
            .collect();
        let slot_index_array = MlxArray::from_u32(
            &slot_indices,
            &[i32::try_from(slot_indices.len()).expect("the slot count fits i32")],
        )?;
        let [gate, up, down] = &self.projections;
        Ok(Self {
            projections: [
                runtime.take_axis(gate, &slot_index_array, 0)?,
                runtime.take_axis(up, &slot_index_array, 0)?,
                runtime.take_axis(down, &slot_index_array, 0)?,
            ],
        })
    }
}
