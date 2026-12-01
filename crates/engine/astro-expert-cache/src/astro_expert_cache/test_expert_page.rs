//! The expert page the table's own tests hold: three float32 arrays with
//! an expert per row, standing for a family's three projections, so the
//! tests exercise the tables and their policy without any family's layout.

use engine_core::expert_paging::{ExpertSlotPage, ExpertWeightPage};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::AstroExpertCache;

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

    fn with_page_arrays(&self, arrays: Vec<MlxArray>) -> Result<Self, MlxRuntimeError> {
        let projections: [MlxArray; 3] =
            arrays
                .try_into()
                .map_err(|_| MlxRuntimeError::RuntimeOperation {
                    operation: "rebuild a test page",
                    description: "a test page has three projections".to_owned(),
                })?;
        Ok(Self { projections })
    }

    /// A family's filler writes its own pack layout, which this page has none of.
    fn can_be_filled_from_storage(&self) -> bool {
        false
    }
}
