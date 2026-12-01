//! Detaches a table from the graphs its slot writes left behind, and takes
//! handles on a page without asking the caller for the runtime.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use engine_core::expert_paging::ExpertSlotPage;

/// Convenience trait for cloning expert weights without importing the runtime.
pub(super) trait RetainedReferenceOk {
    fn retained_reference_ok(&self) -> Self;
}

impl<Page: ExpertSlotPage> RetainedReferenceOk for Page {
    fn retained_reference_ok(&self) -> Self {
        self.retained_page().unwrap()
    }
}

/// Evaluates then detaches every array of one warm-table owner.
///
/// Row-writes leave the table arrays with lazy graphs whose inputs pin each
/// source buffer — the streamed page of a fill, the retired tensor of a
/// growth — for the table's lifetime. Evaluating first materializes the
/// writes; detaching then strips the provenance so those sources free. The
/// buffer stays valid for later reads and writes.
pub fn materialize_and_detach_table_weights<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    weights: &Page,
) -> Result<(), MlxRuntimeError> {
    let mut array_references = Vec::new();
    weights.append_page_arrays(&mut array_references);
    runtime.evaluate_arrays(&array_references)?;
    for array in array_references {
        mlx_c_fork::detach_array(array).map_err(|error| MlxRuntimeError::RuntimeOperation {
            operation: "detach a warm table from its lazy graph",
            description: error.to_string(),
        })?;
    }
    Ok(())
}
