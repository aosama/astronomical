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
    materialize_and_detach_table_weight_batch(runtime, std::slice::from_ref(weights))
}

/// Evaluates and detaches every array across a batch of warm-table owners —
/// plus any family-owned derived views such as 1-expert fused-MoE slices — in
/// one GPU synchronization instead of separate growth and prewarm syncs.
pub fn materialize_and_detach_table_weight_batch<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    weight_pages: &[Page],
) -> Result<(), MlxRuntimeError> {
    if weight_pages.is_empty() {
        return Ok(());
    }
    let mut prepared_views = Vec::with_capacity(weight_pages.len());
    for weights in weight_pages {
        if let Some(page_views) = weights.prepare_derived_views(runtime)? {
            prepared_views.push(page_views);
        }
    }
    let mut array_references = Vec::new();
    for weights in weight_pages {
        weights.append_page_arrays(&mut array_references);
    }
    for page_views in &prepared_views {
        page_views.append_view_arrays(&mut array_references);
    }
    runtime.evaluate_arrays(&array_references)?;
    for array in array_references {
        mlx_c_fork::detach_array(array).map_err(|error| MlxRuntimeError::RuntimeOperation {
            operation: "detach a warm table from its lazy graph",
            description: error.to_string(),
        })?;
    }
    for page_views in prepared_views {
        page_views.commit_evaluated_views()?;
    }
    Ok(())
}
