//! Single-expert view pre-warming and retention for seated expert pages.
//!
//! Affine-quantized and unquantized pages feed `gather_qmm` / `gather_mm`
//! straight from the stacked table, so the full expert axis costs nothing
//! extra: the kernel only touches the routed rows. Remapping the route through
//! the table's slot map then stays on the graphics processor, which removes
//! the per-layer host copy of router indices and the routed-subset gather copy
//! that a seated layer would otherwise pay on every forward.

use super::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_core::model_math::fused_moe_decode::{
    FusedMoeSingleExpertViews, PendingSingleExpertViews, build_single_expert_views,
    prepare_single_expert_view_slices,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

impl Qwen3_5PagedExpertWeights {
    /// Pre-warms 1-expert offset-0 views across every unpopulated page in
    /// `pages` using a single batched GPU evaluation before a forward pass
    /// starts, preventing mid-graph `evaluate_arrays` splits at individual
    /// layers after table creation, trim, or growth.
    pub fn prewarm_single_expert_views_batch(
        runtime: &MlxRuntime,
        pages: &[&Self],
    ) -> Result<bool, MlxRuntimeError> {
        let mut pending_by_page: Vec<(&Self, PendingSingleExpertViews)> = Vec::new();
        for &page in pages {
            if page.single_expert_views.get().is_some() {
                continue;
            }
            match prepare_single_expert_view_slices(
                runtime,
                &page.gate_projection,
                &page.up_projection,
                &page.down_projection,
            )? {
                Some(pending_views) => pending_by_page.push((page, pending_views)),
                None => {
                    let _ = page.single_expert_views.set(None);
                }
            }
        }
        if pending_by_page.is_empty() {
            return Ok(false);
        }
        let mut evaluation_arrays = Vec::with_capacity(pending_by_page.len() * 18);
        for (page, pending_views) in &pending_by_page {
            pending_views.append_evaluation_arrays(
                &page.gate_projection,
                &page.up_projection,
                &page.down_projection,
                &mut evaluation_arrays,
            );
        }
        runtime.evaluate_arrays(&evaluation_arrays)?;
        drop(evaluation_arrays);
        for (page, pending_views) in pending_by_page {
            let evaluated = pending_views.into_evaluated_views(
                &page.gate_projection,
                &page.up_projection,
                &page.down_projection,
            )?;
            let _ = page.single_expert_views.set(evaluated);
        }
        Ok(true)
    }

    /// Returns the retained evaluated 1-expert offset-0 views over this page's
    /// stacked affine projections, building and evaluating them once on first
    /// use so MLX's 50 MB command-buffer threshold does not split per layer.
    pub fn retained_single_expert_views(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<Option<&FusedMoeSingleExpertViews>, MlxRuntimeError> {
        if let Some(existing_views) = self.single_expert_views.get() {
            return Ok(existing_views.as_ref());
        }
        let built = build_single_expert_views(
            runtime,
            &self.gate_projection,
            &self.up_projection,
            &self.down_projection,
        )?;
        let _ = self.single_expert_views.set(built);
        Ok(self.single_expert_views.get().and_then(Option::as_ref))
    }
}
