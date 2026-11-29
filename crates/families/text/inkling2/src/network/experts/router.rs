//! Picks each token's experts and how much each counts.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::network::precision::{wide_scalar, widened};
use crate::network::tensors::TensorScope;
use crate::network::weight_arrays::WeightArrays;
use crate::pack::ExpertRouting;

/// Keeps the weight normalization finite when every chosen score is zero.
const ROUTER_SCORE_EPSILON: f32 = 1e-20;

/// Which experts each token uses.
pub(crate) struct ExpertRoute {
    /// `[tokens, experts_per_token]`, unsigned.
    pub(crate) expert_indices: MlxArray,
    /// `[tokens, experts_per_token]`, wide.
    pub(crate) expert_weights: MlxArray,
}

pub(crate) struct Router {
    /// `[hidden, expert_count]`, wide.
    scoring_matrix: MlxArray,
    /// Added to the scores when choosing, never when weighting.
    choice_bias: MlxArray,
}

impl Router {
    pub(crate) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            scoring_matrix: tensors.transposed("weight")?,
            choice_bias: tensors.required("e_score_correction_bias")?,
        })
    }

    pub(crate) fn expert_count(&self) -> i32 {
        self.scoring_matrix.shape()[1]
    }

    /// Scores every expert, keeps the highest, and weights them by score.
    /// `token_rows` is `[tokens, hidden]`.
    pub(crate) fn route(
        &self,
        runtime: &MlxRuntime,
        token_rows: &MlxArray,
        routing: &ExpertRouting,
    ) -> Result<ExpertRoute, MlxRuntimeError> {
        let token_count = token_rows.shape()[0];
        let expert_logits = runtime.matmul(&widened(runtime, token_rows)?, &self.scoring_matrix)?;
        let expert_scores = runtime.sigmoid(&expert_logits)?;
        let choice_scores = runtime.add(&expert_scores, &self.choice_bias)?;
        let partitioned = runtime.argpartition_axis(
            &runtime.negative(&choice_scores)?,
            routing.experts_per_token - 1,
            -1,
        )?;
        let expert_indices = runtime.slice(
            &partitioned,
            &[0, 0],
            &[token_count, routing.experts_per_token],
            &[1, 1],
        )?;
        let chosen_scores = runtime.take_along_axis(&expert_scores, &expert_indices, -1)?;
        let score_total = runtime.add(
            &runtime.sum_axis(&chosen_scores, -1, true)?,
            &wide_scalar(runtime, ROUTER_SCORE_EPSILON)?,
        )?;
        let expert_weights = runtime.multiply(
            &runtime.divide(&chosen_scores, &score_total)?,
            &wide_scalar(runtime, routing.route_scale)?,
        )?;
        Ok(ExpertRoute {
            expert_indices,
            expert_weights,
        })
    }
}

impl WeightArrays for Router {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.scoring_matrix, &self.choice_bias]);
    }
}
