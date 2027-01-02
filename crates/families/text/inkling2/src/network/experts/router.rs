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
        let expert_logits = runtime.matmul(&widened(runtime, token_rows)?, &self.scoring_matrix)?;
        if let Some(fused) =
            try_router_sigmoid_topk(runtime, &expert_logits, &self.choice_bias, routing)?
        {
            return Ok(fused);
        }
        route_from_logits_composed(runtime, &expert_logits, &self.choice_bias, routing)
    }
}

fn route_from_logits_composed(
    runtime: &MlxRuntime,
    expert_logits: &MlxArray,
    choice_bias: &MlxArray,
    routing: &ExpertRouting,
) -> Result<ExpertRoute, MlxRuntimeError> {
    let token_count = expert_logits.shape()[0];
    let expert_scores = runtime.sigmoid(expert_logits)?;
    let choice_scores = runtime.add(&expert_scores, choice_bias)?;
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

#[cfg(target_os = "macos")]
thread_local! {
    static ROUTER_TOPK_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

#[cfg(target_os = "macos")]
fn try_router_sigmoid_topk(
    runtime: &MlxRuntime,
    expert_logits: &MlxArray,
    choice_bias: &MlxArray,
    routing: &ExpertRouting,
) -> Result<Option<ExpertRoute>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};

    let shape = expert_logits.shape();
    let is_supported = shape.len() == 2
        && shape[0] > 0
        && shape[1] == 128
        && routing.experts_per_token == 8
        && expert_logits.dtype() == MlxDtype::Float32
        && choice_bias.dtype() == MlxDtype::Float32
        && choice_bias.shape() == [128];
    if !is_supported {
        return Ok(None);
    }
    let token_count = shape[0];
    crate::metal_kernels::with_cached_metal_kernel(
        &ROUTER_TOPK_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_ROUTER_SIGMOID_TOPK,
        |kernel| {
            let route_scale = runtime.array_from_f32(&[routing.route_scale], &[])?;
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[expert_logits, choice_bias, &route_scale],
                &[
                    MlxMetalKernelOutput::new(vec![token_count, 8], MlxDtype::UInt32),
                    MlxMetalKernelOutput::new(vec![token_count, 8], MlxDtype::Float32),
                ],
                [32, token_count, 1],
                [32, 1, 1],
                &[],
            )?;
            let [expert_indices, expert_weights]: [MlxArray; 2] = outputs
                .try_into()
                .map_err(|_| crate::network::forward_error("router kernel returned wrong count"))?;
            Ok(Some(ExpertRoute {
                expert_indices,
                expert_weights,
            }))
        },
    )
}

#[cfg(not(target_os = "macos"))]
fn try_router_sigmoid_topk(
    _runtime: &MlxRuntime,
    _expert_logits: &MlxArray,
    _choice_bias: &MlxArray,
    _routing: &ExpertRouting,
) -> Result<Option<ExpertRoute>, MlxRuntimeError> {
    Ok(None)
}

impl WeightArrays for Router {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.scoring_matrix, &self.choice_bias]);
    }
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) mod router_tests {
    use serial_test::file_serial;

    use super::{route_from_logits_composed, try_router_sigmoid_topk};
    use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::test_mlx_runtime;
    use crate::pack::ExpertRouting;

    #[test]
    #[file_serial]
    fn should_match_composed_router_top8_indices_and_weights() {
        let runtime = test_mlx_runtime();
        let tokens = 8_i32;
        let routing = ExpertRouting {
            experts_per_token: 8,
            route_scale: 2.5,
            gate_softcap: 7.0,
            up_softcap: 7.0,
        };
        let logits: Vec<f32> = (0..(tokens * 128))
            .map(|i| (((i * 37 + 11) % 257) as f32 - 128.0) * 0.04)
            .collect();
        let bias: Vec<f32> = (0..128)
            .map(|i| (((i * 17) % 53) as f32 - 26.0) * 0.01)
            .collect();
        let logits_arr = runtime
            .array_from_f32(&logits, &[tokens, 128])
            .expect("logits");
        let bias_arr = runtime.array_from_f32(&bias, &[128]).expect("bias");

        let expected =
            route_from_logits_composed(&runtime, &logits_arr, &bias_arr, &routing).expect("ref");
        let actual = try_router_sigmoid_topk(&runtime, &logits_arr, &bias_arr, &routing)
            .expect("fused")
            .expect("kernel active");

        let exp_ids = expected.expert_indices.to_vec_u32().expect("exp ids");
        let act_ids = actual.expert_indices.to_vec_u32().expect("act ids");
        let exp_w = expected.expert_weights.to_vec_f32().expect("exp w");
        let act_w = actual.expert_weights.to_vec_f32().expect("act w");

        for t in 0..(tokens as usize) {
            let mut exp_pairs: Vec<(u32, f32)> = (0..8)
                .map(|s| (exp_ids[t * 8 + s], exp_w[t * 8 + s]))
                .collect();
            let mut act_pairs: Vec<(u32, f32)> = (0..8)
                .map(|s| (act_ids[t * 8 + s], act_w[t * 8 + s]))
                .collect();
            exp_pairs.sort_by_key(|p| p.0);
            act_pairs.sort_by_key(|p| p.0);
            for (&(ei, ew), &(ai, aw)) in exp_pairs.iter().zip(&act_pairs) {
                assert_eq!(ei, ai, "token {t} expert set mismatch");
                assert!(
                    (ew - aw).abs() < 1e-5,
                    "token {t} expert {ei} weight mismatch: {ew} vs {aw}"
                );
            }
        }
    }
}
