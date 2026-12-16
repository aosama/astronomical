use std::collections::HashMap;

use mlx_bridge::MlxArray;

use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::fused_projections::FusedDenseMlpGateUp;
use crate::qwen3_5_core::model_math::tensor_slicing;
use crate::qwen3_5_core::model_math::weights;
use text_generation::execution_error::TextExecutionError;

/// Pre-bound projections for one dense Qwen3.5 SwiGLU MLP layer.
#[derive(Debug)]
pub struct Qwen3_5DenseMlpWeights {
    pub gate_projection: Qwen3_5DenseProjection,
    pub up_projection: Qwen3_5DenseProjection,
    pub down_projection: Qwen3_5DenseProjection,
    pub fused_gate_up_projection: Option<FusedDenseMlpGateUp>,
}

impl Qwen3_5DenseMlpWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.gate_projection.append_array_references(arrays);
        self.up_projection.append_array_references(arrays);
        self.down_projection.append_array_references(arrays);
        if let Some(fused) = &self.fused_gate_up_projection {
            fused.combined.append_array_references(arrays);
        }
    }
}

pub fn bind_qwen3_5_dense_mlp_weights(
    bound_tensors: &mut HashMap<String, MlxArray>,
    qwen3_5_config: &Qwen3_5Config,
    decoder_layer_prefix: &str,
) -> Result<Qwen3_5DenseMlpWeights, TextExecutionError> {
    let dense_mlp_prefix = format!("{decoder_layer_prefix}.mlp");
    Ok(Qwen3_5DenseMlpWeights {
        gate_projection: weights::take_dense_projection(
            bound_tensors,
            qwen3_5_config,
            &format!("{dense_mlp_prefix}.gate_proj"),
        )?,
        up_projection: weights::take_dense_projection(
            bound_tensors,
            qwen3_5_config,
            &format!("{dense_mlp_prefix}.up_proj"),
        )?,
        down_projection: weights::take_dense_projection(
            bound_tensors,
            qwen3_5_config,
            &format!("{dense_mlp_prefix}.down_proj"),
        )?,
        fused_gate_up_projection: None,
    })
}

impl Qwen3_5ModelBase {
    pub fn forward_qwen3_5_dense_mlp(
        &self,
        normalized_attention: &MlxArray,
        dense_mlp_weights: &Qwen3_5DenseMlpWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let (gate_activations, up_activations) =
            if let Some(fused) = &dense_mlp_weights.fused_gate_up_projection {
                let combined = self.quantized_linear(normalized_attention, &fused.combined)?;
                let gate = tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    &combined,
                    0,
                    fused.gate_width,
                )?;
                let up = tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    &combined,
                    fused.gate_width,
                    fused.gate_width + fused.up_width,
                )?;
                (gate, up)
            } else {
                let shared_input = self.shared_projection_source(normalized_attention);
                let gate = shared_input.project(&dense_mlp_weights.gate_projection)?;
                let up = shared_input.project(&dense_mlp_weights.up_projection)?;
                (gate, up)
            };
        let activated_intermediate_states = self.runtime.apply_compiled_swiglu(
            &self.compiled_swiglu,
            &gate_activations,
            &up_activations,
        )?;
        self.quantized_linear(
            &activated_intermediate_states,
            &dense_mlp_weights.down_projection,
        )
    }
}
