//! Flash-Next's multi-lane residual and the hyper-connections that read it.
//!
//! Instead of one residual vector per token, Flash-Next carries `lanes`
//! of them side by side (`[.., lanes * hidden]`). Before each attention and
//! each expert block, a hyper-connection normalizes every lane, mixes the
//! lanes down to one hidden state for the block, and scores how strongly
//! the block's output is written back to each lane. The model's last mixer
//! only mixes, and its output feeds the vocabulary head directly; it is why
//! the checkpoint has no final norm.

use std::collections::HashMap;

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};
use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::fused_projections::{
    FusedDownAndWriteBack, FusedProjectionCounts, fuse_decoder_layer_shared_projections,
};
use crate::qwen3_5_core::model_math::tensor_slicing;
use crate::qwen3_5_core::model_math::weights::take_dense_projection;

use super::centered_norm::grouped_rms_norm;
use super::lane_mixing_kernels::{LaneMixingKernels, are_all_bfloat16};
pub use super::lane_mixing_proof::fused_lane_mixing_matches_the_composed_steps;
use super::lane_mixing_proof::proven_lane_mixing_kernels;
use runtime_integration::MlxRuntime;

/// One hyper-connection's projections. Its lane norm is bound where the
/// Qwen 3.5 norm it replaces is: the layer's input or post-attention norm,
/// or the model's final norm.
#[derive(Debug)]
pub struct HyperConnectionWeights {
    pub mix_down: Qwen3_5DenseProjection,
    pub mix_up: Qwen3_5DenseProjection,
    /// Scores each lane's share of the block output; absent on the final
    /// mixer, which writes nothing back.
    pub write_back: Option<Qwen3_5DenseProjection>,
    /// Concatenated `[mix_down; write_back]` built at load time so both
    /// outputs share one `QuantizedMatmul` over the normalized lanes.
    pub fused_down_and_write_back: Option<FusedDownAndWriteBack>,
}

/// What a hyper-connection hands a block, and keeps for writing back.
pub struct LaneRead {
    /// The block's input: the lanes mixed down to one hidden state.
    pub block_input: MlxArray,
    /// The lanes as they were before the block.
    pub lanes: MlxArray,
    /// `[.., lanes]`: how much of the block output each lane receives.
    pub write_back_weights: MlxArray,
}

impl HyperConnectionWeights {
    /// Takes the connection under `prefix` out of the bound tensors.
    pub fn take(
        bound_tensors: &mut HashMap<String, MlxArray>,
        config: &Qwen3_5Config,
        prefix: &str,
        writes_back_to_lanes: bool,
    ) -> Result<Self, TextExecutionError> {
        Ok(Self {
            mix_down: take_dense_projection(
                bound_tensors,
                config,
                &format!("{prefix}.input_mix_weight_down"),
            )?,
            mix_up: take_dense_projection(
                bound_tensors,
                config,
                &format!("{prefix}.input_mix_weight_up"),
            )?,
            write_back: writes_back_to_lanes
                .then(|| {
                    take_dense_projection(
                        bound_tensors,
                        config,
                        &format!("{prefix}.block_inject_weight"),
                    )
                })
                .transpose()?,
            fused_down_and_write_back: None,
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        if let Some(fused) = &self.fused_down_and_write_back {
            fused.combined.append_array_references(arrays);
        } else {
            self.mix_down.append_array_references(arrays);
            if let Some(write_back) = &self.write_back {
                write_back.append_array_references(arrays);
            }
        }
        self.mix_up.append_array_references(arrays);
    }
}

impl Qwen3_5ModelBase {
    /// Normalizes the lanes and mixes them into a block's input.
    ///
    /// `mix = silu(down(norm(lanes)) / lanes)`, then each lane is weighted by
    /// `sigmoid(up(mix))` and the lanes are averaged, as the reference does.
    pub fn read_lanes(
        &self,
        lanes: &MlxArray,
        lane_norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let hidden_size = self.config.hidden_size() as i32;
        let lane_count = architecture.residual_lane_count as i32;
        let epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        if let Some(fused) = super::hc_decode_kernels::try_read_lanes_fused(
            self.optional_accelerators.hc_decode_kernels.as_ref(),
            &self.runtime,
            lanes,
            lane_norm_scale,
            connection,
            lane_count,
            hidden_size,
            epsilon,
            true,
            None,
        )? {
            return Ok((fused.block_input, fused.normalized_lanes));
        }
        let normalized =
            self.grouped_rms_norm_or_composed(lanes, lane_norm_scale, hidden_size, epsilon)?;
        let projected_down = self.quantized_linear(&normalized, &connection.mix_down)?;
        let mix = self.lane_mix_gate(&projected_down, lane_count)?;
        let raw_lane_weights = self.quantized_linear(&mix, &connection.mix_up)?;
        let block_input = self.fused_or_composed_lane_read(
            &raw_lane_weights,
            &normalized,
            lane_count,
            hidden_size,
        )?;
        Ok((block_input, normalized))
    }

    /// Reads the lanes for a decoder-layer block, with write-back weights.
    pub fn read_lanes_for_block(
        &self,
        lanes: &MlxArray,
        lane_norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<LaneRead, TextExecutionError> {
        let hidden_size = self.config.hidden_size() as i32;
        let lane_count = architecture.residual_lane_count as i32;
        if let Some(fused) = super::hc_decode_kernels::try_read_lanes_fused(
            self.optional_accelerators.hc_decode_kernels.as_ref(),
            &self.runtime,
            lanes,
            lane_norm_scale,
            connection,
            lane_count,
            hidden_size,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
            false,
            None,
        )? {
            return Ok(fused.into_lane_read());
        }
        self.read_lanes_for_block_composed(lanes, lane_norm_scale, connection, architecture)
    }

    fn read_lanes_for_block_composed(
        &self,
        lanes: &MlxArray,
        lane_norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<LaneRead, TextExecutionError> {
        let lane_count = architecture.residual_lane_count as i32;
        if let Some(fused) = &connection.fused_down_and_write_back {
            return self.read_lanes_for_block_fused(
                lanes,
                lane_norm_scale,
                connection,
                fused,
                lane_count,
            );
        }
        let write_back =
            connection
                .write_back
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "a decoder-layer hyper-connection must write back to its lanes",
                })?;
        let (block_input, normalized) =
            self.read_lanes(lanes, lane_norm_scale, connection, architecture)?;
        let scores = self.quantized_linear(&normalized, write_back)?;
        let write_back_weights = self.lane_write_back_weights(&scores, lane_count)?;
        Ok(LaneRead {
            block_input,
            lanes: lanes.retain()?,
            write_back_weights,
        })
    }

    /// Writes `previous_block_output` back into `previous_read.lanes` and
    /// immediately reads the updated lanes for the next block in two Metal
    /// launches when the 2-launch HC decode kernels apply, avoiding a separate
    /// write-back launch and intermediate lane write on decode/verify windows.
    pub fn read_lanes_for_block_after_write_back(
        &self,
        previous_block_output: &MlxArray,
        previous_read: &LaneRead,
        lane_norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<LaneRead, TextExecutionError> {
        let hidden_size = self.config.hidden_size() as i32;
        let lane_count = architecture.residual_lane_count as i32;
        if let Some(hc_kernels) = self.optional_accelerators.hc_decode_kernels.as_ref()
            && let Some(fused) = hc_kernels.read_lanes(
                &self.runtime,
                &previous_read.lanes,
                lane_norm_scale,
                connection,
                lane_count,
                hidden_size,
                f32::from_bits(self.config.rms_norm_epsilon_bits()),
                Some(super::hc_decode_kernels::PendingLaneWriteBack {
                    block_output: previous_block_output,
                    write_back_weights: &previous_read.write_back_weights,
                }),
            )?
        {
            return Ok(fused.into_lane_read());
        }
        let updated_lanes = self.write_back_to_lanes(previous_block_output, previous_read)?;
        self.read_lanes_for_block(&updated_lanes, lane_norm_scale, connection, architecture)
    }

    fn read_lanes_for_block_fused(
        &self,
        lanes: &MlxArray,
        lane_norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        fused: &FusedDownAndWriteBack,
        lane_count: i32,
    ) -> Result<LaneRead, TextExecutionError> {
        let hidden_size = self.config.hidden_size() as i32;
        let normalized = self.grouped_rms_norm_or_composed(
            lanes,
            lane_norm_scale,
            hidden_size,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        let combined = self.quantized_linear(&normalized, &fused.combined)?;
        let projected_down = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &combined,
            0,
            fused.mix_down_width,
        )?;
        let scores = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &combined,
            fused.mix_down_width,
            fused.mix_down_width + fused.write_back_width,
        )?;
        let mix = self.lane_mix_gate(&projected_down, lane_count)?;
        let raw_lane_weights = self.quantized_linear(&mix, &connection.mix_up)?;
        let block_input = self.fused_or_composed_lane_read(
            &raw_lane_weights,
            &normalized,
            lane_count,
            hidden_size,
        )?;
        let write_back_weights = self.lane_write_back_weights(&scores, lane_count)?;
        Ok(LaneRead {
            block_input,
            lanes: lanes.retain()?,
            write_back_weights,
        })
    }

    /// Adds `block_output` to every lane, weighted per lane.
    pub fn write_back_to_lanes(
        &self,
        block_output: &MlxArray,
        lane_read: &LaneRead,
    ) -> Result<MlxArray, TextExecutionError> {
        self.fused_or_composed_write_back(block_output, lane_read)
    }

    /// The last token's vocabulary logits, float32: the final mixer folds
    /// the lanes into one hidden state, which feeds the head directly.
    pub fn lane_mixed_vocabulary_logits(
        &self,
        lanes: &MlxArray,
        lane_mixer: &HyperConnectionWeights,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let lane_norm_scale = &self.weights.final_normalization_weight;
        let architecture =
            self.config
                .qwen4_exp_architecture()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "only a Flash-Next model mixes residual lanes",
                })?;
        let lane_width = lanes.shape()[2];
        let last_lanes = self.runtime.slice(
            lanes,
            &[0, token_count - 1, 0],
            &[1, token_count, lane_width],
            &[1, 1, 1],
        )?;
        let (mixed, _) =
            self.read_lanes(&last_lanes, lane_norm_scale, lane_mixer, &architecture)?;
        let logits = self.quantized_linear(&mixed, &self.weights.language_model_head_weights)?;
        Ok(self
            .runtime
            .astype(&logits, mlx_bridge::MlxDtype::Float32)?)
    }

    /// Float32 logits for every row of `lanes`, `[1, rows, vocabulary]`: what
    /// verifying a drafted block compares each draft against.
    pub fn lane_mixed_vocabulary_logits_for_every_row(
        &self,
        lanes: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let (Some(lane_mixer), Some(architecture)) = (
            self.weights.final_lane_mixer.as_deref(),
            self.config.qwen4_exp_architecture(),
        ) else {
            return Err(TextExecutionError::InvalidInput {
                description: "only a Flash-Next model mixes residual lanes",
            });
        };
        let (mixed, _) = self.read_lanes(
            lanes,
            &self.weights.final_normalization_weight,
            lane_mixer,
            &architecture,
        )?;
        let logits = self.quantized_linear(&mixed, &self.weights.language_model_head_weights)?;
        Ok(self
            .runtime
            .astype(&logits, mlx_bridge::MlxDtype::Float32)?)
    }

    /// What the first decoder layer reads: the embeddings themselves, or for
    /// Flash-Next the residual lanes they start. Embeddings already widened
    /// into lanes pass through, so every forward entry can call this.
    pub fn decoder_layer_input(
        &self,
        embeddings: MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return Ok(embeddings);
        };
        if embeddings.shape().last().copied() != Some(self.config.hidden_size() as i32) {
            return Ok(embeddings);
        }
        self.lanes_from_embeddings(&embeddings, &architecture)
    }

    /// The first lanes of a forward: every lane starts as the embedding.
    pub fn lanes_from_embeddings(
        &self,
        embeddings: &MlxArray,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let lane_count = architecture.residual_lane_count as usize;
        let copies = vec![embeddings; lane_count];
        Ok(self.runtime.concatenate_axis(&copies, -1)?)
    }
}

/// `[.., lanes * hidden]` viewed as `[.., lanes, hidden]`.
fn lane_split_shape(shape: &[i32], lane_count: i32, hidden_size: i32) -> Vec<i32> {
    let mut lane_shape = shape[..shape.len() - 1].to_vec();
    lane_shape.extend([lane_count, hidden_size]);
    lane_shape
}

#[cfg(test)]
#[path = "hyper_connection_tests.rs"]
mod hyper_connection_tests;

/// The lane mixers' element-wise steps: one fused kernel each once the
/// model has proven the kernels on this GPU, otherwise MLX's own primitives.
impl Qwen3_5ModelBase {
    /// The fused kernels when they are enabled and every operand is the
    /// dtype they are proven for.
    fn lane_mixing_kernels_for(&self, operands: &[&MlxArray]) -> Option<&LaneMixingKernels> {
        if !are_all_bfloat16(operands) {
            return None;
        }
        self.optional_accelerators.lane_mixing_kernels.as_ref()
    }

    /// Grouped RMS norm through the fused Metal kernel when proven on this GPU,
    /// falling back to composed MLX primitives otherwise.
    pub fn grouped_rms_norm_or_composed(
        &self,
        norm_input: &MlxArray,
        norm_scale: &MlxArray,
        group_width: i32,
        epsilon: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) = self.optional_accelerators.lane_mixing_kernels.as_ref()
            && let Some(fused_normalized) = kernels.grouped_rms_norm(
                &self.runtime,
                norm_input,
                norm_scale,
                group_width,
                epsilon,
            )?
        {
            return Ok(fused_normalized);
        }
        grouped_rms_norm(&self.runtime, norm_input, norm_scale, group_width, epsilon)
    }

    /// `bfloat16(float32(normalized_output) * sigmoid(float32(output_gate)))`
    /// through the fused Metal kernel when proven, or composed MLX primitives.
    pub fn precise_sigmoid_gate_or_composed(
        &self,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) = self.lane_mixing_kernels_for(&[normalized_output, output_gate])
            && let Some(gated) =
                kernels.precise_sigmoid_gate(&self.runtime, normalized_output, output_gate)?
        {
            return Ok(gated);
        }
        composed_precise_sigmoid_gate(&self.runtime, normalized_output, output_gate)
    }

    /// Causal dilated depthwise 1D convolution + SiLU through the fused Metal
    /// kernel when proven, or MLX `conv1d` + `silu` otherwise.
    pub fn dilated_depthwise_conv1d_silu_or_composed(
        &self,
        convolution_input: &MlxArray,
        convolution_weight: &MlxArray,
        dilation: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(kernels) =
            self.lane_mixing_kernels_for(&[convolution_input, convolution_weight])
            && let Some(convolved) = kernels.dilated_depthwise_conv1d_silu(
                &self.runtime,
                convolution_input,
                convolution_weight,
                dilation,
            )?
        {
            return Ok(convolved);
        }
        composed_dilated_depthwise_conv1d_silu(
            &self.runtime,
            convolution_input,
            convolution_weight,
            dilation,
        )
    }

    /// Concatenates eligible sibling dense projections that share one input
    /// tensor (hyper-connection `mix_down + write_back`, linear-attention
    /// `in_proj_qkv + z + b + a`, full-attention `q + k + v`) across every
    /// materialized decoder layer, dropping shard-map and replaced handles so
    /// the original weights are freed immediately.
    pub fn fuse_shared_input_projections(&mut self) -> FusedProjectionCounts {
        let allow_attention_fusion = self.layer_additions.borrow().is_none();
        let allow_linear_output_gate_fusion =
            allow_attention_fusion && self.optional_accelerators.output_gate_engine.is_none();
        // Drop shard-map tensor references first so replacing constituent
        // projections with `FusedIntoParent` releases their original bytes
        // immediately rather than keeping both copies resident (same reason
        // `register_ordered_projections` clears them before conversion).
        self.weights.release_model_shard_maps();
        let mut total = FusedProjectionCounts::default();
        for layer in &mut self.weights.decoder_layer_weights {
            match fuse_decoder_layer_shared_projections(
                &self.runtime,
                layer,
                allow_attention_fusion,
                allow_linear_output_gate_fusion,
            ) {
                Ok(layer_counts) => {
                    total.hyper_connections += layer_counts.hyper_connections;
                    total.linear_attention_layers += layer_counts.linear_attention_layers;
                    total.full_attention_layers += layer_counts.full_attention_layers;
                    total.added_padding_bytes = total
                        .added_padding_bytes
                        .saturating_add(layer_counts.added_padding_bytes);
                }
                Err(fusion_error) => {
                    tracing::warn!(%fusion_error, "skipping shared-input projection fusion for layer");
                }
            }
        }
        self.optional_accelerators.fused_projection_padding_bytes = self
            .optional_accelerators
            .fused_projection_padding_bytes
            .saturating_add(total.added_padding_bytes);
        if total.total() > 0 {
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        total
    }

    fn fused_or_composed_lane_read(
        &self,
        raw_lane_weights: &MlxArray,
        normalized: &MlxArray,
        lane_count: i32,
        hidden_size: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[raw_lane_weights, normalized]) {
            Some(kernels) => Ok(kernels.read_lanes(
                &self.runtime,
                raw_lane_weights,
                normalized,
                lane_count,
                hidden_size,
            )?),
            None => composed_lane_read(
                &self.runtime,
                raw_lane_weights,
                normalized,
                lane_count,
                hidden_size,
            ),
        }
    }

    /// `silu(projected_down / lanes)`.
    fn lane_mix_gate(
        &self,
        projected_down: &MlxArray,
        lane_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[projected_down]) {
            Some(kernels) => Ok(kernels.mix_gate(&self.runtime, projected_down)?),
            None => composed_lane_mix_gate(&self.runtime, projected_down, lane_count),
        }
    }

    /// `2 * sigmoid(scores / lanes)`: a lane may take up to twice the output.
    fn lane_write_back_weights(
        &self,
        scores: &MlxArray,
        lane_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.lane_mixing_kernels_for(&[scores]) {
            Some(kernels) => Ok(kernels.write_back_weights(&self.runtime, scores)?),
            None => composed_lane_write_back_weights(&self.runtime, scores, lane_count),
        }
    }

    fn fused_or_composed_write_back(
        &self,
        block_output: &MlxArray,
        lane_read: &LaneRead,
    ) -> Result<MlxArray, TextExecutionError> {
        let operands = [
            &lane_read.lanes,
            block_output,
            &lane_read.write_back_weights,
        ];
        match self.lane_mixing_kernels_for(&operands) {
            Some(kernels) => Ok(kernels.write_back(
                &self.runtime,
                &lane_read.lanes,
                block_output,
                &lane_read.write_back_weights,
            )?),
            None => composed_write_back(
                &self.runtime,
                &lane_read.lanes,
                block_output,
                &lane_read.write_back_weights,
            ),
        }
    }

    /// Declares the fused lane-mixing kernels and turns them on when each
    /// gives the composed steps' result bit for bit on this GPU. Returns
    /// whether they are on; a model without lanes, or a GPU on which a
    /// kernel does not compile or differs, keeps the composed steps.
    pub fn enable_fused_lane_mixing(&mut self) -> bool {
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return false;
        };
        let lane_count = architecture.residual_lane_count as i32;
        let hidden_width = self.config.hidden_size() as i32;
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        match proven_lane_mixing_kernels(&self.runtime, lane_count, hidden_width, rms_norm_epsilon)
        {
            Ok(Some(kernels)) => {
                self.optional_accelerators.lane_mixing_kernels = Some(kernels);
                if let Ok(Some(hc_decode)) = super::hc_decode_proof::proven_hc_decode_kernels(
                    &self.runtime,
                    rms_norm_epsilon,
                ) {
                    self.optional_accelerators.hc_decode_kernels = Some(hc_decode);
                }
                self.enable_sparse_attention_kernels();
                true
            }
            Ok(None) => {
                tracing::info!("the fused lane-mixing kernels are not used on this GPU");
                false
            }
            Err(kernel_error) => {
                tracing::info!(%kernel_error, "the fused lane-mixing kernels could not be proven");
                false
            }
        }
    }
}

pub(super) fn composed_lane_read(
    runtime: &MlxRuntime,
    raw_lane_weights: &MlxArray,
    normalized: &MlxArray,
    lane_count: i32,
    hidden_size: i32,
) -> Result<MlxArray, TextExecutionError> {
    let lane_weights = runtime.sigmoid(raw_lane_weights)?;
    let lane_shape = lane_split_shape(&normalized.shape(), lane_count, hidden_size);
    let weighted_lanes = runtime.multiply(
        &runtime.reshape(&lane_weights, &lane_shape)?,
        &runtime.reshape(normalized, &lane_shape)?,
    )?;
    Ok(runtime.mean_axis(&weighted_lanes, -2, false)?)
}

pub(super) fn composed_lane_mix_gate(
    runtime: &MlxRuntime,
    projected_down: &MlxArray,
    lane_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    Ok(runtime.silu(&runtime.multiply_scalar(projected_down, 1.0 / lane_count as f32)?)?)
}

pub(super) fn composed_lane_write_back_weights(
    runtime: &MlxRuntime,
    scores: &MlxArray,
    lane_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    let scaled = runtime.multiply_scalar(scores, 1.0 / lane_count as f32)?;
    Ok(runtime.multiply_scalar(&runtime.sigmoid(&scaled)?, 2.0)?)
}

pub(super) fn composed_write_back(
    runtime: &MlxRuntime,
    lanes: &MlxArray,
    block_output: &MlxArray,
    lane_weights: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    let block_output = runtime.expand_dims(block_output, -2)?;
    let weights = runtime.expand_dims(lane_weights, -1)?;
    let injected = runtime.multiply(&block_output, &weights)?;
    Ok(runtime.add(lanes, &runtime.reshape(&injected, &lanes.shape())?)?)
}

pub(super) fn composed_precise_sigmoid_gate(
    runtime: &MlxRuntime,
    normalized_output: &MlxArray,
    output_gate: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    let float32 = mlx_bridge::MlxDtype::Float32;
    let gate = runtime.sigmoid(&runtime.astype(output_gate, float32)?)?;
    let gated = runtime.multiply(&runtime.astype(normalized_output, float32)?, &gate)?;
    Ok(runtime.astype(&gated, output_gate.dtype())?)
}

pub(super) fn composed_dilated_depthwise_conv1d_silu(
    runtime: &MlxRuntime,
    convolution_input: &MlxArray,
    convolution_weight: &MlxArray,
    dilation: i32,
) -> Result<MlxArray, TextExecutionError> {
    let channel_count = convolution_input.shape()[2];
    let convolved = runtime.conv1d(
        convolution_input,
        convolution_weight,
        1,
        0,
        dilation,
        channel_count,
    )?;
    Ok(runtime.silu(&convolved)?)
}
