//! Kept dense layers in register order (issues #2568 and #2585).
//!
//! A model that hosts a drafter verifies a draft tree of about sixteen rows
//! every round, and a drafted reply must equal the plain one (issue #2599).
//! The register-ordered kernel gives a row the same bits whatever rows share
//! its call, where MLX's quantized matmul rounds a row among four or more
//! differently from the same row alone; at a tree's row count the two cost
//! the same since MLX 0.32.5 (`cargo measure k-row-verify-cost`). The
//! conversion is applied to each layer the streamer keeps when the drafter
//! binds, so a model with every layer kept verifies the same way.
//!
//! Only kept layers convert. A streamed layer is read from the SSD for one
//! forward in MLX's layout, and converting it would cost more than the pass
//! it serves; kept and streamed layers sit side by side because each
//! projection multiplies through the kernel its own storage names.
//!
//! A converted layer takes the same bytes as the one it replaces (the codes
//! word for word, scale and bias pairs in place of two arrays), so the
//! streamer's payload figures and the governor's plan are unchanged.

use std::rc::Rc;

use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model::register_ordered_projections::convert_layer_projections_to_register_order;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use crate::qwen3_5_core::model_math::fused_projections::{
    FusedProjectionCounts, fuse_decoder_layer_shared_projections,
};
use crate::qwen3_5_text::model::dense_layer_streamer::Qwen3_5DenseLayerStreamer;
use crate::qwen3_5_text::model::streaming_model::Qwen3_5TextModel;
use crate::row_batched_matmul::RowBatchedMatmulKernels;

/// How a layer read from the SSD is bound: the model's configuration and
/// whether its normalization offsets are stored the Hugging Face way.
#[derive(Clone, Copy)]
pub struct LayerBinding<'model> {
    pub qwen3_5_config: &'model Qwen3_5Config,
    pub raw_hugging_face_norm_offsets_apply: bool,
}

impl Qwen3_5DenseLayerStreamer {
    /// Reads one layer to be kept and evaluates it, in register order when
    /// `register_order_kernels` are given. Converting before the layer is
    /// kept means no forward ever sees it in both layouts.
    pub(in crate::qwen3_5_text::model) fn read_layer_to_keep(
        &self,
        runtime: &MlxRuntime,
        layer_binding: LayerBinding<'_>,
        layer_index: usize,
        register_order_kernels: Option<&RowBatchedMatmulKernels>,
        fusion_policy: (bool, bool),
    ) -> Result<(Qwen3_5DecoderLayerWeights, u64), TextExecutionError> {
        let mut layer_weights = self.read_layer(
            runtime,
            layer_binding.qwen3_5_config,
            layer_binding.raw_hugging_face_norm_offsets_apply,
            layer_index,
        )?;
        let mut added_padding_bytes = 0_u64;
        if let Some(register_order_kernels) = register_order_kernels {
            match fuse_decoder_layer_shared_projections(
                runtime,
                &mut layer_weights,
                fusion_policy.0,
                fusion_policy.1,
            ) {
                Ok(layer_counts) => added_padding_bytes = layer_counts.added_padding_bytes,
                Err(fusion_error) => {
                    tracing::warn!(
                        layer_index,
                        %fusion_error,
                        "skipping shared-input projection fusion while keeping dense layer"
                    );
                }
            }
            convert_layer_projections_to_register_order(
                runtime,
                register_order_kernels,
                &mut layer_weights,
            )?;
        }
        let mut layer_arrays = Vec::new();
        layer_weights.append_array_references(&mut layer_arrays);
        runtime.evaluate_arrays(&layer_arrays)?;
        Ok((layer_weights, added_padding_bytes))
    }

    /// Fuses eligible sibling shared-input projections on the currently kept
    /// dense layers without materializing lazy unused layer shells (#3177).
    pub fn fuse_kept_layers_shared_projections(
        &self,
        runtime: &MlxRuntime,
        allow_attention_fusion: bool,
        allow_linear_output_gate_fusion: bool,
    ) -> FusedProjectionCounts {
        let mut total = FusedProjectionCounts::default();
        let mut kept_layers = self.kept_layer_weights.borrow_mut();
        let mut padding_by_layer = self.kept_layer_padding_bytes.borrow_mut();
        padding_by_layer.resize(kept_layers.len(), 0);
        for (layer_index, kept_layer_weights) in kept_layers.iter_mut().enumerate() {
            let Some(solely_held_layer_weights) = Rc::get_mut(kept_layer_weights) else {
                continue;
            };
            match fuse_decoder_layer_shared_projections(
                runtime,
                solely_held_layer_weights,
                allow_attention_fusion,
                allow_linear_output_gate_fusion,
            ) {
                Ok(layer_counts) => {
                    padding_by_layer[layer_index] = padding_by_layer[layer_index]
                        .saturating_add(layer_counts.added_padding_bytes);
                    total.add_assign(layer_counts);
                }
                Err(fusion_error) => {
                    tracing::warn!(%fusion_error, "skipping kept dense-layer shared-input fusion");
                }
            }
        }
        total
    }

    /// Converts the layers kept now and returns how many projections were
    /// converted. A layer a forward still holds is left in MLX's layout,
    /// which is as exact and only slower; the conversion runs while a
    /// drafter binds, when no forward does.
    pub fn convert_kept_layers_to_register_order(
        &self,
        runtime: &MlxRuntime,
        register_order_kernels: &RowBatchedMatmulKernels,
    ) -> Result<usize, TextExecutionError> {
        let mut converted_projection_count = 0;
        for kept_layer_weights in self.kept_layer_weights.borrow_mut().iter_mut() {
            let Some(solely_held_layer_weights) = Rc::get_mut(kept_layer_weights) else {
                continue;
            };
            converted_projection_count += convert_layer_projections_to_register_order(
                runtime,
                register_order_kernels,
                solely_held_layer_weights,
            )?;
        }
        Ok(converted_projection_count)
    }
}

impl Qwen3_5TextModel {
    /// The kernels a layer read to be kept is converted with: present once a
    /// drafter's tree kernels are declared, absent for a model that decodes
    /// a row a step, whose projections keep MLX's layout.
    pub(in crate::qwen3_5_text::model) fn kept_layer_register_order_kernels(
        &self,
    ) -> Option<&RowBatchedMatmulKernels> {
        self.optional_accelerators
            .register_ordered_matmul_kernels
            .as_ref()
    }

    /// Converts what this model holds into register order for a drafter
    /// that is binding, once this GPU's capability probe has run the
    /// kernels: any eligible 4-bit/2-bit output head (dense or sparse MoE,
    /// issue #3174) and the dense layers kept now, while a dense layer kept
    /// later converts as it is read. Returns how many projections converted,
    /// or `None` on a GPU without the matrix units, where nothing can convert.
    pub fn convert_projections_to_register_order(
        &mut self,
        performance_attribution: &mut crate::PerformanceAttribution,
    ) -> Result<Option<usize>, TextExecutionError> {
        if !self.runs_row_batched_matrix_unit_kernels(performance_attribution) {
            return Ok(None);
        }
        self.declare_register_ordered_kernels()?;
        Ok(Some(
            self.convert_hosted_output_head_to_register_order()?
                + self.convert_kept_dense_layers_to_register_order()?,
        ))
    }

    /// Fuses shared-input sibling projections on the currently kept dense
    /// layers without touching lazy unused layer shells (#3177). Padding bytes
    /// are recorded per kept layer on `dense_layer_streamer` so eviction drops
    /// them automatically.
    pub fn fuse_kept_dense_layer_projections(&self) -> FusedProjectionCounts {
        let Some(dense_layer_streamer) = &self.dense_layer_streamer else {
            return FusedProjectionCounts::default();
        };
        let (allow_attention_fusion, allow_linear_output_gate_fusion) =
            self.base.shared_projection_fusion_policy();
        let counts = dense_layer_streamer.fuse_kept_layers_shared_projections(
            &self.runtime,
            allow_attention_fusion,
            allow_linear_output_gate_fusion,
        );
        if counts.total() > 0 {
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        counts
    }

    /// Converts the dense layers kept now, for a drafter that is binding.
    /// Returns 0 for a sparse model, whose expert stacks stay in MLX's
    /// layout for the gathered expert kernels, and before the kernels are
    /// declared.
    #[doc(hidden)]
    pub fn convert_kept_dense_layers_to_register_order(&self) -> Result<usize, TextExecutionError> {
        if self.dense_layer_streamer.is_none() || self.kept_layer_register_order_kernels().is_none()
        {
            return Ok(0);
        }
        // Fuse eligible sibling projections before register-order conversion so
        // `[q; k; v]`, `[qkv; z; b; a]`, and `[gate; up]` each convert into one
        // contiguous register-ordered projection (#3177).
        let fused_counts = self.fuse_kept_dense_layer_projections();
        if fused_counts.total() > 0 {
            tracing::info!(
                linear_attention_layers = fused_counts.linear_attention_layers,
                full_attention_layers = fused_counts.full_attention_layers,
                dense_mlp_layers = fused_counts.dense_mlp_layers,
                "decode path: fused kept dense-layer projections before register-order conversion"
            );
        }
        let (Some(dense_layer_streamer), Some(register_order_kernels)) = (
            &self.dense_layer_streamer,
            self.kept_layer_register_order_kernels(),
        ) else {
            return Ok(0);
        };
        dense_layer_streamer
            .convert_kept_layers_to_register_order(&self.runtime, register_order_kernels)
    }

    /// Converts an eligible 4-bit/2-bit output head to register order when a
    /// drafter binds, on both dense and sparse MoE targets (issue #3174).
    /// Heads with other bit widths (e.g. 6-bit/8-bit) or tied embeddings are
    /// left unchanged and return 0.
    pub(in crate::qwen3_5_text::model) fn convert_hosted_output_head_to_register_order(
        &mut self,
    ) -> Result<usize, TextExecutionError> {
        let Some(register_order_kernels) = self
            .optional_accelerators
            .register_ordered_matmul_kernels
            .take()
        else {
            return Ok(0);
        };
        let converted_head_count =
            self.convert_output_head_to_register_order(&register_order_kernels);
        self.optional_accelerators.register_ordered_matmul_kernels = Some(register_order_kernels);
        converted_head_count
    }
}
