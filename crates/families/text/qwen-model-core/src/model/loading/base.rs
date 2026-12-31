//! The shared Qwen3.5 model base: one loaded artifact's runtime, configuration,
//! typed weights, vision tower, retained Metal kernels, and compiled graphs.
//!
//! Issue #1132: the engine wrapper (`Qwen3_5TextModel`) derefs to this base
//! for every shared field and method.

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxCompiledSwiGlu, MlxMetalKernel};
use runtime_integration::MlxRuntime;

use std::cell::RefCell;

use crate::configuration::Qwen3_5Config;
use crate::model::mlx_layout_projection::QuantizedProjectionParts;
use crate::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::model_math::weights::{EmbeddingResidency, Qwen3_5Weights};
use crate::neural_engine::neural_engine_vision_tower::QwenVisionTowerBackend;
use crate::vision::Qwen3_5VisionEncoder;
use crate::{AstroDecoderStateCacheLayout, ModelMemoryFacts};
use text_generation::execution_error::TextExecutionError;

use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;

pub use super::optional_accelerators::Qwen3_5OptionalAccelerators;

/// Pre-evaluated target-only RoPE scaling frequencies (`linear` or `YaRN`) and
/// attention logit scale multiplier (`1.0` for `linear`, `mscale^2` for `YaRN`),
/// held once on `Qwen3_5ModelBase` while DFlash2 drafter RoPE stays unscaled.
#[derive(Debug)]
pub struct PreparedTargetRopeScaling {
    pub frequency_denominators: MlxArray,
    pub attention_logit_scale_multiplier: f32,
}

/// One resident native Qwen3.5 text model, optional vision tower, and its direct MLX runtime.
#[derive(Debug)]
pub struct Qwen3_5ModelBase {
    pub runtime: MlxRuntime,
    pub config: Qwen3_5Config,
    pub astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout,
    pub astro_ssd_prompt_cache_persistence_layout: AstroDecoderStateCacheLayout,
    pub weights: Qwen3_5Weights,
    /// Embedding rows read from the SSD per forward instead of a resident
    /// table; `None` keeps the table resident. Only a dense model that
    /// streams from the SSD sets it (issue #1985).
    pub disk_embedding_rows: Option<crate::model::disk_embedding_rows::Qwen3_5DiskEmbeddingRows>,
    /// Opaque Flash-Next / Qwen 4 SSD-backed n-gram table (`Arc<NgramTable>`),
    /// shared across threads so layer-major prefill can read Layer 1's rows
    /// while Layer 0 runs on the GPU; absent for Qwen 3.5.
    pub flash_next_ngram_table:
        Option<std::sync::Arc<dyn crate::model_math::flash_next_attachments::FlashNextSyncSlot>>,
    pub vision_model: Option<QwenVisionTowerBackend>,
    /// Single-source MLX RAM split for context, activations, streaming, and experts.
    pub memory_facts: RefCell<ModelMemoryFacts>,

    pub gated_delta_kernel: Option<MlxMetalKernel>,
    pub gated_delta_checkpoint_kernel: Option<MlxMetalKernel>,
    /// Fused decode prework kernel; None when demoted or environment-disabled.
    pub gdn_decode_prework_kernel: Option<MlxMetalKernel>,
    /// Fused draft-tree prework kernel; None when demoted.
    pub gdn_tree_prework_kernel: Option<MlxMetalKernel>,
    /// Pre-declared fused QK-Norm+RoPE and GDN post-norm gate kernels (#3177).
    pub fused_norm_rope_and_gate_kernels:
        Option<crate::model_math::fused_norm_rope_and_gate::FusedNormRopeAndGateKernels>,
    /// Faster paths a model turns on only after proving them on this machine.
    pub optional_accelerators: Qwen3_5OptionalAccelerators,
    pub sorted_expert_weighted_sum_kernel: Option<MlxMetalKernel>,
    pub compiled_swiglu: MlxCompiledSwiGlu,
    pub compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    pub chunking: TextModelChunkingConfiguration,
    /// Model-owned BF16 scalar for the query normalization scale in every
    /// linear-attention forward pass.
    pub inverse_linear_head_dimension_scale: MlxArray,
    /// Model-owned BF16 scalar for the key normalization scale in every
    /// linear-attention forward pass.
    pub inverse_square_root_linear_head_dimension_scale: MlxArray,
    /// Model-owned BF16 per-channel weight folding the query normalization
    /// scale into one `fast_rms_norm` launch on the prefill composed path
    /// (issue #915 item 5); per-channel values equal the scalar scale exactly.
    pub query_normalization_scale_weight: MlxArray,
    /// Model-owned BF16 per-channel weight folding the key normalization
    /// scale into one `fast_rms_norm` launch on the prefill composed path
    /// (issue #915 item 5); per-channel values equal the scalar scale exactly.
    pub key_normalization_scale_weight: MlxArray,
    /// Pre-evaluated target-only `linear`/`YaRN` RoPE scaling (`None` for
    /// standard unscaled RoPE; DFlash2 drafter stays unscaled, issue #3176).
    pub target_rope_scaling: Option<PreparedTargetRopeScaling>,
    /// What a decision model adds to the forward pass; empty for chat.
    pub layer_additions:
        RefCell<Option<std::rc::Rc<crate::model::layer_additions::Qwen3_5LayerAdditions>>>,
}

impl Qwen3_5ModelBase {
    /// Returns highest-logit token IDs for each row in a logits tensor.
    pub fn highest_logit_token_ids(
        &self,
        position_logits: &MlxArray,
    ) -> Result<Vec<u32>, TextExecutionError> {
        let selected_tokens = self.select_highest_logit_token(position_logits)?;
        Ok(selected_tokens.to_vec_u32()?)
    }

    pub fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.argmax_axis(final_position_logits, -1)?)
    }

    /// Returns `(allow_attention_fusion, allow_linear_output_gate_fusion)` for
    /// shared-input projection fusion, respecting decision-model layer
    /// additions and Neural Engine output-gate prefill reservation.
    #[must_use]
    pub fn shared_projection_fusion_policy(&self) -> (bool, bool) {
        let allow_attention_fusion = self.layer_additions.borrow().is_none();
        let allow_linear_output_gate_fusion = allow_attention_fusion
            && !self
                .optional_accelerators
                .reserve_linear_output_gate_for_neural_engine
            && self.optional_accelerators.output_gate_engine.is_none();
        (allow_attention_fusion, allow_linear_output_gate_fusion)
    }

    /// Returns the MLX runtime used by this model.
    #[must_use]
    pub fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    /// Returns the limit this model runs under and its measured geometry.
    #[must_use]
    pub fn memory_facts(&self) -> std::cell::Ref<'_, ModelMemoryFacts> {
        self.memory_facts.borrow()
    }

    /// The MLX active-memory ceiling this model currently runs under.
    #[must_use]
    pub fn mlx_active_memory_ceiling_bytes(&self) -> u64 {
        self.memory_facts.borrow().mlx_active_memory_ceiling_bytes()
    }

    pub fn sorted_expert_weighted_sum_kernel(&self) -> Result<&MlxMetalKernel, TextExecutionError> {
        self.sorted_expert_weighted_sum_kernel
            .as_ref()
            .ok_or(TextExecutionError::InvalidInput {
                description: "sparse Qwen3.5 execution requires a sorted expert output kernel",
            })
    }

    /// Returns the validated text configuration bound to this loaded model.
    #[must_use]
    pub const fn config(&self) -> &Qwen3_5Config {
        &self.config
    }

    /// Returns the active `astro_decoder_state_cache` KV precision format.
    #[must_use]
    pub const fn active_kv_cache_format(
        &self,
    ) -> memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat {
        self.astro_decoder_state_cache_layout.kv_format()
    }

    pub fn quantized_kv_kernels(
        &self,
    ) -> Option<&crate::model_math::quantized_kv_attention::QuantizedKvAttentionKernels> {
        self.optional_accelerators
            .quantized_kv_attention_kernels
            .as_ref()
    }

    /// Returns the full-attention logit scale (`1 / sqrt(head_dim)` multiplied
    /// by YaRN `mscale^2` when target YaRN RoPE scaling is active).
    #[must_use]
    pub fn attention_logit_scale(&self) -> f32 {
        let base_scale = (self.config.head_dimension() as f32).sqrt().recip();
        let multiplier = self
            .target_rope_scaling
            .as_ref()
            .map_or(1.0, |scaling| scaling.attention_logit_scale_multiplier);
        base_scale * multiplier
    }

    /// Applies target-model RoPE (default, `linear`, or `YaRN`) to one
    /// `[1, H, T, D]` attention or sparse-indexer tensor.
    pub fn apply_target_rope_single(
        &self,
        tensor: &MlxArray,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let rope_base = f32::from_bits(self.config.rope_theta_bits());
        match (self.target_rope_scaling.as_ref(), token_position_offsets) {
            (Some(scaling), Some(offsets)) => {
                Ok(self.runtime.rope_with_custom_frequencies_at_positions(
                    tensor,
                    offsets,
                    rotary_dimension,
                    &scaling.frequency_denominators,
                    1.0,
                )?)
            }
            (Some(scaling), None) => Ok(self.runtime.rope_with_custom_frequencies(
                tensor,
                rotary_dimension,
                &scaling.frequency_denominators,
                1.0,
                rope_offset_tokens,
            )?),
            (None, Some(offsets)) => Ok(self.runtime.rope_with_token_position_offsets(
                tensor,
                offsets,
                rotary_dimension,
                rope_base,
            )?),
            (None, None) => {
                Ok(self
                    .runtime
                    .rope(tensor, rotary_dimension, rope_base, rope_offset_tokens)?)
            }
        }
    }

    /// Returns the validated `astro_decoder_state_cache` layout bound to this model artifact.
    #[must_use]
    pub const fn astro_decoder_state_cache_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.astro_decoder_state_cache_layout
    }

    /// Returns the `astro_ssd_prompt_cache` persistence layout bound to this
    /// model artifact (extends the live layout with Qwen 4 / Flash-Next indexer
    /// and n-gram tensors when applicable).
    #[must_use]
    pub const fn astro_ssd_prompt_cache_persistence_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.astro_ssd_prompt_cache_persistence_layout
    }

    /// Creates an empty per-request decoder state whose per-layer
    /// `astro_decoder_state_cache` dtypes match this model's loaded weights,
    /// exactly as production generation does.
    ///
    /// Direct-MLX callers (decision backbones, probes, journeys) drive raw
    /// forwards without the engine's request plumbing; this constructor keeps
    /// their decoder state identical to production. The public config-only
    /// constructor instead assumes BFloat16 in the `astro_decoder_state_cache`,
    /// which can diverge from a loaded artifact's dtypes and would quietly
    /// measure a different graph than the one serving.
    #[cfg(feature = "direct-mlx")]
    pub fn empty_request_decoder_state_matching_loaded_weights(
        &self,
        full_attention_kv_state_growth_tokens: i32,
    ) -> Result<text_generation::RequestDecoderStateStack, runtime_integration::MlxRuntimeError>
    {
        text_generation::RequestDecoderStateStack::
            empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                &self.astro_decoder_state_cache_layout,
                full_attention_kv_state_growth_tokens,
            )
    }

    /// Returns the optional vision tower loaded beside the language model.
    #[must_use]
    pub fn vision_model(&self) -> Option<&dyn Qwen3_5VisionEncoder> {
        self.vision_model
            .as_ref()
            .map(QwenVisionTowerBackend::as_encoder)
    }

    /// Releases the vision tower's weights once an image request has resolved
    /// its embeddings, and returns their bytes to the system.
    ///
    /// For an MLX GPU vision tower, the `mlx_buffer_cache` is cleared here
    /// rather than at request end so the freed bytes are available to this
    /// request's own prefill. For an Apple Neural Engine sidecar vision tower,
    /// loaded Core ML bucket handles are dropped without touching the GPU
    /// stream because no GPU vision weights were mapped.
    pub fn release_vision_tower_after_image_request(&mut self) {
        let Some(vision_model) = self.vision_model.as_mut() else {
            return;
        };
        let is_neural_engine = vision_model.is_neural_engine();
        match vision_model.release_used_weights(&self.runtime) {
            Ok(false) => {}
            Ok(true) if is_neural_engine => tracing::debug!(
                released_vision_payload_bytes = vision_model.tower_payload_bytes(),
                "released Apple Neural Engine vision tower bucket handles after the image request"
            ),
            Ok(true) => match self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            {
                Ok(()) => tracing::debug!(
                    released_vision_payload_bytes = vision_model.tower_payload_bytes(),
                    "released the vision tower weights after the image request"
                ),
                Err(mlx_buffer_cache_clear_error) => tracing::warn!(
                    error = %mlx_buffer_cache_clear_error,
                    "released the vision tower weights but could not clear mlx_buffer_cache"
                ),
            },
            Err(release_error) => tracing::warn!(
                error = %release_error,
                "vision tower weights stay resident because releasing them failed"
            ),
        }
    }

    /// Returns the resident target payload bytes wired after materialization.
    #[must_use]
    pub fn resident_model_payload_byte_count(&self) -> u64 {
        self.weights
            .resident_payload_bytes(self.embedding_residency())
    }

    /// Materializes the target weights, leaving the decoder layers lazy when
    /// a dense layer streamer owns them. An embedding table read from the SSD
    /// stays lazy too. The model calls this with its own layer
    /// ownership; the base has no public materialize of its own, so a caller
    /// reaching the base through deref cannot load a streamer's layers.
    pub fn materialize_target_weights_with(
        &self,
        decoder_layer_residency: crate::model_math::weights::DecoderLayerResidency,
    ) -> Result<(), TextExecutionError> {
        self.weights.materialize(
            &self.runtime,
            self.embedding_residency(),
            decoder_layer_residency,
        )?;
        self.runtime.evaluate_arrays(&[
            &self.inverse_linear_head_dimension_scale,
            &self.inverse_square_root_linear_head_dimension_scale,
            &self.query_normalization_scale_weight,
            &self.key_normalization_scale_weight,
        ])?;
        Ok(())
    }

    /// Whether this model reads embedding rows from the SSD.
    pub const fn embedding_residency(&self) -> EmbeddingResidency {
        match self.disk_embedding_rows {
            Some(_) => EmbeddingResidency::RowsReadFromDisk,
            None => EmbeddingResidency::Resident,
        }
    }

    /// Each token's meaning before any context: its entry in the model's
    /// token lexicon (the embedding lookup). The forty layers turn this into
    /// meaning in context.
    ///
    /// A folded pack stores its lexicon in the rotated basis, so its entries
    /// take the inverse rotation here, where every reader (prompt chunks,
    /// draft trees, the drafter, decision readouts) gets them.
    pub fn context_free_token_meanings(
        &self,
        tokens: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let stored_token_meanings = self.stored_token_meanings(tokens)?;
        self.token_meanings_in_the_layers_basis(stored_token_meanings)
    }

    /// Like [`Self::context_free_token_meanings`], bypassing device-array
    /// readback when the token IDs are already known on the host and the
    /// lexicon is read row-by-row from disk.
    pub fn context_free_token_meanings_with_host_ids(
        &self,
        tokens: &MlxArray,
        host_token_ids: Option<&[u32]>,
    ) -> Result<MlxArray, TextExecutionError> {
        if self.disk_embedding_rows.is_some()
            && let Some(host_token_ids) = host_token_ids
        {
            return self.context_free_token_meanings_for_host_ids(host_token_ids);
        }
        self.context_free_token_meanings(tokens)
    }

    /// Embeds host-resident `host_token_ids` as `[1, tokens, hidden]` directly.
    ///
    /// When the token lexicon stays on disk, reads those rows with zero GPU
    /// evaluation; when resident, uploads the indices once and gathers on GPU.
    pub fn context_free_token_meanings_for_host_ids(
        &self,
        host_token_ids: &[u32],
    ) -> Result<MlxArray, TextExecutionError> {
        let stored_token_meanings = match &self.disk_embedding_rows {
            Some(disk_embedding_rows) => disk_embedding_rows.embed_host_token_ids(
                &self.runtime,
                host_token_ids,
                &self.weights.embedding_weights,
            )?,
            None => {
                let mut signed_token_ids = Vec::with_capacity(host_token_ids.len());
                for &token_id in host_token_ids {
                    signed_token_ids.push(i32::try_from(token_id).map_err(|_| {
                        TextExecutionError::InvalidInput {
                            description: "host token ID exceeds MLX int32 range",
                        }
                    })?);
                }
                let token_indices = self
                    .runtime
                    .array_from_i32(&signed_token_ids, &[1, signed_token_ids.len() as i32])?;
                self.meanings_from_the_resident_token_lexicon(&token_indices)?
            }
        };
        self.token_meanings_in_the_layers_basis(stored_token_meanings)
    }

    /// Token meanings in the basis the layers read: as stored, or through
    /// the inverse rotation of a folded pack's lexicon.
    fn token_meanings_in_the_layers_basis(
        &self,
        stored_token_meanings: MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match &self.weights.embedding_rotation {
            Some(embedding_rotation) => {
                Ok(embedding_rotation.rotate_inverse(&self.runtime, &stored_token_meanings)?)
            }
            None => Ok(stored_token_meanings),
        }
    }

    /// Token meanings as the lexicon stores them: from the part read off
    /// disk when the lexicon stays on disk, else from the lexicon in memory.
    fn stored_token_meanings(&self, tokens: &MlxArray) -> Result<MlxArray, TextExecutionError> {
        match &self.disk_embedding_rows {
            Some(disk_embedding_rows) => disk_embedding_rows.embed_tokens(
                &self.runtime,
                tokens,
                &self.weights.embedding_weights,
            ),
            None => self.meanings_from_the_resident_token_lexicon(tokens),
        }
    }

    fn meanings_from_the_resident_token_lexicon(
        &self,
        tokens: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_lexicon = &self.weights.embedding_weights;
        if let Some(compressed_token_lexicon) = token_lexicon.as_compressed_lexicon() {
            return compressed_token_lexicon.learned_representations_of(&self.runtime, tokens);
        }
        match token_lexicon {
            Qwen3_5AffineWeights::Unquantized { weight } => {
                Ok(self.runtime.take_axis(weight, tokens, 0)?)
            }
            Qwen3_5AffineWeights::Quantized { .. } => Err(TextExecutionError::InvalidInput {
                description: "an affine-quantized token lexicon reads as a compressed lexicon",
            }),
        }
    }

    /// `activations` [..., input] times a projection's weight transposed:
    /// [..., output]. Bound weights multiply through MLX; a dense projection
    /// converted into register order through the register-ordered matmul.
    pub fn quantized_linear(
        &self,
        activations: &MlxArray,
        projection_weights: &impl Qwen3_5LinearWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        projection_weights.project_rows(self, activations)
    }

    /// `activations` times weights as bound from the artifact.
    pub fn bound_linear(
        &self,
        activations: &MlxArray,
        affine_weights: &Qwen3_5AffineWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        match affine_weights {
            Qwen3_5AffineWeights::Unquantized { weight } => {
                self.unquantized_linear(activations, weight)
            }
            Qwen3_5AffineWeights::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => self.quantized_rows_matmul(
                activations,
                &QuantizedProjectionParts {
                    packed_weight,
                    scales: quantization_scales,
                    biases: quantization_biases,
                    group_size: *quantization_group_size,
                    bits: *quantization_bits,
                },
            ),
        }
    }

    /// Applies one pack's signed block Hadamard rotation using the one-launch
    /// Metal kernel when available, or the composed MLX fallback otherwise.
    pub(crate) fn rotate_activations(
        &self,
        rotation: &crate::model_math::hadamard_rotation::HadamardRotation,
        activations: &MlxArray,
    ) -> Result<crate::model_math::hadamard_rotation::RotatedActivations, TextExecutionError> {
        Ok(rotation.rotate(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            self.optional_accelerators
                .signed_hadamard_rotation_kernel
                .as_ref(),
            activations,
        )?)
    }

    /// `activations` through a rotated module: the pack's signed block
    /// Hadamard rotation at the module's input width (one launch when the
    /// signed rotation kernel passed its probe on this GPU), then the stored
    /// affine weights.
    pub fn hadamard_rotated_linear(
        &self,
        activations: &MlxArray,
        rotated: &crate::model_math::dense_projection::HadamardRotatedWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let rotated_activations = self.rotate_activations(&rotated.rotation, activations)?;
        self.bound_linear(rotated_activations.activations(), &rotated.weights)
    }

    /// `activations` through a rotated register-ordered module: when rows fit
    /// one register-ordered dispatch and the fused rotation+group-sum kernel is
    /// eligible, computes both rotated rows and group sums in one launch and
    /// skips the separate `row_batched_group_sum` pass.
    pub fn hadamard_rotated_register_ordered_linear(
        &self,
        activations: &MlxArray,
        rotated: &crate::model_math::dense_projection::HadamardRotatedRegisterOrderedWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(prepared) = self.prepare_fused_rotated_projection_input(
            activations,
            &rotated.rotation,
            rotated.weight.format,
            rotated.weight.parameter_dtype,
        )? {
            return self.register_ordered_prepared_projection(&prepared, &rotated.weight);
        }
        let rotated_activations = self.rotate_activations(&rotated.rotation, activations)?;
        self.register_ordered_projection(rotated_activations.activations(), &rotated.weight)
    }

    fn unquantized_linear(
        &self,
        activations: &MlxArray,
        weight: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let transposed_weight = self.runtime.transpose_axes(weight, &[1, 0])?;
        Ok(self.runtime.matmul(activations, &transposed_weight)?)
    }
}

/// Weights `quantized_linear` multiplies rows by: those bound from the
/// artifact, and dense projections that may have been converted at load.
pub trait Qwen3_5LinearWeights {
    fn project_rows(
        &self,
        model: &Qwen3_5ModelBase,
        activations: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError>;
}

impl Qwen3_5LinearWeights for Qwen3_5AffineWeights {
    fn project_rows(
        &self,
        model: &Qwen3_5ModelBase,
        activations: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        model.bound_linear(activations, self)
    }
}
