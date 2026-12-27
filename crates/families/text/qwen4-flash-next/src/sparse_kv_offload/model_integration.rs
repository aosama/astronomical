//! Model-level wiring connecting `Qwen3_5ModelBase` sparse full-attention
//! layers to `OffloadedSparseKvSession` and `PrefillTailWarmupTracker`
//! (Design 2, issue #3076).

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, FullAttentionKeyValueState,
};
use engine_core::async_storage_io::PosixPreadPool;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntimeError;
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;

use qwen_model_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;

use super::super::sparse_attention::SubBlockIndexerKeys;
use super::super::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;
use super::session::{OffloadedSparseKvConfig, OffloadedSparseKvSession};
use super::warmup::PrefillTailWarmupTracker;
use crate::accelerators::FlashNextModelAcceleratorsExt as _;

/// Lifecycle and lookahead options for live-serving offloaded sparse KV sessions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparseKvOffloadSessionOptions {
    /// Remove the backing `PagedKvStore` file automatically when the session drops.
    pub remove_store_file_on_drop: bool,
    /// Bounded lookahead ring depth (`0` = zero-overhead bypass for current Qwen 4).
    pub lookahead_layers: u8,
}

/// Summary returned after transitioning a prefilled Qwen4 request from full
/// in-memory sparse KV slabs to a bounded global `SparseKvPool` + `PagedKvStore`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseKvOffloadTransitionSummary {
    pub offloaded_layer_count: usize,
    pub total_offloaded_blocks: usize,
    pub seeded_warmup_blocks: usize,
    pub full_kv_bytes_before: u64,
    pub offloaded_pool_bytes_after: u64,
}

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Enables prefill-tail Top-k warm-up tracking for a prompt of
    /// `total_prompt_tokens` so `offload_qwen4_sparse_kv_after_prefill` can
    /// seed the global `SparseKvPool` before decode step 1.
    pub fn enable_qwen4_prefill_tail_warmup_tracking(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        total_prompt_tokens: u32,
    ) -> Result<(), TextExecutionError> {
        let qwen4_state = self.installed_qwen4_exp_state(request_decoder_state)?;
        qwen4_state.prefill_tail_warmup = Some((
            PrefillTailWarmupTracker::with_default_window(),
            total_prompt_tokens,
        ));
        Ok(())
    }

    /// Transitions every sparse full-attention layer of a prefilled request
    /// from append-only `FullAttentionKeyValueState` slabs into a bounded
    /// global cross-layer `OffloadedSparseKvSession` backed by a 4 KiB-aligned
    /// `PagedKvStore` file at `store_path`.
    pub fn offload_qwen4_sparse_kv_after_prefill(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        pool_slot_count: usize,
        store_path: impl AsRef<Path>,
        reader: Arc<PosixPreadPool>,
        use_prefill_tail_warmup: bool,
    ) -> Result<SparseKvOffloadTransitionSummary, TextExecutionError> {
        self.offload_qwen4_sparse_kv_after_prefill_with_options(
            request_decoder_state,
            pool_slot_count,
            store_path,
            reader,
            use_prefill_tail_warmup,
            SparseKvOffloadSessionOptions::default(),
        )
    }

    /// Like [`Self::offload_qwen4_sparse_kv_after_prefill`] with explicit
    /// ephemeral file cleanup and `LookaheadSparseReadRing` depth options.
    pub fn offload_qwen4_sparse_kv_after_prefill_with_options(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        pool_slot_count: usize,
        store_path: impl AsRef<Path>,
        reader: Arc<PosixPreadPool>,
        use_prefill_tail_warmup: bool,
        options: SparseKvOffloadSessionOptions,
    ) -> Result<SparseKvOffloadTransitionSummary, TextExecutionError> {
        let architecture =
            self.config
                .qwen4_exp_architecture()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "sparse KV offload requires a Qwen4 / Flash-Next model",
                })?;
        let full_attention_layers: Vec<usize> = (0..self.config.layer_count() as usize)
            .filter(|&layer_index| self.config.decoder_layer_is_full_attention(layer_index))
            .collect();
        let kv_format = self.active_kv_cache_format();
        let config = OffloadedSparseKvConfig {
            pool_slot_count,
            sparse_layer_count: full_attention_layers.len() as u32,
            kv_heads: self.config.key_value_head_count() as i32,
            tokens_per_block: architecture.indexer_compress_ratio as i32,
            head_dim: self.config.head_dimension() as i32,
            dtype: if kv_format.is_quantized() {
                MlxDtype::UInt8
            } else {
                MlxDtype::BFloat16
            },
            kv_format,
        };
        let mut session = OffloadedSparseKvSession::new(&self.runtime, config, store_path, reader)?
            .with_remove_store_file_on_drop(options.remove_store_file_on_drop)
            .with_lookahead_layers(options.lookahead_layers);
        let warmup_map = self.take_warmup_blocks_for_offload(
            request_decoder_state,
            full_attention_layers.len(),
            pool_slot_count,
            use_prefill_tail_warmup,
        )?;
        let mut full_kv_bytes_before = 0_u64;
        let mut total_offloaded_blocks = 0_usize;
        let mut seeded_warmup_blocks = 0_usize;
        for &layer_index in &full_attention_layers {
            let layer_u16 = layer_index as u16;
            let warmup_blocks = warmup_map.get(&layer_u16).map_or(&[][..], Vec::as_slice);
            let Some(layer_state) = request_decoder_state.layers_mut().get_mut(layer_index) else {
                continue;
            };
            if let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_state {
                full_kv_bytes_before =
                    full_kv_bytes_before.saturating_add(attention.payload_byte_count());
                let offloaded_count = session.offload_layer_from_full_kv(
                    &self.runtime,
                    layer_u16,
                    attention,
                    warmup_blocks,
                )?;
                total_offloaded_blocks += offloaded_count;
                seeded_warmup_blocks += warmup_blocks.len();
            }
        }
        session.flush_background_writes()?;
        let offloaded_pool_bytes_after = session.payload_byte_count();
        let qwen4_state = self.installed_qwen4_exp_state(request_decoder_state)?;
        qwen4_state.offloaded_sparse_kv = Some(Rc::new(RefCell::new(session)));
        Ok(SparseKvOffloadTransitionSummary {
            offloaded_layer_count: full_attention_layers.len(),
            total_offloaded_blocks,
            seeded_warmup_blocks,
            full_kv_bytes_before,
            offloaded_pool_bytes_after,
        })
    }

    fn take_warmup_blocks_for_offload(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        sparse_layer_count: usize,
        pool_slot_count: usize,
        use_prefill_tail_warmup: bool,
    ) -> Result<std::collections::HashMap<u16, Vec<u32>>, TextExecutionError> {
        let qwen4_state = self.installed_qwen4_exp_state(request_decoder_state)?;
        let taken_tracker = qwen4_state.prefill_tail_warmup.take();
        if !use_prefill_tail_warmup || sparse_layer_count == 0 {
            return Ok(std::collections::HashMap::new());
        }
        let Some((tracker, _)) = taken_tracker else {
            return Ok(std::collections::HashMap::new());
        };
        let quota_per_layer = (pool_slot_count / sparse_layer_count).max(1);
        Ok(tracker.all_warmup_blocks(quota_per_layer))
    }

    /// Executes one offloaded sparse full-attention decode / speculative-verify
    /// layer step directly over `OffloadedSparseKvSession` (`SparseKvPool` +
    /// 4 KiB `PagedKvStore` + `astro_family_qwen4_flash_next_sparse_block_sdpa_paged`).
    pub(crate) fn execute_offloaded_sparse_full_attention(
        &self,
        context: &super::super::sparse_attention_sub_blocks::SparseAttentionForwardContext<'_>,
        qkv: (&MlxArray, &MlxArray, &MlxArray),
        key_value_state: &mut FullAttentionKeyValueState,
        sparse_plan: &super::super::sparse_attention_sub_blocks::SparseAttentionPlan,
        session_handle: &Rc<RefCell<OffloadedSparseKvSession>>,
        retain_tail_for_rewind: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        let sparse_kernels = if self.active_kv_cache_format().is_quantized() {
            None
        } else {
            Some(
                self.sparse_attention_kernels()
                    .ok_or(TextExecutionError::InvalidInput {
                        description:
                            "offloaded sparse attention requires proven sparse attention Metal kernels",
                    })?,
            )
        };
        self.execute_paged_sparse_layer_attention(
            context,
            qkv,
            sparse_plan,
            key_value_state,
            sparse_kernels,
            session_handle,
            retain_tail_for_rewind,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_paged_sparse_layer_attention(
        &self,
        context: &super::super::sparse_attention_sub_blocks::SparseAttentionForwardContext<'_>,
        qkv: (&MlxArray, &MlxArray, &MlxArray),
        sparse_plan: &super::super::sparse_attention_sub_blocks::SparseAttentionPlan,
        key_value_state: &mut FullAttentionKeyValueState,
        sparse_kernels: Option<&super::super::sparse_attention_kernels::SparseAttentionKernels>,
        session_handle: &Rc<RefCell<OffloadedSparseKvSession>>,
        retain_tail_for_rewind: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        let (rotated_queries, rotated_keys, transposed_values) = qkv;
        let quantized_step_kv =
            self.quantize_step_kv_for_offload(rotated_keys, transposed_values)?;
        let (ingest_keys, ingest_values) = match &quantized_step_kv {
            Some((packed_k, packed_v)) => (packed_k, packed_v),
            None => (rotated_keys, transposed_values),
        };
        let layer_u16 = context.layer_index as u16;
        let mut session = session_handle.try_borrow_mut().map_err(|_| {
            TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
                operation: "borrow offloaded sparse KV session",
                description: "offloaded sparse KV session is already borrowed".to_owned(),
            })
        })?;
        let tail_window = session.ingest_new_kv_for_step(
            &self.runtime,
            layer_u16,
            context.rope_offset_tokens,
            ingest_keys,
            ingest_values,
            retain_tail_for_rewind,
        )?;
        key_value_state
            .advance_offloaded_offset(context.rope_offset_tokens, context.token_count)?;
        let sub_block_indexer_keys = SubBlockIndexerKeys {
            block_keys: &sparse_plan.block_keys,
            block_keys_f32_transposed: sparse_plan.block_keys_f32_transposed.as_ref(),
            superblock_centroids: sparse_plan.superblock_centroids.as_ref(),
            superblock_radii: sparse_plan.superblock_radii.as_ref(),
        };
        let (query_ends, complete_counts, kept_blocks, _) = self
            .select_sparse_blocks_for_sub_block(
                &sparse_plan.sparse_indexer_queries,
                &sub_block_indexer_keys,
                context.architecture,
            )?;
        let hydrated = session.plan_or_finish_lookahead_layer_step(
            &self.runtime,
            layer_u16,
            &kept_blocks,
            &query_ends,
            &complete_counts,
            &tail_window,
        )?;
        let attention_scale = self.attention_logit_scale();
        let value_pool = session
            .value_pool()
            .ok_or(TextExecutionError::InvalidInput {
                description: "Qwen4 paged sparse SDPA requires separate key/value pool slabs",
            })?;
        self.dispatch_paged_sparse_sdpa(
            sparse_kernels,
            &PagedSparseBlockSdpaInputs {
                queries: rotated_queries,
                key_pool: session.key_pool(),
                value_pool,
                tail_key_slab: &tail_window.tail_key_slab,
                tail_value_slab: &tail_window.tail_value_slab,
                kept_physical_slots: &hydrated.kept_physical_slots,
                tail_counts: &hydrated.tail_counts,
                tail_offsets: &hydrated.tail_offsets,
                attention_scale,
            },
            context.architecture.indexer_compress_ratio as i32,
        )
    }

    fn quantize_step_kv_for_offload(
        &self,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<Option<(MlxArray, MlxArray)>, TextExecutionError> {
        let kv_format = self.active_kv_cache_format();
        if !kv_format.is_quantized() {
            return Ok(None);
        }
        let quant_kernels =
            self.quantized_kv_kernels()
                .ok_or(TextExecutionError::InvalidInput {
                    description:
                        "quantized paged sparse attention requires proven quantized KV kernels",
                })?;
        let packed_k =
            quant_kernels.quantize_pack(&self.runtime, rotated_keys, kv_format, false)?;
        let packed_v =
            quant_kernels.quantize_pack(&self.runtime, transposed_values, kv_format, true)?;
        Ok(Some((packed_k, packed_v)))
    }

    fn dispatch_paged_sparse_sdpa(
        &self,
        sparse_kernels: Option<&crate::sparse_attention_kernels::SparseAttentionKernels>,
        inputs: &PagedSparseBlockSdpaInputs<'_>,
        compress_ratio: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let kv_format = self.active_kv_cache_format();
        if kv_format.is_quantized() {
            let (Some(quant_kernels), Some(quant_sparse)) =
                (self.quantized_kv_kernels(), self.quantized_sparse_kernels())
            else {
                return Err(TextExecutionError::InvalidInput {
                    description: "quantized paged sparse SDPA requires proven quantized KV and sparse kernels",
                });
            };
            return Ok(quant_sparse.attend_paged(
                &self.runtime,
                quant_kernels,
                &crate::sparse_attention_quantized_kernels::QuantizedPagedSparseBlockSdpaInputs {
                    queries: inputs.queries,
                    key_pool: inputs.key_pool,
                    value_pool: inputs.value_pool,
                    tail_key_slab: inputs.tail_key_slab,
                    tail_value_slab: inputs.tail_value_slab,
                    kept_physical_slots: inputs.kept_physical_slots,
                    tail_counts: inputs.tail_counts,
                    tail_offsets: inputs.tail_offsets,
                    attention_scale: inputs.attention_scale,
                    compress_ratio,
                    kv_format,
                },
            )?);
        }
        let sparse_kernels = sparse_kernels.ok_or(TextExecutionError::InvalidInput {
            description: "unquantized paged sparse SDPA requires sparse attention Metal kernels",
        })?;
        sparse_kernels
            .sparse_block_sdpa_paged(&self.runtime, inputs)?
            .ok_or(TextExecutionError::InvalidInput {
                description: "paged sparse SDPA kernel declined geometry",
            })
    }

    pub(crate) fn project_gated_sparse_attention_output(
        &self,
        attended: &MlxArray,
        output_gate: &MlxArray,
        token_count: i32,
        attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let attended = runtime.reshape(
            &runtime.transpose_axes(attended, &[0, 2, 1, 3])?,
            &[1, token_count, -1],
        )?;
        let gated = if token_count > 1 {
            runtime.apply_compiled_attention_output_gate(
                &self.compiled_elementwise_graphs,
                &attended,
                output_gate,
            )?
        } else {
            runtime.multiply(&attended, &runtime.sigmoid(output_gate)?)?
        };
        self.quantized_linear(&gated, &attention_weights.output_projection)
    }
}
