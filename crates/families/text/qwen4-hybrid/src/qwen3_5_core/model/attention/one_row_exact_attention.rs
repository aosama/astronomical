//! A target's one-token step attended through the row-exact kernel, so that a
//! draft tree's rows, which the same kernel verifies in one pass, get the bits
//! their one-token steps give (issues #2599 and #3174).
//!
//! MLX's attention changes kernels with the number of query rows, so a tree
//! verified in one MLX call does not match the one-token step. Scoring the
//! tree a few rows a call does match, and reads the whole context once a
//! call: over the dense 27B's 16 attention layers a 16-row tree cost 34.6 ms
//! that way at 2,048 keys and 61.7 ms at 10,240, against 19.2 and 33.9 ms
//! for one inexact call. The row-exact kernel costs 11.0 and 18.1 ms for the
//! tree and is the same arithmetic for one row, so it serves both. Combined
//! with position-keyed chunk widths (issue #2917), the dedicated zero-SRAM
//! single-row path (`row_exact_one_row_attention`, issue #2651) beats MLX
//! across measured context lengths (2,048 to 61,440 keys: 1.06x-1.28x faster)
//! while remaining bit-equal to verified tree rows on both dense and
//! mixture-of-experts targets.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::Qwen3_5ModelBase;

pub(crate) struct AppendedKvSlabs {
    pub(crate) active_keys: MlxArray,
    pub(crate) active_values: MlxArray,
    pub(crate) stored_keys: MlxArray,
    pub(crate) stored_values: MlxArray,
    pub(crate) context_offset: i32,
}
use crate::qwen3_5_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::qwen3_5_core::model::full_attention::FullAttentionOutputGate;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::quantized_kv_attention::{
    QuantizedKvAttentionInputs, QuantizedKvUnpackOptions,
};
use crate::qwen3_5_core::model_math::row_exact_one_row_attention::{
    RowExactOneRowAttentionInputs, row_exact_one_row_attention, row_exact_one_row_attention_accepts,
};

impl Qwen3_5ModelBase {
    /// Whether this target attends row-exactly at every context length, for
    /// its one-token steps and its trees alike: any non-Flash-Next target
    /// (dense or sparse MoE) whose row-exact tree attention kernels were
    /// enabled when its drafter bound (issue #3174). Flash-Next / Qwen 4
    /// models route past-budget full-attention layers through sparse block
    /// attention and compare short-context linear chains against MLX SDPA,
    /// so they keep the `>= 2,048` threshold.
    pub(in crate::qwen3_5_core::model) fn attends_row_exactly_at_every_position(&self) -> bool {
        should_attend_row_exactly_at_every_position(
            self.optional_accelerators
                .row_exact_tree_attention_kernels
                .is_some(),
            self.config.qwen4_exp_architecture().is_some(),
        )
    }

    /// A forward's attention half once its keys and values are stored: a
    /// one-token step of a target that attends row-exactly through the
    /// kernel, and everything else through MLX's attention.
    pub(in crate::qwen3_5_core::model) fn attended_gated_and_projected(
        &self,
        layer_index: Option<usize>,
        rotated_queries: &MlxArray,
        output_gate: FullAttentionOutputGate<'_>,
        (active_keys, active_values): (&MlxArray, &MlxArray),
        kv_state: &FullAttentionKeyValueState,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some((kv_format, quant_kernels, key_slab, value_slab)) =
            self.active_quantized_kv_slabs(kv_state)?
        {
            return self.attend_quantized_kv_and_project(
                layer_index,
                rotated_queries,
                output_gate,
                (kv_format, quant_kernels, key_slab, value_slab),
                kv_state.offset_tokens(),
                full_attention_weights,
            );
        }
        if let FullAttentionOutputGate::Precomputed(ref precomputed_gate) = output_gate
            && let Some(row_exact_output) = self.one_token_step_attended_row_exactly(
                rotated_queries,
                kv_state,
                precomputed_gate,
                full_attention_weights,
            )?
        {
            return Ok(row_exact_output);
        }
        self.run_full_attention_computation_with_gate(
            layer_index,
            rotated_queries,
            active_keys,
            active_values,
            output_gate,
            self.attention_logit_scale(),
            full_attention_weights,
        )
    }

    fn attend_quantized_kv_and_project(
        &self,
        layer_index: Option<usize>,
        rotated_queries: &MlxArray,
        output_gate: FullAttentionOutputGate<'_>,
        (kv_format, quant_kernels, key_slab, value_slab): (
            memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat,
            &crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels,
            &MlxArray,
            &MlxArray,
        ),
        offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let query_count = rotated_queries.shape()[2];
        let inputs = QuantizedKvAttentionInputs::new(
            rotated_queries,
            (key_slab, value_slab),
            offset_tokens - query_count,
            self.attention_logit_scale(),
            kv_format,
        );
        let attended = if query_count == 1 {
            quant_kernels.attend_one_row(&self.runtime, &inputs)?
        } else {
            quant_kernels.attend_causal_prefill(&self.runtime, &inputs)?
        };
        let resolved_gate = self.resolve_full_attention_output_gate(
            output_gate,
            layer_index,
            full_attention_weights,
            &[&attended],
        )?;
        self.gate_and_project_attended_output(
            layer_index,
            &attended,
            query_count,
            &resolved_gate,
            full_attention_weights,
        )
    }

    pub(crate) fn gate_and_project_attended_output(
        &self,
        layer_index: Option<usize>,
        attended: &MlxArray,
        query_count: i32,
        output_gate: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        self.gate_attended_and_project_mixer_out(
            layer_index,
            attended,
            query_count,
            output_gate,
            &full_attention_weights.output_projection,
        )
    }

    /// Returns the active quantized KV format, declared kernels, and live
    /// packed K/V slabs when KV quantization is enabled; fails closed if
    /// quantized format is active without declared kernels or slabs.
    pub(crate) fn active_quantized_kv_slabs<'state>(
        &self,
        kv_state: &'state FullAttentionKeyValueState,
    ) -> Result<
        Option<(
            memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat,
            &crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels,
            &'state MlxArray,
            &'state MlxArray,
        )>,
        TextExecutionError,
    > {
        let kv_format = self.active_kv_cache_format();
        if !kv_format.is_quantized() {
            return Ok(None);
        }
        let (Some(kernels), Some(key_slab), Some(value_slab)) = (
            self.quantized_kv_kernels(),
            kv_state.keys_state(),
            kv_state.values_state(),
        ) else {
            return Err(TextExecutionError::InvalidInput {
                description: "quantized astro_decoder_state_cache requires quantized KV attention kernels and slabs",
            });
        };
        Ok(Some((kv_format, kernels, key_slab, value_slab)))
    }

    /// Returns the declared row-exact tree attention kernels and live unquantized
    /// K/V slabs when both are ready.
    pub(crate) fn active_row_exact_kv_slabs<'state>(
        &self,
        kv_state: &'state FullAttentionKeyValueState,
    ) -> Option<(
        &crate::qwen3_5_core::model_math::row_exact_tree_attention::RowExactTreeAttentionKernels,
        &'state MlxArray,
        &'state MlxArray,
    )> {
        let kernels = self
            .optional_accelerators
            .row_exact_tree_attention_kernels
            .as_ref()?;
        Some((kernels, kv_state.keys_state()?, kv_state.values_state()?))
    }

    /// Appends this step's rotated keys and transposed values to the append-only
    /// KV state and returns views over the complete used prefix.
    pub fn append_rotated_tensors_to_kv_state(
        &self,
        kv_state: &mut FullAttentionKeyValueState,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let appended =
            self.append_rotated_tensors_with_stored(kv_state, rotated_keys, transposed_values)?;
        Ok((appended.active_keys, appended.active_values))
    }

    /// Encodes and appends rotated K and transposed V into `kv_state`,
    /// returning both the full active views and the newly encoded storage
    /// slices (needed by draft-tree commit).
    pub(crate) fn append_rotated_tensors_with_stored(
        &self,
        kv_state: &mut FullAttentionKeyValueState,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<AppendedKvSlabs, TextExecutionError> {
        let context_offset = kv_state.offset_tokens();
        let (stored_keys, stored_values) =
            self.encode_kv_tensors_for_storage(rotated_keys, transposed_values)?;
        let (active_keys, active_values) = kv_state.update_and_fetch(
            &self.runtime,
            &stored_keys,
            &stored_values,
            context_offset,
        )?;
        Ok(AppendedKvSlabs {
            active_keys,
            active_values,
            stored_keys,
            stored_values,
            context_offset,
        })
    }

    /// Encodes rotated K and transposed V into packed `UInt8` slabs when a
    /// quantized `astro_decoder_state_cache` format is active, or retains them
    /// unchanged in 16-bit native mode.
    pub fn encode_kv_tensors_for_storage(
        &self,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let kv_format = self.active_kv_cache_format();
        if kv_format.is_quantized() {
            let quant_kernels =
                self.quantized_kv_kernels()
                    .ok_or(TextExecutionError::InvalidInput {
                        description:
                            "quantized astro_decoder_state_cache storage requires proven quantized KV kernels",
                    })?;
            let packed_keys =
                quant_kernels.quantize_pack(&self.runtime, rotated_keys, kv_format, false)?;
            let packed_values =
                quant_kernels.quantize_pack(&self.runtime, transposed_values, kv_format, true)?;
            return Ok((packed_keys, packed_values));
        }
        Ok((rotated_keys.retain()?, transposed_values.retain()?))
    }

    /// Unpacks packed `UInt8` K/V slices back into floating-point tensors when
    /// a fallback path (such as masked sparse prefill or branching sparse tree
    /// verification) needs materialized keys and values.
    pub fn decode_kv_tensors_if_quantized(
        &self,
        keys: &MlxArray,
        values: &MlxArray,
        output_dtype: mlx_bridge::MlxDtype,
        head_dim: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let kv_format = self.active_kv_cache_format();
        if !kv_format.is_quantized() {
            return Ok((keys.retain()?, values.retain()?));
        }
        let quant_kernels =
            self.quantized_kv_kernels()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "quantized KV unpack requires proven quantized KV kernels",
                })?;
        let inverse_hadamard = kv_format.uses_hadamard_rotation();
        let key_options = QuantizedKvUnpackOptions {
            head_dim,
            kv_format,
            is_value: false,
            output_dtype,
            inverse_hadamard,
        };
        let value_options = QuantizedKvUnpackOptions {
            is_value: true,
            ..key_options
        };
        Ok((
            quant_kernels.dequantize_unpack(&self.runtime, keys, key_options)?,
            quant_kernels.dequantize_unpack(&self.runtime, values, value_options)?,
        ))
    }

    /// A one-token step's whole attention half after its key and value are
    /// stored: the row-exact kernel's attention, Qwen's output gate and the
    /// output projection. `None` when this target's one-token step takes
    /// MLX's attention.
    fn one_token_step_attended_row_exactly(
        &self,
        rotated_queries: &MlxArray,
        kv_state: &FullAttentionKeyValueState,
        output_gate: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let scale = self.attention_logit_scale();
        let Some(attended) =
            self.one_row_attention_through_the_row_exact_kernel(rotated_queries, kv_state, scale)?
        else {
            return Ok(None);
        };
        Ok(Some(self.gate_and_project_attended_output(
            None,
            &attended,
            1,
            output_gate,
            full_attention_weights,
        )?))
    }

    /// One token's attention over the stored keys, the token's own included,
    /// through the row-exact kernel, with heads still apart:
    /// `[1, query heads, 1, head size]`. `None` when this target's one-token
    /// step takes MLX's attention, or the kernel does not take these inputs.
    fn one_row_attention_through_the_row_exact_kernel(
        &self,
        rotated_queries: &MlxArray,
        kv_state: &FullAttentionKeyValueState,
        scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if rotated_queries.shape().get(2) != Some(&1)
            || !self.attends_row_exactly_at_every_position()
        {
            return Ok(None);
        }
        let Some((kernels, key_slab, value_slab)) = self.active_row_exact_kv_slabs(kv_state) else {
            return Ok(None);
        };
        // The token's own key and value are already stored at `offset_tokens - 1`:
        // run the dedicated single-row fast path without uploading chain tables.
        let kernel_inputs = RowExactOneRowAttentionInputs {
            queries: rotated_queries,
            key_slab,
            value_slab,
            context_length: kv_state.offset_tokens() - 1,
            scale,
        };
        if !row_exact_one_row_attention_accepts(&kernel_inputs) {
            return Ok(None);
        }
        Ok(Some(row_exact_one_row_attention(
            &self.runtime,
            kernels,
            &kernel_inputs,
        )?))
    }
}

/// Pure policy predicate for [`Qwen3_5ModelBase::attends_row_exactly_at_every_position`].
const fn should_attend_row_exactly_at_every_position(
    has_row_exact_kernels: bool,
    is_qwen4_exp: bool,
) -> bool {
    has_row_exact_kernels && !is_qwen4_exp
}

#[cfg(test)]
mod one_row_exact_attention_tests {
    use super::should_attend_row_exactly_at_every_position;

    #[test]
    fn should_enable_row_exact_attention_for_dense_and_standard_moe_targets_only() {
        assert!(should_attend_row_exactly_at_every_position(true, false));
        assert!(!should_attend_row_exactly_at_every_position(true, true));
        assert!(!should_attend_row_exactly_at_every_position(false, false));
        assert!(!should_attend_row_exactly_at_every_position(false, true));
    }
}
