//! Prefill-time `astro_ssd_prompt_cache` capture for pure-ANE Bonsai models.
//!
//! Separated from session lifecycle and prefix restore so complete-block
//! capture, pinned/unpinned partial-tail capture, host KV/boundary extraction,
//! and asynchronous publication each stay concise and focused.

use engine_core::astro_ssd_prompt_cache::capture_planning::{
    BlockCausalInputSelection, block_key_for_captured_block, capture_block_window,
    select_block_causal_input,
};
use engine_core::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};
use engine_core::astro_ssd_prompt_cache::publication_queue::AstroSsdPromptCachePublicationJob;
use engine_core::astro_ssd_prompt_cache::tail_capture_planning::{
    TailBlockCausalInputResolution, build_tail_block_key, prompt_tail_capture_span_for_position,
    resolve_tail_block_causal_input,
};
use engine_core::{
    AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockKey,
    AstroSsdPromptCacheDiskStoreError,
};
use neural_engine::decoder_run::stateful_decoder_stack::StatefulDecoderStack;

use crate::prompt_cache_layout::BonsaiAneCacheLayoutBindings;
use crate::prompt_cache_session::{BonsaiAnePromptCacheSession, BonsaiAneRequestCacheState};

impl BonsaiAnePromptCacheSession {
    /// Persists a complete block or partial-tail / pinned checkpoint whenever
    /// `new_cursor` lands on an `astro_ssd_prompt_cache` boundary.
    ///
    /// Any extraction or publication error disables further capture for this
    /// request and logs a warning so the user's reply continues uninterrupted
    /// from live Neural Engine state.
    pub(crate) fn capture_after_prefill_step(
        &self,
        decoder_stack: &StatefulDecoderStack,
        prompt_tokens: &[u32],
        request_state: &mut BonsaiAneRequestCacheState,
        new_cursor: usize,
    ) {
        if !request_state.can_capture_blocks || new_cursor == 0 {
            return;
        }
        let outcome = if new_cursor.is_multiple_of(request_state.block_token_count) {
            self.capture_complete_block(decoder_stack, prompt_tokens, request_state, new_cursor)
        } else {
            self.capture_partial_tail_or_pinned_block(
                decoder_stack,
                prompt_tokens,
                request_state,
                new_cursor,
            )
        };
        if let Err(capture_error) = outcome {
            tracing::warn!(
                new_cursor,
                reason = %capture_error,
                "disabling ANE astro_ssd_prompt_cache capture for remaining prefill; reply continues from memory"
            );
            request_state.can_capture_blocks = false;
        }
    }

    fn capture_complete_block(
        &self,
        decoder_stack: &StatefulDecoderStack,
        prompt_tokens: &[u32],
        request_state: &mut BonsaiAneRequestCacheState,
        new_cursor: usize,
    ) -> Result<(), String> {
        let window = capture_block_window(
            0,
            new_cursor,
            request_state.block_token_count,
            prompt_tokens.len(),
        )
        .map_err(|rejection| rejection.description().to_owned())?;
        let empty_causal = AstroSsdPromptCacheBlockCausalInput::empty();
        let causal_input =
            match select_block_causal_input(&request_state.block_causal_inputs, window.block_index)
                .map_err(|rejection| rejection.description().to_owned())?
            {
                BlockCausalInputSelection::Empty => &empty_causal,
                BlockCausalInputSelection::FromPlan(planned) => planned,
            };
        let parent_key = request_state.last_complete_block_key.clone();
        let block_key = block_key_for_captured_block(
            parent_key.as_ref(),
            self.disk_store.model_contract_ref(),
            &prompt_tokens[window.block_start..window.block_end],
            causal_input,
        )
        .map_err(|error| error.to_string())?;
        let is_pinned = request_state
            .pinned_prefix_token_offsets
            .iter()
            .any(|&offset| offset >= window.block_end);
        self.publish_if_absent(
            decoder_stack,
            request_state,
            block_key.clone(),
            parent_key,
            window.block_start,
            window.block_end,
            is_pinned,
        )?;
        request_state.last_complete_block_key = Some(block_key);
        Ok(())
    }

    fn capture_partial_tail_or_pinned_block(
        &self,
        decoder_stack: &StatefulDecoderStack,
        prompt_tokens: &[u32],
        request_state: &mut BonsaiAneRequestCacheState,
        new_cursor: usize,
    ) -> Result<(), String> {
        let is_pinned_breakpoint = request_state
            .pinned_prefix_token_offsets
            .binary_search(&new_cursor)
            .is_ok();
        let can_capture_astro_ssd_prompt_cache = true;
        let Some(tail_span) = prompt_tail_capture_span_for_position(
            can_capture_astro_ssd_prompt_cache,
            prompt_tokens.len(),
            request_state.block_token_count,
            new_cursor,
            is_pinned_breakpoint,
        ) else {
            return Ok(());
        };
        let empty_causal = AstroSsdPromptCacheBlockCausalInput::empty();
        let causal_input = match resolve_tail_block_causal_input(
            &request_state.block_causal_inputs,
            tail_span.tail_block_index,
        ) {
            TailBlockCausalInputResolution::EmptyFallback => &empty_causal,
            TailBlockCausalInputResolution::Planned(planned) => planned,
            TailBlockCausalInputResolution::MissingFromPlan => {
                return Err("visual causal input plan does not cover partial tail block".to_owned());
            }
        };
        let tail_tokens = &prompt_tokens[tail_span.tail_block_start..tail_span.tail_capture_end];
        // Interior pinned breakpoints can capture a partial tail before later
        // images in the same block; clip to the evaluated prefix length so the
        // stored key matches partial-tail lookup on subsequent turns.
        let clipped_causal_input = causal_input.for_prefix_token_count(tail_tokens.len());
        let parent_key = request_state.last_complete_block_key.clone();
        let tail_key = build_tail_block_key(
            self.disk_store.model_contract_ref(),
            tail_tokens,
            &clipped_causal_input,
            parent_key.as_ref(),
        )
        .map_err(|error| error.to_string())?;
        self.publish_if_absent(
            decoder_stack,
            request_state,
            tail_key,
            parent_key,
            tail_span.tail_block_start,
            tail_span.tail_capture_end,
            is_pinned_breakpoint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_if_absent(
        &self,
        decoder_stack: &StatefulDecoderStack,
        request_state: &mut BonsaiAneRequestCacheState,
        block_key: AstroSsdPromptCacheBlockKey,
        parent_block_key: Option<AstroSsdPromptCacheBlockKey>,
        token_start: usize,
        token_end: usize,
        is_pinned: bool,
    ) -> Result<(), String> {
        if self
            .disk_store
            .holds_complete_block_with_pin(&block_key.block_hash(), is_pinned)
        {
            return Ok(());
        }
        let sequence_state_tensors =
            extract_sequence_host_tensors(decoder_stack, &self.bindings, token_start, token_end)?;
        let boundary_state_tensors = extract_boundary_host_tensors(decoder_stack, &self.bindings)?;
        if let Some(publication_queue) = self.publication_queue.as_ref() {
            publication_queue
                .enqueue(AstroSsdPromptCachePublicationJob {
                    block_key,
                    parent_block_key,
                    sequence_state_tensors,
                    boundary_state_tensors,
                    is_pinned,
                })
                .map_err(|error| error.to_string())?;
        } else {
            self.disk_store
                .publish_host_block_with_pin(
                    &block_key,
                    parent_block_key.as_ref(),
                    &sequence_state_tensors,
                    &boundary_state_tensors,
                    is_pinned,
                )
                .map_err(|error: AstroSsdPromptCacheDiskStoreError| error.to_string())?;
        }
        if let Some(diagnostics) = request_state.diagnostics.as_mut() {
            diagnostics.published_block_count = diagnostics.published_block_count.saturating_add(1);
        }
        Ok(())
    }
}

fn extract_sequence_host_tensors(
    decoder_stack: &StatefulDecoderStack,
    bindings: &BonsaiAneCacheLayoutBindings,
    token_start: usize,
    token_end: usize,
) -> Result<AstroSsdPromptCacheHostTensors, String> {
    let token_count = token_end.saturating_sub(token_start);
    let mut tensors =
        AstroSsdPromptCacheHostTensors::with_capacity(bindings.attention_layers.len());
    for attention_layer in &bindings.attention_layers {
        let fp16_rows = decoder_stack
            .read_attention_kv_span(
                attention_layer.chunk_index,
                attention_layer.local_layer_index,
                token_start,
                token_end,
            )
            .map_err(|error| error.to_string())?;
        tensors.insert(
            attention_layer.persistent_tensor_name.clone(),
            AstroSsdPromptCacheHostTensor {
                safetensors_dtype_name: "F16",
                shape: vec![token_count, attention_layer.kv_width],
                elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(fp16_rows),
            },
        );
    }
    Ok(tensors)
}

fn extract_boundary_host_tensors(
    decoder_stack: &StatefulDecoderStack,
    bindings: &BonsaiAneCacheLayoutBindings,
) -> Result<AstroSsdPromptCacheHostTensors, String> {
    let mut tensors =
        AstroSsdPromptCacheHostTensors::with_capacity(bindings.deltanet_layers.len() * 2);
    for deltanet_layer in &bindings.deltanet_layers {
        for (state_name, tensor_name, shape) in [
            (
                deltanet_layer.conv_state_name.as_str(),
                &deltanet_layer.conv_tensor_name,
                deltanet_layer.conv_shape,
            ),
            (
                deltanet_layer.rec_state_name.as_str(),
                &deltanet_layer.rec_tensor_name,
                deltanet_layer.rec_shape,
            ),
        ] {
            let fp16_values = decoder_stack
                .read_named_state_fp16(deltanet_layer.chunk_index, state_name)
                .map_err(|error| error.to_string())?;
            tensors.insert(
                tensor_name.clone(),
                AstroSsdPromptCacheHostTensor {
                    safetensors_dtype_name: "F16",
                    shape: shape.to_vec(),
                    elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(fp16_values),
                },
            );
        }
    }
    Ok(tensors)
}
