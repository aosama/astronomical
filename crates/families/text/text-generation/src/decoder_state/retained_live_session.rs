//! Retained live `astro_decoder_state_cache` session and multi-checkpoint
//! selection for zero-I/O, in-place multi-turn rewind (issue #3094).
//!
//! Between consecutive turns of one conversation, the completed request's live
//! decoder state stays resident alongside compact handle-retained checkpoints
//! at `prompt_pre_terminal` (`P_1 - 1`, covering Qwen 3.5's `\n` -> `\n\n` BPE
//! merge on stripped thinking), `prompt_end` (`P_1`, covering Qwen 4 stripped
//! thinking), `thinking_end` (`</think>`), and `decode_end`.

use engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheBlockKey;
use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;

use super::request_state::{RequestDecoderStateStack, RequestDecoderStateTurnCheckpoint};

/// Which semantic turn boundary a retained checkpoint represents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveTurnCheckpointKind {
    /// One token before prompt end (`P_1 - 1`), handling Qwen 3.5's trailing
    /// `\n` -> `\n\n` BPE merge when a subsequent turn strips `<think>`.
    PromptPreTerminal,
    /// Exact end of prompt prefill (`P_1`), handling Qwen 4 stripped thinking.
    PromptEnd,
    /// Exact closing `</think>` token when committed as the latest decode token.
    ThinkingEnd,
    /// Final committed token at request completion.
    DecodeEnd,
}

/// Per-request tracking of committed tokens, durable complete block keys, and
/// captured live turn checkpoints.
#[derive(Default)]
pub struct RequestTurnCheckpoints {
    /// Every token forwarded and kept in `request_decoder_state`.
    /// Invariant: `committed_token_ids.len() == next_position_tokens as usize`.
    pub committed_token_ids: Vec<u32>,
    /// Complete-block keys covering `0..complete_blocks`, matching block index order.
    pub durable_complete_block_keys: Vec<AstroSsdPromptCacheBlockKey>,
    pub prompt_pre_terminal_checkpoint: Option<RequestDecoderStateTurnCheckpoint>,
    pub prompt_end_checkpoint: Option<RequestDecoderStateTurnCheckpoint>,
    pub thinking_end_checkpoint: Option<RequestDecoderStateTurnCheckpoint>,
}

impl RequestTurnCheckpoints {
    /// Collects captured checkpoints into the retained-session list alongside
    /// the final `decode_end_checkpoint`.
    #[must_use]
    pub fn into_retained_checkpoints(
        self,
        decode_end_checkpoint: RequestDecoderStateTurnCheckpoint,
    ) -> (
        Vec<u32>,
        Vec<AstroSsdPromptCacheBlockKey>,
        Vec<(LiveTurnCheckpointKind, RequestDecoderStateTurnCheckpoint)>,
    ) {
        let mut checkpoints = Vec::with_capacity(4);
        if let Some(checkpoint) = self.prompt_pre_terminal_checkpoint {
            checkpoints.push((LiveTurnCheckpointKind::PromptPreTerminal, checkpoint));
        }
        if let Some(checkpoint) = self.prompt_end_checkpoint {
            checkpoints.push((LiveTurnCheckpointKind::PromptEnd, checkpoint));
        }
        if let Some(checkpoint) = self.thinking_end_checkpoint {
            checkpoints.push((LiveTurnCheckpointKind::ThinkingEnd, checkpoint));
        }
        checkpoints.push((LiveTurnCheckpointKind::DecodeEnd, decode_end_checkpoint));
        (
            self.committed_token_ids,
            self.durable_complete_block_keys,
            checkpoints,
        )
    }
}

/// One completed request's live `astro_decoder_state_cache` kept idle between
/// turns so the next request can adopt and rewind it in place.
pub struct RetainedLiveTurnSession {
    pub decoder_state: RequestDecoderStateStack,
    pub committed_token_ids: Vec<u32>,
    pub committed_block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
    pub durable_complete_block_keys: Vec<AstroSsdPromptCacheBlockKey>,
    pub checkpoints: Vec<(LiveTurnCheckpointKind, RequestDecoderStateTurnCheckpoint)>,
    pub retained_payload_bytes: u64,
}

impl RetainedLiveTurnSession {
    /// Selects the deepest checkpoint compatible with `prompt_token_ids` and
    /// `block_causal_inputs`, leaving at least one prompt token to forward
    /// (required both for logits and for DFlash2 prompt tap rows).
    #[must_use]
    pub fn select_best_checkpoint(
        &self,
        prompt_token_ids: &[u32],
        block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
        block_token_count: usize,
    ) -> Option<(LiveTurnCheckpointKind, usize)> {
        let checkpoint_positions: Vec<(LiveTurnCheckpointKind, usize)> = self
            .checkpoints
            .iter()
            .map(|(kind, checkpoint)| (*kind, checkpoint.token_count))
            .collect();
        select_best_checkpoint_position(
            &self.committed_token_ids,
            &self.committed_block_causal_inputs,
            &checkpoint_positions,
            prompt_token_ids,
            block_causal_inputs,
            block_token_count,
        )
    }
}

/// Pure selection over token IDs, causal inputs, and checkpoint offsets so
/// checkpoint matching is unit-testable without allocating MLX arrays.
#[must_use]
pub fn select_best_checkpoint_position(
    committed_token_ids: &[u32],
    committed_block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
    checkpoint_positions: &[(LiveTurnCheckpointKind, usize)],
    prompt_token_ids: &[u32],
    block_causal_inputs: &[AstroSsdPromptCacheBlockCausalInput],
    block_token_count: usize,
) -> Option<(LiveTurnCheckpointKind, usize)> {
    let mut usable_prefix_tokens = committed_token_ids
        .iter()
        .zip(prompt_token_ids)
        .take_while(|(left_token, right_token)| left_token == right_token)
        .count();
    usable_prefix_tokens = usable_prefix_tokens.min(prompt_token_ids.len().saturating_sub(1));
    if block_token_count > 0 {
        let block_limit = committed_block_causal_inputs
            .len()
            .max(block_causal_inputs.len());
        let empty_input = AstroSsdPromptCacheBlockCausalInput::empty();
        for block_index in 0..block_limit {
            let committed_input = committed_block_causal_inputs
                .get(block_index)
                .unwrap_or(&empty_input);
            let requested_input = block_causal_inputs.get(block_index).unwrap_or(&empty_input);
            if committed_input != requested_input {
                usable_prefix_tokens =
                    usable_prefix_tokens.min(block_index.saturating_mul(block_token_count));
                break;
            }
        }
    }
    if usable_prefix_tokens == 0 {
        return None;
    }
    checkpoint_positions
        .iter()
        .enumerate()
        .filter(|(_, (_, token_count))| *token_count > 0 && *token_count <= usable_prefix_tokens)
        .max_by_key(|(_, (_, token_count))| *token_count)
        .map(|(checkpoint_index, (kind, _))| (*kind, checkpoint_index))
}

#[cfg(test)]
mod tests {
    use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;

    use super::{LiveTurnCheckpointKind, select_best_checkpoint_position};

    #[test]
    fn should_select_prompt_pre_terminal_checkpoint_when_qwen35_strips_thinking_and_merges_newline()
    {
        // Turn 1 ended with [..., <think>, \n] (P_1 = 6); Turn 2 replaces \n with \n\n (token 271).
        let committed = vec![1, 2, 3, 4, 248_068, 198, 50, 51, 248_069, 60];
        let prompt_2 = vec![1, 2, 3, 4, 248_068, 271, 248_069, 271, 60, 70];
        let checkpoints = vec![
            (LiveTurnCheckpointKind::PromptPreTerminal, 5),
            (LiveTurnCheckpointKind::PromptEnd, 6),
            (LiveTurnCheckpointKind::ThinkingEnd, 9),
            (LiveTurnCheckpointKind::DecodeEnd, 10),
        ];

        let selected =
            select_best_checkpoint_position(&committed, &[], &checkpoints, &prompt_2, &[], 4);
        assert_eq!(
            selected,
            Some((LiveTurnCheckpointKind::PromptPreTerminal, 0))
        );
    }

    #[test]
    fn should_select_prompt_end_checkpoint_when_qwen4_strips_thinking_at_exact_prompt_end() {
        let committed = vec![1, 2, 3, 4, 248_068, 50, 248_069, 60];
        let prompt_2 = vec![1, 2, 3, 4, 248_068, 248_069, 60, 70];
        let checkpoints = vec![
            (LiveTurnCheckpointKind::PromptPreTerminal, 4),
            (LiveTurnCheckpointKind::PromptEnd, 5),
            (LiveTurnCheckpointKind::ThinkingEnd, 7),
            (LiveTurnCheckpointKind::DecodeEnd, 8),
        ];

        let selected =
            select_best_checkpoint_position(&committed, &[], &checkpoints, &prompt_2, &[], 4);
        assert_eq!(selected, Some((LiveTurnCheckpointKind::PromptEnd, 1)));
    }

    #[test]
    fn should_select_decode_end_checkpoint_when_full_thinking_is_preserved() {
        let committed = vec![1, 2, 3, 4, 248_068, 50, 248_069, 60];
        let prompt_2 = vec![1, 2, 3, 4, 248_068, 50, 248_069, 60, 70, 80];
        let checkpoints = vec![
            (LiveTurnCheckpointKind::PromptPreTerminal, 4),
            (LiveTurnCheckpointKind::PromptEnd, 5),
            (LiveTurnCheckpointKind::ThinkingEnd, 7),
            (LiveTurnCheckpointKind::DecodeEnd, 8),
        ];

        let selected =
            select_best_checkpoint_position(&committed, &[], &checkpoints, &prompt_2, &[], 4);
        assert_eq!(selected, Some((LiveTurnCheckpointKind::DecodeEnd, 3)));
    }

    #[test]
    fn should_clamp_common_prefix_to_leave_at_least_one_prompt_token_and_respect_causal_input_mismatch()
     {
        let committed = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let exact_same_prompt = vec![1, 2, 3, 4, 5, 6];
        let checkpoints = vec![
            (LiveTurnCheckpointKind::PromptPreTerminal, 4),
            (LiveTurnCheckpointKind::PromptEnd, 6),
        ];
        // Exact match with prompt len 6 clamps usable prefix to 5 -> picks 4.
        assert_eq!(
            select_best_checkpoint_position(
                &committed,
                &[],
                &checkpoints,
                &exact_same_prompt,
                &[],
                4
            ),
            Some((LiveTurnCheckpointKind::PromptPreTerminal, 0))
        );

        let first_causal = vec![
            AstroSsdPromptCacheBlockCausalInput::empty(),
            AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(&[1]),
        ];
        let second_causal = vec![
            AstroSsdPromptCacheBlockCausalInput::empty(),
            AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(&[2]),
        ];
        let long_prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(
            select_best_checkpoint_position(
                &committed,
                &first_causal,
                &checkpoints,
                &long_prompt,
                &second_causal,
                4,
            ),
            Some((LiveTurnCheckpointKind::PromptPreTerminal, 0))
        );
    }
}
