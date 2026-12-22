//! Brute-force probe for one restorable partial tail block on top of a matched prefix.
//!
//! Partial tails are stored off the complete-block chain: they hold fewer
//! tokens than one full block and are never chain parents. The store does not
//! index them by parent, so lookup reconstructs each candidate key from the
//! prompt itself and asks the store whether that exact key exists. A hash hit
//! proves both the token span and the chain position, because block hashes
//! cover the parent digest, the causal input, and every tail token.

use crate::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use crate::astro_ssd_prompt_cache::block_key::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;

/// Probes for a restorable partial tail block continuing one matched prefix.
///
/// `restored_complete_block_keys` holds the matched complete-block chain in
/// prompt order. An empty chain probes a root tail keyed from the root seed;
/// otherwise the tail continues the newest matched block. The probe walks
/// candidate token counts longest-first and returns the first key whose
/// sequence-state and recurrent-snapshot files both exist, so the longest
/// stored tail under one parent wins.
///
/// `tail_block_slot_index` is the prompt block slot the tail occupies; it
/// selects the model-owned causal input for that slot. A missing causal input
/// disables the probe (fail-soft, matching complete-block lookup).
// A probe parameterized by its inputs: the contract under test, the tail state,
// two restore-policy switches, and two injected existence checks. The closure
// parameters resist a parameter struct — mixed ownership (references, slices,
// impl Fn) would trade one long signature for a construction site that is just
// as long.
/// Probes for a restorable partial tail block, optionally restricting checks
/// to parent-indexed candidate token counts (longest-first) to avoid
/// brute-force SHA-256 hashing across every length up to a full block.
#[allow(clippy::too_many_arguments)]
pub(in crate::astro_ssd_prompt_cache) fn probe_restorable_partial_tail_block_with_candidates(
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    prompt_tokens: &[u32],
    restored_complete_block_keys: &[AstroSsdPromptCacheBlockKey],
    newest_snapshot_is_chain_tip: bool,
    allow_exact_block_boundary_restore: bool,
    block_causal_inputs: Option<&[AstroSsdPromptCacheBlockCausalInput]>,
    candidate_tail_token_counts: Option<&[usize]>,
    astro_ssd_prompt_cache_kv_block_exists: impl Fn(&[u8; 32]) -> bool,
    astro_ssd_prompt_cache_recurrent_snapshot_exists: impl Fn(&[u8; 32]) -> bool,
) -> Option<AstroSsdPromptCacheBlockKey> {
    if !astro_ssd_prompt_cache_model_contract.has_sequence_state() || prompt_tokens.is_empty() {
        return None;
    }
    let astro_ssd_prompt_cache_block_token_count =
        astro_ssd_prompt_cache_model_contract.block_token_count();
    let tail_start_tokens =
        restored_complete_block_keys.len() * astro_ssd_prompt_cache_block_token_count;
    let tail_token_count = prompt_tokens.len().checked_sub(tail_start_tokens)?;
    if tail_token_count == 0 {
        return None;
    }
    // Generation startup must keep at least one prompt token for the forward
    // pass that produces the first logits; a complete-prefix consumer may
    // consume the whole tail. A tail is also strictly partial, so the longest
    // candidate stays under one full block.
    let retained_suffix_token_count = if allow_exact_block_boundary_restore {
        0
    } else {
        1
    };
    let maximum_tail_token_count = tail_token_count
        .saturating_sub(retained_suffix_token_count)
        .min(astro_ssd_prompt_cache_block_token_count - 1);
    if maximum_tail_token_count == 0 {
        return None;
    }
    // A tail under a complete block is restorable only when the newest
    // boundary snapshot sits on the matched chain tip. Crossing into the next
    // complete block no longer suppresses tail probing because a previous turn
    // may have published a partial tail sharing this prompt's prefix before
    // the conversation crossed the block boundary.
    if !restored_complete_block_keys.is_empty() && !newest_snapshot_is_chain_tip {
        return None;
    }
    let tail_block_slot_index = restored_complete_block_keys.len();
    let empty_block_causal_input = AstroSsdPromptCacheBlockCausalInput::empty();
    let tail_block_causal_input = match block_causal_inputs {
        None => &empty_block_causal_input,
        Some(block_causal_inputs) => block_causal_inputs.get(tail_block_slot_index)?,
    };
    let parent_astro_ssd_prompt_cache_block_key = restored_complete_block_keys.last();
    let probe_candidate =
        |tail_candidate_token_count: usize| -> Option<AstroSsdPromptCacheBlockKey> {
            if tail_candidate_token_count == 0
                || tail_candidate_token_count > maximum_tail_token_count
            {
                return None;
            }
            let tail_tokens =
                &prompt_tokens[tail_start_tokens..tail_start_tokens + tail_candidate_token_count];
            // A shorter partial tail only consumed non-token inputs strictly
            // inside `0..tail_candidate_token_count`; inputs appended later in
            // the same block must not alter the candidate's identity.
            let candidate_tail_causal_input =
                tail_block_causal_input.for_prefix_token_count(tail_candidate_token_count);
            let tail_block_key = match parent_astro_ssd_prompt_cache_block_key {
                None => AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
                    astro_ssd_prompt_cache_model_contract,
                    tail_tokens,
                    &candidate_tail_causal_input,
                ),
                Some(parent_astro_ssd_prompt_cache_block_key) => {
                    parent_astro_ssd_prompt_cache_block_key.for_child_block_with_causal_input(
                        tail_tokens,
                        &candidate_tail_causal_input,
                    )
                }
            }
            .ok()?;
            let tail_block_hash = tail_block_key.block_hash();
            let boundary_snapshot_satisfied = !astro_ssd_prompt_cache_model_contract
                .has_boundary_state()
                || astro_ssd_prompt_cache_recurrent_snapshot_exists(&tail_block_hash);
            (astro_ssd_prompt_cache_kv_block_exists(&tail_block_hash)
                && boundary_snapshot_satisfied)
                .then_some(tail_block_key)
        };
    match candidate_tail_token_counts {
        Some(candidates) => candidates.iter().copied().find_map(probe_candidate),
        None => (1..=maximum_tail_token_count)
            .rev()
            .find_map(probe_candidate),
    }
}
