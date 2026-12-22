//! The decomposition units of one persistent astro SSD prompt cache prefix lookup:
//! block counting, the short-prompt path, chain matching, the boundary scan,
//! miss-reason naming, and the restored-prefix assembly. Each unit is
//! file-private-grade (`pub(in crate::astro_ssd_prompt_cache)`) and receives the shared
//! `AstroSsdPromptCachePrefixLookupInputs` view instead of a long
//! parameter list.

use crate::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use crate::astro_ssd_prompt_cache::partial_tail_probe;
use crate::astro_ssd_prompt_cache::prefix_lookup::{
    AstroSsdPromptCacheLookupDiagnostics, AstroSsdPromptCacheMissReason,
    AstroSsdPromptCachePrefixLookupResult, astro_ssd_prompt_cache_miss_lookup_result,
};
use crate::{AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheModelContract};

/// The caller-supplied inputs of one prefix lookup. Every decomposition unit
/// receives this one coherent view instead of repeating the same long
/// parameter list of contract reference, prompt slice, policy switches, and
/// injected existence checks.
pub(in crate::astro_ssd_prompt_cache) type CandidatePartialTailTokenCountsFn<'lookup> =
    &'lookup dyn Fn(Option<[u8; 32]>, u32, usize) -> Vec<usize>;

pub(in crate::astro_ssd_prompt_cache) struct AstroSsdPromptCachePrefixLookupInputs<
    'lookup,
    KvBlockExists,
    RecurrentSnapshotExists,
> where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    pub(in crate::astro_ssd_prompt_cache) astro_ssd_prompt_cache_model_contract:
        &'lookup AstroSsdPromptCacheModelContract,
    pub(in crate::astro_ssd_prompt_cache) prompt_tokens: &'lookup [u32],
    pub(in crate::astro_ssd_prompt_cache) block_causal_inputs:
        Option<&'lookup [AstroSsdPromptCacheBlockCausalInput]>,
    pub(in crate::astro_ssd_prompt_cache) allow_exact_block_boundary_restore: bool,
    pub(in crate::astro_ssd_prompt_cache) probe_partial_tail_blocks: bool,
    pub(in crate::astro_ssd_prompt_cache) candidate_partial_tail_token_counts:
        Option<CandidatePartialTailTokenCountsFn<'lookup>>,
    pub(in crate::astro_ssd_prompt_cache) astro_ssd_prompt_cache_kv_block_exists: KvBlockExists,
    pub(in crate::astro_ssd_prompt_cache) astro_ssd_prompt_cache_recurrent_snapshot_exists:
        RecurrentSnapshotExists,
}

/// Counts the complete prompt blocks and how many of them may be restored.
pub(in crate::astro_ssd_prompt_cache) fn complete_and_maximum_restorable_block_counts(
    prompt_token_count: usize,
    astro_ssd_prompt_cache_block_token_count: usize,
    allow_exact_block_boundary_restore: bool,
) -> (usize, usize) {
    // The contract resolver guarantees a nonzero block length. Keeping the calculation here
    // contract-driven makes lookup agree with capture on models whose state geometry selects
    // a different boundary size than another artifact on the same machine.
    let complete_prompt_block_count = prompt_token_count / astro_ssd_prompt_cache_block_token_count;
    // An exact block-boundary prompt must retain its final block for a
    // forward pass. The final prompt token produces the logits used to
    // begin decode, while restoring only recurrent state cannot substitute
    // for that model computation.
    let maximum_restorable_block_count = if allow_exact_block_boundary_restore {
        complete_prompt_block_count
    } else if prompt_token_count.is_multiple_of(astro_ssd_prompt_cache_block_token_count) {
        complete_prompt_block_count.saturating_sub(1)
    } else {
        complete_prompt_block_count
    };
    (complete_prompt_block_count, maximum_restorable_block_count)
}

/// Probes a root partial tail block (slot 0, no parent) when no complete
/// block matched, returning the restored lookup result if one hits.
pub(in crate::astro_ssd_prompt_cache) fn probe_root_partial_tail_lookup_result<
    KvBlockExists,
    RecurrentSnapshotExists,
>(
    lookup_inputs: &AstroSsdPromptCachePrefixLookupInputs<
        '_,
        KvBlockExists,
        RecurrentSnapshotExists,
    >,
    mut lookup_diagnostics: AstroSsdPromptCacheLookupDiagnostics,
) -> Result<AstroSsdPromptCachePrefixLookupResult, AstroSsdPromptCacheLookupDiagnostics>
where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    if !lookup_inputs.probe_partial_tail_blocks {
        return Err(lookup_diagnostics);
    }
    let Some(restored_partial_tail_block_key) =
        probe_tail_with_lookup_inputs(lookup_inputs, &[], false)
    else {
        return Err(lookup_diagnostics);
    };
    let restored_token_count = restored_partial_tail_block_key.token_count();
    lookup_diagnostics.record_restored_partial_tail_block_token_count(restored_token_count);
    Ok(AstroSsdPromptCachePrefixLookupResult {
        restored_token_count,
        remaining_tokens: lookup_inputs.prompt_tokens[restored_token_count..].to_vec(),
        last_restored_astro_ssd_prompt_cache_block_key: None,
        restored_partial_tail_block_key: Some(restored_partial_tail_block_key),
        lookup_diagnostics,
    })
}

fn probe_tail_with_lookup_inputs<KvBlockExists, RecurrentSnapshotExists>(
    lookup_inputs: &AstroSsdPromptCachePrefixLookupInputs<
        '_,
        KvBlockExists,
        RecurrentSnapshotExists,
    >,
    matched_astro_ssd_prompt_cache_block_keys: &[AstroSsdPromptCacheBlockKey],
    newest_snapshot_is_chain_tip: bool,
) -> Option<AstroSsdPromptCacheBlockKey>
where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    let block_token_count = lookup_inputs
        .astro_ssd_prompt_cache_model_contract
        .block_token_count();
    let tail_start_tokens = matched_astro_ssd_prompt_cache_block_keys.len() * block_token_count;
    let remaining_tokens = lookup_inputs
        .prompt_tokens
        .len()
        .checked_sub(tail_start_tokens)?;
    let retained_suffix = usize::from(!lookup_inputs.allow_exact_block_boundary_restore);
    let max_tail_tokens = remaining_tokens
        .saturating_sub(retained_suffix)
        .min(block_token_count.saturating_sub(1));
    if max_tail_tokens == 0 {
        return None;
    }
    let parent_block_hash = matched_astro_ssd_prompt_cache_block_keys
        .last()
        .map(AstroSsdPromptCacheBlockKey::block_hash);
    let tail_block_index = u32::try_from(matched_astro_ssd_prompt_cache_block_keys.len()).ok()?;
    let indexed_candidates =
        lookup_inputs
            .candidate_partial_tail_token_counts
            .map(|candidate_lookup| {
                candidate_lookup(parent_block_hash, tail_block_index, max_tail_tokens)
            });
    if indexed_candidates.as_ref().is_some_and(Vec::is_empty) {
        return None;
    }
    partial_tail_probe::probe_restorable_partial_tail_block_with_candidates(
        lookup_inputs.astro_ssd_prompt_cache_model_contract,
        lookup_inputs.prompt_tokens,
        matched_astro_ssd_prompt_cache_block_keys,
        newest_snapshot_is_chain_tip,
        lookup_inputs.allow_exact_block_boundary_restore,
        lookup_inputs.block_causal_inputs,
        indexed_candidates.as_deref(),
        &lookup_inputs.astro_ssd_prompt_cache_kv_block_exists,
        &lookup_inputs.astro_ssd_prompt_cache_recurrent_snapshot_exists,
    )
}

/// Produces the lookup outcome for a prompt too short for one restorable
/// block: a root partial tail when the probe finds one, otherwise a plain
/// astro SSD prompt cache miss.
pub(in crate::astro_ssd_prompt_cache) fn prompt_too_short_lookup_result<
    KvBlockExists,
    RecurrentSnapshotExists,
>(
    lookup_inputs: &AstroSsdPromptCachePrefixLookupInputs<
        '_,
        KvBlockExists,
        RecurrentSnapshotExists,
    >,
    lookup_diagnostics: AstroSsdPromptCacheLookupDiagnostics,
) -> AstroSsdPromptCachePrefixLookupResult
where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    match probe_root_partial_tail_lookup_result(lookup_inputs, lookup_diagnostics) {
        Ok(root_tail_result) => root_tail_result,
        Err(mut miss_diagnostics) => {
            miss_diagnostics.record_miss_reason(
                AstroSsdPromptCacheMissReason::PromptTooShortForAstroSsdPromptCache,
            );
            astro_ssd_prompt_cache_miss_lookup_result(lookup_inputs.prompt_tokens, miss_diagnostics)
        }
    }
}

/// Walks the complete prompt blocks in chain order and returns every block
/// whose key matched the store, stopping at the first gap.
pub(in crate::astro_ssd_prompt_cache) fn matched_sequence_state_block_keys<
    KvBlockExists,
    RecurrentSnapshotExists,
>(
    lookup_inputs: &AstroSsdPromptCachePrefixLookupInputs<
        '_,
        KvBlockExists,
        RecurrentSnapshotExists,
    >,
    maximum_restorable_block_count: usize,
    lookup_diagnostics: &mut AstroSsdPromptCacheLookupDiagnostics,
) -> Vec<AstroSsdPromptCacheBlockKey>
where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    let astro_ssd_prompt_cache_model_contract = lookup_inputs.astro_ssd_prompt_cache_model_contract;
    let prompt_tokens = lookup_inputs.prompt_tokens;
    let block_causal_inputs = lookup_inputs.block_causal_inputs;
    let astro_ssd_prompt_cache_kv_block_exists =
        &lookup_inputs.astro_ssd_prompt_cache_kv_block_exists;
    let astro_ssd_prompt_cache_block_token_count =
        astro_ssd_prompt_cache_model_contract.block_token_count();
    // The key chain is constructed in prompt order. A hit for block N is
    // meaningful only if every predecessor also matched, which prevents
    // reuse across prompts that diverge in an earlier block.
    let mut matched_astro_ssd_prompt_cache_block_keys =
        Vec::with_capacity(maximum_restorable_block_count);
    let mut parent_astro_ssd_prompt_cache_block_key: Option<AstroSsdPromptCacheBlockKey> = None;
    let empty_block_causal_input = AstroSsdPromptCacheBlockCausalInput::empty();
    for block_index in 0..maximum_restorable_block_count {
        let block_start = block_index * astro_ssd_prompt_cache_block_token_count;
        let block_end = block_start + astro_ssd_prompt_cache_block_token_count;
        let block_tokens = &prompt_tokens[block_start..block_end];
        let block_causal_input = match block_causal_inputs {
            None => &empty_block_causal_input,
            Some(block_causal_inputs) => {
                let Some(block_causal_input) = block_causal_inputs.get(block_index) else {
                    lookup_diagnostics
                        .record_first_missing_sequence_state_block_index(block_index, None);
                    break;
                };
                block_causal_input
            }
        };
        let astro_ssd_prompt_cache_block_key =
            match parent_astro_ssd_prompt_cache_block_key.as_ref() {
                None => AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
                    astro_ssd_prompt_cache_model_contract,
                    block_tokens,
                    block_causal_input,
                ),
                Some(parent_astro_ssd_prompt_cache_block_key) => {
                    parent_astro_ssd_prompt_cache_block_key
                        .for_child_block_with_causal_input(block_tokens, block_causal_input)
                }
            };
        let astro_ssd_prompt_cache_block_key = match astro_ssd_prompt_cache_block_key {
            // Invalid key construction is equivalent to a missing block here.
            // This pure decision layer intentionally remains fail-soft; the
            // engine can always process the complete prompt cold.
            Ok(astro_ssd_prompt_cache_block_key) => astro_ssd_prompt_cache_block_key,
            Err(_) => {
                lookup_diagnostics
                    .record_first_missing_sequence_state_block_index(block_index, None);
                break;
            }
        };
        if astro_ssd_prompt_cache_model_contract.has_sequence_state()
            && !astro_ssd_prompt_cache_kv_block_exists(
                &astro_ssd_prompt_cache_block_key.block_hash(),
            )
        {
            lookup_diagnostics.record_first_missing_sequence_state_block_index(
                block_index,
                Some(astro_ssd_prompt_cache_block_key.block_hash()),
            );
            break;
        }
        // Boundary-only models still construct the deterministic chain, but do not require
        // a sequence-state file. Their latest complete boundary snapshot is sufficient for
        // restore, whereas hybrid models require both forms of state at the same boundary.
        parent_astro_ssd_prompt_cache_block_key = Some(astro_ssd_prompt_cache_block_key);
        if let Some(parent_astro_ssd_prompt_cache_block_key) =
            &parent_astro_ssd_prompt_cache_block_key
        {
            matched_astro_ssd_prompt_cache_block_keys
                .push(parent_astro_ssd_prompt_cache_block_key.clone());
        }
    }
    matched_astro_ssd_prompt_cache_block_keys
}

/// Scans the matched chain backward for the newest block whose recurrent
/// snapshot can seed continuation.
pub(in crate::astro_ssd_prompt_cache) fn newest_restorable_boundary_entry(
    has_boundary_state: bool,
    matched_astro_ssd_prompt_cache_block_keys: &[AstroSsdPromptCacheBlockKey],
    astro_ssd_prompt_cache_recurrent_snapshot_exists: impl Fn(&[u8; 32]) -> bool,
) -> Option<(usize, &AstroSsdPromptCacheBlockKey)> {
    // Boundary-only models still construct the deterministic chain, but do not require
    // a sequence-state file. Their latest complete boundary snapshot is sufficient for
    // restore, whereas hybrid models require both forms of state at the same boundary.
    matched_astro_ssd_prompt_cache_block_keys
        .iter()
        .enumerate()
        .rev()
        .find(|(_block_index, astro_ssd_prompt_cache_block_key)| {
            !has_boundary_state
                || astro_ssd_prompt_cache_recurrent_snapshot_exists(
                    &astro_ssd_prompt_cache_block_key.block_hash(),
                )
        })
}

/// Names the reason a matched chain could not be restored at a boundary.
pub(in crate::astro_ssd_prompt_cache) fn boundary_snapshot_miss_reason(
    has_sequence_state: bool,
    first_missing_sequence_state_block_index: Option<usize>,
) -> AstroSsdPromptCacheMissReason {
    match (has_sequence_state, first_missing_sequence_state_block_index) {
        (true, Some(0)) => AstroSsdPromptCacheMissReason::RootSequenceStateBlockMissing,
        (true, Some(_)) | (true, None) | (false, _) => {
            AstroSsdPromptCacheMissReason::BoundaryStateSnapshotMissing
        }
    }
}

/// Assembles the successful lookup result on top of the restored boundary,
/// probing one stored partial tail block when the caller asked for it.
pub(in crate::astro_ssd_prompt_cache) fn restored_prefix_lookup_result<
    KvBlockExists,
    RecurrentSnapshotExists,
>(
    lookup_inputs: &AstroSsdPromptCachePrefixLookupInputs<
        '_,
        KvBlockExists,
        RecurrentSnapshotExists,
    >,
    matched_astro_ssd_prompt_cache_block_keys: &[AstroSsdPromptCacheBlockKey],
    recurrent_snapshot_block_index: usize,
    restored_astro_ssd_prompt_cache_block_key: &AstroSsdPromptCacheBlockKey,
    mut lookup_diagnostics: AstroSsdPromptCacheLookupDiagnostics,
) -> AstroSsdPromptCachePrefixLookupResult
where
    KvBlockExists: Fn(&[u8; 32]) -> bool,
    RecurrentSnapshotExists: Fn(&[u8; 32]) -> bool,
{
    let astro_ssd_prompt_cache_model_contract = lookup_inputs.astro_ssd_prompt_cache_model_contract;
    let prompt_tokens = lookup_inputs.prompt_tokens;
    let astro_ssd_prompt_cache_block_token_count =
        astro_ssd_prompt_cache_model_contract.block_token_count();
    let restored_block_count =
        (restored_astro_ssd_prompt_cache_block_key.block_index() as usize).saturating_add(1);
    let restored_complete_block_token_count =
        restored_block_count.saturating_mul(astro_ssd_prompt_cache_block_token_count);
    if restored_complete_block_token_count == 0
        || restored_complete_block_token_count > prompt_tokens.len()
    {
        lookup_diagnostics
            .record_miss_reason(AstroSsdPromptCacheMissReason::BoundaryStateSnapshotMissing);
        return astro_ssd_prompt_cache_miss_lookup_result(prompt_tokens, lookup_diagnostics);
    }
    // Multi-turn prompts grow by a partial final block. When the previous
    // turn published that suffix as a tail, restore it on top of the
    // complete-block chain so only the suffix not restored from the `astro_ssd_prompt_cache` is prefilled.
    let restored_partial_tail_block_key = if lookup_inputs.probe_partial_tail_blocks {
        probe_tail_with_lookup_inputs(
            lookup_inputs,
            matched_astro_ssd_prompt_cache_block_keys,
            recurrent_snapshot_block_index + 1 == matched_astro_ssd_prompt_cache_block_keys.len(),
        )
    } else {
        None
    };
    if let Some(restored_partial_tail_block_key) = &restored_partial_tail_block_key {
        lookup_diagnostics.record_restored_partial_tail_block_token_count(
            restored_partial_tail_block_key.token_count(),
        );
    }
    let restored_token_count = restored_complete_block_token_count
        + restored_partial_tail_block_key
            .as_ref()
            .map_or(0, AstroSsdPromptCacheBlockKey::token_count);
    // Return the untouched suffix rather than a block-rounded slice. The
    // final partial block and the required final token both belong to the
    // normal prefill path.
    let remaining_tokens = prompt_tokens[restored_token_count..].to_vec();
    AstroSsdPromptCachePrefixLookupResult {
        restored_token_count,
        remaining_tokens,
        last_restored_astro_ssd_prompt_cache_block_key: Some(
            restored_astro_ssd_prompt_cache_block_key.clone(),
        ),
        restored_partial_tail_block_key,
        lookup_diagnostics,
    }
}
