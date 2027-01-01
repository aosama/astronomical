//! Linear-chain candidate selection, padded zero-drafter verification block
//! construction, and lossless `keyed_sample` verification for pure-ANE
//! speculative decoding.

use engine_core::speculative_decoding::dflash_drafter::{
    DraftTreeOptions, HostLinearChainInputs, HostQ8Codebook, KeyedNoise, select_host_linear_chain,
};
use engine_core::speculative_decoding::keyed_sampling::{RequestKeyedNoise, keyed_sample};
use engine_core::speculative_decoding::verification_decision::TargetDistribution;
use neural_engine::decoder_run::locked_surface_sampling::{
    FilteredTargetDistribution, SamplingParameters,
};

pub(crate) struct HostSelectorCodebooks {
    pub(crate) predecessor: HostQ8Codebook,
    pub(crate) successor: HostQ8Codebook,
}

/// Builds a fixed-width `verify_<block_size>` token slice `[anchor_token_id, copied_chain...]`
/// padded to `block_size` with the trailing copied token ID when
/// `copied_chain.len() < block_size - 1`.
///
/// Because [`verify_linear_chain`] bounds acceptance by `copied_chain.len()`,
/// padded tail columns are never accepted or committed into decoder state.
#[must_use]
pub(crate) fn build_padded_verify_block(
    anchor_token_id: u32,
    copied_chain: &[u32],
    block_size: usize,
) -> Vec<u32> {
    let pad_token_id = *copied_chain.last().unwrap_or(&anchor_token_id);
    let mut verify_tokens = Vec::with_capacity(block_size);
    verify_tokens.push(anchor_token_id);
    let copy_take = copied_chain.len().min(block_size.saturating_sub(1));
    verify_tokens.extend_from_slice(&copied_chain[..copy_take]);
    verify_tokens.resize(block_size, pad_token_id);
    verify_tokens
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_linear_draft_tokens(
    codebooks: Option<&HostSelectorCodebooks>,
    candidate_ids: &[u32],
    unary_scores: &[f32],
    selector_projected: &[f32],
    proposal_slots: usize,
    top_k: usize,
    selector_rank: usize,
    anchor_token_id: u32,
    anchor_position: u64,
    sampling: SamplingParameters,
    keyed_seed: u64,
) -> Vec<u32> {
    if let Some(codebooks) = codebooks
        && selector_rank > 0
        && selector_projected.len() == proposal_slots * selector_rank
    {
        let keyed_noise = RequestKeyedNoise { seed: keyed_seed };
        let (noise, sampling_temperature): (Option<&dyn KeyedNoise>, f64) =
            if sampling.temperature > 0.0 {
                (Some(&keyed_noise), f64::from(sampling.temperature))
            } else {
                (None, 1.0)
            };
        let options = DraftTreeOptions {
            sampling_temperature,
            ..DraftTreeOptions::linear_causal_chain(proposal_slots)
        };
        let selected_tree = select_host_linear_chain(
            &codebooks.predecessor,
            &codebooks.successor,
            &HostLinearChainInputs {
                depth: proposal_slots,
                candidate_count: top_k,
                rank: selector_rank,
                candidate_ids,
                unary_scores,
                projected: selector_projected,
                anchor_token_id,
                anchor_position,
            },
            &options,
            noise,
        );
        return selected_tree.token_ids;
    }
    (0..proposal_slots)
        .map(|slot_index| candidate_ids[slot_index * top_k])
        .collect()
}

pub(crate) fn verify_linear_chain(
    draft_tokens: &[u32],
    distributions: &[FilteredTargetDistribution],
    anchor_position: u64,
    sampling: SamplingParameters,
    keyed_seed: u64,
) -> (Vec<u32>, usize) {
    let mut emitted_tokens = Vec::with_capacity(distributions.len());
    let mut accepted_draft_count = 0_usize;
    for (column_index, distribution) in distributions.iter().enumerate() {
        let target_pick = if sampling.temperature == 0.0 {
            distribution.argmax_token_id
        } else {
            let target_position = anchor_position + 1 + column_index as u64;
            keyed_sample(
                keyed_seed,
                target_position,
                &TargetDistribution {
                    token_ids: &distribution.token_ids,
                    probabilities: &distribution.probabilities,
                },
            )
            .unwrap_or(distribution.argmax_token_id)
        };
        emitted_tokens.push(target_pick);
        if column_index < draft_tokens.len() && target_pick == draft_tokens[column_index] {
            accepted_draft_count += 1;
        } else {
            break;
        }
    }
    (emitted_tokens, accepted_draft_count)
}
