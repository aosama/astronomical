//! What the DFlash2 draft-tree journeys share: the code cell they decode, the
//! prompt read, a drafted block searched into a tree or a single chain, and
//! the target's own pick from every verified row. Neither greedy nor keyed
//! sampling depends on drafting (a keyed sample is fixed by seed, position
//! and token, as greedy is by the logits), which is why the journeys can
//! compare one way of drafting with another on the same text.

use mlx_bridge::MlxArray;
use model_serving::RequestDecoderStateStack;
use model_serving::gpu_token_sampling::sampling_distribution_rows;
use model_serving::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DraftTree, DraftTreeOptions, DrafterContextStates, KeyedNoise,
    TENSORFOLD_TREE_BLOCK_ROW_COUNT, best_first_draft_tree, draft_lattice, drafted_hidden_rows,
    tree_block_row_count,
};
use model_serving::speculative_decoding::keyed_sampling::{RequestKeyedNoise, keyed_sample};
use model_serving::speculative_decoding::verification_decision::TargetDistribution;

use super::dflash2_journey_support::host_values;
use super::dflash2_kept_per_round::{
    CODE_PROMPT, Cell, ENGINE_CHILDREN_PER_NODE, ENGINE_NODE_BUDGET, JourneyPair, RoundState,
    TOP_K, TOP_P_THOUSANDTHS,
};
use super::kept_prompt_state::{ReadPrompt, read_prompt};

/// TensorFold's community benchmark seeds its repetitions from 1234.
pub(super) const FIRST_KEYED_SEED: u64 = 1234;

/// The one code cell every code journey decodes: a raw completion at 0.7,
/// the temperature code is served at. The long code cells (`long_code_cell`)
/// are sized by the target.
pub(crate) const CODE_CELL: Cell = journey_cell("code completion 0.7", true, CODE_PROMPT, 700);

const fn journey_cell(
    label: &'static str,
    is_raw_completion: bool,
    prompt: &'static str,
    temperature_thousandths: u16,
) -> Cell {
    Cell {
        label,
        is_raw_completion,
        prompt,
        temperature_thousandths,
        minimum_kept_per_round: 0.0,
        keyed_seed: FIRST_KEYED_SEED,
        node_budget: ENGINE_NODE_BUDGET,
        children_per_node: ENGINE_CHILDREN_PER_NODE,
    }
}

/// How each round drafts: one chain verified as drafted, or the tree with the
/// recorded reference's continuation verified in its place.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Drafting {
    SinglePath,
    Tree,
    /// The tree against a text another engine wrote: the reference's tokens
    /// stand in for the target's picks, so the count is how many rounds this
    /// drafter and tree need for exactly that text.
    TreeOnForcedText,
}

/// Reads the prompt, once per pair for a prompt it has read before
/// (`kept_prompt_state`): the drafter's starting state, the target's decoder
/// state, and the target's first pick.
pub(super) fn prefill(
    pair: &JourneyPair,
    cell: &Cell,
) -> (RoundState, RequestDecoderStateStack, u32) {
    let ReadPrompt {
        decoder_state,
        last_logits,
        tap_rows: pending_tap_rows,
        prompt_token_count,
    } = read_prompt(pair, cell);
    let first_token_id = target_picks(pair, cell, &last_logits, &[prompt_token_count as u64])[0];
    let round = RoundState {
        last_token_id: first_token_id,
        fed_token_count: prompt_token_count as u32,
        pending_tap_rows,
        context_states: DrafterContextStates::new(&pair.drafter_configuration, 0),
    };
    (round, decoder_state, first_token_id)
}

/// The target's pick from every row of `logits` [1, rows, vocabulary]: the
/// argmax for greedy cells, else the keyed sample at the position each
/// row's pick takes, `pick_positions[row]`.
pub(super) fn target_picks(
    pair: &JourneyPair,
    cell: &Cell,
    logits: &MlxArray,
    pick_positions: &[u64],
) -> Vec<u32> {
    let runtime = pair.target.runtime();
    if cell.temperature_thousandths == 0 {
        let argmax = runtime.argmax_axis(logits, -1).expect("argmax builds");
        return host_values(runtime, &argmax)
            .iter()
            .map(|value| *value as u32)
            .collect();
    }
    let (distribution_ids, distribution_probabilities) = sampling_distribution_rows(
        runtime,
        logits,
        cell.temperature_thousandths,
        TOP_P_THOUSANDTHS,
        TOP_K,
    )
    .expect("the target's sampling law applies");
    let kept_ids: Vec<u32> = host_values(runtime, &distribution_ids)
        .iter()
        .map(|value| *value as u32)
        .collect();
    let kept_probabilities = host_values(runtime, &distribution_probabilities);
    let row_count = logits.shape()[1] as usize;
    let kept_per_row = kept_ids.len() / row_count;
    let mut picks = Vec::with_capacity(row_count);
    for row_index in 0..row_count {
        let row_range = row_index * kept_per_row..(row_index + 1) * kept_per_row;
        let distribution = TargetDistribution {
            token_ids: &kept_ids[row_range.clone()],
            probabilities: &kept_probabilities[row_range],
        };
        picks.push(
            keyed_sample(cell.keyed_seed, pick_positions[row_index], &distribution)
                .expect("a row keeps at least one token"),
        );
    }
    picks
}

/// Drafts a block and searches its lattice: TensorFold's tree, or a single
/// chain (one child a node) as deep as the block. Sampled cells add the
/// request's keyed draws, as the target samples with them.
pub(super) fn draft_tree(
    pair: &JourneyPair,
    cell: &Cell,
    round: &mut RoundState,
    drafting: Drafting,
) -> DraftTree {
    let (hidden, draft_logits) = drafted_block(pair, round, drafting, cell.node_budget);
    let lattice = block_lattice(pair, &hidden, &draft_logits, round.last_token_id);
    search_tree(pair, cell, round, drafting, &lattice)
}

/// The block's lattice as serving builds it: through DFlash2's candidate
/// selector, or from the head alone for a DFlash drafter, which has none.
fn block_lattice(
    pair: &JourneyPair,
    hidden: &MlxArray,
    draft_logits: &MlxArray,
    anchor_token_id: u32,
) -> model_serving::speculative_decoding::dflash_drafter::DraftLattice {
    let runtime = pair.target.runtime();
    match &pair.drafter_weights.candidate_selector {
        Some(selector_weights) => draft_lattice(
            runtime,
            selector_weights,
            &pair.drafter_configuration,
            hidden,
            draft_logits,
            anchor_token_id,
        ),
        None => model_serving::speculative_decoding::dflash_drafter::head_only_draft_lattice(
            runtime,
            &pair.drafter_configuration,
            draft_logits,
        ),
    }
    .expect("the lattice reads back")
}

/// A drafted tree with each stage's milliseconds, every stage synced.
pub(super) struct StagedDraftTree {
    pub(super) tree: DraftTree,
    pub(super) drafter_milliseconds: f64,
    pub(super) lattice_milliseconds: f64,
    pub(super) search_milliseconds: f64,
}

pub(super) fn staged_draft_tree(
    pair: &JourneyPair,
    cell: &Cell,
    round: &mut RoundState,
) -> StagedDraftTree {
    let runtime = pair.target.runtime();
    let started_at = std::time::Instant::now();
    let (hidden, draft_logits) = drafted_block(pair, round, Drafting::Tree, cell.node_budget);
    runtime
        .evaluate_arrays(&[&hidden])
        .expect("the drafter evaluates");
    let drafter_milliseconds = started_at.elapsed().as_secs_f64() * 1000.0;
    let started_at = std::time::Instant::now();
    let lattice = block_lattice(pair, &hidden, &draft_logits, round.last_token_id);
    let lattice_milliseconds = started_at.elapsed().as_secs_f64() * 1000.0;
    let started_at = std::time::Instant::now();
    let tree = search_tree(pair, cell, round, Drafting::Tree, &lattice);
    StagedDraftTree {
        tree,
        drafter_milliseconds,
        lattice_milliseconds,
        search_milliseconds: started_at.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Rows the drafted block holds: the checkpoint's trained block, as the
/// engine serves, or TensorFold's 16 rows when its own text is replayed, so
/// the rounds are compared like for like.
fn block_row_count(pair: &JourneyPair, drafting: Drafting, node_budget: usize) -> usize {
    let longest_block_row_count = if drafting == Drafting::TreeOnForcedText {
        TENSORFOLD_TREE_BLOCK_ROW_COUNT
    } else {
        pair.drafter_configuration.block_size as usize
    };
    tree_block_row_count(node_budget, longest_block_row_count)
}

/// The drafter's hidden rows for one block and the target head's logits.
fn drafted_block(
    pair: &JourneyPair,
    round: &mut RoundState,
    drafting: Drafting,
    node_budget: usize,
) -> (MlxArray, MlxArray) {
    let runtime = pair.target.runtime();
    let configuration = &pair.drafter_configuration;
    let block_row_count = block_row_count(pair, drafting, node_budget);
    let mut block_ids = vec![configuration.mask_token_id; block_row_count];
    block_ids[0] = round.last_token_id;
    let block = runtime
        .array_from_u32(&block_ids, &[1, block_row_count as i32])
        .expect("the block builds");
    let target: &dyn DFlashDraftTarget = &*pair.target;
    let hidden = drafted_hidden_rows(
        runtime,
        &pair.drafter_weights,
        configuration,
        target,
        &mut round.context_states,
        &block,
        &round.pending_tap_rows,
    )
    .expect("the drafter runs");
    let draft_logits = target
        .head_logits(runtime, &hidden)
        .expect("the head scores the block");
    (hidden, draft_logits)
}

/// TensorFold's tree over `lattice`, or a single chain (one child a node) as
/// deep as the block. Sampled cells add the request's keyed draws, as the
/// target samples with them.
fn search_tree(
    pair: &JourneyPair,
    cell: &Cell,
    round: &RoundState,
    drafting: Drafting,
    lattice: &model_serving::speculative_decoding::dflash_drafter::DraftLattice,
) -> DraftTree {
    let mut options = DraftTreeOptions {
        sampling_temperature: f64::from(cell.temperature_thousandths) / 1_000.0,
        node_budget: cell.node_budget,
        children_per_node: cell.children_per_node,
        ..DraftTreeOptions::default()
    };
    if drafting == Drafting::SinglePath {
        options.node_budget = pair.drafter_configuration.proposal_count() as usize;
        options.children_per_node = 1;
    }
    let keyed_noise = RequestKeyedNoise {
        seed: cell.keyed_seed,
    };
    let noise: Option<&dyn KeyedNoise> = if cell.temperature_thousandths == 0 {
        None
    } else {
        Some(&keyed_noise)
    };
    best_first_draft_tree(lattice, u64::from(round.fed_token_count), &options, noise)
}
