//! Everything the draft tree searches, computed on the GPU and read back in
//! one synchronization: each slot's kept candidates and logits, and the
//! selector's edge score for every parent a candidate could hang under.
//!
//! A node's parent is always one of the previous slot's candidates (or the
//! anchor, for the first slot), so a `[slots - 1, candidates, candidates]`
//! table holds every edge the search can ask for: 14 x 16 x 16 scores for the
//! 27B's 16-row served block, against walking the codebooks once per node on
//! the host.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::dflash_bilinear_lattice::{
    BilinearLatticeDenseInputs, BilinearLatticeOutputs, BilinearLatticeQ8Codebook,
    BilinearLatticeQ8Inputs, DFlashBilinearLatticeKernels, dflash_bilinear_lattice_dense,
    dflash_bilinear_lattice_q8,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::candidate_selector::kept_candidates;
use super::draft_tree::DraftLattice;
use super::drafter_configuration::DFlashDrafterConfiguration;
use super::drafter_weights::{CandidateSelectorWeights, SelectorCodebook};

/// The lattice of one drafted block: `proposal_hidden_rows` [1, slots, H]
/// from the drafter, `proposal_logits` [1, slots, vocabulary] from the
/// target's head, and the `anchor_token_id` the block follows.
pub fn draft_lattice(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    configuration: &DFlashDrafterConfiguration,
    proposal_hidden_rows: &MlxArray,
    proposal_logits: &MlxArray,
    anchor_token_id: u32,
) -> Result<DraftLattice, MlxRuntimeError> {
    let candidates = SlotCandidates::kept(runtime, configuration, proposal_logits)?;
    draft_lattice_from_candidates(
        runtime,
        weights,
        proposal_hidden_rows,
        candidates,
        anchor_token_id,
    )
}

/// The lattice of one drafted block given already-selected top-K global
/// `candidates` (`[slots, K]` uint32 ids and `[slots, K]` float32 logits),
/// enabling shortlist/dynamic-context head scoring without full-vocab logits.
pub fn draft_lattice_from_candidates(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    candidates: SlotCandidates,
    anchor_token_id: u32,
) -> Result<DraftLattice, MlxRuntimeError> {
    let slot_count = candidates.token_ids.shape()[0];
    let candidate_count = candidates.token_ids.shape()[1];
    let projected = projected_slots(runtime, weights, proposal_hidden_rows, slot_count)?;
    let BilinearLatticeOutputs {
        anchor_edges,
        slot_edges,
    } = compute_bilinear_edges(
        runtime,
        weights,
        &projected,
        &candidates.token_ids,
        anchor_token_id,
    )?;
    runtime.evaluate_arrays(&[
        &candidates.token_ids,
        &candidates.logits,
        &anchor_edges,
        &slot_edges,
    ])?;
    Ok(DraftLattice {
        depth: slot_count as usize,
        candidate_count: candidate_count as usize,
        candidate_ids: candidates.token_ids.to_vec_u32()?,
        unary_scores: candidates.logits.to_vec_f32()?,
        anchor_edge_scores: anchor_edges.to_vec_f32()?,
        edge_scores: slot_edges.to_vec_f32()?,
    })
}

/// Each slot's kept candidates: `[slots, candidates]` uint32 global token ids
/// and their `[slots, candidates]` float32 logits.
pub struct SlotCandidates {
    pub token_ids: MlxArray,
    pub logits: MlxArray,
}

impl SlotCandidates {
    pub fn kept(
        runtime: &MlxRuntime,
        configuration: &DFlashDrafterConfiguration,
        proposal_logits: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        let slot_count = proposal_logits.shape()[1];
        let candidate_count = configuration.lattice_candidate_count();
        let (candidate_ids, candidate_logits) =
            kept_candidates(runtime, configuration, proposal_logits)?;
        Ok(Self {
            token_ids: runtime.reshape(&candidate_ids, &[slot_count, candidate_count])?,
            logits: runtime.reshape(&candidate_logits, &[slot_count, candidate_count])?,
        })
    }
}

/// `[slots, rank]` in the hidden projection's native dtype (`bf16`/`f32`);
/// bilinear dot-product accumulation runs in float32 inside the fused Metal
/// kernel (or after widening on the composed fallback).
fn projected_slots(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    proposal_hidden_rows: &MlxArray,
    slot_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let projected = weights
        .hidden_projection
        .forward(runtime, proposal_hidden_rows)?;
    let rank = projected.shape()[2];
    Ok(runtime.reshape(&projected, &[slot_count, rank])?)
}

fn compute_bilinear_edges(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    projected: &MlxArray,
    candidate_ids: &MlxArray,
    anchor_token_id: u32,
) -> Result<BilinearLatticeOutputs, MlxRuntimeError> {
    if let Some(kernels) = weights.bilinear_lattice_kernels.as_ref()
        && let Some(fused) = try_fused_bilinear_edges(
            runtime,
            kernels,
            weights,
            projected,
            candidate_ids,
            anchor_token_id,
        )?
    {
        return Ok(fused);
    }
    composed_bilinear_edges(runtime, weights, projected, candidate_ids, anchor_token_id)
}

fn try_fused_bilinear_edges(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    weights: &CandidateSelectorWeights,
    projected: &MlxArray,
    candidate_ids: &MlxArray,
    anchor_token_id: u32,
) -> Result<Option<BilinearLatticeOutputs>, MlxRuntimeError> {
    let anchor = runtime.array_from_u32(&[anchor_token_id], &[1])?;
    match (&weights.predecessor_codebook, &weights.successor_codebook) {
        (SelectorCodebook::Quantized8Bit { .. }, SelectorCodebook::Quantized8Bit { .. }) => {
            launch_q8_bilinear_lattice(runtime, kernels, weights, projected, candidate_ids, &anchor)
        }
        (
            SelectorCodebook::FullPrecision(predecessor_codebook),
            SelectorCodebook::FullPrecision(successor_codebook),
        ) => Ok(Some(dflash_bilinear_lattice_dense(
            runtime,
            kernels,
            BilinearLatticeDenseInputs {
                projected,
                predecessor_codebook,
                successor_codebook,
                candidate_ids,
                anchor_token_id: &anchor,
            },
        )?)),
        _ => Ok(None),
    }
}

fn launch_q8_bilinear_lattice(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    weights: &CandidateSelectorWeights,
    projected: &MlxArray,
    candidate_ids: &MlxArray,
    anchor_token_id: &MlxArray,
) -> Result<Option<BilinearLatticeOutputs>, MlxRuntimeError> {
    let (
        SelectorCodebook::Quantized8Bit {
            packed_weight: predecessor_packed_weight,
            scales: predecessor_scales,
            biases: predecessor_biases,
            rank,
        },
        SelectorCodebook::Quantized8Bit {
            packed_weight: successor_packed_weight,
            scales: successor_scales,
            biases: successor_biases,
            ..
        },
    ) = (&weights.predecessor_codebook, &weights.successor_codebook)
    else {
        return Ok(None);
    };
    Ok(Some(dflash_bilinear_lattice_q8(
        runtime,
        kernels,
        BilinearLatticeQ8Inputs {
            projected,
            predecessor: BilinearLatticeQ8Codebook {
                packed_weight: predecessor_packed_weight,
                scales: predecessor_scales,
                biases: predecessor_biases,
            },
            successor: BilinearLatticeQ8Codebook {
                packed_weight: successor_packed_weight,
                scales: successor_scales,
                biases: successor_biases,
            },
            candidate_ids,
            anchor_token_id,
            rank: *rank,
        },
    )?))
}

fn composed_bilinear_edges(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    projected: &MlxArray,
    candidate_ids: &MlxArray,
    anchor_token_id: u32,
) -> Result<BilinearLatticeOutputs, MlxRuntimeError> {
    let slot_count = candidate_ids.shape()[0];
    let projected_f32 = runtime.astype(projected, MlxDtype::Float32)?;
    let codebook_rows = CodebookRows::of(runtime, weights, candidate_ids)?;
    let anchor_edges = anchor_edge_scores(
        runtime,
        weights,
        &projected_f32,
        &codebook_rows,
        anchor_token_id,
    )?;
    let slot_edges = if slot_count > 1 {
        slot_edge_scores(runtime, &projected_f32, &codebook_rows, slot_count)?
    } else {
        let candidate_count = candidate_ids.shape()[1];
        runtime.zeros(&[0, candidate_count, candidate_count], MlxDtype::Float32)?
    };
    Ok(BilinearLatticeOutputs {
        anchor_edges,
        slot_edges,
    })
}

/// The codebook rows of every kept candidate, `[slots, candidates, rank]`
/// float32.
struct CodebookRows {
    predecessor: MlxArray,
    successor: MlxArray,
}

impl CodebookRows {
    fn of(
        runtime: &MlxRuntime,
        weights: &CandidateSelectorWeights,
        candidate_ids: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        let [slot_count, candidate_count] = [candidate_ids.shape()[0], candidate_ids.shape()[1]];
        let rank = weights.predecessor_codebook.rank();
        let flat_candidate_ids = runtime.reshape(candidate_ids, &[slot_count * candidate_count])?;
        let shape = [slot_count, candidate_count, rank];
        Ok(Self {
            predecessor: float32_rows(
                runtime,
                &weights.predecessor_codebook,
                &flat_candidate_ids,
                shape,
            )?,
            successor: float32_rows(
                runtime,
                &weights.successor_codebook,
                &flat_candidate_ids,
                shape,
            )?,
        })
    }
}

/// `[candidates]`: each first-slot candidate's edge after the anchor.
fn anchor_edge_scores(
    runtime: &MlxRuntime,
    weights: &CandidateSelectorWeights,
    projected: &MlxArray,
    codebook_rows: &CodebookRows,
    anchor_token_id: u32,
) -> Result<MlxArray, MlxRuntimeError> {
    let rank = projected.shape()[1];
    let candidate_count = codebook_rows.successor.shape()[1];
    let anchor = runtime.array_from_u32(&[anchor_token_id], &[1])?;
    let anchor_row = runtime.astype(
        &weights.predecessor_codebook.gather_rows(runtime, &anchor)?,
        MlxDtype::Float32,
    )?;
    let first_projected = runtime.slice(projected, &[0, 0], &[1, rank], &[1, 1])?;
    let weighted_anchor = runtime.multiply(&anchor_row, &first_projected)?;
    let first_successors = runtime.reshape(
        &runtime.slice(
            &codebook_rows.successor,
            &[0, 0, 0],
            &[1, candidate_count, rank],
            &[1, 1, 1],
        )?,
        &[candidate_count, rank],
    )?;
    let products = runtime.multiply(&first_successors, &weighted_anchor)?;
    Ok(runtime.sum_axis(&products, -1, false)?)
}

/// `[slots - 1, candidates, candidates]`: at `[s][i][j]`, the edge of slot
/// `s + 1`'s candidate `j` after slot `s`'s candidate `i`, which weighs the
/// rank with slot `s + 1`'s projected row.
fn slot_edge_scores(
    runtime: &MlxRuntime,
    projected: &MlxArray,
    codebook_rows: &CodebookRows,
    slot_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let rank = projected.shape()[1];
    let candidate_count = codebook_rows.successor.shape()[1];
    let parents = runtime.slice(
        &codebook_rows.predecessor,
        &[0, 0, 0],
        &[slot_count - 1, candidate_count, rank],
        &[1, 1, 1],
    )?;
    let child_projected = runtime.reshape(
        &runtime.slice(projected, &[1, 0], &[slot_count, rank], &[1, 1])?,
        &[slot_count - 1, 1, rank],
    )?;
    let weighted_parents = runtime.multiply(&parents, &child_projected)?;
    let children = runtime.slice(
        &codebook_rows.successor,
        &[1, 0, 0],
        &[slot_count, candidate_count, rank],
        &[1, 1, 1],
    )?;
    let children_transposed = runtime.transpose_axes(&children, &[0, 2, 1])?;
    Ok(runtime.matmul(&weighted_parents, &children_transposed)?)
}

/// Codebook rows of `token_ids` as float32, shaped `shape`.
fn float32_rows(
    runtime: &MlxRuntime,
    codebook: &SelectorCodebook,
    token_ids: &MlxArray,
    shape: [i32; 3],
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.astype(
        &runtime.reshape(&codebook.gather_rows(runtime, token_ids)?, &shape)?,
        MlxDtype::Float32,
    )?)
}
