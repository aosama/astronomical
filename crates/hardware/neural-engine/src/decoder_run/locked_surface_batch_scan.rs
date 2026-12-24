//! Parallel multi-column row-major locked-IOSurface scanning for pure-ANE
//! DFlash2 speculative decoding (`draft_<W-1>` top-k candidate extraction and
//! `verify_<W>` filtered target distributions).

use super::locked_surface_sampling::{
    CandidateLogit, FilteredTargetDistribution, SamplingParameters, TAIL_CUTOFF_SCALE,
    build_filtered_distribution,
};
use super::run_error::DecoderRunError;
use super::token_sampling::TokenSamplingError;
use crate::core_ml::{CoreMlGraphProgram, LockedOutputSurface};
use crate::documents::vocabulary_head::logits_slice_name;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

const FP16_EXPONENT_MASK: u16 = 0x7C00;
const FP16_SIGN_MASK: u16 = 0x8000;
const FP16_MAGNITUDE_MASK: u16 = 0x7FFF;
/// Parallel worker cap for 16-slice 248K output-head scans.
const MAX_SURFACE_SCAN_WORKERS: usize = 4;

#[derive(Clone, Copy, Debug)]
struct OrderedFp16Candidate {
    token_id: u32,
    ordered_bits: i16,
    fp16_bits: u16,
}

/// Maps any finite IEEE-754 binary16 value monotonically into `i16` (with
/// `-0.0` and `+0.0` both mapping to `0`), avoiding per-token software
/// `f16 -> f32` conversion across the 248K vocabulary scan.
#[inline(always)]
pub(super) fn fp16_to_ordered_i16(bits: u16) -> i16 {
    let magnitude = (bits & FP16_MAGNITUDE_MASK) as i16;
    if (bits & FP16_SIGN_MASK) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

#[inline(always)]
pub(super) fn is_fp16_non_finite(bits: u16) -> bool {
    (bits & FP16_EXPONENT_MASK) == FP16_EXPONENT_MASK
}

fn lock_all_logit_surfaces<'program>(
    output_head: &'program CoreMlGraphProgram,
    slice_count: usize,
) -> Result<(Vec<LockedOutputSurface<'program>>, Vec<usize>), DecoderRunError> {
    let mut locked_surfaces = Vec::with_capacity(slice_count);
    let mut token_offsets = Vec::with_capacity(slice_count);
    let mut offset = 0_usize;
    for slice_index in 0..slice_count {
        let output_name = logits_slice_name(slice_index);
        let surface = output_head.lock_output_surface(&output_name)?;
        token_offsets.push(offset);
        offset += surface.channel_count();
        locked_surfaces.push(surface);
    }
    Ok((locked_surfaces, token_offsets))
}

fn scan_surface_chunks_parallel<T, E, F>(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    scan_chunk: F,
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(&[LockedOutputSurface<'_>], &[usize]) -> Result<T, E> + Sync,
{
    let worker_count = surfaces.len().clamp(1, MAX_SURFACE_SCAN_WORKERS);
    if worker_count == 1 {
        return Ok(vec![scan_chunk(surfaces, token_offsets)?]);
    }
    let slices_per_worker = surfaces.len().div_ceil(worker_count);
    let scan_ref = &scan_chunk;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for chunk_start in (0..surfaces.len()).step_by(slices_per_worker) {
            let chunk_end = (chunk_start + slices_per_worker).min(surfaces.len());
            let surf_chunk = &surfaces[chunk_start..chunk_end];
            let off_chunk = &token_offsets[chunk_start..chunk_end];
            handles.push(scope.spawn(move || scan_ref(surf_chunk, off_chunk)));
        }
        let mut partials = Vec::with_capacity(handles.len());
        for handle in handles {
            partials.push(handle.join().expect("surface scanner thread panicked")?);
        }
        Ok(partials)
    })
}

/// Extracts the top-`top_k` candidate `(token_ids, unary_scores)` per column
/// across `0..column_count` directly from locked `output_head` surfaces.
///
/// Scans each 64-byte IOSurface row once across all columns in parallel across
/// slice groups using integer-ordered fp16 comparison, converting only the
/// surviving `column_count * top_k` winners to `f32`.
pub fn top_k_candidates_from_output_head(
    output_head: &CoreMlGraphProgram,
    slice_count: usize,
    column_count: usize,
    top_k: usize,
) -> Result<(Vec<u32>, Vec<f32>), DecoderRunError> {
    if slice_count == 0 || column_count == 0 || top_k == 0 {
        return Err(TokenSamplingError::NoLogits.into());
    }
    let (locked_surfaces, token_offsets) = lock_all_logit_surfaces(output_head, slice_count)?;
    let per_worker =
        scan_surface_chunks_parallel(&locked_surfaces, &token_offsets, |surf_chunk, off_chunk| {
            scan_top_k_slice_range(surf_chunk, off_chunk, column_count, top_k)
        })?;
    let mut merged: Vec<Vec<OrderedFp16Candidate>> = (0..column_count)
        .map(|_| Vec::with_capacity(top_k + 1))
        .collect();
    for worker_cols in per_worker {
        for (col_idx, col_candidates) in worker_cols.into_iter().enumerate() {
            for candidate in col_candidates {
                insert_ordered_top_k(&mut merged[col_idx], candidate, top_k);
            }
        }
    }
    let mut candidate_ids = Vec::with_capacity(column_count * top_k);
    let mut unary_scores = Vec::with_capacity(column_count * top_k);
    for col_candidates in &merged {
        for candidate in col_candidates {
            candidate_ids.push(candidate.token_id);
            unary_scores.push(f16_bits_to_f32(candidate.fp16_bits));
        }
    }
    Ok((candidate_ids, unary_scores))
}

fn scan_top_k_slice_range(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    column_count: usize,
    top_k: usize,
) -> Result<Vec<Vec<OrderedFp16Candidate>>, TokenSamplingError> {
    let mut per_col: Vec<Vec<OrderedFp16Candidate>> = (0..column_count)
        .map(|_| Vec::with_capacity(top_k + 1))
        .collect();
    let mut col_floors = vec![i16::MIN; column_count];
    for (surface, &token_offset) in surfaces.iter().zip(token_offsets) {
        let slice_length = surface.channel_count();
        for local_index in 0..slice_length {
            let row = surface.fp16_row(local_index);
            let token_id = (token_offset + local_index) as u32;
            for col_index in 0..column_count {
                let bits = row[col_index];
                if is_fp16_non_finite(bits) {
                    return Err(TokenSamplingError::LogitNotFinite {
                        token_index: token_offset + local_index,
                    });
                }
                let ordered = fp16_to_ordered_i16(bits);
                let col_buf = &mut per_col[col_index];
                if col_buf.len() < top_k || ordered > col_floors[col_index] {
                    insert_ordered_top_k(
                        col_buf,
                        OrderedFp16Candidate {
                            token_id,
                            ordered_bits: ordered,
                            fp16_bits: bits,
                        },
                        top_k,
                    );
                    if col_buf.len() == top_k {
                        col_floors[col_index] = col_buf[top_k - 1].ordered_bits;
                    }
                }
            }
        }
    }
    Ok(per_col)
}

fn insert_ordered_top_k(
    top_buf: &mut Vec<OrderedFp16Candidate>,
    item: OrderedFp16Candidate,
    top_k: usize,
) {
    let pos = top_buf
        .iter()
        .position(|existing| {
            item.ordered_bits > existing.ordered_bits
                || (item.ordered_bits == existing.ordered_bits && item.token_id < existing.token_id)
        })
        .unwrap_or(top_buf.len());
    if pos < top_k {
        top_buf.insert(pos, item);
        if top_buf.len() > top_k {
            top_buf.pop();
        }
    }
}

/// Computes argmax and (when `temperature > 0`) normalized post-top-k/top-p
/// target distributions for every column `0..column_count` of a locked
/// `verify_<W>` output head using parallel single-pass row-major scanning.
pub fn filtered_distributions_from_output_head(
    output_head: &CoreMlGraphProgram,
    slice_count: usize,
    column_count: usize,
    parameters: SamplingParameters,
) -> Result<Vec<FilteredTargetDistribution>, DecoderRunError> {
    parameters.validate()?;
    if slice_count == 0 || column_count == 0 {
        return Err(TokenSamplingError::NoLogits.into());
    }
    let (locked_surfaces, token_offsets) = lock_all_logit_surfaces(output_head, slice_count)?;
    let peaks = find_peaks_all_columns_parallel(&locked_surfaces, &token_offsets, column_count)?;
    if parameters.temperature == 0.0 {
        return Ok(peaks
            .into_iter()
            .map(|(best_token_id, _)| FilteredTargetDistribution {
                argmax_token_id: best_token_id,
                token_ids: vec![best_token_id],
                probabilities: vec![1.0],
            })
            .collect());
    }
    let f32_thresholds: Vec<f32> = peaks
        .iter()
        .map(|&(_, peak_logit)| peak_logit - TAIL_CUTOFF_SCALE * parameters.temperature)
        .collect();
    let ordered_thresholds: Vec<i16> = f32_thresholds
        .iter()
        .map(|&threshold| conservative_fp16_lower_bound(threshold))
        .collect();
    let per_col_candidates = collect_candidates_all_columns_parallel(
        &locked_surfaces,
        &token_offsets,
        &ordered_thresholds,
        &f32_thresholds,
    );
    let mut distributions = Vec::with_capacity(column_count);
    for ((best_token_id, peak_logit), candidates) in peaks.into_iter().zip(per_col_candidates) {
        distributions.push(build_filtered_distribution(
            candidates,
            peak_logit,
            best_token_id,
            parameters,
        ));
    }
    Ok(distributions)
}

pub(super) fn conservative_fp16_lower_bound(threshold: f32) -> i16 {
    if threshold <= -65_504.0 {
        return i16::MIN;
    }
    if threshold >= 65_504.0 {
        return fp16_to_ordered_i16(f32_to_f16_bits(65_504.0));
    }
    // Step down 1 fp16 ULP so rounding never drops a boundary candidate; exact
    // f32 threshold filtering runs only on the tiny surviving set.
    fp16_to_ordered_i16(f32_to_f16_bits(threshold)).saturating_sub(1)
}

fn find_peaks_all_columns_parallel(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    column_count: usize,
) -> Result<Vec<(u32, f32)>, TokenSamplingError> {
    let partials =
        scan_surface_chunks_parallel(surfaces, token_offsets, |surf_chunk, off_chunk| {
            find_peaks_slice_range(surf_chunk, off_chunk, column_count)
        })?;
    let mut merged = vec![(u32::MAX, i16::MIN, 0_u16); column_count];
    for worker_peaks in partials {
        for (col, (tok, ord, bits)) in worker_peaks.into_iter().enumerate() {
            if tok != u32::MAX
                && (merged[col].0 == u32::MAX
                    || ord > merged[col].1
                    || (ord == merged[col].1 && tok < merged[col].0))
            {
                merged[col] = (tok, ord, bits);
            }
        }
    }
    if merged[0].0 == u32::MAX {
        return Err(TokenSamplingError::NoLogits);
    }
    Ok(merged
        .into_iter()
        .map(|(tok, _, bits)| (tok, f16_bits_to_f32(bits)))
        .collect())
}

fn find_peaks_slice_range(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    column_count: usize,
) -> Result<Vec<(u32, i16, u16)>, TokenSamplingError> {
    let mut peaks = vec![(u32::MAX, i16::MIN, 0_u16); column_count];
    for (surface, &token_offset) in surfaces.iter().zip(token_offsets) {
        let slice_length = surface.channel_count();
        for local_index in 0..slice_length {
            let row = surface.fp16_row(local_index);
            let token_id = (token_offset + local_index) as u32;
            for col_index in 0..column_count {
                let bits = row[col_index];
                if is_fp16_non_finite(bits) {
                    return Err(TokenSamplingError::LogitNotFinite {
                        token_index: token_offset + local_index,
                    });
                }
                let ordered = fp16_to_ordered_i16(bits);
                if peaks[col_index].0 == u32::MAX || ordered > peaks[col_index].1 {
                    peaks[col_index] = (token_id, ordered, bits);
                }
            }
        }
    }
    Ok(peaks)
}

fn collect_candidates_all_columns_parallel(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    ordered_thresholds: &[i16],
    f32_thresholds: &[f32],
) -> Vec<Vec<CandidateLogit>> {
    let column_count = ordered_thresholds.len();
    let partials = scan_surface_chunks_parallel::<_, std::convert::Infallible, _>(
        surfaces,
        token_offsets,
        |surf_chunk, off_chunk| {
            Ok(collect_candidates_slice_range(
                surf_chunk,
                off_chunk,
                ordered_thresholds,
                f32_thresholds,
            ))
        },
    )
    .expect("infallible candidate collection");
    let mut merged: Vec<Vec<CandidateLogit>> =
        (0..column_count).map(|_| Vec::with_capacity(64)).collect();
    for worker_cols in partials {
        for (col_idx, col_cands) in worker_cols.into_iter().enumerate() {
            merged[col_idx].extend(col_cands);
        }
    }
    merged
}

fn collect_candidates_slice_range(
    surfaces: &[LockedOutputSurface<'_>],
    token_offsets: &[usize],
    ordered_thresholds: &[i16],
    f32_thresholds: &[f32],
) -> Vec<Vec<CandidateLogit>> {
    let column_count = ordered_thresholds.len();
    let mut per_col: Vec<Vec<CandidateLogit>> =
        (0..column_count).map(|_| Vec::with_capacity(32)).collect();
    for (surface, &token_offset) in surfaces.iter().zip(token_offsets) {
        let slice_length = surface.channel_count();
        for local_index in 0..slice_length {
            let row = surface.fp16_row(local_index);
            let token_id = (token_offset + local_index) as u32;
            for col_index in 0..column_count {
                let bits = row[col_index];
                if fp16_to_ordered_i16(bits) >= ordered_thresholds[col_index] {
                    let logit = f16_bits_to_f32(bits);
                    if logit >= f32_thresholds[col_index] {
                        per_col[col_index].push(CandidateLogit { token_id, logit });
                    }
                }
            }
        }
    }
    per_col
}
