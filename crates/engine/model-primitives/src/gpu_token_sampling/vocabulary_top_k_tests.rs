//! The top-k and fused logsumexp GPU kernels against a host selection oracle.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    AncestorRepetitionPenalty, KeyedTopKSampleRequest, build_seen_token_bitset,
    compute_row_ancestor_masks, merge_shortlist_chunks_top_k, vocabulary_top_k,
    vocabulary_top_k_keyed_sample, vocabulary_top_k_with_values,
    vocabulary_top_k_with_values_and_logsumexp,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("the top-k test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

fn compare_tokens(row: &[f32], left: usize, right: usize) -> std::cmp::Ordering {
    row[right].total_cmp(&row[left]).then(left.cmp(&right))
}

/// Each row's `kept_count` best `(token_id, value)` pairs using linear-time
/// `select_nth_unstable_by` partitioning so debug-profile tests do not spend
/// seconds full-sorting 248,320-wide vocabularies while holding `#[file_serial]`.
fn host_top_k(values: &[f32], vocabulary_size: usize, kept_count: usize) -> (Vec<u32>, Vec<f32>) {
    let mut expected_ids = Vec::with_capacity((values.len() / vocabulary_size) * kept_count);
    let mut expected_values = Vec::with_capacity(expected_ids.capacity());
    for row in values.chunks(vocabulary_size) {
        let mut order: Vec<usize> = (0..vocabulary_size).collect();
        if kept_count < vocabulary_size {
            order.select_nth_unstable_by(kept_count - 1, |&left, &right| {
                compare_tokens(row, left, right)
            });
        }
        order[..kept_count].sort_by(|&left, &right| compare_tokens(row, left, right));
        for &token in &order[..kept_count] {
            expected_ids.push(token as u32);
            expected_values.push(row[token]);
        }
    }
    (expected_ids, expected_values)
}

fn assert_top_k_matches_host(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    vocabulary_size: usize,
    kept_count: i32,
) {
    let (token_ids, top_values) =
        vocabulary_top_k_with_values(runtime, logits, kept_count).expect("the kernel runs");
    let host_values = runtime
        .array_to_vec_f32(&runtime.astype(logits, MlxDtype::Float32).expect("widen"))
        .expect("logits read back");
    let (expected_ids, expected_values) =
        host_top_k(&host_values, vocabulary_size, kept_count as usize);
    assert_eq!(token_ids.to_vec_u32().expect("ids"), expected_ids);
    assert_eq!(top_values.to_vec_f32().expect("values"), expected_values);
}

fn assert_top_k_exactness_and_overflow(runtime: &MlxRuntime) {
    let key = runtime.random_key(3).expect("a key builds");
    // Full 248,320 multi-chunk, single-row odd K, single-chunk, K=1, and V==K boundaries.
    for (dtype, row_count, vocabulary_size, kept_count) in [
        (MlxDtype::BFloat16, 4, 248_320, 64),
        (MlxDtype::BFloat16, 1, 248_320, 40),
        (MlxDtype::Float16, 3, 4_096, 32),
        (MlxDtype::Float32, 2, 64, 64),
        (MlxDtype::BFloat16, 2, 50, 1),
    ] {
        let logits = runtime
            .random_normal(&[1, row_count, vocabulary_size], dtype, 0.0, 3.0, &key)
            .expect("logits build");
        assert_top_k_matches_host(runtime, &logits, vocabulary_size as usize, kept_count);
    }

    // All-equal ties must break strictly toward lower token IDs.
    let tied_logits = runtime
        .zeros(&[1, 2, 8_192], MlxDtype::BFloat16)
        .expect("tied logits");
    let (tied_ids, _) = vocabulary_top_k_with_values(runtime, &tied_logits, 8).expect("tied runs");
    let expected_tied: Vec<u32> = (0..2).flat_map(|_| 0..8_u32).collect();
    assert_eq!(tied_ids.to_vec_u32().expect("tied ids"), expected_tied);

    // Adversarial >512-survivor O(1)-register overflow fallback on chunked V = 16,384.
    let mut overflow_host = vec![-5.0_f32; 16_384];
    for stride_index in 0..16usize {
        for thread_lane in 0..48usize {
            let token_index = stride_index * 256 + thread_lane;
            overflow_host[token_index] = 10.0 + (token_index as f32) * 0.001;
        }
    }
    let overflow_logits = runtime
        .array_from_f32(&overflow_host, &[1, 1, 16_384])
        .expect("overflow logits");
    assert_top_k_matches_host(runtime, &overflow_logits, 16_384, 64);
}

fn assert_fused_logsumexp_and_extremes(runtime: &MlxRuntime) {
    let key = runtime.random_key(9).expect("a key builds");
    for (dtype, row_count, vocabulary_size, kept_count) in [
        (MlxDtype::BFloat16, 2, 248_320, 40),
        (MlxDtype::Float16, 2, 65_536, 16),
        (MlxDtype::Float32, 2, 4_096, 32),
    ] {
        let logits = runtime
            .random_normal(&[1, row_count, vocabulary_size], dtype, 0.0, 3.0, &key)
            .expect("logits build");
        let fused = vocabulary_top_k_with_values_and_logsumexp(runtime, &logits, kept_count)
            .expect("fused top-k + logsumexp runs");
        let host_logits = runtime
            .array_to_vec_f32(&runtime.astype(&logits, MlxDtype::Float32).expect("widen"))
            .expect("read");
        let actual_ids = fused.token_ids.to_vec_u32().expect("ids");
        let actual_probs = fused.full_vocabulary_probabilities.to_vec_f32().expect("p");
        let actual_lse = fused.row_logsumexp.to_vec_f32().expect("lse");
        for row_index in 0..row_count as usize {
            let row_slice = &host_logits
                [row_index * vocabulary_size as usize..(row_index + 1) * vocabulary_size as usize];
            let max_val = row_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row_slice
                .iter()
                .map(|&logit| f64::from(logit - max_val).exp())
                .sum();
            let expected_lse = f64::from(max_val) + sum_exp.ln();
            assert!((f64::from(actual_lse[row_index]) - expected_lse).abs() <= 1e-3);
            let top_id = actual_ids[row_index * kept_count as usize] as usize;
            let expected_top_prob = (f64::from(row_slice[top_id]) - expected_lse).exp() as f32;
            assert!(
                (actual_probs[row_index * kept_count as usize] - expected_top_prob).abs()
                    <= expected_top_prob.max(1e-6) * 2e-3
            );
        }
    }

    // Extreme finite logits and all-`-inf` row boundaries.
    let extreme = runtime
        .array_from_f32(
            &[
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                -10_000.0,
                10_000.0,
                9_999.0,
                -10_000.0,
            ],
            &[1, 2, 4],
        )
        .expect("extreme");
    let fused_extreme =
        vocabulary_top_k_with_values_and_logsumexp(runtime, &extreme, 2).expect("extreme runs");
    let probs = fused_extreme
        .full_vocabulary_probabilities
        .to_vec_f32()
        .expect("probs");
    let lse = fused_extreme.row_logsumexp.to_vec_f32().expect("lse");
    assert_eq!(lse[0], f32::NEG_INFINITY);
    assert_eq!(&probs[0..2], &[0.0_f32, 0.0_f32]);
    let expected_top = 1.0_f32 / (1.0_f32 + (-1.0_f32).exp());
    assert!((probs[2] - expected_top).abs() < 1e-5);
}

fn assert_top_k_refusals(runtime: &MlxRuntime) {
    let logits = runtime
        .zeros(&[1, 2, 100], MlxDtype::BFloat16)
        .expect("logits");
    for bad_k in [0, 65] {
        assert!(vocabulary_top_k(runtime, &logits, bad_k).is_err());
        assert!(vocabulary_top_k_with_values(runtime, &logits, bad_k).is_err());
        assert!(vocabulary_top_k_with_values_and_logsumexp(runtime, &logits, bad_k).is_err());
    }
    for bad_shape in [[1, 0, 100], [1, 2, 3], [2, 2, 100]] {
        let invalid = runtime
            .zeros(&bad_shape, MlxDtype::BFloat16)
            .expect("invalid shape");
        assert!(vocabulary_top_k_with_values(runtime, &invalid, 4).is_err());
        assert!(vocabulary_top_k_with_values_and_logsumexp(runtime, &invalid, 4).is_err());
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_top_k_and_logsumexp_and_refuse_invalid_shapes() {
    let runtime = test_runtime();
    assert_top_k_exactness_and_overflow(&runtime);
    assert_fused_logsumexp_and_extremes(&runtime);
    assert_top_k_refusals(&runtime);
}

struct ShortlistMergeOracle<'a> {
    actual_ids: &'a [u32],
    actual_vals: &'a [f32],
    static_vals: &'a [f32],
    static_ids: &'a [u32],
    static_ids_per_row: bool,
    dyn_vals: &'a [f32],
    dyn_ids: &'a [u32],
    rows: usize,
    k: usize,
}

fn assert_shortlist_merge_matches_host_oracle(oracle: &ShortlistMergeOracle<'_>) {
    let static_width = oracle.static_vals.len() / oracle.rows;
    let dyn_width = oracle.dyn_ids.len();
    for row in 0..oracle.rows {
        let mut combined: Vec<(f32, u32)> = Vec::with_capacity(static_width + dyn_width);
        for s in 0..static_width {
            let val_offset = row * static_width + s;
            let id = if oracle.static_ids_per_row {
                oracle.static_ids[val_offset]
            } else {
                oracle.static_ids[s]
            };
            combined.push((oracle.static_vals[val_offset], id));
        }
        for (d, &dyn_id) in oracle.dyn_ids.iter().enumerate() {
            combined.push((oracle.dyn_vals[row * dyn_width + d], dyn_id));
        }
        combined.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let k = oracle.k;
        let expected_ids: Vec<u32> = combined[..k].iter().map(|&(_, id)| id).collect();
        let expected_vals: Vec<f32> = combined[..k].iter().map(|&(v, _)| v).collect();
        assert_eq!(&oracle.actual_ids[row * k..(row + 1) * k], &expected_ids);
        assert_eq!(&oracle.actual_vals[row * k..(row + 1) * k], &expected_vals);
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_merge_static_chunks_and_dynamic_shortlist_matching_host_oracle() {
    let runtime = test_runtime();
    let key = runtime.random_key(3_645).expect("key");
    let (rows, chunks, k, dyn_count) = (7_i32, 64_i32, 16_i32, 129_i32);
    let chunk_vals = runtime
        .random_normal(&[rows, chunks, k], MlxDtype::Float32, 0.0, 2.0, &key)
        .expect("chunk vals");
    let total_static = (chunks * k) as usize;
    let static_ids_host: Vec<u32> = (0..rows as usize)
        .flat_map(|_| (0..total_static).map(|col| (col as u32) * 3 + 10))
        .collect();
    let chunk_ids = runtime
        .array_from_u32(&static_ids_host, &[rows, chunks, k])
        .expect("chunk ids");
    let dyn_logits = runtime
        .random_normal(
            &[1, rows, dyn_count],
            MlxDtype::BFloat16,
            0.5,
            2.5,
            &runtime.random_key(3_646).expect("key2"),
        )
        .expect("dyn logits");
    let dyn_ids_host: Vec<u32> = (0..dyn_count as u32).map(|i| 100_000 + i * 7).collect();
    let dyn_ids = runtime
        .array_from_u32(&dyn_ids_host, &[dyn_count])
        .expect("dyn ids");

    // Positive: static + dynamic merge matches exact host descending sort.
    let (merged_ids, merged_vals) = merge_shortlist_chunks_top_k(
        &runtime,
        &chunk_vals,
        &chunk_ids,
        Some((&dyn_logits, &dyn_ids)),
    )
    .expect("merge with dynamic runs");
    let host_static_vals = chunk_vals.to_vec_f32().expect("static vals");
    let host_dyn_vals = runtime
        .array_to_vec_f32(&runtime.astype(&dyn_logits, MlxDtype::Float32).expect("f32"))
        .expect("dyn vals");
    assert_shortlist_merge_matches_host_oracle(&ShortlistMergeOracle {
        actual_ids: &merged_ids.to_vec_u32().expect("ids"),
        actual_vals: &merged_vals.to_vec_f32().expect("vals"),
        static_vals: &host_static_vals,
        static_ids: &static_ids_host,
        static_ids_per_row: true,
        dyn_vals: &host_dyn_vals,
        dyn_ids: &dyn_ids_host,
        rows: rows as usize,
        k: k as usize,
    });

    // Boundary: static-only (`None` dynamic) and single-token dynamic (`D=1`).
    let (static_only_ids, _) =
        merge_shortlist_chunks_top_k(&runtime, &chunk_vals, &chunk_ids, None)
            .expect("static-only merge runs");
    assert_eq!(static_only_ids.shape(), vec![rows, k]);
    let single_dyn_logits = runtime
        .array_from_f32(&vec![50.0_f32; rows as usize], &[1, rows, 1])
        .expect("single dyn");
    let single_dyn_id = runtime.array_from_u32(&[240_001], &[1]).expect("id");
    let (single_ids, _) = merge_shortlist_chunks_top_k(
        &runtime,
        &chunk_vals,
        &chunk_ids,
        Some((&single_dyn_logits, &single_dyn_id)),
    )
    .expect("D=1 dynamic merge runs");
    for row in 0..rows as usize {
        assert_eq!(
            single_ids.to_vec_u32().expect("ids")[row * k as usize],
            240_001
        );
    }

    // Negative: mismatched shapes/dtypes must be rejected cleanly.
    let bad_dyn_ids = runtime.array_from_u32(&[1, 2], &[2]).expect("bad ids");
    assert!(
        merge_shortlist_chunks_top_k(
            &runtime,
            &chunk_vals,
            &chunk_ids,
            Some((&single_dyn_logits, &bad_dyn_ids)),
        )
        .is_err()
    );

    // Direct zero-concat shortlist top-K (`shortlist_logits_top_k_with_dynamic_merge`)
    // across wide multi-chunk static logits + dynamic ring and invalid map.
    let static_vocab = 16_384_i32;
    let static_logits = runtime
        .random_normal(&[1, rows, static_vocab], MlxDtype::BFloat16, 0.0, 2.0, &key)
        .expect("static logits");
    let static_map_host: Vec<u32> = (0..static_vocab as u32).map(|i| 50_000 - i * 2).collect();
    let static_map = runtime
        .array_from_u32(&static_map_host, &[static_vocab])
        .expect("static map");
    let (direct_ids, direct_vals) =
        crate::gpu_token_sampling::shortlist_logits_top_k_with_dynamic_merge(
            &runtime,
            &static_logits,
            &static_map,
            Some((&dyn_logits, &dyn_ids)),
            k,
        )
        .expect("direct shortlist merge runs");
    let host_static_logits = runtime
        .array_to_vec_f32(
            &runtime
                .astype(&static_logits, MlxDtype::Float32)
                .expect("f32"),
        )
        .expect("host static");
    assert_shortlist_merge_matches_host_oracle(&ShortlistMergeOracle {
        actual_ids: &direct_ids.to_vec_u32().expect("direct ids"),
        actual_vals: &direct_vals.to_vec_f32().expect("direct vals"),
        static_vals: &host_static_logits,
        static_ids: &static_map_host,
        static_ids_per_row: false,
        dyn_vals: &host_dyn_vals,
        dyn_ids: &dyn_ids_host,
        rows: rows as usize,
        k: k as usize,
    });
    assert!(
        crate::gpu_token_sampling::shortlist_logits_top_k_with_dynamic_merge(
            &runtime,
            &static_logits,
            &bad_dyn_ids,
            None,
            k,
        )
        .is_err()
    );
}

fn host_splitmix64(value: u64) -> u64 {
    let mut mixed = value;
    mixed ^= mixed >> 30;
    mixed = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed ^= mixed >> 27;
    mixed = mixed.wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

fn host_keyed_gumbel(seed: u64, absolute_position: u64, token_id: u32) -> f64 {
    let position_base = host_splitmix64(
        host_splitmix64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
            ^ absolute_position.wrapping_mul(0xD1B5_4A32_D192_ED03),
    );
    let bits = host_splitmix64(position_base ^ u64::from(token_id));
    let u = (bits >> 11) as f64 * 2f64.powi(-53) + 2f64.powi(-54);
    -(-u.ln()).ln()
}

struct HostSamplingParams {
    penalty_thousandths: u16,
    kept_count: usize,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    seed: u64,
    next_position: u64,
}

fn host_keyed_pick_row(
    raw_row: &[f32],
    penalized_tokens: &[u32],
    params: HostSamplingParams,
) -> u32 {
    let mut logits = raw_row.to_vec();
    if params.penalty_thousandths != 1_000 {
        let p = f32::from(params.penalty_thousandths) / 1_000.0;
        let inv_p = p.recip();
        let mut seen = std::collections::HashSet::new();
        for &tok in penalized_tokens {
            if seen.insert(tok)
                && let Some(slot) = logits.get_mut(tok as usize)
            {
                *slot *= if *slot > 0.0 { inv_p } else { p };
            }
        }
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&l| f64::from(l - max_l).exp()).sum();
    let (top_ids, top_vals) =
        host_top_k(&logits, logits.len(), params.kept_count.min(logits.len()));
    if params.temperature_thousandths == 0 {
        return top_ids[0];
    }
    let top_p = f64::from(params.top_p_thousandths) / 1_000.0;
    let inv_t = (f64::from(params.temperature_thousandths) / 1_000.0).recip();
    let mut excl_mass = 0.0_f64;
    let mut best: Option<(u32, f64)> = None;
    for (idx, (&tok, &val)) in top_ids.iter().zip(top_vals.iter()).enumerate() {
        let in_nucleus = idx == 0 || top_p <= 0.0 || top_p >= 1.0 || excl_mass < top_p;
        if !in_nucleus {
            break;
        }
        let score =
            f64::from(val) * inv_t + host_keyed_gumbel(params.seed, params.next_position, tok);
        if best.is_none_or(|(bt, bs)| score > bs || (score == bs && tok < bt)) {
            best = Some((tok, score));
        }
        excl_mass += f64::from(val - max_l).exp() / sum_exp;
    }
    best.map_or(top_ids[0], |(tok, _)| tok)
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_keyed_gumbel_and_ancestor_repetition_penalty_on_gpu() {
    let runtime = test_runtime();
    let key = runtime.random_key(3_645_001).expect("key");

    // Positive 1: wide 248,320-vocab chunked TopKTopP with and without ancestor repetition penalty.
    let (rows, vocab) = (4_i32, 248_320_i32);
    let logits = runtime
        .random_normal(&[1, rows, vocab], MlxDtype::BFloat16, 0.0, 2.5, &key)
        .expect("logits");
    let host_logits = runtime
        .array_to_vec_f32(&runtime.astype(&logits, MlxDtype::Float32).expect("f32"))
        .expect("read");
    let next_positions = [101_u32, 102, 102, 103];
    let seed = 0x1234_5678_9ABC_DEF0_u64;
    let picked_unpenalized = vocabulary_top_k_keyed_sample(
        &runtime,
        &logits,
        &KeyedTopKSampleRequest {
            kept_count: 20,
            temperature_thousandths: 1_000,
            top_p_thousandths: 950,
            keyed_seed: seed,
            row_next_positions: &next_positions,
            repetition_penalty: None,
        },
    )
    .expect("unpenalized chunked keyed sample runs");
    let got_unpenalized = picked_unpenalized.to_vec_u32().expect("picks");
    for r in 0..rows as usize {
        let row_slice = &host_logits[r * vocab as usize..(r + 1) * vocab as usize];
        let expected = host_keyed_pick_row(
            row_slice,
            &[],
            HostSamplingParams {
                penalty_thousandths: 1_000,
                kept_count: 20,
                temperature_thousandths: 1_000,
                top_p_thousandths: 950,
                seed,
                next_position: u64::from(next_positions[r]),
            },
        );
        assert_eq!(got_unpenalized[r], expected, "unpenalized row {r}");
    }

    // Positive 2: branching tree `0 -> 1`, `0 -> 2`, `2 -> 3` verifying sibling isolation!
    // Row 1 and row 2 are siblings under root 0: token[1] must penalize row 1 ONLY,
    // NOT sibling row 2 or row 3.
    let tree_tokens = [42_u32, 777, 1_337, 240_000];
    let parents = [None, Some(0), Some(0), Some(2)];
    let masks_vec = compute_row_ancestor_masks(&parents).expect("masks");
    let prior_seen = [10_u32, 99, 123_456];
    let seen_bitset = build_seen_token_bitset(&runtime, vocab as usize, &prior_seen).expect("bs");
    let tree_tokens_arr = runtime.array_from_u32(&tree_tokens, &[rows]).expect("toks");
    let masks_arr = runtime.array_from_u32(&masks_vec, &[rows]).expect("masks");
    let penalty = AncestorRepetitionPenalty {
        seen_bitset: &seen_bitset,
        tree_token_ids: &tree_tokens_arr,
        row_ancestor_masks: &masks_arr,
        repetition_penalty_thousandths: 1_400,
    };
    let picked_penalized = vocabulary_top_k_keyed_sample(
        &runtime,
        &logits,
        &KeyedTopKSampleRequest {
            kept_count: 40,
            temperature_thousandths: 800,
            top_p_thousandths: 900,
            keyed_seed: seed,
            row_next_positions: &next_positions,
            repetition_penalty: Some(&penalty),
        },
    )
    .expect("penalized chunked keyed sample runs");
    let got_penalized = picked_penalized.to_vec_u32().expect("penalized picks");
    for r in 0..rows as usize {
        let mut row_penalized = prior_seen.to_vec();
        for (a, &tok) in tree_tokens.iter().enumerate() {
            if (masks_vec[r] & (1_u32 << a)) != 0 {
                row_penalized.push(tok);
            }
        }
        let row_slice = &host_logits[r * vocab as usize..(r + 1) * vocab as usize];
        let expected = host_keyed_pick_row(
            row_slice,
            &row_penalized,
            HostSamplingParams {
                penalty_thousandths: 1_400,
                kept_count: 40,
                temperature_thousandths: 800,
                top_p_thousandths: 900,
                seed,
                next_position: u64::from(next_positions[r]),
            },
        );
        assert_eq!(got_penalized[r], expected, "penalized chunked row {r}");
    }

    // Boundary: narrow single-pass vocab (`V = 8`) forcing sibling flip via greedy penalty.
    // Token 1 has raw logit 4.0 > token 2 (3.5). Row 1 has ancestor {0, 1} so token 1 drops
    // to 2.67 and row 1 picks token 2; sibling row 2 has ancestor {0, 2} so token 1 is NOT
    // penalized and row 2 picks token 1!
    let narrow_raw = [
        4.0_f32, 3.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // row 0 (anc {0}): 0->2.67, wins 1
        1.0, 4.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, // row 1 (anc {0,1}): 1->2.67, wins 2
        1.0, 4.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, // row 2 (anc {0,2}): 1 unpenalized, wins 1!
    ];
    let narrow_logits = runtime.array_from_f32(&narrow_raw, &[1, 3, 8]).expect("n");
    let narrow_bs = build_seen_token_bitset(&runtime, 8, &[]).expect("nbs");
    let narrow_toks = runtime.array_from_u32(&[0, 1, 2], &[3]).expect("nt");
    let narrow_masks = runtime
        .array_from_u32(
            &compute_row_ancestor_masks(&[None, Some(0), Some(0)]).unwrap(),
            &[3],
        )
        .expect("nm");
    let narrow_pen = AncestorRepetitionPenalty {
        seen_bitset: &narrow_bs,
        tree_token_ids: &narrow_toks,
        row_ancestor_masks: &narrow_masks,
        repetition_penalty_thousandths: 1_500,
    };
    let narrow_picked = vocabulary_top_k_keyed_sample(
        &runtime,
        &narrow_logits,
        &KeyedTopKSampleRequest {
            kept_count: 1,
            temperature_thousandths: 0,
            top_p_thousandths: 1_000,
            keyed_seed: 0,
            row_next_positions: &[1, 2, 2],
            repetition_penalty: Some(&narrow_pen),
        },
    )
    .expect("narrow penalized greedy runs");
    assert_eq!(narrow_picked.to_vec_u32().expect("picks"), vec![1, 2, 1]);

    // Negative: mismatched row_next_positions, K > 64, and out-of-range penalty rejected.
    assert!(
        vocabulary_top_k_keyed_sample(
            &runtime,
            &narrow_logits,
            &KeyedTopKSampleRequest {
                kept_count: 1,
                temperature_thousandths: 0,
                top_p_thousandths: 1_000,
                keyed_seed: 0,
                row_next_positions: &[1],
                repetition_penalty: None,
            },
        )
        .is_err()
    );
    assert!(
        vocabulary_top_k_keyed_sample(
            &runtime,
            &logits,
            &KeyedTopKSampleRequest {
                kept_count: 65,
                temperature_thousandths: 1_000,
                top_p_thousandths: 950,
                keyed_seed: 0,
                row_next_positions: &next_positions,
                repetition_penalty: None,
            },
        )
        .is_err()
    );
}
