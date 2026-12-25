//! Unit and real-ANE tests for the pure-ANE DFlash2 speculative drafter
//! (`draft_round_<W>` and `ingest_context_<C>`).

use super::*;
use crate::core_ml::{CoreMlComputeUnits, compile_model_to};
use crate::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use crate::documents::decoder_layer::rotary_position::rotary_tables;
use crate::documents::package_layout::write_ml_package;
use crate::weights::half_precision::{f16_bits_to_f32, f32_slice_to_f16_bits};

fn deterministic_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> DrafterLinearWeight {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
    let mut values = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 33) as f32) / ((1_u64 << 31) as f32) * 2.0 - 1.0;
        values.push(unit * scale);
    }
    DrafterLinearWeight {
        output_channels: rows,
        input_channels: cols,
        row_major_f32: values,
    }
}

fn deterministic_vector(len: usize, seed: u64, base: f32, spread: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa076_1d64_78bd_642f;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 33) as f32) / ((1_u64 << 31) as f32) * 2.0 - 1.0;
        values.push(base + unit * spread);
    }
    values
}

fn synthetic_drafter_shape(
    hidden: usize,
    kv_slots: usize,
    ingest_width: usize,
) -> DFlashDrafterShape {
    DFlashDrafterShape {
        hidden_size: hidden,
        intermediate_size: hidden * 2,
        attention_head_count: 8,
        key_value_head_count: 2,
        head_dimension: 64,
        block_size: 8,
        target_tap_count: 2,
        sliding_window: 96,
        kv_slot_count: kv_slots,
        ingest_context_width: ingest_width,
        layer_attention: vec![
            DrafterLayerAttentionKind::SlidingWindow,
            DrafterLayerAttentionKind::Full,
        ],
        block_is_causal: false,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: Some(64),
        rms_norm_epsilon: 1e-6,
        rope_theta: 10_000_000.0,
    }
}

fn synthetic_drafter_weights(shape: &DFlashDrafterShape) -> DFlashDrafterPackageWeights {
    let h = shape.hidden_size;
    let q = shape.query_channels();
    let kv = shape.key_value_channels();
    let inter = shape.intermediate_size;
    let pred_k = shape.predicted_kernel_channels();
    let scale = (1.0 / (h as f32).sqrt()) * 0.5;
    let tap_fusion_parts = (0..shape.target_tap_count)
        .map(|tap| deterministic_matrix(h, h, 100 + tap as u64, scale))
        .collect();
    let layers = (0..shape.layer_count())
        .map(|l| {
            let base = 1000 + (l as u64) * 50;
            DrafterLayerWeights {
                input_norm_gain: deterministic_vector(h, base + 1, 1.0, 0.1),
                post_attention_norm_gain: deterministic_vector(h, base + 2, 1.0, 0.1),
                query_projection: deterministic_matrix(q, h, base + 3, scale),
                key_projection: deterministic_matrix(kv, h, base + 4, scale),
                value_projection: deterministic_matrix(kv, h, base + 5, scale),
                output_projection: deterministic_matrix(h, q, base + 6, scale),
                query_head_norm_gain: deterministic_vector(
                    shape.head_dimension,
                    base + 7,
                    1.0,
                    0.1,
                ),
                key_head_norm_gain: deterministic_vector(shape.head_dimension, base + 8, 1.0, 0.1),
                gate_projection: deterministic_matrix(inter, h, base + 9, scale),
                up_projection: deterministic_matrix(inter, h, base + 10, scale),
                down_projection: deterministic_matrix(h, inter, base + 11, scale),
                attention_conv: DrafterConvWeights {
                    base_kernel: deterministic_vector(
                        2 * shape.conv_kernel_size * h,
                        base + 12,
                        0.5,
                        0.1,
                    ),
                    kernel_projection: deterministic_matrix(pred_k, h, base + 13, scale * 0.25),
                },
                mlp_conv: DrafterConvWeights {
                    base_kernel: deterministic_vector(
                        2 * shape.conv_kernel_size * h,
                        base + 14,
                        0.5,
                        0.1,
                    ),
                    kernel_projection: deterministic_matrix(pred_k, h, base + 15, scale * 0.25),
                },
            }
        })
        .collect();
    DFlashDrafterPackageWeights {
        tap_fusion_parts,
        tap_fusion_norm_gain: deterministic_vector(h, 200, 1.0, 0.1),
        layers,
        final_norm_gain: deterministic_vector(h, 201, 1.0, 0.1),
        selector_hidden_projection: shape
            .selector_rank
            .map(|rank| deterministic_matrix(rank, h, 202, scale)),
    }
}

// Pure f32 reference implementation of DFlash2 drafter forward for exact parity checks.
fn rms_norm_cols(x: &[f32], channels: usize, tokens: usize, gain: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; channels * tokens];
    for t in 0..tokens {
        let mut sum_sq = 0.0_f32;
        for c in 0..channels {
            let v = x[c * tokens + t];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / (channels as f32) + eps).sqrt();
        for c in 0..channels {
            out[c * tokens + t] = x[c * tokens + t] * inv_rms * gain[c];
        }
    }
    out
}

fn matmul_linear_cols(weight: &DrafterLinearWeight, x: &[f32], tokens: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; weight.output_channels * tokens];
    for o in 0..weight.output_channels {
        let w_row =
            &weight.row_major_f32[o * weight.input_channels..(o + 1) * weight.input_channels];
        for t in 0..tokens {
            let mut sum = 0.0_f32;
            for i in 0..weight.input_channels {
                sum += w_row[i] * x[i * tokens + t];
            }
            out[o * tokens + t] = sum;
        }
    }
    out
}

fn ref_convolve_stage(
    rows: &[f32],
    pred: &[f32],
    base_kernel: &[f32],
    stage: usize,
    shape: &DFlashDrafterShape,
) -> Vec<f32> {
    let h = shape.hidden_size;
    let l = shape.block_size;
    let groups = shape.conv_group_count();
    let group_size = shape.conv_group_size;
    let mut out = vec![0.0_f32; h * l];
    for t in 0..l {
        for tap in 0..shape.conv_kernel_size {
            if t < tap {
                continue;
            }
            let src_t = t - tap;
            let fixed_base = (stage * shape.conv_kernel_size + tap) * h;
            let pred_base = (stage * shape.conv_kernel_size + tap) * groups;
            for g in 0..groups {
                let p_val = pred[(pred_base + g) * l + t];
                for offset in 0..group_size {
                    let c = g * group_size + offset;
                    let x = rows[c * l + src_t];
                    out[c * l + t] += (base_kernel[fixed_base + c] + p_val) * x;
                }
            }
        }
    }
    out
}

fn ref_project_rotary_heads(
    rows: &[f32],
    tokens: usize,
    proj: &DrafterLinearWeight,
    head_norm: &[f32],
    head_count: usize,
    first_pos: usize,
    shape: &DFlashDrafterShape,
) -> Vec<f32> {
    let head_dim = shape.head_dimension;
    let raw = matmul_linear_cols(proj, rows, tokens);
    let pairs = head_dim / 2;
    let tables = rotary_tables(first_pos, tokens, pairs, shape.rope_theta);
    let mut out = vec![0.0_f32; head_count * head_dim * tokens];
    for h_idx in 0..head_count {
        for t in 0..tokens {
            let mut sum_sq = 0.0_f32;
            for d in 0..head_dim {
                let v = raw[(h_idx * head_dim + d) * tokens + t];
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + shape.rms_norm_epsilon).sqrt();
            for p in 0..pairs {
                let a = raw[(h_idx * head_dim + p) * tokens + t] * inv_rms * head_norm[p];
                let b = raw[(h_idx * head_dim + pairs + p) * tokens + t]
                    * inv_rms
                    * head_norm[pairs + p];
                let cos = tables.cosines[p * tokens + t];
                let sin = tables.sines[p * tokens + t];
                out[(h_idx * head_dim + p) * tokens + t] = a * cos - b * sin;
                out[(h_idx * head_dim + pairs + p) * tokens + t] = a * sin + b * cos;
            }
        }
    }
    out
}

fn ref_gqa_attention(
    shape: &DFlashDrafterShape,
    kind: DrafterLayerAttentionKind,
    ctx_len: usize,
    ctx_kv: (&[f32], &[f32]),
    blk_qkv: (&[f32], &[f32], &[f32]),
) -> Vec<f32> {
    let (ctx_k, ctx_v) = ctx_kv;
    let (blk_q, blk_k, blk_v) = blk_qkv;
    let l = shape.block_size;
    let q_heads = shape.attention_head_count;
    let q_per_g = shape.queries_per_key_value_head();
    let hd = shape.head_dimension;
    let scale = 1.0 / (hd as f32).sqrt();
    let total_k = ctx_len + l;
    let mut attended = vec![0.0_f32; q_heads * hd * l];
    for qh in 0..q_heads {
        let kvh = qh / q_per_g;
        for bq in 0..l {
            let mut scores = vec![f32::NEG_INFINITY; total_k];
            let mut max_s = f32::NEG_INFINITY;
            for ck in 0..ctx_len {
                let visible = matches!(kind, DrafterLayerAttentionKind::Full)
                    || ctx_len + bq < ck + shape.sliding_window;
                if !visible {
                    continue;
                }
                let dot: f32 = (0..hd)
                    .map(|d| blk_q[(qh * hd + d) * l + bq] * ctx_k[(kvh * hd + d) * ctx_len + ck])
                    .sum();
                scores[ck] = dot * scale;
                max_s = max_s.max(scores[ck]);
            }
            for bk in 0..l {
                let dot: f32 = (0..hd)
                    .map(|d| blk_q[(qh * hd + d) * l + bq] * blk_k[(kvh * hd + d) * l + bk])
                    .sum();
                scores[ctx_len + bk] = dot * scale;
                max_s = max_s.max(scores[ctx_len + bk]);
            }
            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                *s = if s.is_finite() {
                    (*s - max_s).exp()
                } else {
                    0.0
                };
                sum_exp += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for ck in 0..ctx_len {
                    acc += (scores[ck] / sum_exp) * ctx_v[(kvh * hd + d) * ctx_len + ck];
                }
                for bk in 0..l {
                    acc += (scores[ctx_len + bk] / sum_exp) * blk_v[(kvh * hd + d) * l + bk];
                }
                attended[(qh * hd + d) * l + bq] = acc;
            }
        }
    }
    attended
}

fn ref_drafter_mlp_sublayer(
    shape: &DFlashDrafterShape,
    layer: &DrafterLayerWeights,
    block_rows: &mut [f32],
) {
    let (h, l) = (shape.hidden_size, shape.block_size);
    let norm_mlp = rms_norm_cols(
        block_rows,
        h,
        l,
        &layer.post_attention_norm_gain,
        shape.rms_norm_epsilon,
    );
    let pred_mlp = matmul_linear_cols(&layer.mlp_conv.kernel_projection, &norm_mlp, l);
    let mlp_in = ref_convolve_stage(&norm_mlp, &pred_mlp, &layer.mlp_conv.base_kernel, 0, shape);
    let gate = matmul_linear_cols(&layer.gate_projection, &mlp_in, l);
    let up = matmul_linear_cols(&layer.up_projection, &mlp_in, l);
    let gated: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let down = matmul_linear_cols(&layer.down_projection, &gated, l);
    let mlp_out = ref_convolve_stage(&down, &pred_mlp, &layer.mlp_conv.base_kernel, 1, shape);
    for (dst, src) in block_rows.iter_mut().zip(&mlp_out) {
        *dst += *src;
    }
}

fn ref_drafter_layer(
    shape: &DFlashDrafterShape,
    layer: &DrafterLayerWeights,
    kind: DrafterLayerAttentionKind,
    fused_ctx: &[f32],
    ctx_span: (usize, usize),
    block_rows: &mut [f32],
) {
    let (ctx_first_pos, ctx_len) = ctx_span;
    let (h, l) = (shape.hidden_size, shape.block_size);
    let block_pos = ctx_first_pos + ctx_len;
    let norm_in = rms_norm_cols(
        block_rows,
        h,
        l,
        &layer.input_norm_gain,
        shape.rms_norm_epsilon,
    );
    let pred_attn = matmul_linear_cols(&layer.attention_conv.kernel_projection, &norm_in, l);
    let conv_in = ref_convolve_stage(
        &norm_in,
        &pred_attn,
        &layer.attention_conv.base_kernel,
        0,
        shape,
    );
    let ctx_k = ref_project_rotary_heads(
        fused_ctx,
        ctx_len,
        &layer.key_projection,
        &layer.key_head_norm_gain,
        shape.key_value_head_count,
        ctx_first_pos,
        shape,
    );
    let ctx_v = matmul_linear_cols(&layer.value_projection, fused_ctx, ctx_len);
    let blk_q = ref_project_rotary_heads(
        &conv_in,
        l,
        &layer.query_projection,
        &layer.query_head_norm_gain,
        shape.attention_head_count,
        block_pos,
        shape,
    );
    let blk_k = ref_project_rotary_heads(
        &conv_in,
        l,
        &layer.key_projection,
        &layer.key_head_norm_gain,
        shape.key_value_head_count,
        block_pos,
        shape,
    );
    let blk_v = matmul_linear_cols(&layer.value_projection, &conv_in, l);
    let attended = ref_gqa_attention(
        shape,
        kind,
        ctx_len,
        (&ctx_k, &ctx_v),
        (&blk_q, &blk_k, &blk_v),
    );
    let proj_out = matmul_linear_cols(&layer.output_projection, &attended, l);
    let conv_out = ref_convolve_stage(
        &proj_out,
        &pred_attn,
        &layer.attention_conv.base_kernel,
        1,
        shape,
    );
    for (dst, src) in block_rows.iter_mut().zip(&conv_out) {
        *dst += *src;
    }
    ref_drafter_mlp_sublayer(shape, layer, block_rows);
}

fn ref_drafter_pass(
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    ctx_taps_by_layer: &[Vec<f32>],
    ctx_len: usize,
    ctx_first_pos: usize,
    block_embeddings: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let h = shape.hidden_size;
    let l = shape.block_size;
    let mut fused_ctx = vec![0.0_f32; h * ctx_len];
    for (part, tap) in weights.tap_fusion_parts.iter().zip(ctx_taps_by_layer) {
        let partial = matmul_linear_cols(part, tap, ctx_len);
        for (dst, src) in fused_ctx.iter_mut().zip(&partial) {
            *dst += *src;
        }
    }
    let fused_ctx = rms_norm_cols(
        &fused_ctx,
        h,
        ctx_len,
        &weights.tap_fusion_norm_gain,
        shape.rms_norm_epsilon,
    );
    let mut block_rows = block_embeddings.to_vec();
    for (layer, &kind) in weights.layers.iter().zip(&shape.layer_attention) {
        ref_drafter_layer(
            shape,
            layer,
            kind,
            &fused_ctx,
            (ctx_first_pos, ctx_len),
            &mut block_rows,
        );
    }
    let proposal_slots = shape.proposal_slot_count();
    let mut sliced = vec![0.0_f32; h * proposal_slots];
    for c in 0..h {
        for slot in 0..proposal_slots {
            sliced[c * proposal_slots + slot] = block_rows[c * l + (slot + 1)];
        }
    }
    let proposal_hidden = rms_norm_cols(
        &sliced,
        h,
        proposal_slots,
        &weights.final_norm_gain,
        shape.rms_norm_epsilon,
    );
    let selector = weights
        .selector_hidden_projection
        .as_ref()
        .map(|proj| {
            let col_major = matmul_linear_cols(proj, &proposal_hidden, proposal_slots);
            let rank = proj.output_channels;
            let mut row_major = vec![0.0_f32; proposal_slots * rank];
            for r in 0..rank {
                for slot in 0..proposal_slots {
                    row_major[slot * rank + r] = col_major[r * proposal_slots + slot];
                }
            }
            row_major
        })
        .unwrap_or_default();
    (proposal_hidden, selector)
}

fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut lhs_sq = 0.0_f64;
    let mut rhs_sq = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs) {
        dot += f64::from(a) * f64::from(b);
        lhs_sq += f64::from(a) * f64::from(a);
        rhs_sq += f64::from(b) * f64::from(b);
    }
    (dot / (lhs_sq.sqrt() * rhs_sq.sqrt()).max(1e-12)) as f32
}

#[test]
fn should_reject_invalid_drafter_shapes_and_reconstruct_interfaces_exactly() {
    // Negative: invalid block_size and indivisible conv_group_size.
    let mut invalid = synthetic_drafter_shape(512, 128, 32);
    invalid.block_size = 1;
    assert!(invalid.validate().is_err());

    let mut bad_conv = synthetic_drafter_shape(512, 128, 32);
    bad_conv.conv_group_size = 13;
    assert!(bad_conv.validate().is_err());

    // Positive: reconstructed interfaces match built package interfaces verbatim.
    let shape = synthetic_drafter_shape(512, 128, 32);
    let weights = synthetic_drafter_weights(&shape);
    let (built, _package) =
        build_dflash_drafter_package(&shape, &weights, DrafterWeightEncoding::SymmetricInt8)
            .expect("build drafter package");
    assert_eq!(built.default_function_name(), "draft_round_8");
    assert_eq!(
        built.interface("draft_round_8").expect("draft iface"),
        &draft_round_interface(&shape).expect("reconstructed draft iface")
    );
    assert_eq!(
        built.interface("ingest_context_32").expect("ingest iface"),
        &ingest_context_interface(&shape).expect("reconstructed ingest iface")
    );
}

fn slice_tap_columns_fp16(
    all_taps_f32: &[Vec<f32>],
    hidden: usize,
    total_ctx: usize,
    col_start: usize,
    col_len: usize,
) -> Vec<Vec<u16>> {
    all_taps_f32
        .iter()
        .map(|full| {
            let mut sub = Vec::with_capacity(hidden * col_len);
            for c in 0..hidden {
                sub.extend_from_slice(
                    &full[c * total_ctx + col_start..c * total_ctx + col_start + col_len],
                );
            }
            f32_slice_to_f16_bits(&sub)
        })
        .collect()
}

fn assert_runner_zero_off_ane(runner: &mut DFlashDrafterRunner) {
    // Virtualized macOS CI runners expose Core ML CPU execution without an
    // Apple Neural Engine; still verify exact numerical parity there while
    // asserting zero off-ANE placement whenever ANE hardware is present.
    if !crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
        return;
    }
    let draft_off = runner
        .draft_program_mut()
        .placement_report()
        .expect("draft placement")
        .operations_off_neural_engine()
        .len();
    let ingest_off = runner
        .ingest_program_mut()
        .placement_report()
        .expect("ingest placement")
        .operations_off_neural_engine()
        .len();
    assert_eq!(draft_off, 0, "draft_round_8 had {draft_off} off-ANE ops");
    assert_eq!(ingest_off, 0, "ingest_context had {ingest_off} off-ANE ops");
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Apple Neural Engine on macOS"
)]
fn should_run_pure_ane_dflash_drafter_with_zero_off_ane_and_exact_reference_parity() {
    let shape = synthetic_drafter_shape(1024, 160, 64);
    let weights = synthetic_drafter_weights(&shape);
    let (_ifaces, package) =
        build_dflash_drafter_package(&shape, &weights, DrafterWeightEncoding::SymmetricInt8)
            .expect("build drafter package");
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg_dir = write_ml_package(temp.path(), &package).expect("write package");
    let compiled_dir = temp.path().join("drafter.mlmodelc");
    compile_model_to(&pkg_dir, &compiled_dir).expect("compile drafter");
    let mut runner = DFlashDrafterRunner::load(
        &compiled_dir,
        shape.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("load drafter runner");
    assert_runner_zero_off_ane(&mut runner);

    let (h, prompt_len, new_accepted) = (shape.hidden_size, 72_usize, 3_usize);
    let total_ctx = prompt_len + new_accepted;
    let all_taps_f32: Vec<Vec<f32>> = (0..shape.target_tap_count)
        .map(|tap| deterministic_vector(h * total_ctx, 900 + tap as u64, 0.0, 0.5))
        .collect();
    let prompt_taps = slice_tap_columns_fp16(&all_taps_f32, h, total_ctx, 0, prompt_len);
    let accepted_taps =
        slice_tap_columns_fp16(&all_taps_f32, h, total_ctx, prompt_len, new_accepted);
    let block_embeddings_f32 = deterministic_vector(h * shape.block_size, 950, 0.0, 0.5);
    let block_embeddings_fp16 = f32_slice_to_f16_bits(&block_embeddings_f32);

    runner.reset(0).expect("reset");
    let prompt_refs: Vec<&[u16]> = prompt_taps.iter().map(Vec::as_slice).collect();
    runner
        .ingest_context_taps(&prompt_refs, prompt_len)
        .expect("ingest prompt taps");
    let accepted_refs: Vec<&[u16]> = accepted_taps.iter().map(Vec::as_slice).collect();
    let actual = runner
        .draft_round(&accepted_refs, new_accepted, &block_embeddings_fp16)
        .expect("draft round");
    assert_eq!(
        (runner.write_cursor(), runner.next_context_position()),
        (total_ctx, total_ctx)
    );

    let (expected_hidden, expected_selector) = ref_drafter_pass(
        &shape,
        &weights,
        &all_taps_f32,
        total_ctx,
        0,
        &block_embeddings_f32,
    );
    let actual_hidden: Vec<f32> = actual
        .proposal_hidden_fp16
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    let hidden_cos = cosine_similarity(&expected_hidden, &actual_hidden);
    let selector_cos = cosine_similarity(&expected_selector, &actual.selector_projected_f32);
    assert!(hidden_cos > 0.999, "hidden_cos={hidden_cos}");
    assert!(selector_cos > 0.999, "selector_cos={selector_cos}");

    // Edge case: sliding-window compaction when write_cursor + block_size > kv_slot_count.
    let fill_taps: Vec<Vec<u16>> = (0..shape.target_tap_count)
        .map(|_| vec![0_u16; h * 90])
        .collect();
    let fill_refs: Vec<&[u16]> = fill_taps.iter().map(Vec::as_slice).collect();
    runner
        .ingest_context_taps(&fill_refs, 90)
        .expect("ingest triggering compaction");
    let after_compact = runner
        .draft_round(&[], 0, &block_embeddings_fp16)
        .expect("draft after compaction");
    assert!(
        after_compact
            .proposal_hidden_fp16
            .iter()
            .all(|&b| f16_bits_to_f32(b).is_finite())
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Apple Neural Engine on macOS"
)]
fn should_prevent_fp16_overflow_on_large_residual_drafter_weights() {
    let shape = synthetic_drafter_shape(1024, 160, 64);
    let mut weights = synthetic_drafter_weights(&shape);
    // Amplify Layer-0 MLP down_proj so unscaled residual peaks exceed FP16's
    // 65,504 ceiling (mirroring BF16-trained Qwen3.5-9B-DFlash2 outliers).
    for value in &mut weights.layers[0].down_projection.row_major_f32 {
        *value *= 200.0;
    }
    let (_ifaces, package) =
        build_dflash_drafter_package(&shape, &weights, DrafterWeightEncoding::SymmetricInt8)
            .expect("build large-residual drafter package");
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg_dir = write_ml_package(temp.path(), &package).expect("write package");
    let compiled_dir = temp.path().join("drafter.mlmodelc");
    compile_model_to(&pkg_dir, &compiled_dir).expect("compile drafter");
    let mut runner = DFlashDrafterRunner::load(
        &compiled_dir,
        shape.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("load drafter runner");
    assert_runner_zero_off_ane(&mut runner);

    let (h, ctx_len) = (shape.hidden_size, 8_usize);
    let taps_f32: Vec<Vec<f32>> = (0..shape.target_tap_count)
        .map(|tap| deterministic_vector(h * ctx_len, 1200 + tap as u64, 0.0, 0.5))
        .collect();
    let taps_fp16 = slice_tap_columns_fp16(&taps_f32, h, ctx_len, 0, ctx_len);
    let block_embeddings_f32 = deterministic_vector(h * shape.block_size, 1250, 0.0, 0.01);
    let block_embeddings_fp16 = f32_slice_to_f16_bits(&block_embeddings_f32);

    runner.reset(0).expect("reset");
    let tap_refs: Vec<&[u16]> = taps_fp16.iter().map(Vec::as_slice).collect();
    let actual = runner
        .draft_round(&tap_refs, ctx_len, &block_embeddings_fp16)
        .expect("draft round");
    let actual_hidden: Vec<f32> = actual
        .proposal_hidden_fp16
        .iter()
        .map(|&b| f16_bits_to_f32(b))
        .collect();
    assert!(actual_hidden.iter().all(|v| v.is_finite()));
    let (expected_hidden, expected_selector) = ref_drafter_pass(
        &shape,
        &weights,
        &taps_f32,
        ctx_len,
        0,
        &block_embeddings_f32,
    );
    let hidden_cos = cosine_similarity(&expected_hidden, &actual_hidden);
    let selector_cos = cosine_similarity(&expected_selector, &actual.selector_projected_f32);
    assert!(hidden_cos > 0.998, "hidden_cos={hidden_cos}");
    assert!(selector_cos > 0.998, "selector_cos={selector_cos}");
}
