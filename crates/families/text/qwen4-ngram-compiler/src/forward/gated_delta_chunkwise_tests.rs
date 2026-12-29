use mlx_bridge::{
    MlxArray, MlxArrayVector, MlxCError, MlxClosure, MlxDtype, value_and_grad_of_closure,
};

use super::{ChunkwiseGatedDeltaInputs, run_gated_delta_chunkwise};
use crate::forward::linear_attention::run_gated_delta_sequence;
use crate::runtime_init::initialize_mlx_gpu_context;

fn synthetic_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| (((index as f32 * 0.37 + seed).sin() * 1.13).cos()) * scale)
        .collect()
}

fn normalized_unit_rows(rows: usize, dim: usize, seed: f32) -> Vec<f32> {
    let mut raw = synthetic_vec(rows * dim, seed, 1.0);
    for row_index in 0..rows {
        let slice = &mut raw[row_index * dim..(row_index + 1) * dim];
        let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for elem in slice.iter_mut() {
            *elem /= norm;
        }
    }
    raw
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn build_synthetic_gdn_tensors(
    batch: i32,
    tokens: i32,
    k_heads: i32,
    v_heads: i32,
    head_dim: i32,
) -> (MlxArray, MlxArray, MlxArray, MlxArray, MlxArray) {
    let q_rows = (batch * tokens * k_heads) as usize;
    let v_rows = (batch * tokens * v_heads) as usize;
    let gate_count = (batch * tokens * v_heads) as usize;
    let q = MlxArray::from_f32(
        &normalized_unit_rows(q_rows, head_dim as usize, 1.0),
        &[batch, tokens, k_heads, head_dim],
    )
    .expect("q tensor");
    let k = MlxArray::from_f32(
        &normalized_unit_rows(q_rows, head_dim as usize, 7.0),
        &[batch, tokens, k_heads, head_dim],
    )
    .expect("k tensor");
    let v = MlxArray::from_f32(
        &synthetic_vec(v_rows * head_dim as usize, 13.0, 0.5),
        &[batch, tokens, v_heads, head_dim],
    )
    .expect("v tensor");
    let log_d_vals: Vec<f32> = (0..gate_count)
        .map(|i| -0.02 - 0.35 * ((i as f32 * 0.19).sin().abs()))
        .collect();
    let log_d = MlxArray::from_f32(&log_d_vals, &[batch, tokens, v_heads]).expect("log_d tensor");
    let u_vals: Vec<f32> = (0..gate_count)
        .map(|i| 0.15 + 0.70 * ((i as f32 * 0.29 + 0.5).cos().abs()))
        .collect();
    let u = MlxArray::from_f32(&u_vals, &[batch, tokens, v_heads]).expect("u tensor");
    (q, k, v, log_d, u)
}

#[test]
#[serial_test::file_serial]
fn should_match_sequential_gated_delta_forward_across_sub_chunk_exact_and_multi_chunk_lengths() {
    let (runtime, _) = initialize_mlx_gpu_context().expect("init mlx gpu");
    let ctx = &*runtime;
    let batch = 2_i32;
    let k_heads = 2_i32;
    let v_heads = 4_i32;
    let head_dim = 16_i32;

    for tokens in [1_i32, 7, 32, 52, 70] {
        let (q, k, v, log_d, u) =
            build_synthetic_gdn_tensors(batch, tokens, k_heads, v_heads, head_dim);
        let decays = ctx.exp(&log_d).expect("exp log_d");

        for has_initial_state in [false, true] {
            let init_state = if has_initial_state {
                MlxArray::from_f32(
                    &synthetic_vec((batch * v_heads * head_dim * head_dim) as usize, 23.0, 0.25),
                    &[batch, v_heads, head_dim, head_dim],
                )
                .expect("init state")
            } else {
                ctx.zeros(&[batch, v_heads, head_dim, head_dim], MlxDtype::Float32)
                    .expect("zero state")
            };

            let (seq_out, seq_state) = run_gated_delta_sequence(
                ctx,
                &q,
                &k,
                &v,
                &decays,
                &u,
                init_state.retain().expect("retain"),
            )
            .expect("sequential forward");
            let (chunk_out, chunk_state) = run_gated_delta_chunkwise(
                ctx,
                ChunkwiseGatedDeltaInputs {
                    queries: &q,
                    keys: &k,
                    values: &v,
                    log_decays: &log_d,
                    update_rates: &u,
                    initial_state: has_initial_state.then_some(&init_state),
                    compute_final_state: true,
                },
            )
            .expect("chunkwise forward");

            let out_diff = max_abs_diff(
                &seq_out.to_vec_f32().expect("seq out"),
                &chunk_out.to_vec_f32().expect("chunk out"),
            );
            let state_diff = max_abs_diff(
                &seq_state.to_vec_f32().expect("seq state"),
                &chunk_state
                    .expect("chunk state")
                    .to_vec_f32()
                    .expect("chunk state vec"),
            );
            assert!(
                out_diff < 1e-4,
                "output mismatch at tokens={tokens} init={has_initial_state}: {out_diff}"
            );
            assert!(
                state_diff < 1e-4,
                "final state mismatch at tokens={tokens} init={has_initial_state}: {state_diff}"
            );
        }
    }
}

#[test]
#[serial_test::file_serial]
fn should_match_sequential_gated_delta_gradients_via_mlx_value_and_grad() {
    let (runtime, _) = initialize_mlx_gpu_context().expect("init mlx gpu");
    let ctx = &*runtime;
    let batch = 2_i32;
    let tokens = 52_i32;
    let k_heads = 2_i32;
    let v_heads = 4_i32;
    let head_dim = 16_i32;
    let (q, k, v, log_d, u) =
        build_synthetic_gdn_tensors(batch, tokens, k_heads, v_heads, head_dim);
    let loss_weights = MlxArray::from_f32(
        &synthetic_vec((batch * tokens * v_heads * head_dim) as usize, 41.0, 0.3),
        &[batch, tokens, v_heads, head_dim],
    )
    .expect("loss weights");

    let lw_seq = loss_weights.retain().expect("retain");
    let seq_closure = MlxClosure::from_fn(
        move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
            let c = runtime_integration::platform_bindings_context()?;
            let decays = c.exp(&inputs[3])?;
            let zero = c.zeros(&[batch, v_heads, head_dim, head_dim], MlxDtype::Float32)?;
            let (out, _) = run_gated_delta_sequence(
                &c, &inputs[0], &inputs[1], &inputs[2], &decays, &inputs[4], zero,
            )
            .map_err(|e| MlxCError {
                operation: "seq",
                description: e.to_string(),
            })?;
            let loss = c.sum(&c.multiply(&out, &lw_seq)?, false)?;
            Ok(vec![loss])
        },
    )
    .expect("seq closure");

    let lw_chunk = loss_weights.retain().expect("retain");
    let chunk_closure = MlxClosure::from_fn(
        move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
            let c = runtime_integration::platform_bindings_context()?;
            let (out, _) = run_gated_delta_chunkwise(
                &c,
                ChunkwiseGatedDeltaInputs {
                    queries: &inputs[0],
                    keys: &inputs[1],
                    values: &inputs[2],
                    log_decays: &inputs[3],
                    update_rates: &inputs[4],
                    initial_state: None,
                    compute_final_state: false,
                },
            )
            .map_err(|e| MlxCError {
                operation: "chunk",
                description: e.to_string(),
            })?;
            let loss = c.sum(&c.multiply(&out, &lw_chunk)?, false)?;
            Ok(vec![loss])
        },
    )
    .expect("chunk closure");

    let seq_vg = value_and_grad_of_closure(&seq_closure, &[0, 1, 2, 3, 4]).expect("seq vg");
    let chunk_vg = value_and_grad_of_closure(&chunk_closure, &[0, 1, 2, 3, 4]).expect("chunk vg");
    let arg_vec = MlxArrayVector::new(&[&q, &k, &v, &log_d, &u]).expect("args");
    let (seq_vals, seq_grads) = seq_vg.apply(&arg_vec).expect("apply seq vg");
    let (chunk_vals, chunk_grads) = chunk_vg.apply(&arg_vec).expect("apply chunk vg");

    let loss_diff = max_abs_diff(
        &seq_vals
            .array_at(0, "seq loss")
            .expect("seq loss")
            .to_vec_f32()
            .expect("f32"),
        &chunk_vals
            .array_at(0, "chunk loss")
            .expect("chunk loss")
            .to_vec_f32()
            .expect("f32"),
    );
    assert!(loss_diff < 1e-4, "loss mismatch: {loss_diff}");

    for (grad_index, label) in ["dQ", "dK", "dV", "dLogD", "dU"].iter().enumerate() {
        let sg = seq_grads
            .array_at(grad_index, "seq grad")
            .expect("seq grad")
            .to_vec_f32()
            .expect("f32");
        let cg = chunk_grads
            .array_at(grad_index, "chunk grad")
            .expect("chunk grad")
            .to_vec_f32()
            .expect("f32");
        assert!(cg.iter().all(|x| x.is_finite()), "non-finite {label}");
        let diff = max_abs_diff(&sg, &cg);
        assert!(diff < 2e-4, "gradient mismatch for {label}: {diff}");
    }
    let _ = ctx;
}

#[test]
#[serial_test::file_serial]
fn should_stay_finite_under_extreme_decay_and_zero_update_boundary_inputs() {
    let (runtime, _) = initialize_mlx_gpu_context().expect("init mlx gpu");
    let ctx = &*runtime;
    let batch = 1_i32;
    let tokens = 40_i32;
    let k_heads = 2_i32;
    let v_heads = 4_i32;
    let head_dim = 16_i32;
    let (q, k, v, _, _) = build_synthetic_gdn_tensors(batch, tokens, k_heads, v_heads, head_dim);
    // Extreme negative log-decay (`exp(-80) = 0.0` in float32) + zero update rate boundary.
    let log_d = ctx
        .full(&[batch, tokens, v_heads], -80.0_f32, MlxDtype::Float32)
        .expect("extreme log_d");
    let u = ctx
        .zeros(&[batch, tokens, v_heads], MlxDtype::Float32)
        .expect("zero u");

    let closure = MlxClosure::from_fn(
        move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
            let c = runtime_integration::platform_bindings_context()?;
            let (out, _) = run_gated_delta_chunkwise(
                &c,
                ChunkwiseGatedDeltaInputs {
                    queries: &inputs[0],
                    keys: &inputs[1],
                    values: &inputs[2],
                    log_decays: &inputs[3],
                    update_rates: &inputs[4],
                    initial_state: None,
                    compute_final_state: false,
                },
            )
            .map_err(|e| MlxCError {
                operation: "extreme",
                description: e.to_string(),
            })?;
            Ok(vec![c.sum(&out, false)?])
        },
    )
    .expect("extreme closure");

    let vg = value_and_grad_of_closure(&closure, &[0, 1, 2, 3, 4]).expect("vg");
    let arg_vec = MlxArrayVector::new(&[&q, &k, &v, &log_d, &u]).expect("args");
    let (vals, grads) = vg.apply(&arg_vec).expect("apply extreme vg");
    let loss_vals = vals
        .array_at(0, "loss")
        .expect("loss")
        .to_vec_f32()
        .expect("f32");
    assert!(
        loss_vals.iter().all(|x| x.is_finite()),
        "loss must stay finite"
    );
    assert!(
        loss_vals[0].abs() < 1e-6,
        "zero update rate must produce zero output"
    );
    for grad_index in 0..5 {
        let g = grads
            .array_at(grad_index, "grad")
            .expect("grad")
            .to_vec_f32()
            .expect("f32");
        assert!(
            g.iter().all(|x| x.is_finite()),
            "gradient {grad_index} must stay finite under extreme decay"
        );
    }
}
