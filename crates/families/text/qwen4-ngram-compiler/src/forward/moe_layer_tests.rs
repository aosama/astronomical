use std::rc::Rc;

use mlx_bridge::{
    MlxArray, MlxArrayVector, MlxCError, MlxClosure, MlxDtype, value_and_grad_of_closure,
};

use super::{evaluate_routed_experts_sorted, evaluate_routed_experts_unsorted};
use crate::runtime_init::initialize_mlx_gpu_context;
use crate::weights::{LinearProjection, MoeLayerWeights, StackedExpertsProjection};

fn build_synthetic_moe_weights(
    ctx: &mlx_bridge::MlxBindingsContext,
    experts: i32,
    hidden: i32,
    inter: i32,
) -> Rc<MoeLayerWeights> {
    let up_data: Vec<f32> = (0..(experts * inter * hidden) as usize)
        .map(|index| ((index as f32 * 0.13).sin()) * 0.08)
        .collect();
    let down_data: Vec<f32> = (0..(experts * hidden * inter) as usize)
        .map(|index| ((index as f32 * 0.17 + 1.0).cos()) * 0.08)
        .collect();
    let up_arr = ctx
        .astype(
            &MlxArray::from_f32(&up_data, &[experts, inter, hidden]).expect("up"),
            MlxDtype::BFloat16,
        )
        .expect("up bf16");
    let down_arr = ctx
        .astype(
            &MlxArray::from_f32(&down_data, &[experts, hidden, inter]).expect("down"),
            MlxDtype::BFloat16,
        )
        .expect("down bf16");
    let (g_w, g_s, g_b) = ctx.quantize_affine(&up_arr, 64, 4).expect("quantize gate");
    let (u_w, u_s, u_b) = ctx.quantize_affine(&up_arr, 64, 4).expect("quantize up");
    let (d_w, d_s, d_b) = ctx
        .quantize_affine(&down_arr, 64, 4)
        .expect("quantize down");
    let dummy_dense = || LinearProjection::Dense {
        weight: ctx.zeros(&[1, 1], MlxDtype::BFloat16).expect("dummy"),
    };
    Rc::new(MoeLayerWeights {
        router_gate: dummy_dense(),
        expert_gate_proj: StackedExpertsProjection {
            packed_weight: g_w,
            scales: g_s,
            biases: g_b,
            group_size: 64,
            bits: 4,
        },
        expert_up_proj: StackedExpertsProjection {
            packed_weight: u_w,
            scales: u_s,
            biases: u_b,
            group_size: 64,
            bits: 4,
        },
        expert_down_proj: StackedExpertsProjection {
            packed_weight: d_w,
            scales: d_s,
            biases: d_b,
            group_size: 64,
            bits: 4,
        },
        shared_gate_proj: dummy_dense(),
        shared_up_proj: dummy_dense(),
        shared_down_proj: dummy_dense(),
        shared_expert_gate: dummy_dense(),
    })
}

#[test]
#[serial_test::file_serial]
fn should_match_unsorted_routed_experts_forward_and_gradients_across_token_counts() {
    let (runtime, _) = initialize_mlx_gpu_context().expect("init mlx gpu");
    let ctx = &*runtime;
    let experts = 16_i32;
    let hidden = 128_i32;
    let inter = 64_i32;
    let top_k = 4_i32;
    let moe = build_synthetic_moe_weights(ctx, experts, hidden, inter);

    for token_count in [1_i32, 12] {
        let x_data: Vec<f32> = (0..(token_count * hidden) as usize)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.25)
            .collect();
        let x = ctx
            .astype(
                &MlxArray::from_f32(&x_data, &[1, token_count, hidden]).expect("x"),
                MlxDtype::BFloat16,
            )
            .expect("x bf16");
        let idx_data: Vec<u32> = (0..(token_count * top_k) as usize)
            .map(|i| ((i * 5 + 3) % experts as usize) as u32)
            .collect();
        let idx = MlxArray::from_u32(&idx_data, &[1, token_count, top_k]).expect("idx");
        let weights_data: Vec<f32> = (0..(token_count * top_k * hidden) as usize)
            .map(|i| ((i as f32 * 0.31).cos()) * 0.5)
            .collect();
        let loss_w =
            MlxArray::from_f32(&weights_data, &[1, token_count, top_k, hidden]).expect("lw");

        let moe_u = Rc::clone(&moe);
        let idx_u = idx.retain().expect("retain");
        let lw_u = loss_w.retain().expect("retain");
        let unsorted_cl = MlxClosure::from_fn(
            move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
                let c = runtime_integration::platform_bindings_context()?;
                let out = evaluate_routed_experts_unsorted(&c, &moe_u, &inputs[0], &idx_u)
                    .map_err(|e| MlxCError {
                        operation: "unsorted",
                        description: e.to_string(),
                    })?;
                let out_4d = c.reshape(
                    &c.astype(&out, MlxDtype::Float32)?,
                    &[1, token_count, top_k, hidden],
                )?;
                Ok(vec![c.sum(&c.multiply(&out_4d, &lw_u)?, false)?])
            },
        )
        .expect("unsorted cl");

        let moe_s = Rc::clone(&moe);
        let idx_s = idx.retain().expect("retain");
        let lw_s = loss_w.retain().expect("retain");
        let sorted_cl = MlxClosure::from_fn(
            move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
                let c = runtime_integration::platform_bindings_context()?;
                let out = evaluate_routed_experts_sorted(&c, &moe_s, &inputs[0], &idx_s).map_err(
                    |e| MlxCError {
                        operation: "sorted",
                        description: e.to_string(),
                    },
                )?;
                let out_4d = c.reshape(
                    &c.astype(&out, MlxDtype::Float32)?,
                    &[1, token_count, top_k, hidden],
                )?;
                Ok(vec![c.sum(&c.multiply(&out_4d, &lw_s)?, false)?])
            },
        )
        .expect("sorted cl");

        let vg_u = value_and_grad_of_closure(&unsorted_cl, &[0]).expect("vg u");
        let vg_s = value_and_grad_of_closure(&sorted_cl, &[0]).expect("vg s");
        let arg = MlxArrayVector::new(&[&x]).expect("arg");
        let (vu, gu) = vg_u.apply(&arg).expect("apply u");
        let (vs, gs) = vg_s.apply(&arg).expect("apply s");

        let lu = vu.array_at(0, "lu").expect("lu").to_vec_f32().expect("f32")[0];
        let ls = vs.array_at(0, "ls").expect("ls").to_vec_f32().expect("f32")[0];
        assert!(
            (lu - ls).abs() <= 1e-2 * lu.abs().max(1.0),
            "forward loss mismatch at token_count={token_count}: unsorted={lu} sorted={ls}"
        );
        let grad_u = ctx
            .astype(&gu.array_at(0, "gu").expect("gu"), MlxDtype::Float32)
            .expect("cast")
            .to_vec_f32()
            .expect("f32");
        let grad_s = ctx
            .astype(&gs.array_at(0, "gs").expect("gs"), MlxDtype::Float32)
            .expect("cast")
            .to_vec_f32()
            .expect("f32");
        let max_rel_diff = grad_u
            .iter()
            .zip(&grad_s)
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-2))
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel_diff < 0.02,
            "gradient mismatch at token_count={token_count}: max_rel_diff={max_rel_diff}"
        );
    }
}
