// SPDX-License-Identifier: Apache-2.0
// Fused MoE router GEMV (x @ W.T) for 1..16 decode/verify rows: one simdgroup
// per (expert, row) so the 256-expert / 512-expert router spreads across the
// full GPU instead of MLX's 32-threadgroup single-row dispatch, while matching
// MLX gemv_t bit for bit.
//
// Attribution: adapted from Apple MLX `gemv.h` (MIT) and oMLX
// `qwen35_moe_router.py` (Apache-2.0).
//
// @header astro_family_qwen_model_core_moe_decode_router.h
// @input x T
// @input w T
// @output logits T
// @template T typename
// @template K int
// @template NE int
// @template M int
// @compile-with T=bfloat16_t K=2048 NE=256 M=1
// @compile-with T=bfloat16_t K=2048 NE=256 M=3
// @compile-with T=bfloat16_t K=2560 NE=512 M=1
// @contract direct_mlx::fused_moe_decode
// @probe none, the model compares it with the composed steps when it loads (enable_fused_moe_decode)

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint global_sg = threadgroup_position_in_grid.y * 4u + simd_gid;
    const uint expert = global_sg / uint(M);
    const uint row = global_sg % uint(M);
    if (expert >= uint(NE)) {
        return;
    }
    float result[1];
    astro_router_gemv_rows<T, K, 1>(
        w + size_t(expert) * size_t(K),
        x + size_t(row) * size_t(K),
        simd_lid,
        result
    );
    if (simd_lid == 0) {
        logits[size_t(row) * size_t(NE) + size_t(expert)] = static_cast<T>(result[0]);
    }
