// SPDX-License-Identifier: Apache-2.0
// Fused 1..16-row MoE router softmax + top-k + optional score normalization
// in one Metal launch, matching MLX's block softmax and argpartition tie-break
// bit for bit. Used for 3..16-row verify windows where folding top-k into
// every gate+up simdgroup would repeat routing ALU across too many rows.
//
// Attribution: adapted from oMLX `qwen35_moe_router.py` (Apache-2.0) and
// Apple MLX `softmax.h` (MIT).
//
// @header astro_family_qwen_model_core_moe_decode_router.h
// @input logits T
// @output indices uint32_t
// @output scores T
// @template T typename
// @template NE int
// @template TOPK int
// @template NORMALIZE int
// @compile-with T=bfloat16_t NE=256 TOPK=8 NORMALIZE=1
// @compile-with T=bfloat16_t NE=512 TOPK=10 NORMALIZE=1
// @contract direct_mlx::fused_moe_decode
// @probe none, the model compares it with the composed steps when it loads (enable_fused_moe_decode)

    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    astro_router_topk<T, NE>::template write<TOPK, NORMALIZE>(
        logits + size_t(row) * size_t(NE),
        lane,
        indices + size_t(row) * size_t(TOPK),
        scores + size_t(row) * size_t(TOPK)
    );
