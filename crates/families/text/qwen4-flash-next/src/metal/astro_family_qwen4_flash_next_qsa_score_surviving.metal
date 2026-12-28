// Pass 3a of Exact Convex Branch-and-Bound QSA (issue #3575): scores ONLY the
// fine blocks belonging to `surviving_sbs[q, 0..surviving_counts[q])`.
//
// Non-surviving threadgroups (`surv_idx >= surviving_counts[q]`) return
// immediately without reading `block_keys` or writing DRAM. Surviving blocks
// are written contiguously to `candidate_scores[q, surv_idx * 32 + off]`;
// global block indices are reconstructed arithmetically on the fly in Pass 3b
// (`surviving_sbs[q, i >> 5] * 32 + (i & 31)`), halving candidate DRAM writes.
//
// Grid: `[total_superblocks * 32, Q, 1]`, threadgroup `[32, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input queries T
// @input block_keys T
// @input surviving_sbs int32_t may-be-small
// @input surviving_counts int32_t may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output candidate_scores float
// @template T typename
// @compile-with T=bfloat16_t
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, verified against flat QSA at model load (proven_sparse_attention_kernels)

    const uint lane = thread_position_in_threadgroup.x;
    const uint surv_idx = threadgroup_position_in_grid.x;
    const uint q_idx = threadgroup_position_in_grid.y;
    const int query_count = dims[0];
    const int block_count = dims[1];
    const int total_superblocks = dims[2];
    if (query_count <= 0
        || block_count <= 0
        || total_superblocks <= 0
        || int(q_idx) >= query_count)
    {
        return;
    }

    const int raw_surv_count = surviving_counts[q_idx];
    if (raw_surv_count <= 0 || surv_idx >= uint(raw_surv_count)) {
        return;
    }

    const uint g = uint(surviving_sbs[size_t(q_idx) * size_t(total_superblocks) + size_t(surv_idx)]);
    const int comp = complete_counts[q_idx];
    float4 q0;
    float4 q1;
    float4 q2;
    float4 q3;
    astro_qsa_load_four_query_heads_128d<T>(
        queries,
        q_idx,
        uint(query_count),
        lane,
        q0,
        q1,
        q2,
        q3
    );

    const size_t cand_base =
        size_t(q_idx) * size_t(total_superblocks) * 32ul + size_t(surv_idx) * 32ul;
    for (uint off = 0u; off < 32u; ++off) {
        const uint b = g * 32u + off;
        float sc = -INFINITY;
        if (int(b) < block_count && int(b) < comp) {
            sc = astro_qsa_score_four_head_128d<T>(
                block_keys + size_t(b) * 128ul,
                lane,
                inv_sqrt_d,
                q0,
                q1,
                q2,
                q3
            );
        }
        if (lane == 0u) {
            candidate_scores[cand_base + size_t(off)] = sc;
        }
    }
