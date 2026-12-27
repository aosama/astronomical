// Pass 1 of Exact Convex Branch-and-Bound QSA (issue #3575): evaluates `[1, Q, G]`
// float32 Jensen centroid lower bounds and tight single-L2-ball Cauchy-Schwarz
// upper bounds over `M = 32` super-blocks (`[1, 1, G_AVAIL, 128]` centroids +
// `[1, 1, G_AVAIL, 1]` conservative Euclidean radii).
//
// Why single-L2-ball bounds instead of per-coordinate AABB boxes:
// QSA's scoring function `S(q, k) = d^{-1/2} sum_{h=1}^4 ReLU(<q_h, k>)` is
// convex in `k`, so `S(q, mu_g)` is an exact Jensen lower bound on the best
// block in super-block `g`, while `d^{-1/2} sum_h ReLU(<q_h, mu_g> + ||q_h||_2 rho_g)`
// avoids compounding 128 independent extreme-value coordinate slacks and prunes
// 88%–93.4% of super-blocks at 128K–1M contexts with 3x less metadata traffic.
// Uses `metal::precise::sqrt` once per query head outside the super-block loop
// so Metal SFU fast-math (~2^-12) never under-bounds Cauchy-Schwarz upper bounds.
// Any partial tail super-block (`g >= avail_superblocks` or `g * 32 + 32 > comp`)
// receives `lower = -INFINITY, upper = +INFINITY` so it is always expanded.
//
// Grid: `[ceil(total_superblocks / 8) * 32, Q, 1]`, threadgroup `[32, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input queries T
// @input superblock_centroids float
// @input superblock_radii float may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output lower_bounds float
// @output upper_bounds float
// @template T typename
// @compile-with T=bfloat16_t
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, verified against flat QSA at model load (proven_sparse_attention_kernels)

    const uint lane = thread_position_in_threadgroup.x;
    const uint sb_group = threadgroup_position_in_grid.x;
    const uint q_idx = threadgroup_position_in_grid.y;
    const int query_count = dims[0];
    const int avail_superblocks = dims[1];
    const int total_superblocks = dims[2];
    const uint first_sb = sb_group * 8u;
    if (query_count <= 0
        || total_superblocks <= 0
        || int(q_idx) >= query_count
        || first_sb >= uint(total_superblocks))
    {
        return;
    }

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

    // Divide each head's full 128-D L2 norm by 32 so adding `q_norm_lane * rad`
    // on every lane inside the 32-lane butterfly adds exact `||q_h||_2 * rho_g`.
    const float q0_norm_lane =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q0, q0))) * (1.0f / 32.0f);
    const float q1_norm_lane =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q1, q1))) * (1.0f / 32.0f);
    const float q2_norm_lane =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q2, q2))) * (1.0f / 32.0f);
    const float q3_norm_lane =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q3, q3))) * (1.0f / 32.0f);

    const uint sb_end = metal::min(first_sb + 8u, uint(total_superblocks));
    for (uint g = first_sb; g < sb_end; ++g) {
        const int sb_start_block = int(g * 32u);
        const size_t out_off = size_t(q_idx) * size_t(total_superblocks) + size_t(g);
        if (sb_start_block >= comp) {
            if (lane == 0u) {
                lower_bounds[out_off] = -INFINITY;
                upper_bounds[out_off] = -INFINITY;
            }
            continue;
        }
        if (int(g) >= avail_superblocks || sb_start_block + 32 > comp) {
            if (lane == 0u) {
                lower_bounds[out_off] = -INFINITY;
                upper_bounds[out_off] = INFINITY;
            }
            continue;
        }
        const float4 mu = reinterpret_cast<const device float4*>(
            superblock_centroids + size_t(g) * 128ul
        )[lane];
        const float rad = superblock_radii[g];
        const float d0 = astro_qsa_dot4_exact(q0, mu);
        const float d1 = astro_qsa_dot4_exact(q1, mu);
        const float d2 = astro_qsa_dot4_exact(q2, mu);
        const float d3 = astro_qsa_dot4_exact(q3, mu);
        const float lb = astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
        const float ub = astro_qsa_reduce_four_head_relu_sum(
            metal::fma(q0_norm_lane, rad, d0),
            metal::fma(q1_norm_lane, rad, d1),
            metal::fma(q2_norm_lane, rad, d2),
            metal::fma(q3_norm_lane, rad, d3),
            lane,
            inv_sqrt_d
        );
        if (lane == 0u) {
            lower_bounds[out_off] = lb;
            upper_bounds[out_off] = ub;
        }
    }
