// Pass 1 of Exact Convex Branch-and-Bound QSA (issue #3575): evaluates `[1, Q, G]`
// float32 Jensen centroid lower bounds and tight single-L2-ball Cauchy-Schwarz
// upper bounds over `M = 32` super-blocks (`[1, 1, G_AVAIL, 128]` centroids +
// `[1, 1, G_AVAIL, 1]` conservative Euclidean radii).
//
// Processes up to 2 queries per simdgroup in explicit vector registers (`40`
// live scalar floats/thread, staying under Apple GPU's 48-GPR occupancy cliff
// with zero stack allocas) so centroid/radius reads are shared across query pairs.
//
// Grid: `[ceil(total_superblocks / 8) * 32, ceil(Q / 2), 1]`, threadgroup `[32, 1, 1]`.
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
    const uint q_pair = threadgroup_position_in_grid.y;
    const int query_count = dims[0];
    const int avail_superblocks = dims[1];
    const int total_superblocks = dims[2];
    const uint q0_idx = q_pair * 2u;
    const uint q1_idx = q0_idx + 1u;
    const uint first_sb = sb_group * 8u;
    if (query_count <= 0
        || total_superblocks <= 0
        || int(q0_idx) >= query_count
        || first_sb >= uint(total_superblocks))
    {
        return;
    }

    const bool has_q1 = int(q1_idx) < query_count;
    const int comp0 = complete_counts[q0_idx];
    const int comp1 = has_q1 ? complete_counts[q1_idx] : 0;

    float4 q0_h0;
    float4 q0_h1;
    float4 q0_h2;
    float4 q0_h3;
    astro_qsa_load_four_query_heads_128d<T>(
        queries,
        q0_idx,
        uint(query_count),
        lane,
        q0_h0,
        q0_h1,
        q0_h2,
        q0_h3
    );
    const float q0_n0 =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q0_h0, q0_h0))) * (1.0f / 32.0f);
    const float q0_n1 =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q0_h1, q0_h1))) * (1.0f / 32.0f);
    const float q0_n2 =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q0_h2, q0_h2))) * (1.0f / 32.0f);
    const float q0_n3 =
        metal::precise::sqrt(metal::simd_sum(metal::dot(q0_h3, q0_h3))) * (1.0f / 32.0f);

    float4 q1_h0 = float4(0.0f);
    float4 q1_h1 = float4(0.0f);
    float4 q1_h2 = float4(0.0f);
    float4 q1_h3 = float4(0.0f);
    float q1_n0 = 0.0f;
    float q1_n1 = 0.0f;
    float q1_n2 = 0.0f;
    float q1_n3 = 0.0f;
    if (has_q1) {
        astro_qsa_load_four_query_heads_128d<T>(
            queries,
            q1_idx,
            uint(query_count),
            lane,
            q1_h0,
            q1_h1,
            q1_h2,
            q1_h3
        );
        q1_n0 =
            metal::precise::sqrt(metal::simd_sum(metal::dot(q1_h0, q1_h0))) * (1.0f / 32.0f);
        q1_n1 =
            metal::precise::sqrt(metal::simd_sum(metal::dot(q1_h1, q1_h1))) * (1.0f / 32.0f);
        q1_n2 =
            metal::precise::sqrt(metal::simd_sum(metal::dot(q1_h2, q1_h2))) * (1.0f / 32.0f);
        q1_n3 =
            metal::precise::sqrt(metal::simd_sum(metal::dot(q1_h3, q1_h3))) * (1.0f / 32.0f);
    }

    const uint sb_end = metal::min(first_sb + 8u, uint(total_superblocks));
    for (uint g = first_sb; g < sb_end; ++g) {
        const int sb_start_block = int(g * 32u);
        const bool have_stats = int(g) < avail_superblocks;
        const bool full0 = have_stats && (sb_start_block + 32 <= comp0);
        const bool full1 = has_q1 && have_stats && (sb_start_block + 32 <= comp1);
        float4 mu = float4(0.0f);
        float rad = 0.0f;
        if (full0 || full1) {
            mu = reinterpret_cast<const device float4*>(
                superblock_centroids + size_t(g) * 128ul
            )[lane];
            rad = superblock_radii[g];
        }

        const size_t out0 = size_t(q0_idx) * size_t(total_superblocks) + size_t(g);
        if (sb_start_block >= comp0) {
            if (lane == 0u) {
                lower_bounds[out0] = -INFINITY;
                upper_bounds[out0] = -INFINITY;
            }
        } else if (!full0) {
            if (lane == 0u) {
                lower_bounds[out0] = -INFINITY;
                upper_bounds[out0] = INFINITY;
            }
        } else {
            const float d0 = astro_qsa_dot4_exact(q0_h0, mu);
            const float d1 = astro_qsa_dot4_exact(q0_h1, mu);
            const float d2 = astro_qsa_dot4_exact(q0_h2, mu);
            const float d3 = astro_qsa_dot4_exact(q0_h3, mu);
            const float lb = astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
            const float ub = astro_qsa_reduce_four_head_relu_sum(
                metal::fma(q0_n0, rad, d0),
                metal::fma(q0_n1, rad, d1),
                metal::fma(q0_n2, rad, d2),
                metal::fma(q0_n3, rad, d3),
                lane,
                inv_sqrt_d
            );
            if (lane == 0u) {
                lower_bounds[out0] = lb;
                upper_bounds[out0] = ub;
            }
        }

        if (has_q1) {
            const size_t out1 = size_t(q1_idx) * size_t(total_superblocks) + size_t(g);
            if (sb_start_block >= comp1) {
                if (lane == 0u) {
                    lower_bounds[out1] = -INFINITY;
                    upper_bounds[out1] = -INFINITY;
                }
            } else if (!full1) {
                if (lane == 0u) {
                    lower_bounds[out1] = -INFINITY;
                    upper_bounds[out1] = INFINITY;
                }
            } else {
                const float d0 = astro_qsa_dot4_exact(q1_h0, mu);
                const float d1 = astro_qsa_dot4_exact(q1_h1, mu);
                const float d2 = astro_qsa_dot4_exact(q1_h2, mu);
                const float d3 = astro_qsa_dot4_exact(q1_h3, mu);
                const float lb =
                    astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
                const float ub = astro_qsa_reduce_four_head_relu_sum(
                    metal::fma(q1_n0, rad, d0),
                    metal::fma(q1_n1, rad, d1),
                    metal::fma(q1_n2, rad, d2),
                    metal::fma(q1_n3, rad, d3),
                    lane,
                    inv_sqrt_d
                );
                if (lane == 0u) {
                    lower_bounds[out1] = lb;
                    upper_bounds[out1] = ub;
                }
            }
        }
    }
