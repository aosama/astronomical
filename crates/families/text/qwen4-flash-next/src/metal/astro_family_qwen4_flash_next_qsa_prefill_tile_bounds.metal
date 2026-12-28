// Pass 1 of Dual Query-Tile x Key-Superblock L2-Ball Convex Branch-and-Bound
// QSA Prefill (issue #3589): evaluates `[1, T_q, G]` centroid anchor proxy
// scores `C(t, g)` and certified dual-L2-ball upper bounds `U(t, g)` across
// all `16 x 32 = 512` query-block pairs per `(query_tile, superblock)`:
//
//   U(t, g) = sum_{h=0}^3 s * ReLU(<nu_{h,t}, mu_g> + ||nu_{h,t}||_2 * rho_g
//                                 + r_{h,t} * (||mu_g||_2 + rho_g))
//
// Grid: `[ceil(total_superblocks / 8) * 32, ceil(T_q / 2), 1]`, threadgroup `[32, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input query_centroids float
// @input query_centroid_norms float may-be-small
// @input query_radii float may-be-small
// @input superblock_centroids float
// @input superblock_radii float may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output tile_center_scores float
// @output tile_upper_bounds float
// @template Q_TILE int
// @compile-with Q_TILE=16
// @contract qwen4_exp::sparse_attention_prefill_bnb::sparse_attention_prefill_bnb_tests
// @probe none, verified against flat prefill QSA at model load (proven_sparse_attention_kernels)

    const uint lane = thread_position_in_threadgroup.x;
    const uint sb_group = threadgroup_position_in_grid.x;
    const uint tile_pair = threadgroup_position_in_grid.y;
    const int query_offset = dims[0];
    const int batch_query_count = dims[1];
    const int tile_count = dims[2];
    const int avail_superblocks = dims[3];
    const int total_superblocks = dims[4];
    const int t0 = int(tile_pair * 2u);
    const int t1 = t0 + 1;
    const uint first_sb = sb_group * 8u;
    if (batch_query_count <= 0
        || tile_count <= 0
        || total_superblocks <= 0
        || t0 >= tile_count
        || first_sb >= uint(total_superblocks))
    {
        return;
    }

    const bool has_t1 = t1 < tile_count;
    const int q0_local = t0 * Q_TILE;
    const int q0_valid = metal::min(Q_TILE, batch_query_count - q0_local);
    const int c0_lane = (int(lane) < q0_valid)
        ? complete_counts[query_offset + q0_local + int(lane)]
        : complete_counts[query_offset + q0_local];
    const int min_comp0 = metal::simd_min(c0_lane);
    const int max_comp0 = metal::simd_max(c0_lane);

    int min_comp1 = 0;
    int max_comp1 = 0;
    if (has_t1) {
        const int q1_local = t1 * Q_TILE;
        const int q1_valid = metal::min(Q_TILE, batch_query_count - q1_local);
        const int c1_lane = (int(lane) < q1_valid)
            ? complete_counts[query_offset + q1_local + int(lane)]
            : complete_counts[query_offset + q1_local];
        min_comp1 = metal::simd_min(c1_lane);
        max_comp1 = metal::simd_max(c1_lane);
    }

    const device float4* q_cent_vec = reinterpret_cast<const device float4*>(query_centroids);
    const size_t head_tile_stride = size_t(tile_count);

    const float4 nu0_h0 = q_cent_vec[(0ul * head_tile_stride + size_t(t0)) * 32ul + size_t(lane)];
    const float4 nu0_h1 = q_cent_vec[(1ul * head_tile_stride + size_t(t0)) * 32ul + size_t(lane)];
    const float4 nu0_h2 = q_cent_vec[(2ul * head_tile_stride + size_t(t0)) * 32ul + size_t(lane)];
    const float4 nu0_h3 = q_cent_vec[(3ul * head_tile_stride + size_t(t0)) * 32ul + size_t(lane)];
    const float nn0_h0 = query_centroid_norms[0ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float nn0_h1 = query_centroid_norms[1ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float nn0_h2 = query_centroid_norms[2ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float nn0_h3 = query_centroid_norms[3ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float qr0_h0 = query_radii[0ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float qr0_h1 = query_radii[1ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float qr0_h2 = query_radii[2ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);
    const float qr0_h3 = query_radii[3ul * head_tile_stride + size_t(t0)] * (1.0f / 32.0f);

    float4 nu1_h0 = float4(0.0f), nu1_h1 = float4(0.0f), nu1_h2 = float4(0.0f), nu1_h3 = float4(0.0f);
    float nn1_h0 = 0.0f, nn1_h1 = 0.0f, nn1_h2 = 0.0f, nn1_h3 = 0.0f;
    float qr1_h0 = 0.0f, qr1_h1 = 0.0f, qr1_h2 = 0.0f, qr1_h3 = 0.0f;
    if (has_t1) {
        nu1_h0 = q_cent_vec[(0ul * head_tile_stride + size_t(t1)) * 32ul + size_t(lane)];
        nu1_h1 = q_cent_vec[(1ul * head_tile_stride + size_t(t1)) * 32ul + size_t(lane)];
        nu1_h2 = q_cent_vec[(2ul * head_tile_stride + size_t(t1)) * 32ul + size_t(lane)];
        nu1_h3 = q_cent_vec[(3ul * head_tile_stride + size_t(t1)) * 32ul + size_t(lane)];
        nn1_h0 = query_centroid_norms[0ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        nn1_h1 = query_centroid_norms[1ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        nn1_h2 = query_centroid_norms[2ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        nn1_h3 = query_centroid_norms[3ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        qr1_h0 = query_radii[0ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        qr1_h1 = query_radii[1ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        qr1_h2 = query_radii[2ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
        qr1_h3 = query_radii[3ul * head_tile_stride + size_t(t1)] * (1.0f / 32.0f);
    }

    const uint sb_end = metal::min(first_sb + 8u, uint(total_superblocks));
    for (uint g = first_sb; g < sb_end; ++g) {
        const int sb_start_block = int(g * 32u);
        const bool have_stats = int(g) < avail_superblocks;
        const bool full0 = have_stats && (sb_start_block + 32 <= min_comp0);
        const bool full1 = has_t1 && have_stats && (sb_start_block + 32 <= min_comp1);

        float4 mu = float4(0.0f);
        float rho = 0.0f;
        float mu_plus_rho = 0.0f;
        if (full0 || full1) {
            mu = reinterpret_cast<const device float4*>(
                superblock_centroids + size_t(g) * 128ul
            )[lane];
            rho = superblock_radii[g];
            const float mu_norm =
                metal::precise::sqrt(metal::simd_sum(metal::dot(mu, mu))) * 1.0005f + 1e-5f;
            mu_plus_rho = mu_norm + rho;
        }

        const size_t out0 = size_t(t0) * size_t(total_superblocks) + size_t(g);
        if (sb_start_block >= max_comp0) {
            if (lane == 0u) {
                tile_center_scores[out0] = -INFINITY;
                tile_upper_bounds[out0] = -INFINITY;
            }
        } else if (!full0) {
            if (lane == 0u) {
                tile_center_scores[out0] = -INFINITY;
                tile_upper_bounds[out0] = INFINITY;
            }
        } else {
            const float d0 = astro_qsa_dot4_exact(nu0_h0, mu);
            const float d1 = astro_qsa_dot4_exact(nu0_h1, mu);
            const float d2 = astro_qsa_dot4_exact(nu0_h2, mu);
            const float d3 = astro_qsa_dot4_exact(nu0_h3, mu);
            const float center_sc =
                astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
            const float ub_raw = astro_qsa_reduce_four_head_relu_sum(
                d0 + nn0_h0 * rho + qr0_h0 * mu_plus_rho,
                d1 + nn0_h1 * rho + qr0_h1 * mu_plus_rho,
                d2 + nn0_h2 * rho + qr0_h2 * mu_plus_rho,
                d3 + nn0_h3 * rho + qr0_h3 * mu_plus_rho,
                lane,
                inv_sqrt_d
            );
            if (lane == 0u) {
                tile_center_scores[out0] = center_sc;
                tile_upper_bounds[out0] = ub_raw * 1.0005f + 2e-5f;
            }
        }

        if (has_t1) {
            const size_t out1 = size_t(t1) * size_t(total_superblocks) + size_t(g);
            if (sb_start_block >= max_comp1) {
                if (lane == 0u) {
                    tile_center_scores[out1] = -INFINITY;
                    tile_upper_bounds[out1] = -INFINITY;
                }
            } else if (!full1) {
                if (lane == 0u) {
                    tile_center_scores[out1] = -INFINITY;
                    tile_upper_bounds[out1] = INFINITY;
                }
            } else {
                const float d0 = astro_qsa_dot4_exact(nu1_h0, mu);
                const float d1 = astro_qsa_dot4_exact(nu1_h1, mu);
                const float d2 = astro_qsa_dot4_exact(nu1_h2, mu);
                const float d3 = astro_qsa_dot4_exact(nu1_h3, mu);
                const float center_sc =
                    astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
                const float ub_raw = astro_qsa_reduce_four_head_relu_sum(
                    d0 + nn1_h0 * rho + qr1_h0 * mu_plus_rho,
                    d1 + nn1_h1 * rho + qr1_h1 * mu_plus_rho,
                    d2 + nn1_h2 * rho + qr1_h2 * mu_plus_rho,
                    d3 + nn1_h3 * rho + qr1_h3 * mu_plus_rho,
                    lane,
                    inv_sqrt_d
                );
                if (lane == 0u) {
                    tile_center_scores[out1] = center_sc;
                    tile_upper_bounds[out1] = ub_raw * 1.0005f + 2e-5f;
                }
            }
        }
    }
