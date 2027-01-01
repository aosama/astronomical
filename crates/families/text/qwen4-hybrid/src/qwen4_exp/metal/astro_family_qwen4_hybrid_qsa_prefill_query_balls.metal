// Pass 0 of Dual Query-Tile x Key-Superblock L2-Ball Convex Branch-and-Bound
// QSA Prefill (issue #3589): computes `[1, 4, T_q, 128]` float32 query-tile
// centroids `nu_{h,t}`, `[1, 4, T_q]` conservative centroid norms `||nu_{h,t}||_2`,
// and `[1, 4, T_q]` conservative Euclidean radii `r_{h,t}` for consecutive
// query tiles of `Q_TILE = 16` rows starting at `query_offset`, reading the
// full `[1, 4, total_queries, 128]` buffer directly without non-contiguous
// slicing copies (`0` SRAM, `0` barriers, `0` stack allocas).
//
// Grid: `[32, T_q, 4]`, threadgroup `[32, 1, 1]`.
//
// @input queries T
// @input dims int32_t always-small
// @output query_centroids float
// @output query_centroid_norms float
// @output query_radii float
// @template T typename
// @template Q_TILE int
// @compile-with T=bfloat16_t Q_TILE=16
// @contract qwen4_exp::sparse_attention_prefill_bnb::sparse_attention_prefill_bnb_tests
// @probe none, verified against flat prefill QSA at model load (proven_sparse_attention_kernels)

    const uint lane = thread_position_in_threadgroup.x;
    const int tile_idx = int(threadgroup_position_in_grid.y);
    const int head_idx = int(threadgroup_position_in_grid.z);
    const int total_query_stride = dims[0];
    const int query_offset = dims[1];
    const int batch_query_count = dims[2];
    const int tile_count = dims[3];
    const int local_q_base = tile_idx * Q_TILE;
    if (total_query_stride <= 0
        || batch_query_count <= 0
        || tile_count <= 0
        || tile_idx >= tile_count
        || local_q_base >= batch_query_count)
    {
        return;
    }

    const int valid_queries = metal::min(Q_TILE, batch_query_count - local_q_base);
    const int global_q_base = query_offset + local_q_base;
    const device vec<T, 4>* queries_vec = reinterpret_cast<const device vec<T, 4>*>(queries);
    const size_t head_base_vecs = size_t(head_idx) * size_t(total_query_stride) * 32ul;

    float4 sum_vec = float4(0.0f);
    for (int q_local = 0; q_local < valid_queries; ++q_local) {
        const vec<T, 4> raw_q =
            queries_vec[head_base_vecs + size_t(global_q_base + q_local) * 32ul + size_t(lane)];
        sum_vec += float4(float(raw_q[0]), float(raw_q[1]), float(raw_q[2]), float(raw_q[3]));
    }
    const float4 centroid_vec = sum_vec * (1.0f / float(valid_queries));

    const size_t scalar_out_idx = size_t(head_idx) * size_t(tile_count) + size_t(tile_idx);
    reinterpret_cast<device float4*>(query_centroids)[scalar_out_idx * 32ul + size_t(lane)] =
        centroid_vec;

    const float centroid_norm_sq = metal::simd_sum(metal::dot(centroid_vec, centroid_vec));
    const float conservative_centroid_norm =
        metal::precise::sqrt(centroid_norm_sq) * 1.0005f + 1e-5f;

    float max_distance = 0.0f;
    for (int q_local = 0; q_local < valid_queries; ++q_local) {
        const vec<T, 4> raw_q =
            queries_vec[head_base_vecs + size_t(global_q_base + q_local) * 32ul + size_t(lane)];
        const float4 q_vec =
            float4(float(raw_q[0]), float(raw_q[1]), float(raw_q[2]), float(raw_q[3]));
        const float4 diff = q_vec - centroid_vec;
        const float dist = metal::precise::sqrt(metal::simd_sum(metal::dot(diff, diff)));
        max_distance = metal::max(max_distance, dist);
    }

    if (lane == 0u) {
        query_centroid_norms[scalar_out_idx] = conservative_centroid_norm;
        query_radii[scalar_out_idx] = max_distance * 1.0005f + 1e-5f;
    }
