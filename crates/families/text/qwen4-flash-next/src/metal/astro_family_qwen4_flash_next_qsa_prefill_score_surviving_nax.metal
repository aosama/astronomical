// Pass 3a (Metal 4 M5 NAX Tier) of Dual Query-Tile x Key-Superblock L2-Ball
// Convex Branch-and-Bound QSA Prefill (issue #3589): scores ONLY the surviving
// `[Q_TILE = 16, B_TILE = 32]` `(query_tile, superblock)` tiles using exact
// `matmul2d(16, 32, 128, false, true, false)` cooperative tensor ops reading
// `queries` at `query_offset` directly (`0` non-contiguous slice copies).
//
// Grid: `[total_superblocks * 32, T_q, 1]`, threadgroup `[32, 1, 1]`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries T
// @input block_keys T
// @input surviving_sbs int32_t may-be-small
// @input surviving_counts int32_t may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output candidate_scores float
// @template T typename
// @template H_IDX int
// @template D int
// @template Q_TILE int
// @compile-with T=bfloat16_t H_IDX=4 D=128 Q_TILE=16
// @contract qwen4_exp::sparse_attention_prefill_bnb::sparse_attention_prefill_bnb_tests
// @probe none, verified against flat NAX prefill QSA at model load (proven_sparse_attention_kernels)

    constexpr int B_TILE = 32;
    const uint lane = thread_index_in_simdgroup;
    const uint surv_idx = threadgroup_position_in_grid.x;
    const int tile_idx = int(threadgroup_position_in_grid.y);
    const int total_query_stride = dims[0];
    const int query_offset = dims[1];
    const int batch_query_count = dims[2];
    const int block_count = dims[3];
    const int total_superblocks = dims[4];
    const int local_q_base = tile_idx * Q_TILE;
    if (total_query_stride <= 0
        || batch_query_count <= 0
        || block_count <= 0
        || total_superblocks <= 0
        || local_q_base >= batch_query_count)
    {
        return;
    }

    const int raw_surv_count = surviving_counts[tile_idx];
    if (raw_surv_count <= 0 || surv_idx >= uint(raw_surv_count)) {
        return;
    }

    const int sb_id =
        surviving_sbs[size_t(tile_idx) * size_t(total_superblocks) + size_t(surv_idx)];
    const int block_base = sb_id * B_TILE;
    const int valid_queries = metal::min(Q_TILE, batch_query_count - local_q_base);
    const int valid_blocks = metal::max(0, metal::min(B_TILE, block_count - block_base));
    const int global_q_base = query_offset + local_q_base;

    threadgroup int tile_complete_counts[Q_TILE];
    if (int(lane) < valid_queries) {
        tile_complete_counts[lane] = complete_counts[global_q_base + int(lane)];
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    const size_t cand_row_stride = size_t(total_superblocks) * 32ul;
    const size_t cand_col_base = size_t(surv_idx) * 32ul;

    if (valid_blocks <= 0) {
        for (uint flat_idx = lane; flat_idx < uint(valid_queries * B_TILE); flat_idx += 32u) {
            const int lq = int(flat_idx) / B_TILE;
            const int lb = int(flat_idx) % B_TILE;
            candidate_scores[size_t(local_q_base + lq) * cand_row_stride + cand_col_base + size_t(lb)] =
                -INFINITY;
        }
        return;
    }

    using namespace mpp::tensor_ops;
    constexpr auto dot_descriptor = matmul2d_descriptor(
        Q_TILE, B_TILE, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dot_descriptor, execution_simdgroup> dot_operation;

    auto key_tile_view = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        (device T*)block_keys + long(block_base) * long(D),
        dextents<int32_t, 2>(D, valid_blocks));
    auto score_accumulator = dot_operation.template get_destination_cooperative_tensor<
        tensor<device T, dextents<int32_t, 2>, tensor_inline>,
        decltype(key_tile_view),
        float>();
    #pragma clang loop unroll(full)
    for (ushort elem_idx = 0; elem_idx < score_accumulator.get_capacity(); ++elem_idx) {
        score_accumulator[elem_idx] = 0.0f;
    }

    #pragma clang loop unroll(full)
    for (int head_idx = 0; head_idx < H_IDX; ++head_idx) {
        const long q_head_off =
            (long(head_idx) * long(total_query_stride) + long(global_q_base)) * long(D);
        auto query_tile_view = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
            (device T*)queries + q_head_off,
            dextents<int32_t, 2>(D, valid_queries));
        auto head_dot_tile = dot_operation.template get_destination_cooperative_tensor<
            decltype(query_tile_view),
            decltype(key_tile_view),
            float>();
        dot_operation.run(query_tile_view, key_tile_view, head_dot_tile);
        #pragma clang loop unroll(full)
        for (ushort elem_idx = 0; elem_idx < score_accumulator.get_capacity(); ++elem_idx) {
            const float dot_val = head_dot_tile[elem_idx];
            score_accumulator[elem_idx] += (dot_val > 0.0f) ? dot_val : 0.0f;
        }
    }

    #pragma clang loop unroll(full)
    for (ushort elem_idx = 0; elem_idx < score_accumulator.get_capacity(); ++elem_idx) {
        if (score_accumulator.is_valid_element(elem_idx)) {
            const auto coord = score_accumulator.get_multidimensional_index(elem_idx);
            const int local_block = int(coord[0]);
            const int local_query = int(coord[1]);
            if (local_query < valid_queries && local_block < B_TILE) {
                const int global_block = block_base + local_block;
                const bool valid =
                    (local_block < valid_blocks) && (global_block < tile_complete_counts[local_query]);
                const float sc = valid ? (score_accumulator[elem_idx] * inv_sqrt_d) : -INFINITY;
                candidate_scores[size_t(local_q_base + local_query) * cand_row_stride
                    + cand_col_base + size_t(local_block)] = sc;
            }
        }
    }
