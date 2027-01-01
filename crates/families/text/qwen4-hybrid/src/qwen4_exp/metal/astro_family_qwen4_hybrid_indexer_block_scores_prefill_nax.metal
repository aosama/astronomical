// M5 NAX matrix-unit fused prefill sparse-attention indexer block scoring for
// Qwen 4 and Flash-Next (`Q > 4`, `H_IDX = 4`, `D = 64 | 128`, issue #3092).
//
// Why this kernel replaces the float32 `Matmul` + `indexer_block_scores` pair:
// 1. `indexer_block_scores_direct` is register-resident for `Q <= 4`, so
//    prefill previously cast `queries` and `block_keys` to float32, ran a
//    4-head float32 GEMM writing a `[1, 4, Q, B]` transient tensor (150.9 MiB
//    at `Q = 2048, B = 1024`; 604 MiB at 64K), and then read it back to apply
//    ReLU, head sum, scale, and causal `-INFINITY` masking (`~2.5 ms/layer`).
// 2. Each 32-lane `execution_simdgroup` owns one `(Q_TILE, B_TILE)` output
//    tile with only `Q_TILE * 4` bytes of SRAM for `complete_counts` and zero
//    `threadgroup_barrier`s, reading bfloat16 `queries` and `block_keys`
//    straight from device memory via `tensor_inline`, accumulating each head's
//    `Q_TILE x B_TILE` dot product into float32 registers via exact-precision
//    NAX `matmul2d`, applying ReLU + head sum in registers, and writing only
//    the masked `[1, Q, B]` float32 `block_scores`.
// 3. Tiles whose `b_base >= max(complete_counts[q_base .. q_base + valid_q])`
//    skip all `H_IDX` matrix-unit multiplies and emit `-INFINITY` directly.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries T
// @input block_keys T
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output block_scores float
// @template T typename
// @template H_IDX int
// @template D int
// @template Q_TILE int
// @template B_TILE int
// @compile-with T=bfloat16_t H_IDX=4 D=128 Q_TILE=32 B_TILE=32
// @compile-with T=bfloat16_t H_IDX=4 D=64 Q_TILE=32 B_TILE=32
// @compile-with T=bfloat16_t H_IDX=4 D=128 Q_TILE=16 B_TILE=32
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with composed float32 block scoring when it loads (proven_sparse_attention_kernels)

    const uint lane = thread_index_in_simdgroup;
    const int query_count = dims[0];
    const int block_count = dims[1];
    const int block_base = int(threadgroup_position_in_grid.x) * B_TILE;
    const int query_base = int(threadgroup_position_in_grid.y) * Q_TILE;
    if (query_base >= query_count || block_base >= block_count) {
        return;
    }

    const int valid_queries = metal::min(Q_TILE, query_count - query_base);
    const int valid_blocks = metal::min(B_TILE, block_count - block_base);

    // Stage complete_counts for this tile's queries in Q_TILE * 4 bytes of SRAM
    // (up to 128 bytes for Q_TILE <= 32) so masked writeback avoids extra device
    // reads without affecting threadgroup occupancy.
    threadgroup int tile_complete_counts[Q_TILE];
    const int lane_complete_count =
        (int(lane) < valid_queries) ? complete_counts[query_base + int(lane)] : 0;
    if (int(lane) < valid_queries) {
        tile_complete_counts[lane] = lane_complete_count;
    }
    const int max_complete_count = metal::simd_max(lane_complete_count);

    // Causal early-out: every block in this tile lies past every query's
    // complete-block boundary, so skip all matrix-unit dot products.
    if (block_base >= max_complete_count) {
        const uint total_cells = uint(valid_queries * valid_blocks);
        for (uint flat_index = lane; flat_index < total_cells; flat_index += 32u) {
            const int local_query = int(flat_index) / valid_blocks;
            const int local_block = int(flat_index) % valid_blocks;
            const long output_offset =
                long(query_base + local_query) * long(block_count) + long(block_base + local_block);
            block_scores[output_offset] = -INFINITY;
        }
        return;
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    // Keep relaxed_precision = false so bfloat16 -> float32 accumulation
    // preserves block-ranking accuracy against MLX's float32 reference GEMM.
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
    for (ushort element_index = 0; element_index < score_accumulator.get_capacity();
         ++element_index) {
        score_accumulator[element_index] = 0.0f;
    }

    #pragma clang loop unroll(full)
    for (int head_index = 0; head_index < H_IDX; ++head_index) {
        const long query_head_offset =
            (long(head_index) * long(query_count) + long(query_base)) * long(D);
        auto query_tile_view = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
            (device T*)queries + query_head_offset,
            dextents<int32_t, 2>(D, valid_queries));
        auto head_dot_tile = dot_operation.template get_destination_cooperative_tensor<
            decltype(query_tile_view),
            decltype(key_tile_view),
            float>();
        dot_operation.run(query_tile_view, key_tile_view, head_dot_tile);
        #pragma clang loop unroll(full)
        for (ushort element_index = 0; element_index < score_accumulator.get_capacity();
             ++element_index) {
            const float dot_product = head_dot_tile[element_index];
            score_accumulator[element_index] += (dot_product > 0.0f) ? dot_product : 0.0f;
        }
    }

    #pragma clang loop unroll(full)
    for (ushort element_index = 0; element_index < score_accumulator.get_capacity();
         ++element_index) {
        if (score_accumulator.is_valid_element(element_index)) {
            const auto tile_coordinate = score_accumulator.get_multidimensional_index(element_index);
            const int local_block = int(tile_coordinate[0]);
            const int local_query = int(tile_coordinate[1]);
            if (local_query < valid_queries && local_block < valid_blocks) {
                const int global_block = block_base + local_block;
                const int query_complete_count = tile_complete_counts[local_query];
                const float masked_score = (global_block < query_complete_count)
                    ? (score_accumulator[element_index] * inv_sqrt_d)
                    : -INFINITY;
                const long output_offset =
                    long(query_base + local_query) * long(block_count) + long(global_block);
                block_scores[output_offset] = masked_score;
            }
        }
    }
