// Direct bfloat16-to-float32 sparse-attention indexer block scoring for Qwen 4
// and Flash-Next decode/verify windows (dispatched for `Q <= 4`).
//
// Reads `block_keys` in bfloat16 directly without materializing a float32 copy
// of the full `[1, 1, B, D]` block-key table or the `[1, H_IDX, Q, B]` product
// tensor: each 32-lane simdgroup owns one block `b`, loads `block_keys[b]` once
// into registers, and scores every query row and indexer head in float32.
//
// @input queries T
// @input block_keys T
// @input complete_counts int32_t may-be-small
// @input block_count_input int32_t always-small
// @input inv_sqrt_d float scalar
// @output block_scores float
// @template T typename
// @template H_IDX int
// @template D int
// @compile-with T=bfloat16_t H_IDX=4 D=128
// @compile-with T=bfloat16_t H_IDX=4 D=64
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint block_index = thread_position_in_grid.y;
    const int block_count = block_count_input[0];
    if (int(block_index) >= block_count) {
        return;
    }

    const int query_count = queries_shape[2];
    const uint key_base = block_index * uint(D) + lane * ELEMS;
    float key_values[ELEMS];
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        key_values[e] = float(block_keys[key_base + e]);
    }

    for (int q = 0; q < query_count; ++q) {
        const uint output_offset = uint(q) * uint(block_count) + block_index;
        if (int(block_index) >= complete_counts[q]) {
            if (lane == 0u) {
                block_scores[output_offset] = -INFINITY;
            }
            continue;
        }
        float score_sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < H_IDX; ++h) {
            const uint query_base = uint((h * query_count + q) * D) + lane * ELEMS;
            float partial_dot = 0.0f;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                partial_dot = metal::fma(float(queries[query_base + e]), key_values[e], partial_dot);
            }
            const float dot = metal::simd_sum(partial_dot);
            score_sum += (dot > 0.0f) ? dot : 0.0f;
        }
        if (lane == 0u) {
            block_scores[output_offset] = score_sum * inv_sqrt_d;
        }
    }
