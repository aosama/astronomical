// Fused sparse-attention indexer block scoring for Qwen4 / Flash-Next:
// sum_h(max(products[h, q, b], 0)) * inv_sqrt_d with causal -INFINITY mask
// for incomplete blocks (b >= complete_counts[q]).
//
// Replaces 6 MLX primitives (Maximum, Sum, MultiplyScalar, Arange, Less,
// Select) over [1, H_IDX, Q, B] float32 with one coalesced pass.
//
// @input products float
// @input complete_counts int32_t may-be-small
// @input inv_sqrt_d float scalar
// @output block_scores float
// @template H_IDX int
// @template Q int
// @template B int
// @compile-with H_IDX=4 Q=512 B=1024
// @compile-with H_IDX=4 Q=4 B=16
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint block_index = thread_position_in_grid.x;
    const uint query_index = thread_position_in_grid.y;
    const uint output_offset = query_index * uint(B) + block_index;
    if (int(block_index) >= complete_counts[query_index]) {
        block_scores[output_offset] = -INFINITY;
        return;
    }
    const uint head_stride = uint(Q) * uint(B);
    float score_sum = 0.0f;
    for (uint head_index = 0; head_index < uint(H_IDX); ++head_index) {
        const float dot_product = products[head_index * head_stride + output_offset];
        score_sum += (dot_product > 0.0f) ? dot_product : 0.0f;
    }
    block_scores[output_offset] = score_sum * inv_sqrt_d;
