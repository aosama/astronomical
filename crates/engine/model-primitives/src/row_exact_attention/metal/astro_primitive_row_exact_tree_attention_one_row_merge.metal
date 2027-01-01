// Single-row fast path for the second pass of row-exact tree attention:
// merges compact [kv_heads, QUERY_GROUP, chunk_count, 256] partials in chunk
// order across eight threadgroups per query head (32 output dimensions = one
// coalesced 128-byte cache line per simdgroup) so all GPU cores stay saturated
// and read chunk partials while still hot in SLC (issue #2651).
//
// @input chunk_outputs float
// @input chunk_maxima float
// @input chunk_sums float
// @output attended T
// @template T typename
// @template QUERY_GROUP int
// @compile-with T=bfloat16_t QUERY_GROUP=4
// @compile-with T=float16_t QUERY_GROUP=4
// @compile-with T=bfloat16_t QUERY_GROUP=6
// @compile-with T=float16_t QUERY_GROUP=6
// @compile-with T=bfloat16_t QUERY_GROUP=8
// @compile-with T=bfloat16_t QUERY_GROUP=16
// @contract direct_mlx::qwen3_5::row_exact_tree_attention
// @probe none, no capability probe exists for it yet

    const uint lane = thread_index_in_simdgroup;
    const int query_vector = threadgroup_position_in_grid.x;
    const int key_value_head = threadgroup_position_in_grid.y;
    const int slice_index = threadgroup_position_in_grid.z;
    const int chunk_count = chunk_maxima_shape[2];
    const int head = key_value_head * QUERY_GROUP + query_vector;
    const int dimension_index = slice_index * 32 + int(lane);
    const size_t vector_base = ((size_t)key_value_head * QUERY_GROUP + query_vector) * chunk_count;

    float merged_maximum = -INFINITY;
    float merged_sum = 0.0f;
    float merged_output = 0.0f;
    for (int chunk = 0; chunk < chunk_count; ++chunk) {
        const size_t partial_row = vector_base + chunk;
        const float chunk_maximum = chunk_maxima[partial_row];
        if (chunk_maximum == -INFINITY) {
            continue;
        }
        const float next_maximum = max(merged_maximum, chunk_maximum);
        const float merged_scale = fast::exp2(merged_maximum - next_maximum);
        const float chunk_scale = fast::exp2(chunk_maximum - next_maximum);
        merged_sum = merged_sum * merged_scale + chunk_sums[partial_row] * chunk_scale;
        merged_output = merged_output * merged_scale
            + chunk_outputs[partial_row * 256 + dimension_index] * chunk_scale;
        merged_maximum = next_maximum;
    }
    attended[(size_t)head * 256 + dimension_index] = T(merged_output / merged_sum);
