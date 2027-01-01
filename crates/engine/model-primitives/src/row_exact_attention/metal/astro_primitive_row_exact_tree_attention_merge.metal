// The third pass of row-exact tree attention: merges a row's shared-prefix
// chunk partials followed by its ancestor-tail chunk partials in exact chunk
// order (issue #2917), using coalesced float4 loads and vec<T, 4> stores.
//
// @input prefix_outputs float
// @input prefix_maxima float
// @input prefix_sums float
// @input tail_outputs float
// @input tail_maxima float
// @input tail_sums float
// @input context_length int32_t always-small
// @input chain_lengths int32_t may-be-small
// @input prefix_chunk_count_input int32_t always-small
// @output attended T
// @template T typename
// @template QUERY_GROUP int
// @template CHUNK_KEYS int
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=512
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=512
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=1024
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=256
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=512
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=512
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=1024
// @contract direct_mlx::qwen3_5::row_exact_tree_attention
// @probe none, no capability probe exists for it yet

    const uint lane = thread_index_in_simdgroup;
    const int query_vector = int(threadgroup_position_in_grid.x);
    const int key_value_head = int(threadgroup_position_in_grid.y);
    const int row_count = chain_lengths_shape[0];
    const int prefix_chunk_count = prefix_chunk_count_input[0];
    const int prefix_stride_chunks = prefix_maxima_shape[1];
    const int tail_stride_chunks = tail_maxima_shape[1];
    const int padded_vectors = tail_maxima_shape[2];
    const int tree_row = query_vector / QUERY_GROUP;
    const int head = key_value_head * QUERY_GROUP + query_vector % QUERY_GROUP;
    const int seen_keys = context_length[0] + chain_lengths[tree_row];
    const int own_chunk_count = (seen_keys + CHUNK_KEYS - 1) / CHUNK_KEYS;
    const int own_prefix_chunks = min(own_chunk_count, prefix_chunk_count);
    const int own_tail_chunks = max(0, own_chunk_count - prefix_chunk_count);
    const int lower_half_offset = int(lane) * 4;
    const int upper_half_offset = 128 + lower_half_offset;

    float merged_maximum = -INFINITY;
    float merged_sum = 0.0f;
    float4 lower_half_output = float4(0.0f);
    float4 upper_half_output = float4(0.0f);

    for (int chunk = 0; chunk < own_prefix_chunks; ++chunk) {
        const size_t partial_row = ((size_t)key_value_head * prefix_stride_chunks + chunk)
            * padded_vectors + query_vector;
        const float chunk_maximum = prefix_maxima[partial_row];
        if (chunk_maximum == -INFINITY) {
            continue;
        }
        const float next_maximum = max(merged_maximum, chunk_maximum);
        const float merged_scale = fast::exp2(merged_maximum - next_maximum);
        const float chunk_scale = fast::exp2(chunk_maximum - next_maximum);
        merged_sum = merged_sum * merged_scale + prefix_sums[partial_row] * chunk_scale;
        const device float* row_base = prefix_outputs + partial_row * 256;
        lower_half_output = lower_half_output * merged_scale
            + *(const device float4*)(row_base + lower_half_offset) * chunk_scale;
        upper_half_output = upper_half_output * merged_scale
            + *(const device float4*)(row_base + upper_half_offset) * chunk_scale;
        merged_maximum = next_maximum;
    }

    for (int local_chunk = 0; local_chunk < own_tail_chunks; ++local_chunk) {
        const size_t partial_row = ((size_t)key_value_head * tail_stride_chunks + local_chunk)
            * padded_vectors + query_vector;
        const float chunk_maximum = tail_maxima[partial_row];
        if (chunk_maximum == -INFINITY) {
            continue;
        }
        const float next_maximum = max(merged_maximum, chunk_maximum);
        const float merged_scale = fast::exp2(merged_maximum - next_maximum);
        const float chunk_scale = fast::exp2(chunk_maximum - next_maximum);
        merged_sum = merged_sum * merged_scale + tail_sums[partial_row] * chunk_scale;
        const device float* row_base = tail_outputs + partial_row * 256;
        lower_half_output = lower_half_output * merged_scale
            + *(const device float4*)(row_base + lower_half_offset) * chunk_scale;
        upper_half_output = upper_half_output * merged_scale
            + *(const device float4*)(row_base + upper_half_offset) * chunk_scale;
        merged_maximum = next_maximum;
    }

    device T* destination = attended + ((size_t)head * row_count + tree_row) * 256;
    *(device vec<T, 4>*)(destination + lower_half_offset) = vec<T, 4>(
        T(lower_half_output.x / merged_sum),
        T(lower_half_output.y / merged_sum),
        T(lower_half_output.z / merged_sum),
        T(lower_half_output.w / merged_sum));
    *(device vec<T, 4>*)(destination + upper_half_offset) = vec<T, 4>(
        T(upper_half_output.x / merged_sum),
        T(upper_half_output.y / merged_sum),
        T(upper_half_output.z / merged_sum),
        T(upper_half_output.w / merged_sum));
