// Merges shared-prefix and ancestor-tail chunk partials from quantized
// `astro_decoder_state_cache` attention in exact chunk order and optionally
// fuses the orthonormal inverse `FWHT-D` (`INVERSE_HADAMARD = 1`) before
// writing `[1, query_heads, query_count, D]` output (issue #3176).
//
// @header astro_primitive_quantized_kv_codec.h
// @input prefix_out float
// @input prefix_m float
// @input prefix_l float
// @input tail_out float
// @input tail_m float
// @input tail_l float
// @input context_length_input int32_t always-small
// @input chain_lengths int32_t may-be-small
// @input prefix_chunk_count_input int32_t always-small
// @output attended T
// @template T typename
// @template QUERY_GROUP int
// @template D int
// @template CHUNK_KEYS int
// @template INVERSE_HADAMARD int
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 CHUNK_KEYS=256 INVERSE_HADAMARD=0
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 CHUNK_KEYS=1024 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t QUERY_GROUP=8 D=256 CHUNK_KEYS=512 INVERSE_HADAMARD=1
// @compile-with T=float16_t QUERY_GROUP=6 D=128 CHUNK_KEYS=256 INVERSE_HADAMARD=1
// @compile-with T=float QUERY_GROUP=4 D=64 CHUNK_KEYS=256 INVERSE_HADAMARD=1
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

    constexpr uint ELEMS = uint(D) / 32u;
    const uint lane = thread_position_in_threadgroup.x;
    const int query_vector = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int row_count = chain_lengths_shape[0];
    const int prefix_chunk_count = prefix_chunk_count_input[0];
    const int prefix_stride_chunks = prefix_m_shape[1];
    const int tail_stride_chunks = tail_m_shape[1];
    const int vector_count = tail_m_shape[2];
    const int tree_row = query_vector / QUERY_GROUP;
    const int head = kv_head * QUERY_GROUP + (query_vector % QUERY_GROUP);
    const int seen_keys = context_length_input[0] + chain_lengths[tree_row];
    const int own_chunk_count = (seen_keys + CHUNK_KEYS - 1) / CHUNK_KEYS;
    const int own_prefix_chunks = min(own_chunk_count, prefix_chunk_count);
    const int own_tail_chunks = max(0, own_chunk_count - prefix_chunk_count);
    const uint elem_base = lane * ELEMS;

    float merged_m = -INFINITY;
    float merged_l = 0.0f;
    float merged_acc[ELEMS];
#pragma clang loop unroll(full)
    for (uint e = 0u; e < ELEMS; ++e) {
        merged_acc[e] = 0.0f;
    }

    for (int chunk = 0; chunk < own_prefix_chunks; ++chunk) {
        const size_t partial_row =
            ((size_t)kv_head * prefix_stride_chunks + chunk) * vector_count + query_vector;
        const float chunk_m = prefix_m[partial_row];
        if (chunk_m == -INFINITY) {
            continue;
        }
        const float next_m = max(merged_m, chunk_m);
        const float merged_scale = (merged_m == -INFINITY) ? 0.0f : metal::fast::exp2(merged_m - next_m);
        const float chunk_scale = metal::fast::exp2(chunk_m - next_m);
        merged_l = merged_l * merged_scale + prefix_l[partial_row] * chunk_scale;
        const device float* row_base = prefix_out + partial_row * uint(D) + elem_base;
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            merged_acc[e] = metal::fma(row_base[e], chunk_scale, merged_acc[e] * merged_scale);
        }
        merged_m = next_m;
    }

    for (int local_chunk = 0; local_chunk < own_tail_chunks; ++local_chunk) {
        const size_t partial_row =
            ((size_t)kv_head * tail_stride_chunks + local_chunk) * vector_count + query_vector;
        const float chunk_m = tail_m[partial_row];
        if (chunk_m == -INFINITY) {
            continue;
        }
        const float next_m = max(merged_m, chunk_m);
        const float merged_scale = (merged_m == -INFINITY) ? 0.0f : metal::fast::exp2(merged_m - next_m);
        const float chunk_scale = metal::fast::exp2(chunk_m - next_m);
        merged_l = merged_l * merged_scale + tail_l[partial_row] * chunk_scale;
        const device float* row_base = tail_out + partial_row * uint(D) + elem_base;
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            merged_acc[e] = metal::fma(row_base[e], chunk_scale, merged_acc[e] * merged_scale);
        }
        merged_m = next_m;
    }

    const float inv_l = (merged_l > 0.0f) ? (1.0f / merged_l) : 0.0f;
    const size_t dst_base = ((size_t)head * row_count + tree_row) * uint(D);

    if constexpr (INVERSE_HADAMARD == 1) {
        threadgroup float tg_out[D];
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            tg_out[elem_base + e] = merged_acc[e] * inv_l;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        astro_kv_hadamard_transform_tg<D>(tg_out, short(lane));
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            attended[dst_base + elem_base + e] = T(tg_out[elem_base + e]);
        }
    } else {
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            attended[dst_base + elem_base + e] = T(merged_acc[e] * inv_l);
        }
    }
