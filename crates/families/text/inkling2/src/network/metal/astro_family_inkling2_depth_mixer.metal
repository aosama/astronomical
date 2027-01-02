// SPDX-License-Identifier: Apache-2.0
// Single-launch fused depth-mixture (`mix_over_depth`) for Inkling-2
// (`~108` calls per forward pass: attention inputs, expert inputs, loop
// messages, and output head).
//
// Replaces 13+ unfused MLX ops (`expand_dims + concatenate + transpose +
// transpose + matmul + multiply + softmax(max+sub+exp+sum+div) + swapaxes +
// matmul` = ~1,300 graph nodes per forward pass) in one 256-thread launch per
// `(token, query)` using 100 bytes of threadgroup SRAM.
//
// @input completed_blocks float
// @input normed_partial float
// @input queries float
// @output mixed float
// @compile-with
// @contract inkling2 network::depth_mixer::depth_mixer_tests
// @probe none, verified by GPU exactness contract against composed mix_over_depth

    constexpr uint MAX_SOURCES = 17u; // up to 16 completed blocks + 1 partial block
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    const uint query_idx = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;

    const uint completed_count = uint(completed_blocks_shape[0]);
    const uint t_count = uint(normed_partial_shape[1]);
    const uint hidden = uint(normed_partial_shape[2]);
    const uint query_count = uint(queries_shape[0]);
    const uint total_sources = completed_count + 1u;

    if (tok >= t_count || query_idx >= query_count || total_sources > MAX_SOURCES) {
        return;
    }

    threadgroup float tg_red[8];
    threadgroup float tg_weights[MAX_SOURCES];

    const device float* q_row = queries + (size_t)query_idx * (size_t)hidden;
    const float inv_sqrt_h = metal::rsqrt(float(hidden));
    const size_t block_stride = (size_t)t_count * (size_t)hidden;
    const size_t tok_offset = (size_t)tok * (size_t)hidden;

    // Pass 1: score each depth source against `queries[query_idx]` in float32.
    for (uint s = 0u; s < total_sources; ++s) {
        const device float* src_row = (s < completed_count)
            ? (completed_blocks + (size_t)s * block_stride + tok_offset)
            : (normed_partial + tok_offset);
        float partial = 0.0f;
        for (uint h = tid; h < hidden; h += 256u) {
            partial = fma(src_row[h], q_row[h], partial);
        }
        const float sg_sum = simd_sum(partial);
        if (simd_lid == 0u) {
            tg_red[simd_gid] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float dot_total = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                            + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
            tg_weights[s] = dot_total * inv_sqrt_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact float32 softmax over the `total_sources` scores in thread 0.
    if (tid == 0u) {
        float max_s = tg_weights[0];
        for (uint s = 1u; s < total_sources; ++s) {
            max_s = metal::max(max_s, tg_weights[s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < total_sources; ++s) {
            const float e = metal::exp(tg_weights[s] - max_s);
            tg_weights[s] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (uint s = 0u; s < total_sources; ++s) {
            tg_weights[s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: stream weighted sum over hidden channels straight into `[1, T, Q, H]`.
    device float* out_row = mixed + ((size_t)tok * (size_t)query_count + (size_t)query_idx) * (size_t)hidden;
    for (uint h = tid; h < hidden; h += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < total_sources; ++s) {
            const device float* src_row = (s < completed_count)
                ? (completed_blocks + (size_t)s * block_stride + tok_offset)
                : (normed_partial + tok_offset);
            acc = fma(tg_weights[s], src_row[h], acc);
        }
        out_row[h] = acc;
    }
