// Shared MSL primitives for Qwen 4 / Flash-Next exact convex branch-and-bound
// QSA super-block pruning and indirect radix top-K selection (issue #3575).
//
// Preserves the exact 4-FMA per-lane dot-product order and 6-shuffle 4-head
// butterfly reduction of `astro_family_qwen4_flash_next_indexer_block_scores_direct`
// so surviving fine-block float32 scores match flat QSA bit-for-bit (0 ULPs),
// and shares a 256-thread (8-simdgroup) parallel reverse-prefix radix pivot
// finder with zero serial 2048-bucket loops and zero stack allocas.

inline uint astro_qsa_float_to_ordered_key(float score) {
    const uint bits = as_type<uint>(score);
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

inline float astro_qsa_ordered_key_to_float(uint ordered_key) {
    const uint orig_bits =
        (ordered_key & 0x80000000u) ? (ordered_key ^ 0x80000000u) : (~ordered_key);
    return as_type<float>(orig_bits);
}

// Matches the `e = 0..4` FMA accumulation order of `indexer_block_scores_direct`
// starting from 0.0f so every surviving block score is bit-exact with flat QSA.
inline float astro_qsa_dot4_exact(float4 query_vec, float4 key_vec) {
    float acc = 0.0f;
    acc = metal::fma(query_vec.x, key_vec.x, acc);
    acc = metal::fma(query_vec.y, key_vec.y, acc);
    acc = metal::fma(query_vec.z, key_vec.z, acc);
    acc = metal::fma(query_vec.w, key_vec.w, acc);
    return acc;
}

// 4-way butterfly reduce-scatter across a 32-lane simdgroup for 4 query heads x
// 128 dims (4 elements per lane), returning the scaled ReLU sum on lane 0.
inline float astro_qsa_reduce_four_head_relu_sum(
    float d0,
    float d1,
    float d2,
    float d3,
    uint lane,
    float inv_sqrt_d
) {
    const bool hi16 = (lane & 16u) != 0u;
    const bool hi8 = (lane & 8u) != 0u;
    float p0 = hi16 ? d2 : d0;
    float p1 = hi16 ? d3 : d1;
    p0 += metal::simd_shuffle_xor(hi16 ? d0 : d2, 16u);
    p1 += metal::simd_shuffle_xor(hi16 ? d1 : d3, 16u);
    float ph = hi8 ? p1 : p0;
    ph += metal::simd_shuffle_xor(hi8 ? p0 : p1, 8u);
    ph += metal::simd_shuffle_xor(ph, 4u);
    ph += metal::simd_shuffle_xor(ph, 2u);
    ph += metal::simd_shuffle_xor(ph, 1u);
    const float relu_h = (ph > 0.0f) ? ph : 0.0f;
    const float sum_01 = relu_h + metal::simd_shuffle_down(relu_h, 8u);
    const float total_score = sum_01 + metal::simd_shuffle_down(sum_01, 16u);
    return total_score * inv_sqrt_d;
}

template <typename KeyT>
inline float astro_qsa_score_four_head_128d(
    const device KeyT* key_ptr,
    uint lane,
    float inv_sqrt_d,
    float4 q0,
    float4 q1,
    float4 q2,
    float4 q3
) {
    const vec<KeyT, 4> raw_kv =
        reinterpret_cast<const device vec<KeyT, 4>*>(key_ptr)[lane];
    const float4 kv = float4(float(raw_kv[0]), float(raw_kv[1]), float(raw_kv[2]), float(raw_kv[3]));
    const float d0 = astro_qsa_dot4_exact(q0, kv);
    const float d1 = astro_qsa_dot4_exact(q1, kv);
    const float d2 = astro_qsa_dot4_exact(q2, kv);
    const float d3 = astro_qsa_dot4_exact(q3, kv);
    return astro_qsa_reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
}

// Loads `[1, 4, query_count, 128]` rotated queries for `query_index` into four
// explicit `float4` vector registers per lane (zero local arrays, zero allocas).
template <typename T>
inline void astro_qsa_load_four_query_heads_128d(
    const device T* queries,
    uint query_index,
    uint query_count,
    uint lane,
    thread float4& q0,
    thread float4& q1,
    thread float4& q2,
    thread float4& q3
) {
    const device vec<T, 4>* queries_vec =
        reinterpret_cast<const device vec<T, 4>*>(queries);
    const size_t head_stride_vecs = size_t(query_count) * 32ul;
    const size_t base_vec = size_t(query_index) * 32ul + size_t(lane);
    const vec<T, 4> v0 = queries_vec[base_vec];
    const vec<T, 4> v1 = queries_vec[base_vec + head_stride_vecs];
    const vec<T, 4> v2 = queries_vec[base_vec + 2ul * head_stride_vecs];
    const vec<T, 4> v3 = queries_vec[base_vec + 3ul * head_stride_vecs];
    q0 = float4(float(v0[0]), float(v0[1]), float(v0[2]), float(v0[3]));
    q1 = float4(float(v1[0]), float(v1[1]), float(v1[2]), float(v1[3]));
    q2 = float4(float(v2[0]), float(v2[1]), float(v2[2]), float(v2[3]));
    q3 = float4(float(v3[0]), float(v3[1]), float(v3[2]), float(v3[3]));
}

// Parallel 256-thread (8-simdgroup) reverse-prefix radix pivot finder over
// `buckets` (2048 or 1024) histogram entries.
inline void astro_qsa_find_radix_pivot_256(
    uint lane,
    uint sg,
    uint buckets,
    uint remaining,
    const threadgroup metal::atomic_uint* hist,
    threadgroup uint* sg_totals,
    threadgroup uint& shared_win_sg,
    threadgroup uint& shared_sg_running,
    threadgroup uint& shared_pivot,
    threadgroup uint& shared_greater_count,
    threadgroup uint& shared_pivot_count
) {
    const uint buckets_per_sg = buckets / 8u;
    const uint buckets_per_lane = buckets_per_sg / 32u;
    const uint sg_base = sg * buckets_per_sg;
    uint lane_sum = 0u;
    for (uint offset = 0u; offset < buckets_per_lane; ++offset) {
        lane_sum += metal::atomic_load_explicit(
            &hist[sg_base + lane * buckets_per_lane + offset],
            metal::memory_order_relaxed
        );
    }
    const uint sg_sum = metal::simd_sum(lane_sum);
    if (lane == 0u) {
        sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint rev_sg_val = (lane < 8u) ? sg_totals[7u - lane] : 0u;
        const uint sg_inc = metal::simd_prefix_inclusive_sum(rev_sg_val);
        const uint sg_exc = sg_inc - rev_sg_val;
        if (lane < 8u && sg_exc < remaining && sg_inc >= remaining) {
            shared_win_sg = 7u - lane;
            shared_sg_running = sg_exc;
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint win_sg_base = shared_win_sg * buckets_per_sg;
        const uint rev_chunk_lo = win_sg_base + (31u - lane) * buckets_per_lane;
        uint chunk_sum = 0u;
        for (uint offset = 0u; offset < buckets_per_lane; ++offset) {
            chunk_sum += metal::atomic_load_explicit(
                &hist[rev_chunk_lo + offset],
                metal::memory_order_relaxed
            );
        }
        const uint chunk_inc = metal::simd_prefix_inclusive_sum(chunk_sum);
        const uint chunk_exc = chunk_inc - chunk_sum;
        const uint base_running = shared_sg_running + chunk_exc;
        if (base_running < remaining && shared_sg_running + chunk_inc >= remaining) {
            uint running = base_running;
            for (int offset = int(buckets_per_lane) - 1; offset >= 0; --offset) {
                const uint bucket = rev_chunk_lo + uint(offset);
                const uint count = metal::atomic_load_explicit(
                    &hist[bucket],
                    metal::memory_order_relaxed
                );
                if (running + count >= remaining) {
                    shared_pivot = bucket;
                    shared_greater_count = running;
                    shared_pivot_count = count;
                    break;
                }
                running += count;
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
