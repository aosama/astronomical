// Fused FP32 LayerNorm + AdaLN `(1 + scale)` modulation for Qwen-Image-2.1
// single-stream DiT blocks (#3536).
//
// Replaces 4 unfused kernels (`astype(f32)` -> `layer_norm` -> `astype(bf16)` ->
// `multiply(one_plus_scale)`) with one vectorized 256-thread pass (`4 x vec<T, 4>`
// in explicit scalar float4 registers, zero stack allocas). Supports both
// per-token `[B, S, 4096]` modulation on step-0 Extract/Prefill (`SHARED_SCALE=0`)
// and broadcast `[B, 1, 4096]` L1-resident modulation on steps 1..N Reuse
// (`SHARED_SCALE=1`), preserving exact intermediate BF16 rounding before scale.
//
// @input hidden_states T
// @input one_plus_scale T
// @input eps float always-small
// @output modulated T
// @template T typename
// @template D int
// @template SHARED_SCALE int
// @compile-with T=bfloat16_t D=4096 SHARED_SCALE=0
// @compile-with T=bfloat16_t D=4096 SHARED_SCALE=1
// @compile-with T=float D=4096 SHARED_SCALE=0
// @compile-with T=float D=4096 SHARED_SCALE=1
// @contract qwen-image-21 transformer::fused_kernels::fused_kernels_tests
// @probe none, uses only standard Metal simd_sum and threadgroup barrier

    threadgroup float shared_partial[8];
    threadgroup float shared_stats[2];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd_id = simdgroup_index_in_threadgroup;
    const uint token_index = threadgroup_position_in_grid.y;
    const uint token_count = threadgroups_per_grid.y;
    const uint batch_index = threadgroup_position_in_grid.z;

    const size_t row_offset = ((size_t)batch_index * (size_t)token_count + (size_t)token_index) * (size_t)D;
    const size_t scale_offset = (SHARED_SCALE != 0)
        ? ((size_t)batch_index * (size_t)D)
        : row_offset;

    const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(hidden_states + row_offset);
    const device vec<T, 4>* scale_vec = reinterpret_cast<const device vec<T, 4>*>(one_plus_scale + scale_offset);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(modulated + row_offset);

    const float4 v0 = float4(src_vec[tid]);
    const float4 v1 = float4(src_vec[tid + 256u]);
    const float4 v2 = float4(src_vec[tid + 512u]);
    const float4 v3 = float4(src_vec[tid + 768u]);

    const float4 sum4 = (v0 + v1) + (v2 + v3);
    const float thread_sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
    const float warp_sum = simd_sum(thread_sum);
    if (lane == 0u) {
        shared_partial[simd_id] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float block_sum = simd_sum(lane < 8u ? shared_partial[lane] : 0.0f);
        if (lane == 0u) {
            shared_stats[0] = block_sum * (1.0f / float(D));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float mean = shared_stats[0];
    const float4 d0 = v0 - mean;
    const float4 d1 = v1 - mean;
    const float4 d2 = v2 - mean;
    const float4 d3 = v3 - mean;

    const float4 sq4 = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    const float thread_sq = (sq4.x + sq4.y) + (sq4.z + sq4.w);
    const float warp_sq = simd_sum(thread_sq);
    if (lane == 0u) {
        shared_partial[simd_id] = warp_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float block_sq = simd_sum(lane < 8u ? shared_partial[lane] : 0.0f);
        if (lane == 0u) {
            shared_stats[1] = metal::rsqrt(block_sq * (1.0f / float(D)) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_std = shared_stats[1];
    const vec<T, 4> s0 = scale_vec[tid];
    const vec<T, 4> s1 = scale_vec[tid + 256u];
    const vec<T, 4> s2 = scale_vec[tid + 512u];
    const vec<T, 4> s3 = scale_vec[tid + 768u];

    dst_vec[tid] = vec<T, 4>(
        T(float(T(d0.x * inv_std)) * float(s0.x)),
        T(float(T(d0.y * inv_std)) * float(s0.y)),
        T(float(T(d0.z * inv_std)) * float(s0.z)),
        T(float(T(d0.w * inv_std)) * float(s0.w)));
    dst_vec[tid + 256u] = vec<T, 4>(
        T(float(T(d1.x * inv_std)) * float(s1.x)),
        T(float(T(d1.y * inv_std)) * float(s1.y)),
        T(float(T(d1.z * inv_std)) * float(s1.z)),
        T(float(T(d1.w * inv_std)) * float(s1.w)));
    dst_vec[tid + 512u] = vec<T, 4>(
        T(float(T(d2.x * inv_std)) * float(s2.x)),
        T(float(T(d2.y * inv_std)) * float(s2.y)),
        T(float(T(d2.z * inv_std)) * float(s2.z)),
        T(float(T(d2.w * inv_std)) * float(s2.w)));
    dst_vec[tid + 768u] = vec<T, 4>(
        T(float(T(d3.x * inv_std)) * float(s3.x)),
        T(float(T(d3.y * inv_std)) * float(s3.y)),
        T(float(T(d3.z * inv_std)) * float(s3.z)),
        T(float(T(d3.w * inv_std)) * float(s3.w)));
