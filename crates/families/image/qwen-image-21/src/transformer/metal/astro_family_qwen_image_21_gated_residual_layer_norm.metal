// Fused gated residual update (`updated = residual + branch_output * gate`) +
// next-subblock FP32 LayerNorm + `(1 + scale)` modulation for Qwen-Image-2.1
// single-stream DiT blocks (#3536).
//
// Collapses 6 separate GPU kernels between Attention -> MLP and Block[i] ->
// Block[i+1] / OutputHead into one register-resident pass so `updated_residual`
// is written once and normalized directly from `float4` registers without being
// re-read from device memory (~4.0 GiB saved per 32-block denoising step).
//
// @input residual T
// @input branch_output T
// @input gate T
// @input next_one_plus_scale T
// @input eps float always-small
// @output updated_residual T
// @output modulated_norm T
// @template T typename
// @template D int
// @template SHARED_MODULATION int
// @compile-with T=bfloat16_t D=4096 SHARED_MODULATION=0
// @compile-with T=bfloat16_t D=4096 SHARED_MODULATION=1
// @compile-with T=float D=4096 SHARED_MODULATION=0
// @compile-with T=float D=4096 SHARED_MODULATION=1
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
    const size_t mod_offset = (SHARED_MODULATION != 0)
        ? ((size_t)batch_index * (size_t)D)
        : row_offset;

    const device vec<T, 4>* res_vec = reinterpret_cast<const device vec<T, 4>*>(residual + row_offset);
    const device vec<T, 4>* branch_vec = reinterpret_cast<const device vec<T, 4>*>(branch_output + row_offset);
    const device vec<T, 4>* gate_vec = reinterpret_cast<const device vec<T, 4>*>(gate + mod_offset);
    const device vec<T, 4>* scale_vec = reinterpret_cast<const device vec<T, 4>*>(next_one_plus_scale + mod_offset);
    device vec<T, 4>* out_res_vec = reinterpret_cast<device vec<T, 4>*>(updated_residual + row_offset);
    device vec<T, 4>* out_norm_vec = reinterpret_cast<device vec<T, 4>*>(modulated_norm + row_offset);

    const vec<T, 4> r0 = res_vec[tid];
    const vec<T, 4> r1 = res_vec[tid + 256u];
    const vec<T, 4> r2 = res_vec[tid + 512u];
    const vec<T, 4> r3 = res_vec[tid + 768u];

    const vec<T, 4> b0 = branch_vec[tid];
    const vec<T, 4> b1 = branch_vec[tid + 256u];
    const vec<T, 4> b2 = branch_vec[tid + 512u];
    const vec<T, 4> b3 = branch_vec[tid + 768u];

    const vec<T, 4> g0 = gate_vec[tid];
    const vec<T, 4> g1 = gate_vec[tid + 256u];
    const vec<T, 4> g2 = gate_vec[tid + 512u];
    const vec<T, 4> g3 = gate_vec[tid + 768u];

    const vec<T, 4> u0 = vec<T, 4>(
        T(float(r0.x) + float(T(float(b0.x) * float(g0.x)))),
        T(float(r0.y) + float(T(float(b0.y) * float(g0.y)))),
        T(float(r0.z) + float(T(float(b0.z) * float(g0.z)))),
        T(float(r0.w) + float(T(float(b0.w) * float(g0.w)))));
    const vec<T, 4> u1 = vec<T, 4>(
        T(float(r1.x) + float(T(float(b1.x) * float(g1.x)))),
        T(float(r1.y) + float(T(float(b1.y) * float(g1.y)))),
        T(float(r1.z) + float(T(float(b1.z) * float(g1.z)))),
        T(float(r1.w) + float(T(float(b1.w) * float(g1.w)))));
    const vec<T, 4> u2 = vec<T, 4>(
        T(float(r2.x) + float(T(float(b2.x) * float(g2.x)))),
        T(float(r2.y) + float(T(float(b2.y) * float(g2.y)))),
        T(float(r2.z) + float(T(float(b2.z) * float(g2.z)))),
        T(float(r2.w) + float(T(float(b2.w) * float(g2.w)))));
    const vec<T, 4> u3 = vec<T, 4>(
        T(float(r3.x) + float(T(float(b3.x) * float(g3.x)))),
        T(float(r3.y) + float(T(float(b3.y) * float(g3.y)))),
        T(float(r3.z) + float(T(float(b3.z) * float(g3.z)))),
        T(float(r3.w) + float(T(float(b3.w) * float(g3.w)))));

    out_res_vec[tid] = u0;
    out_res_vec[tid + 256u] = u1;
    out_res_vec[tid + 512u] = u2;
    out_res_vec[tid + 768u] = u3;

    const float4 v0 = float4(u0);
    const float4 v1 = float4(u1);
    const float4 v2 = float4(u2);
    const float4 v3 = float4(u3);

    const float4 sum4 = (v0 + v1) + (v2 + v3);
    const float warp_sum = simd_sum((sum4.x + sum4.y) + (sum4.z + sum4.w));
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
    const float warp_sq = simd_sum((sq4.x + sq4.y) + (sq4.z + sq4.w));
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

    out_norm_vec[tid] = vec<T, 4>(
        T(float(T(d0.x * inv_std)) * float(s0.x)),
        T(float(T(d0.y * inv_std)) * float(s0.y)),
        T(float(T(d0.z * inv_std)) * float(s0.z)),
        T(float(T(d0.w * inv_std)) * float(s0.w)));
    out_norm_vec[tid + 256u] = vec<T, 4>(
        T(float(T(d1.x * inv_std)) * float(s1.x)),
        T(float(T(d1.y * inv_std)) * float(s1.y)),
        T(float(T(d1.z * inv_std)) * float(s1.z)),
        T(float(T(d1.w * inv_std)) * float(s1.w)));
    out_norm_vec[tid + 512u] = vec<T, 4>(
        T(float(T(d2.x * inv_std)) * float(s2.x)),
        T(float(T(d2.y * inv_std)) * float(s2.y)),
        T(float(T(d2.z * inv_std)) * float(s2.z)),
        T(float(T(d2.w * inv_std)) * float(s2.w)));
    out_norm_vec[tid + 768u] = vec<T, 4>(
        T(float(T(d3.x * inv_std)) * float(s3.x)),
        T(float(T(d3.y * inv_std)) * float(s3.y)),
        T(float(T(d3.z * inv_std)) * float(s3.z)),
        T(float(T(d3.w * inv_std)) * float(s3.w)));
