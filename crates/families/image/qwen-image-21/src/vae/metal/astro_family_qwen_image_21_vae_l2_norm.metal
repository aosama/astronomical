// Fused FP32-accumulated L2 channel normalization (`F.normalize(x, dim=-1,
// eps=1e-12) * sqrt(C) * gamma`) + optional SiLU activation for the
// Qwen-Image-2.1 VAE decoder (#3536).
//
// Collapses 9-11 unfused full-resolution ops and 2-3 blocking `.evaluate()`
// barriers per norm into one 64-thread (2-SIMD-group) vectorized `vec<T, 4>`
// Metal kernel while keeping L2 sum-of-squares and `gamma` scaling in Float32.
//
// @input input T
// @input gamma float
// @input params float always-small
// @output output T
// @template T typename
// @template C int
// @template APPLY_SILU int
// @compile-with T=bfloat16_t C=144 APPLY_SILU=0
// @compile-with T=bfloat16_t C=144 APPLY_SILU=1
// @compile-with T=bfloat16_t C=288 APPLY_SILU=0
// @compile-with T=bfloat16_t C=288 APPLY_SILU=1
// @compile-with T=bfloat16_t C=576 APPLY_SILU=0
// @compile-with T=bfloat16_t C=576 APPLY_SILU=1
// @compile-with T=bfloat16_t C=1152 APPLY_SILU=0
// @compile-with T=bfloat16_t C=1152 APPLY_SILU=1
// @compile-with T=float C=144 APPLY_SILU=0
// @compile-with T=float C=144 APPLY_SILU=1
// @compile-with T=float C=288 APPLY_SILU=0
// @compile-with T=float C=288 APPLY_SILU=1
// @compile-with T=float C=576 APPLY_SILU=0
// @compile-with T=float C=576 APPLY_SILU=1
// @compile-with T=float C=1152 APPLY_SILU=0
// @compile-with T=float C=1152 APPLY_SILU=1
// @contract qwen-image-21 vae::fused_vae_kernels::fused_vae_kernels_tests
// @probe none, uses only standard Metal simd_sum and threadgroup barrier

    threadgroup float shared_partial[2];
    threadgroup float shared_inv_norm;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd_id = simdgroup_index_in_threadgroup;
    const uint pixel_index = threadgroup_position_in_grid.y;
    const uint pixel_count = threadgroups_per_grid.y;
    const uint batch_index = threadgroup_position_in_grid.z;

    const size_t row_offset = ((size_t)batch_index * (size_t)pixel_count + (size_t)pixel_index) * size_t(C);
    const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(input + row_offset);
    const device float4* gamma_vec = reinterpret_cast<const device float4*>(gamma);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(output + row_offset);

    constexpr uint VEC_COUNT = uint(C) / 4u;
    float local_sq = 0.0f;
    for (uint vec_idx = tid; vec_idx < VEC_COUNT; vec_idx += 64u) {
        const float4 x = float4(src_vec[vec_idx]);
        local_sq += (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
    }

    const float warp_sq = simd_sum(local_sq);
    if (lane == 0u) {
        shared_partial[simd_id] = warp_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float total_sq = shared_partial[0] + shared_partial[1];
        const float l2_norm = metal::max(metal::sqrt(total_sq), params[0]);
        shared_inv_norm = params[1] / l2_norm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_norm = shared_inv_norm;
    for (uint vec_idx = tid; vec_idx < VEC_COUNT; vec_idx += 64u) {
        const float4 y = (float4(src_vec[vec_idx]) * inv_norm) * gamma_vec[vec_idx];
        if (APPLY_SILU != 0) {
            const float s0 = 1.0f / (1.0f + metal::exp(-metal::abs(y.x)));
            const float s1 = 1.0f / (1.0f + metal::exp(-metal::abs(y.y)));
            const float s2 = 1.0f / (1.0f + metal::exp(-metal::abs(y.z)));
            const float s3 = 1.0f / (1.0f + metal::exp(-metal::abs(y.w)));
            dst_vec[vec_idx] = vec<T, 4>(
                T(y.x * (y.x < 0.0f ? 1.0f - s0 : s0)),
                T(y.y * (y.y < 0.0f ? 1.0f - s1 : s1)),
                T(y.z * (y.z < 0.0f ? 1.0f - s2 : s2)),
                T(y.w * (y.w < 0.0f ? 1.0f - s3 : s3)));
        } else {
            dst_vec[vec_idx] = vec<T, 4>(T(y.x), T(y.y), T(y.z), T(y.w));
        }
    }
