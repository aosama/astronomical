// Coalesced fused NHWC 32-group GroupNorm affine + optional SiLU apply pass
// for the FLUX.2 Klein VAE decoder (#1915).
//
// Each 256-thread threadgroup caches the 32 per-group (mean, inv_std) pairs in
// threadgroup memory, then applies norm + affine + optional overflow-safe SiLU
// across contiguous whole pixels with one coalesced `vec<T, 4>` read and write
// per thread.
//
// @input input T
// @input group_stats float
// @input weight float
// @input bias float
// @input params int32_t always-small
// @output output T
// @template T typename
// @template C int
// @template APPLY_SILU int
// @compile-with T=bfloat16_t C=128 APPLY_SILU=0
// @compile-with T=bfloat16_t C=128 APPLY_SILU=1
// @compile-with T=bfloat16_t C=256 APPLY_SILU=0
// @compile-with T=bfloat16_t C=256 APPLY_SILU=1
// @compile-with T=bfloat16_t C=512 APPLY_SILU=0
// @compile-with T=bfloat16_t C=512 APPLY_SILU=1
// @compile-with T=float C=128 APPLY_SILU=0
// @compile-with T=float C=128 APPLY_SILU=1
// @compile-with T=float C=256 APPLY_SILU=0
// @compile-with T=float C=256 APPLY_SILU=1
// @compile-with T=float C=512 APPLY_SILU=0
// @compile-with T=float C=512 APPLY_SILU=1
// @contract flux2-klein vae::fused_vae_kernels::fused_vae_kernels_tests
// @probe none, uses only standard Metal arithmetic and threadgroup barrier

    constexpr uint GROUP_COUNT = 32u;
    constexpr uint THREADS_PER_PIXEL = uint(C) / 4u;
    constexpr uint PIXELS_PER_TG = 256u / THREADS_PER_PIXEL;
    constexpr uint VECS_PER_GROUP = uint(C) / 128u;

    threadgroup float shared_mean[32];
    threadgroup float shared_inv_std[32];

    const uint tid = thread_position_in_threadgroup.x;
    const uint pixel_block = threadgroup_position_in_grid.y;
    const uint batch_index = threadgroup_position_in_grid.z;
    const uint pixel_count = uint(params[0]);

    if (tid < GROUP_COUNT) {
        const size_t stats_offset = ((size_t)batch_index * (size_t)GROUP_COUNT + (size_t)tid) * 2u;
        shared_mean[tid] = group_stats[stats_offset];
        shared_inv_std[tid] = group_stats[stats_offset + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pixel_index = pixel_block * PIXELS_PER_TG + (tid / THREADS_PER_PIXEL);
    if (pixel_index >= pixel_count) {
        return;
    }

    const uint vec_idx = tid % THREADS_PER_PIXEL;
    const uint group_idx = vec_idx / VECS_PER_GROUP;
    const size_t row_offset = ((size_t)batch_index * (size_t)pixel_count + (size_t)pixel_index) * size_t(C);

    const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(input + row_offset);
    const device float4* weight_vec = reinterpret_cast<const device float4*>(weight);
    const device float4* bias_vec = reinterpret_cast<const device float4*>(bias);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(output + row_offset);

    const float group_mean = shared_mean[group_idx];
    const float inv_std = shared_inv_std[group_idx];
    const float4 y = ((float4(src_vec[vec_idx]) - group_mean) * inv_std) * weight_vec[vec_idx] + bias_vec[vec_idx];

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
