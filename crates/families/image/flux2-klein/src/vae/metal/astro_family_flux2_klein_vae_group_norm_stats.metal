// Coalesced single-read FP32 partial-statistics pass for NHWC 32-group GroupNorm
// in the FLUX.2 Klein VAE decoder (#1915).
//
// Each 256-thread threadgroup processes contiguous whole pixels across all 32
// groups simultaneously so DRAM is read once at full cache-line coalescing
// (adjacent threads read adjacent `vec<T, 4>` elements). For C in {128, 256, 512},
// `PIXELS_PER_TG_STEP * VECS_PER_GROUP == 8`, so exactly 8 threads own each group
// and combine via Chan's parallel formula with shifted-origin per-thread sums.
//
// @input input T
// @input params int32_t always-small
// @output partial_stats float
// @template T typename
// @template C int
// @compile-with T=bfloat16_t C=128
// @compile-with T=bfloat16_t C=256
// @compile-with T=bfloat16_t C=512
// @compile-with T=float C=128
// @compile-with T=float C=256
// @compile-with T=float C=512
// @contract flux2-klein vae::fused_vae_kernels::fused_vae_kernels_tests
// @probe none, uses only standard Metal threadgroup memory and barrier

    constexpr uint GROUP_COUNT = 32u;
    constexpr uint THREADS_PER_PIXEL = uint(C) / 4u;
    constexpr uint PIXELS_PER_TG_STEP = 256u / THREADS_PER_PIXEL;
    constexpr uint VECS_PER_GROUP = uint(C) / 128u;
    constexpr uint SLOTS_PER_GROUP = 8u;

    threadgroup float shared_n[256];
    threadgroup float shared_mean[256];
    threadgroup float shared_m2[256];

    const uint tid = thread_position_in_threadgroup.x;
    const uint chunk_idx = threadgroup_position_in_grid.x;
    const uint batch_idx = threadgroup_position_in_grid.z;

    const uint pixel_count = uint(params[0]);
    const uint num_chunks = uint(params[1]);

    const uint pixel_in_step = tid / THREADS_PER_PIXEL;
    const uint vec_in_pixel = tid % THREADS_PER_PIXEL;
    const uint group_idx = vec_in_pixel / VECS_PER_GROUP;
    const uint slot_in_group = pixel_in_step * VECS_PER_GROUP + (vec_in_pixel % VECS_PER_GROUP);

    const uint start_pixel = chunk_idx * PIXELS_PER_TG_STEP + pixel_in_step;
    const uint stride = num_chunks * PIXELS_PER_TG_STEP;

    float n = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    if (start_pixel < pixel_count) {
        const size_t batch_base = (size_t)batch_idx * (size_t)pixel_count;
        const size_t vec_offset = (size_t)(vec_in_pixel * 4u);
        const size_t first_row = (batch_base + (size_t)start_pixel) * size_t(C) + vec_offset;
        const device vec<T, 4>* first_vec_ptr = reinterpret_cast<const device vec<T, 4>*>(input + first_row);
        const float origin_value = float(first_vec_ptr[0].x);
        float sum_delta = 0.0f;
        float sum_delta_sq = 0.0f;

        for (uint pixel = start_pixel; pixel < pixel_count; pixel += stride) {
            const size_t row_offset = (batch_base + (size_t)pixel) * size_t(C) + vec_offset;
            const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(input + row_offset);
            const float4 delta = float4(src_vec[0]) - origin_value;
            sum_delta += (delta.x + delta.y) + (delta.z + delta.w);
            sum_delta_sq += (delta.x * delta.x + delta.y * delta.y) + (delta.z * delta.z + delta.w * delta.w);
            n += 4.0f;
        }
        mean = origin_value + sum_delta / n;
        m2 = metal::max(0.0f, sum_delta_sq - (sum_delta * sum_delta) / n);
    }

    const uint shared_index = group_idx * SLOTS_PER_GROUP + slot_in_group;
    shared_n[shared_index] = n;
    shared_mean[shared_index] = mean;
    shared_m2[shared_index] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < GROUP_COUNT) {
        const uint base_slot = tid * SLOTS_PER_GROUP;
        float acc_n = shared_n[base_slot];
        float acc_mean = shared_mean[base_slot];
        float acc_m2 = shared_m2[base_slot];
        for (uint slot = 1u; slot < SLOTS_PER_GROUP; ++slot) {
            const float other_n = shared_n[base_slot + slot];
            if (other_n > 0.0f) {
                if (acc_n == 0.0f) {
                    acc_n = other_n;
                    acc_mean = shared_mean[base_slot + slot];
                    acc_m2 = shared_m2[base_slot + slot];
                } else {
                    const float total_n = acc_n + other_n;
                    const float delta = shared_mean[base_slot + slot] - acc_mean;
                    acc_mean = acc_mean + delta * (other_n / total_n);
                    acc_m2 = acc_m2 + shared_m2[base_slot + slot] + delta * delta * (acc_n * other_n / total_n);
                    acc_n = total_n;
                }
            }
        }
        const size_t out_offset =
            (((size_t)batch_idx * (size_t)GROUP_COUNT + (size_t)tid) * (size_t)num_chunks + (size_t)chunk_idx) * 3u;
        partial_stats[out_offset] = acc_n;
        partial_stats[out_offset + 1u] = acc_mean;
        partial_stats[out_offset + 2u] = acc_m2;
    }
