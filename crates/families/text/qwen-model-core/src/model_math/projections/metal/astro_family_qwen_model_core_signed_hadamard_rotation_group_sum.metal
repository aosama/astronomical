// Fused forward signed Hadamard rotation and per-group sums for register-
// ordered projections: produces the exact same rotated activations [M, K] T
// as astro_family_qwen_model_core_signed_hadamard_rotation and the exact same padded
// group sums [K / GS, MP] float32 as astro_primitive_row_batched_group_sum in
// one launch, without re-reading the rotated activations from device memory.
//
// Each threadgroup owns one Hadamard block of size N = 1 << LOG_BLOCK (a
// multiple of GS) for one row. Padded rows (M <= row < MP) zero their group
// sum entries and exit without touching activations or rotated. For real rows,
// vectorized vec<T, 4> / float4 loads and stores pack the block, the rounded T
// values are written to rotated and parked back in threadgroup SRAM, and for
// GS in {64, 128} all threads collaborate in parallel (8 lanes per 128-element
// group or 4 lanes per 64-element group via simd_shuffle_xor butterfly) to
// evaluate the exact same 32-leaf pairwise addition tree (-5.9% to -7.4% GPU
// time across 12 interleaved profiler rounds vs 1-thread-per-group reduction).
//
// @header astro_primitive_pairwise_group_sum.h astro_family_qwen_model_core_signed_hadamard_rotation.h
// @input activations T
// @input signs float
// @input row_dimensions int32_t always-small
// @output rotated T
// @output group_sums float
// @template T typename
// @template LOG_BLOCK int
// @template BLOCKS_PER_ROW int
// @template GS int
// @define SIGNED_ROTATION_SCALE
// @compile-with T=float16_t LOG_BLOCK=10 BLOCKS_PER_ROW=5 GS=128 SIGNED_ROTATION_SCALE=3.125000000e-02f
// @compile-with T=bfloat16_t LOG_BLOCK=10 BLOCKS_PER_ROW=5 GS=128 SIGNED_ROTATION_SCALE=3.125000000e-02f
// @compile-with T=float16_t LOG_BLOCK=7 BLOCKS_PER_ROW=40 GS=128 SIGNED_ROTATION_SCALE=8.838834614e-02f
// @contract none yet; its capability probe checks bit-for-bit parity against the separate rotation and group sum kernels
// @probe prism_hadamard_signed_rotation

    constexpr int N = 1 << LOG_BLOCK;
    constexpr short max_radix = 16;
    constexpr short read_width = 4;
    constexpr short num_threads = N / max_radix;
    constexpr int GROUPS_PER_BLOCK = N / GS;

    const int M = row_dimensions[0];
    const int MP = row_dimensions[1];
    const uint block_row = threadgroup_position_in_grid.y;
    const int row = int(block_row / uint(BLOCKS_PER_ROW));
    const int block_in_row = int(block_row % uint(BLOCKS_PER_ROW));
    const short thread_index = short(thread_position_in_threadgroup.x);

    if (row >= M) {
        if (int(thread_index) < GROUPS_PER_BLOCK) {
            const int group_index = block_in_row * GROUPS_PER_BLOCK + int(thread_index);
            group_sums[group_index * MP + row] = 0.0f;
        }
        return;
    }

    const int block_offset = int(block_row) * N;
    const int sign_offset = block_in_row * N;

    threadgroup float block_values[N];

#pragma clang loop unroll(full)
    for (short read_step = 0; read_step < max_radix / read_width; read_step++) {
        const short element_index = read_step * read_width * num_threads + thread_index * read_width;
        const vec<T, 4> activation_quad =
            *(const device vec<T, 4>*)(activations + block_offset + element_index);
        const float4 sign_quad = *(const device float4*)(signs + sign_offset + element_index);
        *(threadgroup float4*)(block_values + element_index) = float4(activation_quad) * sign_quad;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    astronomical_hadamard_block_transform<LOG_BLOCK>(block_values, thread_index);

#pragma clang loop unroll(full)
    for (short read_step = 0; read_step < max_radix / read_width; read_step++) {
        const short element_index = read_step * read_width * num_threads + thread_index * read_width;
        const float4 transformed_quad = *(const threadgroup float4*)(block_values + element_index);
        const vec<T, 4> rounded_quad = vec<T, 4>(transformed_quad * SIGNED_ROTATION_SCALE);
        *(device vec<T, 4>*)(rotated + block_offset + element_index) = rounded_quad;
        *(threadgroup float4*)(block_values + element_index) = float4(rounded_quad);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (GS == 128 && num_threads >= GROUPS_PER_BLOCK * 8) {
        if (int(thread_index) < GROUPS_PER_BLOCK * 8) {
            const int local_group = int(thread_index) >> 3;
            const int group_lane = int(thread_index) & 7;
            float partial = pairwise_sum_16_threadgroup(
                block_values + local_group * 128 + group_lane * 16);
            partial += simd_shuffle_xor(partial, 1);
            partial += simd_shuffle_xor(partial, 2);
            partial += simd_shuffle_xor(partial, 4);
            if (group_lane == 0) {
                const int group_index = block_in_row * GROUPS_PER_BLOCK + local_group;
                group_sums[group_index * MP + row] = partial;
            }
        }
    } else if constexpr (GS == 64 && num_threads >= GROUPS_PER_BLOCK * 4) {
        if (int(thread_index) < GROUPS_PER_BLOCK * 4) {
            const int local_group = int(thread_index) >> 2;
            const int group_lane = int(thread_index) & 3;
            float partial = pairwise_sum_16_threadgroup(
                block_values + local_group * 64 + group_lane * 16);
            partial += simd_shuffle_xor(partial, 1);
            partial += simd_shuffle_xor(partial, 2);
            if (group_lane == 0) {
                const int group_index = block_in_row * GROUPS_PER_BLOCK + local_group;
                group_sums[group_index * MP + row] = partial;
            }
        }
    } else if (int(thread_index) < GROUPS_PER_BLOCK) {
        const int group_base = int(thread_index) * GS;
        float group_sum = 0.0f;
        if constexpr (GS == 64) {
            group_sum = pairwise_sum_64_threadgroup(block_values + group_base);
        } else if constexpr (GS == 128) {
            group_sum = pairwise_sum_128_threadgroup(block_values + group_base);
        } else {
            for (int value_index = 0; value_index < GS; value_index++) {
                group_sum += block_values[group_base + value_index];
            }
        }
        const int group_index = block_in_row * GROUPS_PER_BLOCK + int(thread_index);
        group_sums[group_index * MP + row] = group_sum;
    }
