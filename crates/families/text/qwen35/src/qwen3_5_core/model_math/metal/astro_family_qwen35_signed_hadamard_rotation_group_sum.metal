// Fused forward signed Hadamard rotation and per-group sums for register-
// ordered projections: produces the exact same rotated activations [M, K] T
// as astro_family_qwen35_signed_hadamard_rotation and the exact same padded
// group sums [K / GS, MP] float32 as astro_primitive_row_batched_group_sum in
// one launch, without re-reading the rotated activations from device memory.
//
// Each threadgroup owns one Hadamard block of size N = 1 << LOG_BLOCK (a
// multiple of GS) for one row. Padded rows (M <= row < MP) zero their group
// sum entries and exit without touching activations or rotated. For real rows,
// the rounded T values are written to rotated and parked back in threadgroup
// SRAM so GROUPS_PER_BLOCK threads reduce each GS-element group using the
// shared 32-leaf pairwise tree for GS in {64, 128} (bit-identical to
// astro_primitive_row_batched_group_sum and the single-row register-ordered
// kernels) or sequential index order 0..GS-1 for other group sizes.
//
// @header astro_primitive_pairwise_group_sum.h astro_family_qwen35_signed_hadamard_rotation.h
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
        short element_index = read_step * read_width * num_threads + thread_index * read_width;
#pragma clang loop unroll(full)
        for (short lane = 0; lane < read_width; lane++) {
            block_values[element_index + lane] =
                float(activations[block_offset + element_index + lane]) * signs[sign_offset + element_index + lane];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    astronomical_hadamard_block_transform<LOG_BLOCK>(block_values, thread_index);

#pragma clang loop unroll(full)
    for (short read_step = 0; read_step < max_radix / read_width; read_step++) {
        short element_index = read_step * read_width * num_threads + thread_index * read_width;
#pragma clang loop unroll(full)
        for (short lane = 0; lane < read_width; lane++) {
            const T rounded = T(block_values[element_index + lane] * SIGNED_ROTATION_SCALE);
            rotated[block_offset + element_index + lane] = rounded;
            block_values[element_index + lane] = float(rounded);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(thread_index) < GROUPS_PER_BLOCK) {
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
