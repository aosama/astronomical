// Tiled bank-conflict-free token-major `[1, tile_count * TILE_WIDTH, C]` IN_T
// to channel-major `[tile_count, C, TILE_WIDTH]` float16 transpose+cast kernel
// with optional fused per-token peak extraction and `[-1, 1]` unit scaling for
// Apple Neural Engine prefill slices (issue #3662).
//
// Replaces 6–7 separate MLX operations (`astype`, `reshape`, `transpose`,
// `slice`, `slice`, `concatenate`, plus `channel_major_fp16_unit_scale`) with
// one coalesced Metal launch (3x lower DRAM traffic across 40–80 ANE layers).
//
// When `COMPUTE_UNIT_SCALE == 0`, grid is `[256, (tile_count * TILE_WIDTH) / 32, C / 32]`
// and each threadgroup transposes one 32x32 block through `transpose_tile[32][33]`
// threadgroup SRAM. When `COMPUTE_UNIT_SCALE != 0`, grid is
// `[256, (tile_count * TILE_WIDTH) / 32, 1]`: Pass 1 streams across all `C`
// channels for 32 tokens using `simd_max` (100% coalesced, fitting inside L2
// cache), and Pass 2 rescales and writes coalesced 32x32 channel-major tiles.
//
// Input:
//   token_major        [1, tile_count * TILE_WIDTH, C] (IN_T)
// Outputs:
//   channel_major_fp16 [tile_count, C, TILE_WIDTH]     (float16_t)
//   token_peaks        [tile_count, TILE_WIDTH] when COMPUTE_UNIT_SCALE != 0,
//                      or `[1]` unused placeholder when COMPUTE_UNIT_SCALE == 0 (float)
//
// @input token_major IN_T
// @output channel_major_fp16 float16_t
// @output token_peaks float
// @template IN_T typename
// @template TILE_WIDTH int
// @template COMPUTE_UNIT_SCALE int
// @compile-with IN_T=bfloat16_t TILE_WIDTH=512 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=bfloat16_t TILE_WIDTH=512 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=bfloat16_t TILE_WIDTH=1024 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=bfloat16_t TILE_WIDTH=1024 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=bfloat16_t TILE_WIDTH=2048 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=bfloat16_t TILE_WIDTH=2048 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=bfloat16_t TILE_WIDTH=64 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=bfloat16_t TILE_WIDTH=64 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=float16_t TILE_WIDTH=512 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=float16_t TILE_WIDTH=512 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=float16_t TILE_WIDTH=64 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=float16_t TILE_WIDTH=64 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=float TILE_WIDTH=512 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=float TILE_WIDTH=512 COMPUTE_UNIT_SCALE=1
// @compile-with IN_T=float TILE_WIDTH=64 COMPUTE_UNIT_SCALE=0
// @compile-with IN_T=float TILE_WIDTH=64 COMPUTE_UNIT_SCALE=1
// @contract qwen4_hybrid qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal threadgroup memory and simd_max

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;

    const size_t total_channels = (size_t)token_major_shape[2];
    const size_t tile_channel_base = (size_t)tile_index * total_channels;

    threadgroup float16_t transpose_tile[32][33];

    if (COMPUTE_UNIT_SCALE == 0) {
        const uint channel_base = threadgroup_position_in_grid.z * 32u;
        for (uint step = 0u; step < 4u; ++step) {
            const uint token_in_block = step * 8u + simd_group;
            const size_t input_offset =
                (size_t)(global_token_base + token_in_block) * total_channels
                + channel_base + lane;
            transpose_tile[token_in_block][lane] = float16_t(token_major[input_offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < 4u; ++step) {
            const uint channel_in_chunk = step * 8u + simd_group;
            const size_t output_offset =
                (tile_channel_base + channel_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
                + token_in_tile_base + lane;
            channel_major_fp16[output_offset] = transpose_tile[lane][channel_in_chunk];
        }
        return;
    }

    // Pass 1: 8 simdgroups compute per-token dynamic peak `max(max_c |x|, 2^-10)`
    // across all `C` channels with 100% coalesced 64-byte loads.
    threadgroup float inverse_peaks[32];
    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const size_t row_base = (size_t)(global_token_base + token_in_block) * total_channels;
        float local_peak = 0.0f;
        for (size_t channel = (size_t)lane; channel < total_channels; channel += 32u) {
            // Convert through float16 before taking max to match the exact fp16
            // dynamic range seen by `channel_major_fp16_unit_scale`.
            local_peak = max(local_peak, abs(float(float16_t(token_major[row_base + channel]))));
        }
        const float token_peak = max(simd_max(local_peak), 1.0f / 1024.0f);
        if (lane == 0u) {
            token_peaks[(size_t)(global_token_base + token_in_block)] = token_peak;
            inverse_peaks[token_in_block] = 1.0f / token_peak;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: stream 32-channel blocks from L2 cache, scale into `[-1, 1]` fp16,
    // transpose through `transpose_tile[32][33]`, and write coalesced rows.
    for (size_t channel_base = 0u; channel_base < total_channels; channel_base += 32u) {
        for (uint step = 0u; step < 4u; ++step) {
            const uint token_in_block = step * 8u + simd_group;
            const size_t input_offset =
                (size_t)(global_token_base + token_in_block) * total_channels
                + channel_base + lane;
            const float value_f32 = float(float16_t(token_major[input_offset]));
            transpose_tile[token_in_block][lane] =
                float16_t(value_f32 * inverse_peaks[token_in_block]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < 4u; ++step) {
            const uint channel_in_chunk = step * 8u + simd_group;
            const size_t output_offset =
                (tile_channel_base + channel_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
                + token_in_tile_base + lane;
            channel_major_fp16[output_offset] = transpose_tile[lane][channel_in_chunk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
