// Tiled bank-conflict-free token-major `[1, valid_tokens, C]` IN_T to
// zero-padded channel-major `[tile_count, C, TILE_WIDTH]` float16 transpose+cast
// kernel with optional per-token `[-1, 1]` unit scaling from precomputed row peaks
// (`astro_family_qwen4_hybrid_token_major_row_peaks`) for Apple Neural Engine
// prefill slices (issue #3662).
//
// Both `COMPUTE_UNIT_SCALE == 0` and `COMPUTE_UNIT_SCALE != 0` run with the full
// 2D `[256, (tile_count * TILE_WIDTH) / 32, C / 32]` grid (8,192 threadgroups at
// T=4096, C=2048) and a single `threadgroup_barrier`, eliminating the earlier
// `grid_z = 1` 129-barrier serial channel loop.
//
// Inputs:
//   token_major        [1, valid_tokens, C]         (IN_T)
//   precomputed_peaks  [tile_count, TILE_WIDTH] when COMPUTE_UNIT_SCALE != 0,
//                      or `[1]` placeholder when COMPUTE_UNIT_SCALE == 0 (float)
// Output:
//   channel_major_fp16 [tile_count, C, TILE_WIDTH]  (float16_t)
//
// @input token_major IN_T
// @input precomputed_peaks float may-be-small
// @output channel_major_fp16 float16_t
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
// @probe none, uses only standard Metal threadgroup memory

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;
    const uint channel_base = threadgroup_position_in_grid.z * 32u;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;

    const uint total_rows = (uint)token_major_shape[1];
    const size_t total_channels = (size_t)token_major_shape[2];
    const size_t tile_channel_base = (size_t)tile_index * total_channels;

    threadgroup float16_t transpose_tile[32][33];

    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const uint global_token = global_token_base + token_in_block;
        if (global_token < total_rows) {
            const size_t input_offset =
                (size_t)global_token * total_channels + channel_base + lane;
            if (COMPUTE_UNIT_SCALE == 0) {
                transpose_tile[token_in_block][lane] = float16_t(token_major[input_offset]);
            } else {
                // `global_token` is uniform across all 32 lanes of `simd_group`.
                const float inv_peak = 1.0f / precomputed_peaks[(size_t)global_token];
                const float value_f32 = float(float16_t(token_major[input_offset]));
                transpose_tile[token_in_block][lane] = float16_t(value_f32 * inv_peak);
            }
        } else {
            transpose_tile[token_in_block][lane] = float16_t(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < 4u; ++step) {
        const uint channel_in_chunk = step * 8u + simd_group;
        const size_t output_offset =
            (tile_channel_base + channel_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
            + token_in_tile_base + lane;
        channel_major_fp16[output_offset] = transpose_tile[lane][channel_in_chunk];
    }
