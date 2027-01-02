// Tiled bank-conflict-free channel-major `[tile_count, C, TILE_WIDTH]` float16
// to token-major `[1, tile_count * TILE_WIDTH, C]` OUT_T transpose+cast kernel
// with optional per-token peak restoration (`PreScaledW8A8`) and optional fused
// residual addition (`ADD_RESIDUAL`, eliminating the standalone `[1, T, C]`
// `add` launch and 64 MiB/layer DRAM round-trip when combining ANE Shared
// Expert outputs with GPU routed-expert sums).
//
// Inputs:
//   channel_major_fp16 [tile_count, C, TILE_WIDTH] (float16_t)
//   token_peaks        [tile_count, TILE_WIDTH] when APPLY_TOKEN_SCALE != 0,
//                      or `[1]` placeholder when APPLY_TOKEN_SCALE == 0 (float)
//   residual           [1, valid_tokens, C] when ADD_RESIDUAL != 0,
//                      or `[1]` placeholder when ADD_RESIDUAL == 0 (OUT_T)
//   valid_tokens_param [1] valid output token count (`<= tile_count * TILE_WIDTH`) (int)
// Output:
//   token_major        [1, valid_tokens, C] (OUT_T)
//
// Grid: `[256, ceil(valid_tokens / 32), C / 32]`, threadgroup: `[256, 1, 1]`.
//
// @input channel_major_fp16 float16_t
// @input token_peaks float may-be-small
// @input residual OUT_T may-be-small
// @input valid_tokens_param int may-be-small
// @output token_major OUT_T
// @template OUT_T typename
// @template TILE_WIDTH int
// @template APPLY_TOKEN_SCALE int
// @template ADD_RESIDUAL int
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=1
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=1024 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=1024 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=1024 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=2048 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=0
// @compile-with OUT_T=bfloat16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=1
// @compile-with OUT_T=float16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=float16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=float16_t TILE_WIDTH=512 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=0
// @compile-with OUT_T=float16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=float16_t TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=float TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=0
// @compile-with OUT_T=float TILE_WIDTH=64 APPLY_TOKEN_SCALE=0 ADD_RESIDUAL=1
// @compile-with OUT_T=float TILE_WIDTH=64 APPLY_TOKEN_SCALE=1 ADD_RESIDUAL=0
// @contract qwen4_hybrid qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal threadgroup memory

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;
    const uint channel_block = threadgroup_position_in_grid.z;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;

    const uint channel_base = channel_block * 32u;
    const size_t total_channels = (size_t)channel_major_fp16_shape[1];
    const size_t tile_channel_base = (size_t)tile_index * total_channels + channel_base;

    threadgroup float16_t transpose_tile[32][33];
    threadgroup float peak_tile[32];
    if (APPLY_TOKEN_SCALE != 0 && simd_group == 0u) {
        peak_tile[lane] = token_peaks[(size_t)(global_token_base + lane)];
    }
    for (uint step = 0u; step < 4u; ++step) {
        const uint channel_in_chunk = step * 8u + simd_group;
        const size_t input_offset =
            (tile_channel_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
            + token_in_tile_base + lane;
        transpose_tile[channel_in_chunk][lane] = channel_major_fp16[input_offset];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint valid_tokens = (uint)valid_tokens_param[0];
    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const uint global_token = global_token_base + token_in_block;
        if (global_token < valid_tokens) {
            const size_t output_offset =
                (size_t)global_token * total_channels + channel_base + lane;
            const float16_t raw_value = transpose_tile[lane][token_in_block];
            OUT_T converted = (APPLY_TOKEN_SCALE != 0)
                ? OUT_T(float(raw_value) * peak_tile[token_in_block])
                : OUT_T(raw_value);
            if (ADD_RESIDUAL != 0) {
                converted = residual[output_offset] + converted;
            }
            token_major[output_offset] = converted;
        }
    }
