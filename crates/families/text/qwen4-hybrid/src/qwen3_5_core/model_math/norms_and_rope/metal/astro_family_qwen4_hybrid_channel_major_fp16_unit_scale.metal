// Coalesced per-token dynamic peak extraction and unit-range `[-1, 1]` fp16
// rescaling for Apple Neural Engine `PreScaledW8A8` `Mixer OUT` offload
// (issue #3661).
//
// Moves `abs -> reduce_max -> max(2^-10) -> reciprocal -> mul` off the ANE
// onto Apple Silicon's GPU, cutting the ANE MIL graph from 13 ops to 5 ops
// (`quantize_dequantize_int8 -> split -> 2x conv_int8 -> add`). Because the
// innermost axis of `[tile_count, C, TILE_WIDTH]` is `TILE_WIDTH` (tokens),
// each 256-thread (8-simdgroup) threadgroup owns 32 consecutive tokens
// (`lane = 0..31`) and streams across `C` channels with 100% coalesced 64-byte
// reads and writes (256 KB per threadgroup fits in L2/SLC so Pass 2 avoids
// DRAM re-reads). Output `token_peaks` `[tile_count, TILE_WIDTH]` (float) is
// multiplied back inside `channel_major_tiles_to_token_major` at zero extra
// memory traffic.
//
// Input:
//   channel_major_fp16 [tile_count, C, TILE_WIDTH] (float16_t)
// Outputs:
//   unit_scaled_fp16   [tile_count, C, TILE_WIDTH] (float16_t)
//   token_peaks        [tile_count, TILE_WIDTH]    (float)
//
// Grid: `[256, (tile_count * TILE_WIDTH) / 32, 1]`, threadgroup: `[256, 1, 1]`.
//
// @input channel_major_fp16 float16_t
// @output unit_scaled_fp16 float16_t
// @output token_peaks float
// @template TILE_WIDTH int
// @compile-with TILE_WIDTH=512
// @compile-with TILE_WIDTH=1024
// @compile-with TILE_WIDTH=2048
// @compile-with TILE_WIDTH=64
// @contract qwen4_hybrid qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal threadgroup memory and float32 max

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;

    const size_t total_channels = (size_t)channel_major_fp16_shape[1];
    const size_t tile_channel_base = (size_t)tile_index * total_channels;
    const size_t token_col = (size_t)(token_in_tile_base + lane);

    // Pass 1: 8 simdgroups stride across all channels; lane `t` tracks max|x|
    // for token `token_in_tile_base + t` with 64-byte coalesced loads.
    float local_peak = 0.0f;
    for (size_t channel = (size_t)simd_group; channel < total_channels; channel += 8u) {
        const size_t offset = (tile_channel_base + channel) * (size_t)uint(TILE_WIDTH) + token_col;
        local_peak = max(local_peak, abs(float(channel_major_fp16[offset])));
    }

    threadgroup float simd_peaks[8][33];
    simd_peaks[simd_group][lane] = local_peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce the 8 simdgroup partial maxima for this lane's token.
    float token_peak = 1.0f / 1024.0f;
    for (uint group_index = 0u; group_index < 8u; ++group_index) {
        token_peak = max(token_peak, simd_peaks[group_index][lane]);
    }
    if (simd_group == 0u) {
        token_peaks[(size_t)tile_index * (size_t)uint(TILE_WIDTH) + token_col] = token_peak;
    }

    // Pass 2: stream-scale channels into `[-1, 1]` fp16 from L2/SLC.
    const float inverse_peak = 1.0f / token_peak;
    for (size_t channel = (size_t)simd_group; channel < total_channels; channel += 8u) {
        const size_t offset = (tile_channel_base + channel) * (size_t)uint(TILE_WIDTH) + token_col;
        unit_scaled_fp16[offset] = float16_t(float(channel_major_fp16[offset]) * inverse_peak);
    }
