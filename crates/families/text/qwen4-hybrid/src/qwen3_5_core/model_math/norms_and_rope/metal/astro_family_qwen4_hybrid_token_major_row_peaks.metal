// Zero-barrier coalesced per-token FP16 peak extractor for `PreScaledW8A8`
// Apple Neural Engine input tiles.
//
// Why this exists as a separate pass ahead of `token_major_to_channel_major_fp16`:
// Computing `max_c |x|` and transposing 32x32 tiles inside a single `grid_z = 1`
// kernel (`[256, T / 32, 1]`, only 64–128 threadgroups) serialized 64 channel
// loop iterations and 129 `threadgroup_barrier`s per threadgroup, starving 20-core
// Apple GPUs. Splitting peak extraction into `[256, (tile_count * TILE_WIDTH) / 8, 1]`
// (512 zero-barrier threadgroups at T=4096, 1 simdgroup per token row) followed by
// `[256, (tile_count * TILE_WIDTH) / 32, C / 32]` (8,192 1-barrier threadgroups)
// saturates all GPU cores and cuts `PreScaledW8A8` tile preparation to ~30 us.
//
// Input:
//   token_major [1, valid_tokens, C]               (IN_T)
// Output:
//   token_peaks [tile_count, TILE_WIDTH]           (float)
//
// Grid: `[256, (tile_count * TILE_WIDTH) / 8, 1]`, threadgroup: `[256, 1, 1]`.
//
// @input token_major IN_T
// @output token_peaks float
// @template IN_T typename
// @compile-with IN_T=bfloat16_t
// @compile-with IN_T=float16_t
// @compile-with IN_T=float
// @contract qwen4_hybrid qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal simd_max

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint global_token = threadgroup_position_in_grid.y * 8u + simd_group;

    const uint total_rows = (uint)token_major_shape[1];
    const size_t total_channels = (size_t)token_major_shape[2];

    float local_peak = 0.0f;
    if (global_token < total_rows) {
        const size_t row_base = (size_t)global_token * total_channels;
        for (size_t channel = (size_t)lane; channel < total_channels; channel += 32u) {
            // Convert through float16 before taking max to match the exact fp16
            // dynamic range seen by `channel_major_fp16_unit_scale`.
            local_peak = max(local_peak, abs(float(float16_t(token_major[row_base + channel]))));
        }
    }
    const float token_peak = max(simd_max(local_peak), 1.0f / 1024.0f);
    if (lane == 0u) {
        token_peaks[(size_t)global_token] = token_peak;
    }
