// Fused hyper-connection lane-mixing read + channel-major FP16 ANE tile
// emitter (with optional `PreScaledW8A8` per-token peak extraction and
// `[-1, 1]` rescaling) for Qwen4 Dual ANE + GPU prompt prefill (issue #3688).
//
// Eliminates the standalone `token_major_to_channel_major_fp16` dispatch across
// all 80 ANE overlap boundaries (40 Shared Expert + 40 in_proj_z/q_gate) per
// prefill chunk while keeping `block_input` bit-identical to
// `astro_family_qwen4_hybrid_lane_mixing_read.metal` (`max_ulp == 0`) and
// keeping `channel_major_fp16` / `token_peaks` exact against
// `astro_family_qwen4_hybrid_token_major_to_channel_major_fp16.metal`.
//
// Threadgroup geometry (256 threads = 8 simdgroups covering 32 tokens):
// - `COMPUTE_UNIT_SCALE == 0` (Shared Expert FP16): grid `[256, ceil(T/32), H/32]`.
//   Each threadgroup reads 4 lanes of 32 tokens x 32 channels (100% coalesced
//   64-byte loads), writes bit-exact `block_input` (coalesced), transposes
//   through `transpose_tile[32][33]` (2.1 KiB SRAM), and writes coalesced
//   64-byte channel-major FP16 rows for all full `TILE_WIDTH` tiles. Trailing
//   tail tokens (`>= floor(T / TILE_WIDTH) * TILE_WIDTH`) write only
//   `block_input` and exit before the transpose barrier.
// - `COMPUTE_UNIT_SCALE != 0` (`PreScaledW8A8` `in_proj_z` / `q_gate`): grid
//   `[256, ceil(T/32), 1]`. Pass 1 streams each token row across `0..H` once
//   (coalesced), writes bit-exact `block_input` (hot in L2: 128 KiB/TG), and
//   reduces `token_peak = max(simd_max(|float(float16_t(val))|), 2^-10)` in a
//   single scalar register (zero `alloca` / zero spills). After a device +
//   threadgroup fence, Pass 2 reads L2-hot `block_input`, rescales into
//   `[-1, 1]` FP16, transposes through `transpose_tile[32][33]`, and writes
//   100% coalesced 64-byte channel-major rows.
//
// @input raw_weights T
// @input normalized T
// @output block_input T
// @output channel_major_fp16 float16_t
// @output token_peaks float
// @template T typename
// @template H int
// @template L int
// @template TILE_WIDTH int
// @template COMPUTE_UNIT_SCALE int
// @compile-with T=bfloat16_t H=2048 L=4 TILE_WIDTH=512 COMPUTE_UNIT_SCALE=0
// @compile-with T=bfloat16_t H=2048 L=4 TILE_WIDTH=512 COMPUTE_UNIT_SCALE=1
// @compile-with T=bfloat16_t H=2560 L=4 TILE_WIDTH=512 COMPUTE_UNIT_SCALE=0
// @compile-with T=bfloat16_t H=2560 L=4 TILE_WIDTH=512 COMPUTE_UNIT_SCALE=1
// @compile-with T=bfloat16_t H=64 L=4 TILE_WIDTH=64 COMPUTE_UNIT_SCALE=0
// @compile-with T=bfloat16_t H=64 L=4 TILE_WIDTH=64 COMPUTE_UNIT_SCALE=1
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;

    const uint total_rows = (uint)raw_weights_shape[1];
    const uint tile_count = total_rows / uint(TILE_WIDTH);
    const uint offloaded_tokens = tile_count * uint(TILE_WIDTH);

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;
    const size_t tile_channel_base = (size_t)tile_index * (size_t)uint(H);

    const T inverse_lanes = T(1.0f / float(L));
    threadgroup float16_t transpose_tile[32][33];

    if (COMPUTE_UNIT_SCALE == 0) {
        const uint channel_base = threadgroup_position_in_grid.z * 32u;
        const uint channel = channel_base + lane;
        for (uint step = 0u; step < 4u; ++step) {
            const uint token_in_block = step * 8u + simd_group;
            const uint global_token = global_token_base + token_in_block;
            if (global_token < total_rows) {
                const size_t row_base =
                    (size_t)global_token * (size_t)uint(L) * (size_t)uint(H) + (size_t)channel;
                T lane_sum = T(0.0f);
                for (uint lane_idx = 0u; lane_idx < uint(L); ++lane_idx) {
                    const size_t element = row_base + (size_t)lane_idx * (size_t)uint(H);
                    const T raw = raw_weights[element];
                    auto y = 1 / (1 + metal::precise::exp(metal::abs(raw)));
                    const T weight = (raw < 0) ? y : 1 - y;
                    const T weighted = weight * normalized[element];
                    lane_sum = lane_sum + weighted;
                }
                const T out_val = lane_sum * inverse_lanes;
                block_input[(size_t)global_token * (size_t)uint(H) + (size_t)channel] = out_val;
                if (global_token_base < offloaded_tokens) {
                    transpose_tile[token_in_block][lane] = float16_t(out_val);
                }
            }
        }
        if (global_token_base >= offloaded_tokens) {
            return;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < 4u; ++step) {
            const uint channel_in_chunk = step * 8u + simd_group;
            const size_t output_offset =
                (tile_channel_base + (size_t)(channel_base + channel_in_chunk))
                    * (size_t)uint(TILE_WIDTH)
                + (size_t)(token_in_tile_base + lane);
            channel_major_fp16[output_offset] = transpose_tile[lane][channel_in_chunk];
        }
        return;
    }

    // Pass 1 (COMPUTE_UNIT_SCALE != 0): compute bit-exact `block_input` and
    // per-token FP16 peak in one coalesced pass per token row.
    threadgroup float inverse_peaks[32];
    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const uint global_token = global_token_base + token_in_block;
        float local_peak = 0.0f;
        if (global_token < total_rows) {
            const size_t row_lane_base =
                (size_t)global_token * (size_t)uint(L) * (size_t)uint(H);
            const size_t row_out_base = (size_t)global_token * (size_t)uint(H);
            for (uint channel_base = 0u; channel_base < uint(H); channel_base += 32u) {
                const uint channel = channel_base + lane;
                T lane_sum = T(0.0f);
                for (uint lane_idx = 0u; lane_idx < uint(L); ++lane_idx) {
                    const size_t element =
                        row_lane_base + (size_t)lane_idx * (size_t)uint(H) + (size_t)channel;
                    const T raw = raw_weights[element];
                    auto y = 1 / (1 + metal::precise::exp(metal::abs(raw)));
                    const T weight = (raw < 0) ? y : 1 - y;
                    const T weighted = weight * normalized[element];
                    lane_sum = lane_sum + weighted;
                }
                const T out_val = lane_sum * inverse_lanes;
                block_input[row_out_base + (size_t)channel] = out_val;
                local_peak = max(local_peak, abs(float(float16_t(out_val))));
            }
        }
        if (global_token_base < offloaded_tokens) {
            const float token_peak = max(simd_max(local_peak), 1.0f / 1024.0f);
            if (lane == 0u) {
                token_peaks[(size_t)global_token] = token_peak;
                inverse_peaks[token_in_block] = 1.0f / token_peak;
            }
        }
    }
    if (global_token_base >= offloaded_tokens) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 2: stream L2-hot `block_input` in 32-channel blocks, rescale into
    // `[-1, 1]` FP16, transpose through `transpose_tile[32][33]`, and emit
    // 100% coalesced 64-byte channel-major rows.
    for (uint channel_base = 0u; channel_base < uint(H); channel_base += 32u) {
        for (uint step = 0u; step < 4u; ++step) {
            const uint token_in_block = step * 8u + simd_group;
            const size_t input_offset =
                (size_t)(global_token_base + token_in_block) * (size_t)uint(H)
                + (size_t)(channel_base + lane);
            const float value_f32 = float(float16_t(block_input[input_offset]));
            transpose_tile[token_in_block][lane] =
                float16_t(value_f32 * inverse_peaks[token_in_block]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < 4u; ++step) {
            const uint channel_in_chunk = step * 8u + simd_group;
            const size_t output_offset =
                (tile_channel_base + (size_t)(channel_base + channel_in_chunk))
                    * (size_t)uint(TILE_WIDTH)
                + (size_t)(token_in_tile_base + lane);
            channel_major_fp16[output_offset] = transpose_tile[lane][channel_in_chunk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
