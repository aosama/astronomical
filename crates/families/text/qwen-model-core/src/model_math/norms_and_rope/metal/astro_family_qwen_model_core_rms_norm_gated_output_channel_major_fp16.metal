// Fused GDN per-head RMSNorm + float32 SiLU/Sigmoid output gate + tiled
// channel-major `[tile_count, H_V * D, TILE_WIDTH]` float16 emission for Apple
// Neural Engine `Mixer OUT` Thermal Offload Mode (#3661).
//
// Eliminates the intermediate BF16 gated tensor, FP16 cast, and uncoalesced
// 3D transpose+slice+concat pass on all 30 Qwen4 Gated DeltaNet layers. Each
// 256-thread (8-simdgroup) threadgroup processes one 32-token block of one
// value head (`H_V`), reads `recurrent_output` and `output_gate` in coalesced
// 64-byte transactions, transposes 32x32 tiles through bank-conflict-free
// `tile_buf[32][33]` threadgroup SRAM (2.1 KB), and stores coalesced 64-byte
// channel-major fp16 rows directly ready for ANE IOSurface transfer.
//
// Inputs:
//   recurrent_output [1, T, H_V, D]   (dtype T; T = tile_count * TILE_WIDTH)
//   output_gate      [1, T, H_V, D] when GATE_COL_OFFSET == 0, or contiguous
//                    fused `[1, T, TOTAL_COLS]` when GATE_COL_OFFSET > 0
//   norm_weight      [D]              (dtype TW)
//   epsilon_param    [1]              (float)
// Output:
//   channel_major_fp16 [tile_count, H_V * D, TILE_WIDTH] (float16_t)
//
// Grid: `[256, T / 32, H_V]`, threadgroup: `[256, 1, 1]`.
//
// @input recurrent_output T
// @input output_gate T
// @input norm_weight TW
// @input epsilon_param float always-small
// @output channel_major_fp16 float16_t
// @template T typename
// @template TW typename
// @template H_V int
// @template D int
// @template USE_SIGMOID int
// @template GATE_COL_OFFSET int
// @template TILE_WIDTH int
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=8192 TILE_WIDTH=512
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=8192 TILE_WIDTH=1024
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=8192 TILE_WIDTH=2048
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=0 TILE_WIDTH=512
// @compile-with T=bfloat16_t TW=float H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=0 TILE_WIDTH=64
// @compile-with T=float16_t TW=float16_t H_V=32 D=128 USE_SIGMOID=0 GATE_COL_OFFSET=0 TILE_WIDTH=64
// @contract qwen35 qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal simd_sum, threadgroup memory, and float32 exp

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;
    const uint head_index = threadgroup_position_in_grid.z;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;

    // Pass 1: each of the 8 simdgroups computes inv_rms for its 4 tokens and
    // keeps the 4 scalars in registers (zero shared-memory round-trip).
    float inv_rms_for_step[4];
    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const size_t x_row_base =
            ((size_t)(global_token_base + token_in_block) * uint(H_V) + head_index) * uint(D);
        float sum_sq = 0.0f;
        for (uint dim_index = lane; dim_index < uint(D); dim_index += 32u) {
            const float value = float(recurrent_output[x_row_base + dim_index]);
            sum_sq = fma(value, value, sum_sq);
        }
        inv_rms_for_step[step] = rsqrt(simd_sum(sum_sq) / float(D) + epsilon_param[0]);
    }

    // Pass 2: normalize, gate, transpose 32 channels x 32 tokens in padded
    // threadgroup SRAM, and store coalesced channel-major fp16 rows.
    threadgroup float16_t transpose_tile[32][33];
    const size_t total_channels = (size_t)uint(H_V) * uint(D);
    const size_t gate_row_stride =
        (GATE_COL_OFFSET == 0) ? total_channels : (size_t)output_gate_shape[2];
    const size_t tile_head_channel_base =
        (size_t)tile_index * total_channels + (size_t)head_index * uint(D);

    for (uint dim_base = 0u; dim_base < uint(D); dim_base += 32u) {
        const float weight_value = float(norm_weight[dim_base + lane]);
        for (uint step = 0u; step < 4u; ++step) {
            const uint token_in_block = step * 8u + simd_group;
            const size_t token_row = (size_t)(global_token_base + token_in_block);
            const size_t x_offset =
                (token_row * uint(H_V) + head_index) * uint(D) + dim_base + lane;
            const size_t gate_offset = (GATE_COL_OFFSET == 0)
                ? x_offset
                : (token_row * gate_row_stride + (size_t)uint(GATE_COL_OFFSET)
                    + (size_t)head_index * uint(D) + dim_base + lane);
            // Round normalized value to `T` before float32 gating so output
            // matches `astro_family_qwen_model_core_rms_norm_gated_output.metal`
            // bit-for-bit prior to the final `float16_t` cast.
            const float normed =
                float(T((float(recurrent_output[x_offset]) * inv_rms_for_step[step]) * weight_value));
            const float gate_value = float(output_gate[gate_offset]);
            const float sigmoid_value = 1.0f / (1.0f + exp(-gate_value));
            const float activated =
                (USE_SIGMOID != 0) ? sigmoid_value : (gate_value * sigmoid_value);
            transpose_tile[lane][token_in_block] = float16_t(T(normed * activated));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < 4u; ++step) {
            const uint channel_in_chunk = step * 8u + simd_group;
            const size_t output_offset =
                (tile_head_channel_base + dim_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
                + token_in_tile_base + lane;
            channel_major_fp16[output_offset] = transpose_tile[channel_in_chunk][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
