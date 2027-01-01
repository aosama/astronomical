// Fused full-attention head-merge + sigmoid output gate + tiled channel-major
// `[tile_count, H * D, TILE_WIDTH]` float16 emission for Apple Neural Engine
// `Mixer OUT` Thermal Offload Mode (#3661).
//
// Replaces transpose([0, 2, 1, 3]) + reshape([1, T, H * D]) + compiled
// attention sigmoid gate + astype(Float16) + 3D transpose + slice/concat across
// all 10 Qwen4 full-attention layers (dense, quantized-KV, and sparse paths)
// with one 250+ GB/s coalesced Metal launch using 2.1 KB of bank-conflict-free
// threadgroup SRAM.
//
// Inputs:
//   attended    [1, H, T, D]     (dtype T; T = tile_count * TILE_WIDTH)
//   output_gate [1, T, H * D]    (dtype T)
// Output:
//   channel_major_fp16 [tile_count, H * D, TILE_WIDTH] (float16_t)
//
// Grid: `[256, T / 32, (H * D) / 32]`, threadgroup: `[256, 1, 1]`.
//
// @input attended T
// @input output_gate T
// @output channel_major_fp16 float16_t
// @template T typename
// @template H int
// @template D int
// @template TILE_WIDTH int
// @compile-with T=bfloat16_t H=16 D=256 TILE_WIDTH=512
// @compile-with T=bfloat16_t H=16 D=256 TILE_WIDTH=1024
// @compile-with T=bfloat16_t H=16 D=256 TILE_WIDTH=2048
// @compile-with T=bfloat16_t H=16 D=256 TILE_WIDTH=64
// @compile-with T=float16_t H=8 D=128 TILE_WIDTH=64
// @contract qwen4_hybrid qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::mixer_out_channel_major_kernels_tests
// @probe none, uses only standard Metal threadgroup memory and float32 exp

    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint token_block = threadgroup_position_in_grid.y;
    const uint channel_block = threadgroup_position_in_grid.z;

    constexpr uint BLOCKS_PER_TILE = uint(TILE_WIDTH) / 32u;
    const uint tile_index = token_block / BLOCKS_PER_TILE;
    const uint token_in_tile_base = (token_block % BLOCKS_PER_TILE) * 32u;
    const uint global_token_base = token_block * 32u;

    const uint channel_base = channel_block * 32u;
    const uint head_index = channel_base / uint(D);
    const uint dim_base = channel_base % uint(D);

    const size_t total_tokens = (size_t)attended_shape[2];
    const size_t total_channels = (size_t)uint(H) * uint(D);

    threadgroup float16_t transpose_tile[32][33];
    for (uint step = 0u; step < 4u; ++step) {
        const uint token_in_block = step * 8u + simd_group;
        const size_t token_row = (size_t)(global_token_base + token_in_block);
        const size_t attended_offset =
            ((size_t)head_index * total_tokens + token_row) * uint(D) + dim_base + lane;
        const size_t gate_offset = token_row * total_channels + channel_base + lane;
        const T attended_value = attended[attended_offset];
        const T gate_value = output_gate[gate_offset];
        // Match MLX's Metal Sigmoid<T> + Multiply<T> bit-for-bit (`unary_ops.h:308`).
        const T exp_abs = T(metal::precise::exp(metal::abs(float(gate_value))));
        const T y = T(1.0f) / (T(1.0f) + exp_abs);
        const T sigmoid_value = (gate_value < T(0.0f)) ? y : (T(1.0f) - y);
        transpose_tile[lane][token_in_block] = float16_t(attended_value * sigmoid_value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t tile_channel_base = (size_t)tile_index * total_channels + channel_base;
    for (uint step = 0u; step < 4u; ++step) {
        const uint channel_in_chunk = step * 8u + simd_group;
        const size_t output_offset =
            (tile_channel_base + channel_in_chunk) * (size_t)uint(TILE_WIDTH)
            + token_in_tile_base + lane;
        channel_major_fp16[output_offset] = transpose_tile[channel_in_chunk][lane];
    }
