// The one-time conversion of MLX's packed 2-bit group-128 layout into register
// order: Wq [N, K / 16] uint32 and its half or bf16 scales S and biases B
// [N, K / 128] in; R the codes in register order, one 256-word block per
// 32-column tile and 128-value group (tile-major), and P [K / 128, N] uint32
// scale-and-bias words out. One threadgroup of 256 threads converts one block.
//
// One 32-column x 128-value 2-bit tile occupies 256 uint32 words, the same
// size as one 32-column x 64-value 4-bit tile: low half (t < 128) holds the
// first 64 inputs (k_half = 0) and high half (t >= 128) holds inputs 64..127
// (k_half = 1). Each word holds the 16 two-bit codes one lane unpacks for one
// 8-column quadrant across a 64-input matmul2d tile, with even/odd pair halves
// in the low and high 16-bit halfwords so unpacking is eight shift-and-mask
// operations per word.
//
// @input Wq uint32_t
// @input S T
// @input B T
// @output R uint32_t
// @output P uint32_t
// @template T typename
// @template N int
// @template K int
// @compile-with T=float16_t N=5120 K=5120
// @compile-with T=float16_t N=32 K=128
// @compile-with T=bfloat16_t N=5120 K=5120
// @contract direct_mlx::register_ordered_matmul
// @probe row_batched_matmul

  constexpr int GROUP_COUNT = K / 128;
  const uint t = thread_position_in_threadgroup.x;
  const uint block = threadgroup_position_in_grid.x;
  const uint tile = block / GROUP_COUNT, group = block % GROUP_COUNT;
  const uint k_half = t >> 7;
  const uint lane = (t >> 2) & 31;
  const uint quadrant = t & 3;
  const uint column = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * quadrant;
  const uint bit_shift = 16 * ((lane >> 3) & 1) + 8 * (lane & 1);
  const device uint32_t* column_words =
      Wq + (size_t)(tile * 32 + column) * (K / 16) + group * 8 + k_half * 4;
  const uint a0 = (column_words[0] >> bit_shift) & 0xFFu;
  const uint c0 = (column_words[1] >> bit_shift) & 0xFFu;
  const uint a1 = (column_words[2] >> bit_shift) & 0xFFu;
  const uint c1 = (column_words[3] >> bit_shift) & 0xFFu;
  const uint byte0 = (a0 & 0x3u) | (((a0 >> 4) & 0x3u) << 2)
      | ((a1 & 0x3u) << 4) | (((a1 >> 4) & 0x3u) << 6);
  const uint byte1 = (c0 & 0x3u) | (((c0 >> 4) & 0x3u) << 2)
      | ((c1 & 0x3u) << 4) | (((c1 >> 4) & 0x3u) << 6);
  const uint byte2 = ((a0 >> 2) & 0x3u) | (((a0 >> 6) & 0x3u) << 2)
      | (((a1 >> 2) & 0x3u) << 4) | (((a1 >> 6) & 0x3u) << 6);
  const uint byte3 = ((c0 >> 2) & 0x3u) | (((c0 >> 6) & 0x3u) << 2)
      | (((c1 >> 2) & 0x3u) << 4) | (((c1 >> 6) & 0x3u) << 6);
  R[(size_t)block * 256 + t] = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);
  if (t < 32) {
    const uint output_column = tile * 32 + t;
    const uint scale_bits = as_type<ushort>(S[(size_t)output_column * GROUP_COUNT + group]);
    const uint bias_bits = as_type<ushort>(B[(size_t)output_column * GROUP_COUNT + group]);
    P[(size_t)group * N + output_column] = scale_bits | (bias_bits << 16);
  }
