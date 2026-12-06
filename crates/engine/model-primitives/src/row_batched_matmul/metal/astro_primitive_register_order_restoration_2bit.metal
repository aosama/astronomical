// The 2-bit register-order conversion run backwards, for large prompt chunks
// and off-serving readers that need MLX's packed layout back: R and P as the
// 2-bit conversion writes them for a weight N wide, and tile_ids [T] int32,
// in; for the 32 columns of each listed tile in list order, Wq [32 T, K / 16]
// uint32 and S, B [32 T, K / 128] half or bf16 out. One threadgroup of 256
// threads restores one tile and group.
//
// @input R uint32_t
// @input P uint32_t
// @input tile_ids int32_t may-be-small
// @output Wq uint32_t
// @output S T
// @output B T
// @template T typename
// @template N int
// @template K int
// @compile-with T=float16_t N=5120 K=5120
// @compile-with T=float16_t N=32 K=128
// @compile-with T=bfloat16_t N=5120 K=5120
// @contract direct_mlx::register_ordered_matmul
// @probe none, it rebuilds MLX's layout for prompt chunks and off-serving readers; its contract compares the round trip with the original weight

  constexpr int GROUP_COUNT = K / 128;
  const uint t = thread_position_in_threadgroup.x;
  const uint block = threadgroup_position_in_grid.x;
  const uint listed_tile = block / GROUP_COUNT, group = block % GROUP_COUNT;
  const uint tile = uint(tile_ids[listed_tile]);
  const uint k_half = t >> 7;
  const uint lane = (t >> 2) & 31;
  const uint quadrant = t & 3;
  const uint column = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1) + 8 * quadrant;
  const uint byte_index = 2 * ((lane >> 3) & 1) + (lane & 1);
  const uint ordered = R[((size_t)tile * GROUP_COUNT + group) * 256 + t];
  const uint byte0 = ordered & 0xFFu;
  const uint byte1 = (ordered >> 8) & 0xFFu;
  const uint byte2 = (ordered >> 16) & 0xFFu;
  const uint byte3 = (ordered >> 24) & 0xFFu;
  const uint a0 = (byte0 & 0x3u) | ((byte2 & 0x3u) << 2)
      | (((byte0 >> 2) & 0x3u) << 4) | (((byte2 >> 2) & 0x3u) << 6);
  const uint c0 = (byte1 & 0x3u) | ((byte3 & 0x3u) << 2)
      | (((byte1 >> 2) & 0x3u) << 4) | (((byte3 >> 2) & 0x3u) << 6);
  const uint a1 = ((byte0 >> 4) & 0x3u) | (((byte2 >> 4) & 0x3u) << 2)
      | (((byte0 >> 6) & 0x3u) << 4) | (((byte2 >> 6) & 0x3u) << 6);
  const uint c1 = ((byte1 >> 4) & 0x3u) | (((byte3 >> 4) & 0x3u) << 2)
      | (((byte1 >> 6) & 0x3u) << 4) | (((byte3 >> 6) & 0x3u) << 6);
  threadgroup uchar column_bytes[1024];
  const uint word_base = column * 8 + k_half * 4;
  column_bytes[(word_base + 0) * 4 + byte_index] = uchar(a0);
  column_bytes[(word_base + 1) * 4 + byte_index] = uchar(c0);
  column_bytes[(word_base + 2) * 4 + byte_index] = uchar(a1);
  column_bytes[(word_base + 3) * 4 + byte_index] = uchar(c1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint restored_column = t / 8, restored_word = t % 8;
  const uint output_row = listed_tile * 32 + restored_column;
  Wq[(size_t)output_row * (K / 16) + group * 8 + restored_word] =
      uint(column_bytes[t * 4]) | (uint(column_bytes[t * 4 + 1]) << 8)
      | (uint(column_bytes[t * 4 + 2]) << 16) | (uint(column_bytes[t * 4 + 3]) << 24);
  if (t < 32) {
    const uint pair_word = P[(size_t)group * N + tile * 32 + t];
    S[(size_t)(listed_tile * 32 + t) * GROUP_COUNT + group] = as_type<T>(ushort(pair_word & 0xFFFFu));
    B[(size_t)(listed_tile * 32 + t) * GROUP_COUNT + group] = as_type<T>(ushort(pair_word >> 16));
  }
