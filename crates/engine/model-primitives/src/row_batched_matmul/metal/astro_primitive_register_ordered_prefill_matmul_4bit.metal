// Direct register-ordered 4-bit group-64 prefill GEMM (#3177): multiplies
// X [M, K] bf16 (with group sums XS [K / 64, MP] float32) against register-
// ordered codes W and scale-bias words SB [K / 64, N] uint32 into Y [M, N] bf16
// without allocating or unpacking a transient MLX-layout weight copy.
//
// Each threadgroup packs 4 simdgroups across 4 adjacent 32-column output tiles
// (BN = 128) sharing the same RB * 16 input rows (BM = 64 when RB = 4) hot in
// L1. Each simdgroup unpacks its 32-column register-ordered weight group once
// into a half cooperative tensor and reuses it across all RB 16-row blocks with
// zero split-K barriers or threadgroup memory.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_pairwise_group_sum.h astro_primitive_register_ordered_matmul.h
// @input X bfloat16_t
// @input XS float
// @input W uint32_t
// @input SB uint32_t
// @input row_dimensions int32_t always-small
// @output Y bfloat16_t
// @template N int
// @template K int
// @template RB int
// @compile-with N=5120 K=5120 RB=4
// @compile-with N=17408 K=5120 RB=4
// @compile-with N=32 K=64 RB=4
// @contract direct_mlx::register_ordered_matmul
// @probe row_batched_matmul

  constexpr int SIMDGROUPS_PER_TG = 4;
  constexpr int TILE_COUNT = N / 32;
  const int tile = int(threadgroup_position_in_grid.x) * SIMDGROUPS_PER_TG
      + int(simdgroup_index_in_threadgroup);
  if (tile >= TILE_COUNT) return;
  const int first_row = int(threadgroup_position_in_grid.y) * (RB * 16);
  const int remaining_rows = row_dimensions[0] - first_row;
  if (remaining_rows <= 0) return;

  const int row_stride = row_dimensions[1];
  const int lane = int(thread_index_in_simdgroup);
  const int first_column = tile * 32;
  constexpr int GROUP_COUNT = K / 64;
  const int column_base = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int row_base = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int active_blocks = min(RB, (remaining_rows + 15) / 16);
  const int tile_rows = min(remaining_rows, RB * 16);

  constexpr auto descriptor = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> operation;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> rows_tensor(
      (device bfloat*)X + (size_t)first_row * K, dextents<int32_t, 2>(K, tile_rows));
  auto first_rows_slice = rows_tensor.slice(0, 0);
  auto codes = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto products = operation.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(first_rows_slice)>,
      metal::remove_addrspace_t<decltype(codes)>, float>();
  thread half2* code_pairs = (thread half2*)&codes[0];
  const device uint4* lane_codes = (const device uint4*)W + (size_t)tile * GROUP_COUNT * 64 + lane;
  const device uint4* pair_quads = (const device uint4*)SB;
  const device float* row_sums_base = XS + first_row + row_base;
  const half2 fp16_code_offset = half2(1024.0h);

  float accumulated[RB][16];
  for (int block = 0; block < RB; block++) {
    for (int index = 0; index < 16; index++) accumulated[block][index] = 0.0f;
  }

  PrefillRegisterGroupLoad next = {};
  if (GROUP_COUNT > 0) {
    next = fetch_prefill_register_group(
        lane_codes, pair_quads, 0, N, first_column + column_base);
  }
  for (int group = 0; group < GROUP_COUNT; group++) {
    const PrefillRegisterGroupLoad current = next;
    for (int word_index = 0; word_index < 8; word_index++) {
      const uint word = word_index < 4 ? current.low_codes[word_index] : current.high_codes[word_index - 4];
      const uint low_nibbles = word & 0x0F0F0F0Fu;
      const uint high_nibbles = (word >> 4) & 0x0F0F0F0Fu;
      const int element = 16 * (word_index & 1) + 2 * (word_index >> 1);
      code_pairs[element] = as_type<half2>((low_nibbles & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 1] = as_type<half2>((high_nibbles & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 8] = as_type<half2>(((low_nibbles >> 8) & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 9] = as_type<half2>(((high_nibbles >> 8) & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
    }
    if (group + 1 < GROUP_COUNT) {
      next = fetch_prefill_register_group(
          lane_codes, pair_quads, group + 1, N, first_column + column_base);
    }
    // Decode bf16 scales/biases once per group before the RB block loop:
    // mlx-performance-profiler measured hoisted decode -0.8% faster than
    // restored MLX on 34816x5120 M=512 (32.22 vs 32.45 ms, 12/12 rounds),
    // whereas inline per-block decode slowed to +1.3% (33.05 ms).
    float low_scale[4], low_bias[4], high_scale[4], high_bias[4];
    for (int pair = 0; pair < 4; pair++) {
      low_scale[pair] = as_type<float>(current.low_pairs[pair] << 16);
      low_bias[pair] = as_type<float>(current.low_pairs[pair] & 0xFFFF0000u);
      high_scale[pair] = as_type<float>(current.high_pairs[pair] << 16);
      high_bias[pair] = as_type<float>(current.high_pairs[pair] & 0xFFFF0000u);
    }
    const device float* group_sums_ptr = row_sums_base + (size_t)group * row_stride;
    for (int block = 0; block < active_blocks; block++) {
      auto rows_slice = rows_tensor.slice(group * 64, block * 16);
      operation.run(rows_slice, codes, products);
      const float low_sum = group_sums_ptr[block * 16];
      const float high_sum = group_sums_ptr[block * 16 + 8];
      for (int pair = 0; pair < 4; pair++) {
        accumulated[block][pair] = fma(low_scale[pair], products[pair], fma(low_bias[pair], low_sum, accumulated[block][pair]));
        accumulated[block][4 + pair] = fma(low_scale[pair], products[4 + pair], fma(low_bias[pair], high_sum, accumulated[block][4 + pair]));
        accumulated[block][8 + pair] = fma(high_scale[pair], products[8 + pair], fma(high_bias[pair], low_sum, accumulated[block][8 + pair]));
        accumulated[block][12 + pair] = fma(high_scale[pair], products[12 + pair], fma(high_bias[pair], high_sum, accumulated[block][12 + pair]));
      }
    }
  }

  for (int block = 0; block < active_blocks; block++) {
    const int block_row_offset = first_row + block * 16;
    const int block_m = min(row_dimensions[0] - block_row_offset, 16);
    for (int index = 0; index < 16; index++) {
      const int row = row_base + 8 * ((index >> 2) & 1);
      const int column = first_column + column_base + 16 * (index >> 3) + (index & 3);
      if (row < block_m) {
        Y[(size_t)(block_row_offset + row) * N + column] = static_cast<bfloat>(accumulated[block][index]);
      }
    }
  }
