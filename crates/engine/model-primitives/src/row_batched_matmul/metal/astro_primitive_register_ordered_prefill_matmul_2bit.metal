// Direct register-ordered 2-bit group-128 prefill GEMM (#3177): multiplies
// X [M, K] (half or bfloat) with group sums XS [K / 128, MP] float32 against
// register-ordered codes W and scale-bias words SB [K / 128, N] uint32 into
// Y [M, N] without allocating or unpacking a transient MLX-layout weight copy.
//
// Each threadgroup packs 4 simdgroups across 4 adjacent 32-column output tiles
// sharing RB * 16 input rows hot in L1; each simdgroup unpacks each 64-element
// half-group once and reuses it across all RB 16-row blocks.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_pairwise_group_sum.h astro_primitive_register_ordered_matmul.h
// @input X T
// @input XS float
// @input W uint32_t
// @input SB uint32_t
// @input row_dimensions int32_t always-small
// @output Y T
// @template T typename
// @template N int
// @template K int
// @template RB int
// @compile-with T=float16_t N=5120 K=5120 RB=4
// @compile-with T=bfloat16_t N=5120 K=5120 RB=4
// @compile-with T=float16_t N=32 K=128 RB=4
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
  constexpr int GROUP_COUNT = K / 128;
  const int column_base = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int row_base = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int active_blocks = min(RB, (remaining_rows + 15) / 16);
  const int tile_rows = min(remaining_rows, RB * 16);

  constexpr auto multiply_descriptor = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<multiply_descriptor, execution_simdgroup> half_op;
  tensor<device T, dextents<int32_t, 2>, tensor_inline> rows_tensor(
      (device T*)X + (size_t)first_row * K, dextents<int32_t, 2>(K, tile_rows));
  auto first_rows_slice = rows_tensor.slice(0, 0);
  auto codes = half_op.template get_right_input_cooperative_tensor<T, half, float>();
  auto products = half_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(first_rows_slice)>,
      metal::remove_addrspace_t<decltype(codes)>, float>();
  thread half2* code_pairs = (thread half2*)&codes[0];
  const device uint4* lane_codes = (const device uint4*)W + (size_t)tile * GROUP_COUNT * 64 + lane;
  const device uint4* pair_quads = (const device uint4*)SB;
  const device float* row_sums_base = XS + first_row + row_base;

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
    float low_scales[4], low_biases[4], high_scales[4], high_biases[4];
    for (int pair = 0; pair < 4; pair++) {
      low_scales[pair] = float(as_type<T>(ushort(current.low_pairs[pair] & 0xFFFFu)));
      low_biases[pair] = float(as_type<T>(ushort(current.low_pairs[pair] >> 16)));
      high_scales[pair] = float(as_type<T>(ushort(current.high_pairs[pair] & 0xFFFFu)));
      high_biases[pair] = float(as_type<T>(ushort(current.high_pairs[pair] >> 16)));
    }
    const device float* group_sums_ptr = row_sums_base + (size_t)group * row_stride;

    // Low 64 inputs: unpack once and multiply across all active 16-row blocks.
    unpack_register_ordered_2bit_quad(current.low_codes, code_pairs);
    for (int block = 0; block < active_blocks; block++) {
      auto low_rows_slice = rows_tensor.slice(group * 128, block * 16);
      half_op.run(low_rows_slice, codes, products);
      const float low_sum = group_sums_ptr[block * 16];
      const float high_sum = group_sums_ptr[block * 16 + 8];
      for (int pair = 0; pair < 4; pair++) {
        accumulated[block][pair] = fma(low_scales[pair], products[pair], fma(low_biases[pair], low_sum, accumulated[block][pair]));
        accumulated[block][4 + pair] = fma(low_scales[pair], products[4 + pair], fma(low_biases[pair], high_sum, accumulated[block][4 + pair]));
        accumulated[block][8 + pair] = fma(high_scales[pair], products[8 + pair], fma(high_biases[pair], low_sum, accumulated[block][8 + pair]));
        accumulated[block][12 + pair] = fma(high_scales[pair], products[12 + pair], fma(high_biases[pair], high_sum, accumulated[block][12 + pair]));
      }
    }

    // High 64 inputs: unpack once, prefetch next group, and accumulate scale * high_products.
    unpack_register_ordered_2bit_quad(current.high_codes, code_pairs);
    if (group + 1 < GROUP_COUNT) {
      next = fetch_prefill_register_group(
          lane_codes, pair_quads, group + 1, N, first_column + column_base);
    }
    for (int block = 0; block < active_blocks; block++) {
      auto high_rows_slice = rows_tensor.slice(group * 128 + 64, block * 16);
      half_op.run(high_rows_slice, codes, products);
      for (int pair = 0; pair < 4; pair++) {
        accumulated[block][pair] = fma(low_scales[pair], products[pair], accumulated[block][pair]);
        accumulated[block][4 + pair] = fma(low_scales[pair], products[4 + pair], accumulated[block][4 + pair]);
        accumulated[block][8 + pair] = fma(high_scales[pair], products[8 + pair], accumulated[block][8 + pair]);
        accumulated[block][12 + pair] = fma(high_scales[pair], products[12 + pair], accumulated[block][12 + pair]);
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
        Y[(size_t)(block_row_offset + row) * N + column] = static_cast<T>(accumulated[block][index]);
      }
    }
  }
