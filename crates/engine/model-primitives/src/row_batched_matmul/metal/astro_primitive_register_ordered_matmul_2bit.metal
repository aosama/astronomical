// The register-ordered 2-bit group-128 projection: X [M, K] half or bf16 with
// its group sums XS [K / 128, MP] float32, the register-ordered codes W and
// the scale-and-bias words SB [K / 128, N] uint32 (scale in the low half, bias
// in the high half); Y [M, N] of the same dtype T. Template arguments: T
// (half or bfloat), N, K, SK input slices (one simdgroup each).
//
// Each 128-input group loads as two uint4 vectors per lane — the exact same
// per-group fetch as the 4-bit kernel — with low_codes carrying inputs 0..63
// and high_codes carrying inputs 64..127. Two matmul2d(16, 32, 64) matrix-unit
// operations accumulate the 128-element integer dot product into one shared
// cooperative tensor before one affine scale-and-bias FMA updates the running
// accumulator. Prefetching the next group right after high_codes unpack overlaps
// memory latency with the second matrix-unit multiply and FMA without extending
// code register live ranges.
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
// @template SK int
// @compile-with T=float16_t N=5120 K=5120 SK=4
// @compile-with T=float16_t N=32 K=128 SK=1
// @compile-with T=bfloat16_t N=5120 K=5120 SK=4
// @contract direct_mlx::register_ordered_matmul
// @probe row_batched_matmul

  const int first_row = int(threadgroup_position_in_grid.y) * 16;
  const int block_row_count = row_dimensions[0] - first_row;
  if (block_row_count <= 0) return;
  const int row_stride = row_dimensions[1];
  const int lane = int(thread_index_in_simdgroup);
  const int slice_index = int(simdgroup_index_in_threadgroup);
  const int M = min(block_row_count, 16);
  const int tile = int(threadgroup_position_in_grid.x);
  const int first_column = tile * 32;
  constexpr int GROUP_COUNT = K / 128;
  const int column_base = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int row_base = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first_group = (slice_index * GROUP_COUNT) / SK;
  const int last_group = ((slice_index + 1) * GROUP_COUNT) / SK;

  constexpr auto multiply_descriptor = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto accumulate_descriptor = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<multiply_descriptor, execution_simdgroup> first_half_op;
  matmul2d<accumulate_descriptor, execution_simdgroup> second_half_op;
  tensor<device T, dextents<int32_t, 2>, tensor_inline> rows_tensor(
      (device T*)X + (size_t)first_row * K, dextents<int32_t, 2>(K, M));
  auto first_rows_slice = rows_tensor.slice(0, 0);
  auto codes = first_half_op.template get_right_input_cooperative_tensor<T, half, float>();
  auto products = first_half_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(first_rows_slice)>, metal::remove_addrspace_t<decltype(codes)>, float>();
  thread half2* code_pairs = (thread half2*)&codes[0];
  const device uint4* lane_codes = (const device uint4*)W + (size_t)tile * GROUP_COUNT * 64 + lane;
  const device uint4* pair_quads = (const device uint4*)SB;
  const device float* row_sums = XS + first_row;
  float accumulated[16];
  for (int index = 0; index < 16; index++) accumulated[index] = 0.0f;
  RegisterGroupLoad next = {};
  if (first_group < last_group)
    next = fetch_register_group(lane_codes, pair_quads, row_sums, first_group, N,
                                first_column + column_base, row_base, row_stride);
  for (int group = first_group; group < last_group; group++) {
    const RegisterGroupLoad current = next;
    unpack_register_ordered_2bit_quad(current.low_codes, code_pairs);
    auto low_rows_slice = rows_tensor.slice(group * 128, 0);
    first_half_op.run(low_rows_slice, codes, products);
    unpack_register_ordered_2bit_quad(current.high_codes, code_pairs);
    if (group + 1 < last_group)
      next = fetch_register_group(lane_codes, pair_quads, row_sums, group + 1, N,
                                  first_column + column_base, row_base, row_stride);
    auto high_rows_slice = rows_tensor.slice(group * 128 + 64, 0);
    second_half_op.run(high_rows_slice, codes, products);
    for (int pair = 0; pair < 4; pair++) {
      const float low_scale = float(as_type<T>(ushort(current.low_pairs[pair] & 0xFFFFu)));
      const float low_bias = float(as_type<T>(ushort(current.low_pairs[pair] >> 16)));
      const float high_scale = float(as_type<T>(ushort(current.high_pairs[pair] & 0xFFFFu)));
      const float high_bias = float(as_type<T>(ushort(current.high_pairs[pair] >> 16)));
      accumulated[pair] = fma(low_scale, products[pair], fma(low_bias, current.low_sum, accumulated[pair]));
      accumulated[4 + pair] = fma(low_scale, products[4 + pair], fma(low_bias, current.high_sum, accumulated[4 + pair]));
      accumulated[8 + pair] = fma(high_scale, products[8 + pair], fma(high_bias, current.low_sum, accumulated[8 + pair]));
      accumulated[12 + pair] = fma(high_scale, products[12 + pair], fma(high_bias, current.high_sum, accumulated[12 + pair]));
    }
  }
  threadgroup float slice_partials[(SK > 1 ? SK - 1 : 1) * 16 * 32];
  if (SK > 1) {
    if (slice_index > 0)
      for (int index = 0; index < 16; index++) slice_partials[((slice_index - 1) * 16 + index) * 32 + lane] = accumulated[index];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice_index == 0)
      for (int other_slice = 1; other_slice < SK; other_slice++)
        for (int index = 0; index < 16; index++) accumulated[index] += slice_partials[((other_slice - 1) * 16 + index) * 32 + lane];
  }
  if (slice_index == 0)
    for (int index = 0; index < 16; index++) {
      const int row = row_base + 8 * ((index >> 2) & 1);
      const int column = first_column + column_base + 16 * (index >> 3) + (index & 3);
      if (row < M) Y[(size_t)(first_row + row) * N + column] = static_cast<T>(accumulated[index]);
    }
