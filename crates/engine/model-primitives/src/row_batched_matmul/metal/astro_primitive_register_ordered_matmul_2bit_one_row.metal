// Single-row fast path for the register-ordered 2-bit group-128 projection:
// X [1, K] half or bf16, register-ordered codes W, scale-and-bias words
// SB [K / 128, N] uint32; Y [1, N] T (issue #2651).
//
// Matches the multi-row 2-bit kernel bit-for-bit while computing the 128-wide
// pairwise group sum inline, keeping only row 0's 8 accumulators, and shrinking
// slice_partials threadgroup SRAM by 16x.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_pairwise_group_sum.h astro_primitive_register_ordered_matmul.h
// @input X T
// @input W uint32_t
// @input SB uint32_t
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

  const int lane = int(thread_index_in_simdgroup);
  const int slice_index = int(simdgroup_index_in_threadgroup);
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
  const device T* input_row = (const device T*)X;
  tensor<device T, dextents<int32_t, 2>, tensor_inline> rows_tensor(
      (device T*)X, dextents<int32_t, 2>(K, 1));
  auto first_rows_slice = rows_tensor.slice(0, 0);
  auto codes = first_half_op.template get_right_input_cooperative_tensor<T, half, float>();
  auto products = first_half_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(first_rows_slice)>,
      metal::remove_addrspace_t<decltype(codes)>, float>();
  thread half2* code_pairs = (thread half2*)&codes[0];
  const device uint4* lane_codes = (const device uint4*)W + (size_t)tile * GROUP_COUNT * 64 + lane;
  const device uint4* pair_quads = (const device uint4*)SB;
  float accumulated[8];
  for (int accumulator_index = 0; accumulator_index < 8; accumulator_index++) {
    accumulated[accumulator_index] = 0.0f;
  }

  OneRowRegisterGroupLoad next = {};
  if (first_group < last_group) {
    next = fetch_one_row_register_group_2bit(
        lane_codes, pair_quads, input_row, first_group, N, first_column + column_base, lane);
  }
  for (int group = first_group; group < last_group; group++) {
    const OneRowRegisterGroupLoad current = next;
    unpack_register_ordered_2bit_quad(current.low_codes, code_pairs);
    auto low_rows_slice = rows_tensor.slice(group * 128, 0);
    first_half_op.run(low_rows_slice, codes, products);
    unpack_register_ordered_2bit_quad(current.high_codes, code_pairs);
    if (group + 1 < last_group) {
      next = fetch_one_row_register_group_2bit(
          lane_codes, pair_quads, input_row, group + 1, N, first_column + column_base, lane);
    }
    auto high_rows_slice = rows_tensor.slice(group * 128 + 64, 0);
    second_half_op.run(high_rows_slice, codes, products);
    for (int column_offset = 0; column_offset < 4; column_offset++) {
      const float low_scale = float(as_type<T>(ushort(current.low_pairs[column_offset] & 0xFFFFu)));
      const float low_bias = float(as_type<T>(ushort(current.low_pairs[column_offset] >> 16)));
      const float high_scale = float(as_type<T>(ushort(current.high_pairs[column_offset] & 0xFFFFu)));
      const float high_bias = float(as_type<T>(ushort(current.high_pairs[column_offset] >> 16)));
      accumulated[column_offset] = fma(
          low_scale, products[column_offset], fma(low_bias, current.row_sum, accumulated[column_offset]));
      accumulated[4 + column_offset] = fma(
          high_scale, products[8 + column_offset], fma(high_bias, current.row_sum, accumulated[4 + column_offset]));
    }
  }

  threadgroup float slice_partials[(SK > 1 ? (SK - 1) * 32 : 1)];
  if constexpr (SK > 1) {
    const int row_zero_lane_slot = (lane & 1) | ((lane >> 2) & 2);
    if (slice_index > 0 && row_base == 0) {
      const int slice_partial_offset = ((slice_index - 1) * 4 + row_zero_lane_slot) * 8;
      for (int accumulator_index = 0; accumulator_index < 8; accumulator_index++) {
        slice_partials[slice_partial_offset + accumulator_index] = accumulated[accumulator_index];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice_index == 0 && row_base == 0) {
      for (int other_slice = 1; other_slice < SK; other_slice++) {
        const int slice_partial_offset = ((other_slice - 1) * 4 + row_zero_lane_slot) * 8;
        for (int accumulator_index = 0; accumulator_index < 8; accumulator_index++) {
          accumulated[accumulator_index] += slice_partials[slice_partial_offset + accumulator_index];
        }
      }
    }
  }
  if (slice_index == 0 && row_base == 0) {
    for (int column_offset = 0; column_offset < 4; column_offset++) {
      Y[first_column + column_base + column_offset] = static_cast<T>(accumulated[column_offset]);
      Y[first_column + column_base + 16 + column_offset] = static_cast<T>(accumulated[4 + column_offset]);
    }
  }
