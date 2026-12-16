// Single-row fast path for the register-ordered 4-bit group-64 projection:
// X [1, K] bf16, register-ordered codes W, scale-and-bias words SB [K / 64, N]
// uint32; Y [1, N] bf16 (issue #2651).
//
// Runs the exact same matmul2d(16, 32, 64) matrix-unit instructions, affine
// FMA order, and SK slice reduction order as the multi-row kernel so every
// output bit equals the same row inside a verified draft tree, while:
// - computing the per-group sum inline via 32-lane pairwise butterfly (no
//   separate group-sum kernel launch or XS buffer round-trip),
// - keeping only row 0's 8 accumulators (half the registers and inner FMAs),
// - shrinking slice_partials threadgroup SRAM by 16x (4 active row-0 lanes x 8
//   floats per slice = 128 B per extra slice, 896 B at SK=8 vs 14,336 B).
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_pairwise_group_sum.h astro_primitive_register_ordered_matmul.h
// @input X bfloat16_t
// @input W uint32_t
// @input SB uint32_t
// @output Y bfloat16_t
// @template N int
// @template K int
// @template SK int
// @compile-with N=5120 K=5120 SK=4
// @compile-with N=32 K=64 SK=1
// @contract direct_mlx::register_ordered_matmul
// @probe row_batched_matmul

  const int lane = int(thread_index_in_simdgroup);
  const int slice_index = int(simdgroup_index_in_threadgroup);
  const int tile = int(threadgroup_position_in_grid.x);
  const int first_column = tile * 32;
  constexpr int GROUP_COUNT = K / 64;
  const int column_base = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
  const int row_base = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first_group = (slice_index * GROUP_COUNT) / SK;
  const int last_group = ((slice_index + 1) * GROUP_COUNT) / SK;

  constexpr auto descriptor = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> operation;
  const device bfloat* input_row = (const device bfloat*)X;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> rows_tensor(
      (device bfloat*)X, dextents<int32_t, 2>(K, 1));
  auto first_rows_slice = rows_tensor.slice(0, 0);
  auto codes = operation.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto products = operation.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(first_rows_slice)>,
      metal::remove_addrspace_t<decltype(codes)>, float>();
  thread half2* code_pairs = (thread half2*)&codes[0];
  const device uint4* lane_codes = (const device uint4*)W + (size_t)tile * GROUP_COUNT * 64 + lane;
  const device uint4* pair_quads = (const device uint4*)SB;
  const half2 fp16_code_offset = half2(1024.0h);
  float accumulated[8];
  for (int accumulator_index = 0; accumulator_index < 8; accumulator_index++) {
    accumulated[accumulator_index] = 0.0f;
  }

  OneRowRegisterGroupLoad next = {};
  if (first_group < last_group) {
    next = fetch_one_row_register_group_4bit(
        lane_codes, pair_quads, input_row, first_group, N, first_column + column_base, lane);
  }
  for (int group = first_group; group < last_group; group++) {
    const OneRowRegisterGroupLoad current = next;
    for (int word_index = 0; word_index < 8; word_index++) {
      const uint word = word_index < 4 ? current.low_codes[word_index] : current.high_codes[word_index - 4];
      const uint low_nibbles = word & 0x0F0F0F0Fu, high_nibbles = (word >> 4) & 0x0F0F0F0Fu;
      const int element = 16 * (word_index & 1) + 2 * (word_index >> 1);
      code_pairs[element] = as_type<half2>((low_nibbles & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 1] = as_type<half2>((high_nibbles & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 8] = as_type<half2>(((low_nibbles >> 8) & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
      code_pairs[element + 9] = as_type<half2>(((high_nibbles >> 8) & 0x00FF00FFu) | 0x64006400u) - fp16_code_offset;
    }
    if (group + 1 < last_group) {
      next = fetch_one_row_register_group_4bit(
          lane_codes, pair_quads, input_row, group + 1, N, first_column + column_base, lane);
    }
    auto rows_slice = rows_tensor.slice(group * 64, 0);
    operation.run(rows_slice, codes, products);
    for (int column_offset = 0; column_offset < 4; column_offset++) {
      const float low_scale = as_type<float>(current.low_pairs[column_offset] << 16);
      const float low_bias = as_type<float>(current.low_pairs[column_offset] & 0xFFFF0000u);
      const float high_scale = as_type<float>(current.high_pairs[column_offset] << 16);
      const float high_bias = as_type<float>(current.high_pairs[column_offset] & 0xFFFF0000u);
      accumulated[column_offset] = fma(
          low_scale, products[column_offset], fma(low_bias, current.row_sum, accumulated[column_offset]));
      accumulated[4 + column_offset] = fma(
          high_scale, products[8 + column_offset], fma(high_bias, current.row_sum, accumulated[4 + column_offset]));
    }
  }

  threadgroup float slice_partials[(SK > 1 ? (SK - 1) * 32 : 1)];
  if constexpr (SK > 1) {
    // Only the 4 lanes with row_base == 0 (lanes 0, 1, 8, 9) hold row 0's 32
    // output columns, mapped bijectively to slots 0..3.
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
      Y[first_column + column_base + column_offset] = static_cast<bfloat>(accumulated[column_offset]);
      Y[first_column + column_base + 16 + column_offset] = static_cast<bfloat>(accumulated[4 + column_offset]);
    }
  }
