// Per-group loads for multi-row and single-row register-ordered projections,
// their fetch helpers, and the 2-bit quad unpack into matrix-unit right-input
// registers. Pairwise group-sum reductions live in the shared header
// `astro_primitive_pairwise_group_sum.h`.

// One lane's codes, its two scale-and-bias quads and its two row sums for one group.
struct RegisterGroupLoad { uint4 low_codes, high_codes, low_pairs, high_pairs; float low_sum, high_sum; };

// One lane's codes and scale-and-bias quads for a direct prefill group (row sums
// are loaded per 16-row block so one weight decode feeds RB consecutive blocks).
struct PrefillRegisterGroupLoad { uint4 low_codes, high_codes, low_pairs, high_pairs; };

inline PrefillRegisterGroupLoad fetch_prefill_register_group(
    const device uint4* lane_codes, const device uint4* pair_quads,
    int group, int output_width, int column) {
  return {lane_codes[(size_t)group * 64], lane_codes[(size_t)group * 64 + 32],
          pair_quads[((size_t)group * output_width + column) / 4],
          pair_quads[((size_t)group * output_width + column + 16) / 4]};
}

// One lane's codes, scale-and-bias quads, and single-row group sum for M == 1.
struct OneRowRegisterGroupLoad { uint4 low_codes, high_codes, low_pairs, high_pairs; float row_sum; };

inline RegisterGroupLoad fetch_register_group(
    const device uint4* lane_codes, const device uint4* pair_quads, const device float* row_sums,
    int group, int output_width, int column, int row, int row_stride) {
  return {lane_codes[(size_t)group * 64], lane_codes[(size_t)group * 64 + 32],
          pair_quads[((size_t)group * output_width + column) / 4],
          pair_quads[((size_t)group * output_width + column + 16) / 4],
          row_sums[group * row_stride + row], row_sums[group * row_stride + row + 8]};
}

inline OneRowRegisterGroupLoad fetch_one_row_register_group_4bit(
    const device uint4* lane_codes, const device uint4* pair_quads, const device bfloat* input_row,
    int group, int output_width, int column, int lane) {
  return {lane_codes[(size_t)group * 64], lane_codes[(size_t)group * 64 + 32],
          pair_quads[((size_t)group * output_width + column) / 4],
          pair_quads[((size_t)group * output_width + column + 16) / 4],
          simd_pairwise_group_sum_64(input_row + (size_t)group * 64, lane)};
}

template <typename T>
inline OneRowRegisterGroupLoad fetch_one_row_register_group_2bit(
    const device uint4* lane_codes, const device uint4* pair_quads, const device T* input_row,
    int group, int output_width, int column, int lane) {
  return {lane_codes[(size_t)group * 64], lane_codes[(size_t)group * 64 + 32],
          pair_quads[((size_t)group * output_width + column) / 4],
          pair_quads[((size_t)group * output_width + column + 16) / 4],
          simd_pairwise_group_sum_128(input_row + (size_t)group * 128, lane)};
}

inline OneRowRegisterGroupLoad fetch_one_row_precomputed_register_group(
    const device uint4* lane_codes, const device uint4* pair_quads, const device float* row_sums,
    int group, int output_width, int column, int row_stride) {
  return {lane_codes[(size_t)group * 64], lane_codes[(size_t)group * 64 + 32],
          pair_quads[((size_t)group * output_width + column) / 4],
          pair_quads[((size_t)group * output_width + column + 16) / 4],
          row_sums[group * row_stride]};
}

// Unpacks one lane's uint4 of 64 two-bit codes (four 8-column quadrants, 16
// codes per word) into the 32 half2 pairs a matmul2d(16, 32, 64) right-input
// cooperative tensor expects. Placing a 2-bit code c at bit positions 0, 2, 4,
// or 6 of an fp16 mantissa with exponent 2^10 (1024), 2^8 (256), 2^6 (64), or
// 2^4 (16) yields base + c directly without shifting, so only one >> 8 per
// word is needed for all eight pairs.
inline void unpack_register_ordered_2bit_quad(uint4 quad_words, thread half2* code_pairs) {
  const half2 offset_1024 = half2(1024.0h);
  const half2 offset_256 = half2(256.0h);
  const half2 offset_64 = half2(64.0h);
  const half2 offset_16 = half2(16.0h);
  for (int quadrant = 0; quadrant < 4; quadrant++) {
    const uint low_word = quad_words[quadrant];
    const uint high_word = low_word >> 8;
    const int element = 2 * quadrant;
    code_pairs[element] = as_type<half2>((low_word & 0x00030003u) | 0x64006400u) - offset_1024;
    code_pairs[element + 1] = as_type<half2>((low_word & 0x000C000Cu) | 0x5C005C00u) - offset_256;
    code_pairs[element + 16] = as_type<half2>((low_word & 0x00300030u) | 0x54005400u) - offset_64;
    code_pairs[element + 17] = as_type<half2>((low_word & 0x00C000C0u) | 0x4C004C00u) - offset_16;
    code_pairs[element + 8] = as_type<half2>((high_word & 0x00030003u) | 0x64006400u) - offset_1024;
    code_pairs[element + 9] = as_type<half2>((high_word & 0x000C000Cu) | 0x5C005C00u) - offset_256;
    code_pairs[element + 24] = as_type<half2>((high_word & 0x00300030u) | 0x54005400u) - offset_64;
    code_pairs[element + 25] = as_type<half2>((high_word & 0x00C000C0u) | 0x4C004C00u) - offset_16;
  }
}
