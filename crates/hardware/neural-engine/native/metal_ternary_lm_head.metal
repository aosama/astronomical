// Metal 2-bit affine ternary vocabulary GEMV for hybrid Bonsai ANE serving
// (issue #3481).
//
// Computes:
//   logits_fp16[row] = half(sum_k (scale[row, b] * code[row, k] + bias[row, b]) * x[k])
// where `code[row, k]` is stored 16 codes per little-endian uint32 word (2 bits
// each, LSB-first) and `b = k / block_input_columns` (`block_input_columns` is
// a multiple of 64, matching `PackedTernaryLexicon`).
//
// Apple Silicon optimizations applied:
// 1. Shift-free fp16 mantissa-injection unpack (1 `>> 8` per 16 codes instead
//    of 16 shifts + 16 int-to-float casts): host pre-pairs `x` as
//    `(x[i], x[i+8])` in `float2` (~2 us for K=2048).
// 2. Host precomputes 64-element quad sums `quad_x_sums[quad_idx]` once per
//    token so the GPU never recomputes `sum_x` across 248,320 rows.
// 3. 8 consecutive lanes cooperatively compute 1 row (4 rows per SIMD group,
//    32 rows per 256-thread threadgroup), fetching 8 * 16B = 128B cache lines
//    with <= ~16 live GPRs, zero threadgroup memory, and zero `alloca`s.

#include <metal_stdlib>
using namespace metal;

struct MetalTernaryLmHeadParams {
  uint row_count;
  uint hidden_channels;
  uint words_per_row;
  uint blocks_per_row;
  uint quads_per_block;
};

static inline float2 dot_16_codes_paired(uint low_word, const device float2 *x_pairs) {
  const half2 off_1024 = half2(1024.0h);
  const half2 off_256 = half2(256.0h);
  const half2 off_64 = half2(64.0h);
  const half2 off_16 = half2(16.0h);

  const uint high_word = low_word >> 8u;
  float2 acc = float2(0.0f);
  acc = fma(float2(as_type<half2>((low_word & 0x00030003u) | 0x64006400u) - off_1024), x_pairs[0], acc);
  acc = fma(float2(as_type<half2>((low_word & 0x000C000Cu) | 0x5C005C00u) - off_256), x_pairs[1], acc);
  acc = fma(float2(as_type<half2>((low_word & 0x00300030u) | 0x54005400u) - off_64), x_pairs[2], acc);
  acc = fma(float2(as_type<half2>((low_word & 0x00C000C0u) | 0x4C004C00u) - off_16), x_pairs[3], acc);
  acc = fma(float2(as_type<half2>((high_word & 0x00030003u) | 0x64006400u) - off_1024), x_pairs[4], acc);
  acc = fma(float2(as_type<half2>((high_word & 0x000C000Cu) | 0x5C005C00u) - off_256), x_pairs[5], acc);
  acc = fma(float2(as_type<half2>((high_word & 0x00300030u) | 0x54005400u) - off_64), x_pairs[6], acc);
  acc = fma(float2(as_type<half2>((high_word & 0x00C000C0u) | 0x4C004C00u) - off_16), x_pairs[7], acc);
  return acc;
}

kernel void astro_ane_ternary_lm_head_fp16(
    device const uint4 *packed_code_quads [[buffer(0)]],
    device const half *fp16_scales [[buffer(1)]],
    device const half *fp16_biases [[buffer(2)]],
    device const float2 *rotated_hidden_pairs [[buffer(3)]],
    device const float *quad_x_sums [[buffer(4)]],
    device half *logits_fp16 [[buffer(5)]],
    constant MetalTernaryLmHeadParams &params [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
  constexpr uint SIMDS_PER_TG = 8u;
  constexpr uint ROWS_PER_SIMD = 4u;

  const uint row_in_simd = lane_id >> 3u;
  const uint lane_in_row = lane_id & 7u;
  const uint row = (tg_id * SIMDS_PER_TG + simd_id) * ROWS_PER_SIMD + row_in_simd;
  if (row >= params.row_count) {
    return;
  }

  const uint quads_per_row = params.words_per_row >> 2u;
  const device uint4 *row_quads = packed_code_quads + ulong(row) * ulong(quads_per_row);
  const device half *row_scales = fp16_scales + ulong(row) * ulong(params.blocks_per_row);
  const device half *row_biases = fp16_biases + ulong(row) * ulong(params.blocks_per_row);

  float acc = 0.0f;
  for (uint quad_idx = lane_in_row; quad_idx < quads_per_row; quad_idx += 8u) {
    const uint4 words = row_quads[quad_idx];
    const device float2 *x_base = rotated_hidden_pairs + quad_idx * 32u;
    float2 dot_pair = dot_16_codes_paired(words.x, x_base + 0u);
    dot_pair += dot_16_codes_paired(words.y, x_base + 8u);
    dot_pair += dot_16_codes_paired(words.z, x_base + 16u);
    dot_pair += dot_16_codes_paired(words.w, x_base + 24u);

    const uint block_idx = quad_idx / params.quads_per_block;
    const float scale = float(row_scales[block_idx]);
    const float bias = float(row_biases[block_idx]);
    acc = fma(scale, dot_pair.x + dot_pair.y, fma(bias, quad_x_sums[quad_idx], acc));
  }

  acc += simd_shuffle_xor(acc, 4u);
  acc += simd_shuffle_xor(acc, 2u);
  acc += simd_shuffle_xor(acc, 1u);

  if (lane_in_row == 0u) {
    logits_fp16[row] = half(clamp(acc, -65504.0f, 65504.0f));
  }
}
