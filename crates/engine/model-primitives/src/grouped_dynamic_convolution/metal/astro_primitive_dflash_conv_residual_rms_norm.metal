// Fused Stage-1 grouped dynamic causal convolution + skip-connection residual
// add + post-sublayer RMSNorm for DFlash2 drafter layers (issue #3645).
//
// Collapses three (or four on the final layer, including anchor-row slicing)
// small-grid elementwise launches per DFlash2 sublayer exit into a single
// row-parallel Metal launch with one threadgroup barrier and zero stack
// allocas:
//   1. Computes Stage-1 causal grouped dynamic convolution in registers using
//      the exact fixed-then-predicted tap accumulation order of
//      `astro_primitive_grouped_dynamic_convolution.metal`.
//   2. Adds `residual[row, c]` in `T` to produce `after` (bit-exact with
//      `add(residual, convolved)`), stores `after` to `residual_out` when
//      `EMIT_RESIDUAL != 0` (or temporarily to `normalized_out` when
//      `EMIT_RESIDUAL == 0`), and accumulates `float(after)^2`.
//   3. Reduces sum-of-squares across 8 simdgroups with a single threadgroup
//      barrier and writes `T(norm_weight[c]) * T(float(after) * inv_rms)`.
//
// When `SKIP_ANCHOR_ROW != 0` (final layer MLP exit), row 0 is still read as a
// causal tap source for row 1 while only proposal rows `1..L` are normalized
// and written to `normalized_out` (`[1, L - 1, H]`).
//
// @input rows T may-be-small
// @input predicted_kernels T may-be-small
// @input base_kernel B may-be-small
// @input residual T may-be-small
// @input norm_weight W may-be-small
// @input rms_epsilon float always-small
// @output residual_out T
// @output normalized_out T
// @template T typename
// @template B typename
// @template W typename
// @template KERNEL_SIZE int
// @template GROUP_SIZE int
// @template EMIT_RESIDUAL int
// @template SKIP_ANCHOR_ROW int
// @compile-with T=bfloat16_t B=bfloat16_t W=bfloat16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=1 SKIP_ANCHOR_ROW=0
// @compile-with T=bfloat16_t B=bfloat16_t W=bfloat16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=0 SKIP_ANCHOR_ROW=1
// @compile-with T=bfloat16_t B=float W=bfloat16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=1 SKIP_ANCHOR_ROW=0
// @compile-with T=bfloat16_t B=float W=bfloat16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=0 SKIP_ANCHOR_ROW=1
// @compile-with T=float16_t B=float16_t W=float16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=1 SKIP_ANCHOR_ROW=0
// @compile-with T=float16_t B=float16_t W=float16_t KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=0 SKIP_ANCHOR_ROW=1
// @compile-with T=float B=float W=float KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=1 SKIP_ANCHOR_ROW=0
// @compile-with T=float B=float W=float KERNEL_SIZE=2 GROUP_SIZE=16 EMIT_RESIDUAL=0 SKIP_ANCHOR_ROW=1
// @contract grouped_dynamic_convolution::grouped_dynamic_convolution_tests
// @probe none, elementwise causal convolution and row RMSNorm without matrix-unit dependency

  constexpr uint THREADS = 256u;
  constexpr uint SIMDGROUPS = THREADS / 32u;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int out_row = int(threadgroup_position_in_grid.y);
  const int row = out_row + SKIP_ANCHOR_ROW;
  const int row_count = rows_shape[1];
  const int channel_count = rows_shape[2];
  if (row >= row_count) return;

  const int group_count = channel_count / GROUP_SIZE;
  const size_t predicted_stage_offset = ((size_t)row * 2 + 1) * KERNEL_SIZE * group_count;
  const size_t base_stage_offset = (size_t)KERNEL_SIZE * channel_count;
  const size_t row_base = (size_t)row * channel_count;
  const size_t out_row_base = (size_t)out_row * channel_count;

  float local_sq = 0.0f;
  for (int channel = int(tid); channel < channel_count; channel += int(THREADS)) {
    const int group = channel / GROUP_SIZE;
    T accumulated = T(0.0f);
    for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
      const int source_row = row - tap;
      const T source_value = source_row >= 0
          ? rows[(size_t)source_row * channel_count + channel]
          : T(0.0f);
      const T fixed_weight =
          T(base_kernel[base_stage_offset + (size_t)tap * channel_count + channel]);
      const T predicted_weight =
          predicted_kernels[predicted_stage_offset + (size_t)tap * group_count + group];
      const T fixed_product = fixed_weight * source_value;
      const T predicted_product = predicted_weight * source_value;
      accumulated = (tap == 0) ? fixed_product : T(accumulated + fixed_product);
      accumulated = T(accumulated + predicted_product);
    }
    const T after = T(residual[row_base + channel] + accumulated);
    if (EMIT_RESIDUAL != 0) {
      residual_out[row_base + channel] = after;
    } else {
      normalized_out[out_row_base + channel] = after;
    }
    const float after_f = float(after);
    local_sq = metal::fma(after_f, after_f, local_sq);
  }

  threadgroup float sg_sums[SIMDGROUPS];
  const float sg_sq = metal::simd_sum(local_sq);
  if (lane == 0u) {
    sg_sums[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total_sq = metal::simd_sum(lane < SIMDGROUPS ? sg_sums[lane] : 0.0f);
  const float inv_rms = metal::precise::rsqrt(total_sq / float(channel_count) + rms_epsilon[0]);

  for (int channel = int(tid); channel < channel_count; channel += int(THREADS)) {
    const T after = (EMIT_RESIDUAL != 0)
        ? residual_out[row_base + channel]
        : normalized_out[out_row_base + channel];
    // Match MLX `rms_norm.metal` rounding: scale in float32, round to T, then
    // multiply by `T(norm_weight[channel])`.
    normalized_out[out_row_base + channel] = T(norm_weight[channel]) * T(float(after) * inv_rms);
  }
