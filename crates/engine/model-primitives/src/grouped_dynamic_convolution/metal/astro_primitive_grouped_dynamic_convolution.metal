// Fused grouped dynamic causal convolution for DFlash2 drafter sublayers
// (issue #2656).
//
// Computes for each row t in 0..L and channel c in 0..H (with group
// g = c / GROUP_SIZE):
//   output[t, c] = sum_{tap=0..KERNEL_SIZE-1}
//     (T(base_kernel[STAGE, tap, c]) * rows[t - tap, c]
//      + predicted_kernels[t, STAGE, tap, g] * rows[t - tap, c])
// with rows[t - tap, c] = 0 for t < tap, preserving the exact fixed-then-
// predicted add order of the composed MLX implementation while collapsing
// ~27 composed ops per stage into a single kernel launch.
//
// @input rows T may-be-small
// @input predicted_kernels T may-be-small
// @input base_kernel B may-be-small
// @output convolved T
// @template T typename
// @template B typename
// @template STAGE int
// @template KERNEL_SIZE int
// @template GROUP_SIZE int
// @compile-with T=bfloat16_t B=bfloat16_t STAGE=0 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=bfloat16_t B=bfloat16_t STAGE=1 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=bfloat16_t B=float STAGE=0 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=bfloat16_t B=float STAGE=1 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=float16_t B=float16_t STAGE=0 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=float16_t B=float16_t STAGE=1 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=float B=float STAGE=0 KERNEL_SIZE=2 GROUP_SIZE=16
// @compile-with T=float B=float STAGE=1 KERNEL_SIZE=2 GROUP_SIZE=16
// @contract grouped_dynamic_convolution::grouped_dynamic_convolution_tests
// @probe none, elementwise causal convolution without matrix-unit dependency

  const int channel_count = rows_shape[2];
  const int row_count = rows_shape[1];
  const int channel = int(thread_position_in_grid.x);
  const int row = int(thread_position_in_grid.y);
  if (channel >= channel_count || row >= row_count) return;

  const int group_count = channel_count / GROUP_SIZE;
  const int group = channel / GROUP_SIZE;
  const size_t predicted_stage_offset = ((size_t)row * 2 + STAGE) * KERNEL_SIZE * group_count;
  const size_t base_stage_offset = (size_t)STAGE * KERNEL_SIZE * channel_count;

  T accumulated = T(0.0f);
  for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
    const int source_row = row - tap;
    const T source_value = source_row >= 0
        ? rows[(size_t)source_row * channel_count + channel]
        : T(0.0f);
    const T fixed_weight = T(base_kernel[base_stage_offset + (size_t)tap * channel_count + channel]);
    const T predicted_weight =
        predicted_kernels[predicted_stage_offset + (size_t)tap * group_count + group];
    const T fixed_product = fixed_weight * source_value;
    const T predicted_product = predicted_weight * source_value;
    accumulated = (tap == 0) ? fixed_product : T(accumulated + fixed_product);
    accumulated = T(accumulated + predicted_product);
  }
  convolved[(size_t)row * channel_count + channel] = accumulated;
