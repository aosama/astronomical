// The thread-local radix butterfly of MLX's hadamard.h (radix_func) and the
// threadgroup block butterfly shared by the standalone and group-sum-fused
// signed Hadamard rotation kernels. The butterfly index names (h for the
// half-span, j and k for the butterfly pair positions) are kept as MLX writes
// them so the two sources can be audited side by side; the arithmetic order
// is what parity relies on.

template <short R>
METAL_FUNC void astronomical_hadamard_radix(thread float* butterfly_values) {
  constexpr short logR = __builtin_ctz(R);
  short h = 1;
  // Full unrolling (as MLX's STEEL_PRAGMA_UNROLL does) keeps every index
  // constant so the butterfly array stays in registers; a rolled loop
  // indexes thread memory dynamically and runs several times slower.
#pragma clang loop unroll(full)
  for (short stage = 0; stage < logR; stage++) {
#pragma clang loop unroll(full)
    for (short pair_index = 0; pair_index < R / 2; pair_index++) {
      short k = pair_index & (h - 1);
      short j = ((pair_index - k) << 1) + k;
      float upper = butterfly_values[j];
      float lower = butterfly_values[j + h];
      butterfly_values[j] = upper + lower;
      butterfly_values[j + h] = upper - lower;
    }
    h <<= 1;
  }
}

template <int LOG_BLOCK>
METAL_FUNC void astronomical_hadamard_block_transform(
    threadgroup float* block_values,
    short thread_index) {
  constexpr short max_radix = 16;
  constexpr short num_threads = (1 << LOG_BLOCK) / max_radix;
  constexpr short logR = 4;
  constexpr short num_steps = LOG_BLOCK / logR;
  constexpr short logFinal = LOG_BLOCK % logR;
  constexpr short final_radix = 1 << logFinal;

  float butterfly_values[max_radix];
  short h = 1;

#pragma clang loop unroll(full)
  for (short pass = 0; pass < num_steps; pass++) {
    short k = thread_index & (h - 1);
    short j = ((thread_index - k) << logR) + k;
#pragma clang loop unroll(full)
    for (short radix_index = 0; radix_index < max_radix; radix_index++) {
      butterfly_values[radix_index] = block_values[j + h * radix_index];
    }
    astronomical_hadamard_radix<max_radix>(butterfly_values);
#pragma clang loop unroll(full)
    for (short radix_index = 0; radix_index < max_radix; radix_index++) {
      block_values[j + h * radix_index] = butterfly_values[radix_index];
    }
    h <<= logR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (final_radix > 1) {
#pragma clang loop unroll(full)
    for (int butterfly = 0; butterfly < max_radix / final_radix; butterfly++) {
      short butterfly_index = thread_index + butterfly * num_threads;
      short k = butterfly_index & (h - 1);
      short j = ((butterfly_index - k) << logFinal) + k;
#pragma clang loop unroll(full)
      for (short radix_index = 0; radix_index < final_radix; radix_index++) {
        butterfly_values[radix_index] = block_values[j + h * radix_index];
      }
      astronomical_hadamard_radix<final_radix>(butterfly_values);
#pragma clang loop unroll(full)
      for (short radix_index = 0; radix_index < final_radix; radix_index++) {
        block_values[j + h * radix_index] = butterfly_values[radix_index];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
