// Shared deterministic 32-leaf pairwise group-sum helpers for group sizes 64
// and 128. Both the scalar recursive tree (used by row-batched group sums and
// fused signed Hadamard rotation) and the 32-lane simd_shuffle_xor butterfly
// (used by single-row register-ordered projections) evaluate the exact same
// binary addition tree, guaranteeing bit-for-bit parity across row counts
// without spilling a thread-local array to stack memory.

template <typename T>
inline float pairwise_sum_4_device(const device T* group_values) {
  const vec<T, 4> quad = *(const device vec<T, 4>*)group_values;
  return (float(quad[0]) + float(quad[1])) + (float(quad[2]) + float(quad[3]));
}

template <typename T>
inline float pairwise_sum_8_device(const device T* group_values) {
  return pairwise_sum_4_device(group_values) + pairwise_sum_4_device(group_values + 4);
}

template <typename T>
inline float pairwise_sum_16_device(const device T* group_values) {
  return pairwise_sum_8_device(group_values) + pairwise_sum_8_device(group_values + 8);
}

template <typename T>
inline float pairwise_sum_32_device(const device T* group_values) {
  return pairwise_sum_16_device(group_values) + pairwise_sum_16_device(group_values + 16);
}

template <typename T>
inline float pairwise_sum_64_device(const device T* group_values) {
  return pairwise_sum_32_device(group_values) + pairwise_sum_32_device(group_values + 32);
}

template <typename T>
inline float pairwise_sum_128_device(const device T* group_values) {
  return pairwise_sum_64_device(group_values) + pairwise_sum_64_device(group_values + 64);
}

inline float pairwise_sum_4_threadgroup(const threadgroup float* group_values) {
  return (group_values[0] + group_values[1]) + (group_values[2] + group_values[3]);
}

inline float pairwise_sum_8_threadgroup(const threadgroup float* group_values) {
  return pairwise_sum_4_threadgroup(group_values) + pairwise_sum_4_threadgroup(group_values + 4);
}

inline float pairwise_sum_16_threadgroup(const threadgroup float* group_values) {
  return pairwise_sum_8_threadgroup(group_values) + pairwise_sum_8_threadgroup(group_values + 8);
}

inline float pairwise_sum_32_threadgroup(const threadgroup float* group_values) {
  return pairwise_sum_16_threadgroup(group_values) + pairwise_sum_16_threadgroup(group_values + 16);
}

inline float pairwise_sum_64_threadgroup(const threadgroup float* group_values) {
  return pairwise_sum_32_threadgroup(group_values) + pairwise_sum_32_threadgroup(group_values + 32);
}

inline float pairwise_sum_128_threadgroup(const threadgroup float* group_values) {
  return pairwise_sum_64_threadgroup(group_values) + pairwise_sum_64_threadgroup(group_values + 64);
}

inline float simd_pairwise_group_sum_64(const device bfloat* group_values, int lane) {
  const bfloat2 pair = *(const device bfloat2*)(group_values + lane * 2);
  float running_sum = float(pair.x) + float(pair.y);
  running_sum += simd_shuffle_xor(running_sum, 1);
  running_sum += simd_shuffle_xor(running_sum, 2);
  running_sum += simd_shuffle_xor(running_sum, 4);
  running_sum += simd_shuffle_xor(running_sum, 8);
  running_sum += simd_shuffle_xor(running_sum, 16);
  return running_sum;
}

template <typename T>
inline float simd_pairwise_group_sum_128(const device T* group_values, int lane) {
  const vec<T, 4> quad = *(const device vec<T, 4>*)(group_values + lane * 4);
  float running_sum = (float(quad[0]) + float(quad[1])) + (float(quad[2]) + float(quad[3]));
  running_sum += simd_shuffle_xor(running_sum, 1);
  running_sum += simd_shuffle_xor(running_sum, 2);
  running_sum += simd_shuffle_xor(running_sum, 4);
  running_sum += simd_shuffle_xor(running_sum, 8);
  running_sum += simd_shuffle_xor(running_sum, 16);
  return running_sum;
}
