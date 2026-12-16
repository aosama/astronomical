// Shared orthonormal Fast Walsh-Hadamard Transform (FWHT-D) butterfly and
// quantized astro_decoder_state_cache (INT8, K8V5, KV4) register codecs
// (issue #3176).
//
// Format IDs match `memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat`:
//   1 = INT8  (symmetric int8, group=64, Float16 scale per group, unrotated)
//   2 = K8V5  (FWHT-D; K symmetric int8 group=32; V asymmetric uint5 group=32, 24 B/group)
//   3 = KV4   (FWHT-D; symmetric 4-bit [-7, 7] biased +8, group=16, uint8 micro-scales + Float16 super-scale)
//
// Every packed head vector is 4-byte aligned so Metal kernels load and store
// contiguous uint32 words directly without separate scale allocations.

template <short R>
METAL_FUNC void astro_kv_hadamard_radix(thread float* butterfly_values) {
  constexpr short logR = __builtin_ctz(R);
  short h = 1;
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

// Orthonormal involutory FWHT-D in threadgroup memory (D in {64, 128, 256}).
// Callers supply `num_threads = D / 16` active threads (`tid < num_threads`)
// and synchronize before/after if other threads in the threadgroup read `block`.
template <int D>
METAL_FUNC void astro_kv_hadamard_transform_tg(
    threadgroup float* block_values,
    short thread_index) {
  constexpr short log_d = __builtin_ctz(D);
  constexpr short max_radix = 16;
  constexpr short num_threads = D / max_radix;
  constexpr short log_r = 4;
  constexpr short num_steps = log_d / log_r;
  constexpr short log_final = log_d % log_r;
  constexpr short final_radix = 1 << log_final;
  constexpr float inv_sqrt_d = (D == 256) ? 0.0625f : ((D == 128) ? 0.08838834764831845f : 0.125f);

  float butterfly_values[max_radix];
  short h = 1;

#pragma clang loop unroll(full)
  for (short pass = 0; pass < num_steps; pass++) {
    if (thread_index < num_threads) {
      short k = thread_index & (h - 1);
      short j = ((thread_index - k) << log_r) + k;
#pragma clang loop unroll(full)
      for (short radix_index = 0; radix_index < max_radix; radix_index++) {
        butterfly_values[radix_index] = block_values[j + h * radix_index];
      }
      astro_kv_hadamard_radix<max_radix>(butterfly_values);
#pragma clang loop unroll(full)
      for (short radix_index = 0; radix_index < max_radix; radix_index++) {
        block_values[j + h * radix_index] = butterfly_values[radix_index];
      }
    }
    h <<= log_r;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  if (final_radix > 1) {
    if (thread_index < num_threads) {
#pragma clang loop unroll(full)
      for (short butterfly = 0; butterfly < max_radix / final_radix; butterfly++) {
        short butterfly_index = thread_index + butterfly * num_threads;
        short k = butterfly_index & (h - 1);
        short j = ((butterfly_index - k) << log_final) + k;
#pragma clang loop unroll(full)
        for (short radix_index = 0; radix_index < final_radix; radix_index++) {
          butterfly_values[radix_index] = block_values[j + h * radix_index];
        }
        astro_kv_hadamard_radix<final_radix>(butterfly_values);
#pragma clang loop unroll(full)
        for (short radix_index = 0; radix_index < final_radix; radix_index++) {
          block_values[j + h * radix_index] = butterfly_values[radix_index];
        }
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  if (thread_index < num_threads) {
    const short base = thread_index * max_radix;
#pragma clang loop unroll(full)
    for (short i = 0; i < max_radix; i++) {
      block_values[base + i] *= inv_sqrt_d;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

template <int KV_FORMAT, int D>
METAL_FUNC constexpr uint astro_kv_packed_key_bytes() {
  return (KV_FORMAT == 1)
      ? (((uint(D) + (uint(D) / 64u) * 2u) + 3u) & ~3u)
      : ((KV_FORMAT == 2)
             ? (((uint(D) + (uint(D) / 32u) * 2u) + 3u) & ~3u)
             : (((uint(D) / 2u + uint(D) / 16u + 4u) + 3u) & ~3u));
}

template <int KV_FORMAT, int D>
METAL_FUNC constexpr uint astro_kv_packed_value_bytes() {
  return (KV_FORMAT == 2) ? ((uint(D) / 32u) * 24u) : astro_kv_packed_key_bytes<KV_FORMAT, D>();
}

template <int ELEMS>
METAL_FUNC void astro_kv_unpack_int8_words(
    uint w0,
    uint w1,
    float scale,
    thread float* out_vals) {
  static_assert(ELEMS == 2 || ELEMS == 4 || ELEMS == 8, "ELEMS must be 2, 4, or 8");
  if constexpr (ELEMS == 8) {
    out_vals[0] = float(int8_t(w0 & 0xFFu)) * scale;
    out_vals[1] = float(int8_t((w0 >> 8) & 0xFFu)) * scale;
    out_vals[2] = float(int8_t((w0 >> 16) & 0xFFu)) * scale;
    out_vals[3] = float(int8_t((w0 >> 24) & 0xFFu)) * scale;
    out_vals[4] = float(int8_t(w1 & 0xFFu)) * scale;
    out_vals[5] = float(int8_t((w1 >> 8) & 0xFFu)) * scale;
    out_vals[6] = float(int8_t((w1 >> 16) & 0xFFu)) * scale;
    out_vals[7] = float(int8_t((w1 >> 24) & 0xFFu)) * scale;
  } else if constexpr (ELEMS == 4) {
    out_vals[0] = float(int8_t(w0 & 0xFFu)) * scale;
    out_vals[1] = float(int8_t((w0 >> 8) & 0xFFu)) * scale;
    out_vals[2] = float(int8_t((w0 >> 16) & 0xFFu)) * scale;
    out_vals[3] = float(int8_t((w0 >> 24) & 0xFFu)) * scale;
  } else {
    out_vals[0] = float(int8_t(w0 & 0xFFu)) * scale;
    out_vals[1] = float(int8_t((w0 >> 8) & 0xFFu)) * scale;
  }
}

template <int ELEMS>
METAL_FUNC void astro_kv_unpack_k8v5_values(
    uint lo_nibbles,
    uint hi_bits,
    float scale,
    float min_val,
    thread float* out_vals) {
#pragma clang loop unroll(full)
  for (uint e = 0u; e < uint(ELEMS); ++e) {
    const uint q5 = ((lo_nibbles >> (e * 4u)) & 0xFu) | (((hi_bits >> e) & 1u) << 4u);
    out_vals[e] = metal::fma(float(q5), scale, min_val);
  }
}

template <int ELEMS>
METAL_FUNC void astro_kv_unpack_kv4_nibbles(
    uint nibbles,
    float eff_scale,
    thread float* out_vals) {
#pragma clang loop unroll(full)
  for (uint e = 0u; e < uint(ELEMS); ++e) {
    const int signed_code = int((nibbles >> (e * 4u)) & 0xFu) - 8;
    out_vals[e] = float(signed_code) * eff_scale;
  }
}

// Register-dequantizes one lane's `ELEMS = D / 32` key elements from a
// 4-byte-aligned threadgroup row (`row_u32`).
template <int KV_FORMAT, int D, int ELEMS>
METAL_FUNC void astro_kv_decode_key_lane_tg(
    const threadgroup uint* row_u32,
    uint lane,
    thread float* out_vals) {
  const threadgroup uint8_t* row_bytes = reinterpret_cast<const threadgroup uint8_t*>(row_u32);
  if constexpr (KV_FORMAT == 1 || KV_FORMAT == 2) {
    constexpr uint group_size = (KV_FORMAT == 1) ? 64u : 32u;
    const uint group_idx = (lane * uint(ELEMS)) / group_size;
    const float scale = float(reinterpret_cast<const threadgroup half*>(row_bytes + uint(D))[group_idx]);
    if constexpr (ELEMS == 8) {
      astro_kv_unpack_int8_words<8>(row_u32[lane * 2u], row_u32[lane * 2u + 1u], scale, out_vals);
    } else if constexpr (ELEMS == 4) {
      astro_kv_unpack_int8_words<4>(row_u32[lane], 0u, scale, out_vals);
    } else {
      const uint packed = (row_u32[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
      astro_kv_unpack_int8_words<2>(packed, 0u, scale, out_vals);
    }
  } else {
    const uint group_idx = (lane * uint(ELEMS)) / 16u;
    const float super_scale =
        float(*reinterpret_cast<const threadgroup half*>(row_bytes + uint(D) / 2u + uint(D) / 16u));
    const uint micro_u8 = uint(row_bytes[uint(D) / 2u + group_idx]);
    const float eff_scale = super_scale * (float(micro_u8) * (1.0f / 255.0f));
    uint nibbles = 0u;
    if constexpr (ELEMS == 8) {
      nibbles = row_u32[lane];
    } else if constexpr (ELEMS == 4) {
      nibbles = (row_u32[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
    } else {
      nibbles = (row_u32[lane >> 2] >> ((lane & 3u) * 8u)) & 0xFFu;
    }
    astro_kv_unpack_kv4_nibbles<ELEMS>(nibbles, eff_scale, out_vals);
  }
}

// Register-dequantizes one lane's `ELEMS = D / 32` value elements from a
// 4-byte-aligned threadgroup row (`row_u32`).
template <int KV_FORMAT, int D, int ELEMS>
METAL_FUNC void astro_kv_decode_value_lane_tg(
    const threadgroup uint* row_u32,
    uint lane,
    thread float* out_vals) {
  if constexpr (KV_FORMAT == 2) {
    const uint elem_start = lane * uint(ELEMS);
    const uint group_idx = elem_start / 32u;
    const uint offset_in_group = elem_start & 31u;
    const threadgroup uint* group_u32 = row_u32 + group_idx * 6u;
    const half2 params = as_type<half2>(group_u32[5]);
    const uint hi_word = group_u32[4];
    uint lo_nibbles = 0u;
    if constexpr (ELEMS == 8) {
      lo_nibbles = group_u32[offset_in_group >> 3];
    } else if constexpr (ELEMS == 4) {
      lo_nibbles = (group_u32[offset_in_group >> 3] >> (((offset_in_group >> 2) & 1u) * 16u)) & 0xFFFFu;
    } else {
      lo_nibbles = (group_u32[offset_in_group >> 3] >> (((offset_in_group >> 1) & 3u) * 8u)) & 0xFFu;
    }
    const uint hi_bits = hi_word >> offset_in_group;
    astro_kv_unpack_k8v5_values<ELEMS>(lo_nibbles, hi_bits, float(params.x), float(params.y), out_vals);
  } else {
    astro_kv_decode_key_lane_tg<KV_FORMAT, D, ELEMS>(row_u32, lane, out_vals);
  }
}

// Single-token online-softmax accumulation over one register-dequantized
// packed K/V token staged in threadgroup memory.
template <int KV_FORMAT, int D, int ELEMS>
METAL_FUNC void astro_kv_accumulate_token_tg(
    const threadgroup uint* k_row_u32,
    const threadgroup uint* v_row_u32,
    uint lane,
    const thread float* q_reg,
    thread float* acc,
    thread float& m_val,
    thread float& l_val) {
  float kv_reg[ELEMS];
  astro_kv_decode_key_lane_tg<KV_FORMAT, D, ELEMS>(k_row_u32, lane, kv_reg);
  float dot = 0.0f;
#pragma clang loop unroll(full)
  for (uint e = 0u; e < uint(ELEMS); ++e) {
    dot = metal::fma(q_reg[e], kv_reg[e], dot);
  }
  const float score = metal::simd_sum(dot);
  astro_kv_decode_value_lane_tg<KV_FORMAT, D, ELEMS>(v_row_u32, lane, kv_reg);
  const float next_m = metal::max(m_val, score);
  const float rescale = (m_val == -INFINITY) ? 0.0f : metal::fast::exp2(m_val - next_m);
  const float weight = metal::fast::exp2(score - next_m);
  l_val = metal::fma(l_val, rescale, weight);
  m_val = next_m;
#pragma clang loop unroll(full)
  for (uint e = 0u; e < uint(ELEMS); ++e) {
    acc[e] = metal::fma(weight, kv_reg[e], acc[e] * rescale);
  }
}

// Writes `ELEMS = D / 32` decoded floats for `lane` into `dst_row` using
// coalesced vector stores (zero bank conflicts across 32 lanes).
template <typename T, int ELEMS>
METAL_FUNC void astro_kv_store_lane_tg(
    threadgroup T* dst_row,
    uint lane,
    const thread float* vals) {
  static_assert(ELEMS == 2 || ELEMS == 4 || ELEMS == 8, "ELEMS must be 2, 4, or 8");
  if constexpr (ELEMS == 8) {
    *(threadgroup vec<T, 4>*)(dst_row + lane * 8u) =
        vec<T, 4>(T(vals[0]), T(vals[1]), T(vals[2]), T(vals[3]));
    *(threadgroup vec<T, 4>*)(dst_row + lane * 8u + 4u) =
        vec<T, 4>(T(vals[4]), T(vals[5]), T(vals[6]), T(vals[7]));
  } else if constexpr (ELEMS == 4) {
    *(threadgroup vec<T, 4>*)(dst_row + lane * 4u) =
        vec<T, 4>(T(vals[0]), T(vals[1]), T(vals[2]), T(vals[3]));
  } else {
    *(threadgroup vec<T, 2>*)(dst_row + lane * 2u) = vec<T, 2>(T(vals[0]), T(vals[1]));
  }
}

// Writes zero for `lane`'s `ELEMS = D / 32` elements of a padded tile row.
template <typename T, int D>
METAL_FUNC void astro_kv_zero_row_tg(threadgroup T* dst_row, uint lane) {
  constexpr int ELEMS = D / 32;
  float zeros[ELEMS];
#pragma clang loop unroll(full)
  for (int e = 0; e < ELEMS; ++e) {
    zeros[e] = 0.0f;
  }
  astro_kv_store_lane_tg<T, ELEMS>(dst_row, lane, zeros);
}

// Coalesced direct-device dequantization of one packed K or V token row by a
// full 32-lane simdgroup straight into threadgroup memory (`dst_row[0..D)`).
// Adjacent lanes load contiguous uint32/uint2 words from the same 128-272 B
// packed row with zero intermediate staging or barriers.
template <typename T, int KV_FORMAT, int D, bool IS_VALUE>
METAL_FUNC void astro_kv_dequant_row_to_tg(
    const device uint* row_u32,
    uint lane,
    threadgroup T* dst_row) {
  static_assert(D == 64 || D == 128 || D == 256, "quantized KV codec supports D in {64, 128, 256}");
  constexpr int ELEMS = D / 32;
  float decoded[ELEMS];
  const device uint8_t* row_bytes = reinterpret_cast<const device uint8_t*>(row_u32);
  if constexpr (IS_VALUE && KV_FORMAT == 2) {
    const uint elem_start = lane * uint(ELEMS);
    const uint group_idx = elem_start / 32u;
    const uint offset_in_group = elem_start & 31u;
    const device uint* group_u32 = row_u32 + group_idx * 6u;
    const half2 params = as_type<half2>(group_u32[5]);
    const uint hi_word = group_u32[4];
    uint lo_nibbles = 0u;
    if constexpr (ELEMS == 8) {
      lo_nibbles = group_u32[offset_in_group >> 3];
    } else if constexpr (ELEMS == 4) {
      lo_nibbles =
          (group_u32[offset_in_group >> 3] >> (((offset_in_group >> 2) & 1u) * 16u)) & 0xFFFFu;
    } else {
      lo_nibbles =
          (group_u32[offset_in_group >> 3] >> (((offset_in_group >> 1) & 3u) * 8u)) & 0xFFu;
    }
    astro_kv_unpack_k8v5_values<ELEMS>(
        lo_nibbles, hi_word >> offset_in_group, float(params.x), float(params.y), decoded);
  } else if constexpr (KV_FORMAT == 1 || KV_FORMAT == 2) {
    constexpr uint group_size = (KV_FORMAT == 1) ? 64u : 32u;
    const uint group_idx = (lane * uint(ELEMS)) / group_size;
    const float scale = float(reinterpret_cast<const device half*>(row_bytes + uint(D))[group_idx]);
    if constexpr (ELEMS == 8) {
      const uint2 words = *reinterpret_cast<const device uint2*>(row_u32 + lane * 2u);
      astro_kv_unpack_int8_words<8>(words.x, words.y, scale, decoded);
    } else if constexpr (ELEMS == 4) {
      astro_kv_unpack_int8_words<4>(row_u32[lane], 0u, scale, decoded);
    } else {
      const uint packed = (row_u32[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
      astro_kv_unpack_int8_words<2>(packed, 0u, scale, decoded);
    }
  } else {
    const uint group_idx = (lane * uint(ELEMS)) / 16u;
    const float super_scale =
        float(*reinterpret_cast<const device half*>(row_bytes + uint(D) / 2u + uint(D) / 16u));
    const uint micro_u8 = uint(row_bytes[uint(D) / 2u + group_idx]);
    const float eff_scale = super_scale * (float(micro_u8) * (1.0f / 255.0f));
    uint nibbles = 0u;
    if constexpr (ELEMS == 8) {
      nibbles = row_u32[lane];
    } else if constexpr (ELEMS == 4) {
      nibbles = (row_u32[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
    } else {
      nibbles = (row_u32[lane >> 2] >> ((lane & 3u) * 8u)) & 0xFFu;
    }
    astro_kv_unpack_kv4_nibbles<ELEMS>(nibbles, eff_scale, decoded);
  }
  astro_kv_store_lane_tg<T, ELEMS>(dst_row, lane, decoded);
}
