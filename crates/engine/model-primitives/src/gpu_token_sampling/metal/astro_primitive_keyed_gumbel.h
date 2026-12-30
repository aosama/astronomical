// Exact splitmix64 keyed Gumbel draw and ancestor-aware repetition-penalty
// helpers shared by GPU speculative verification sampling kernels (#3645).

inline ulong keyed_splitmix64(ulong value) {
  ulong mixed = value;
  mixed ^= mixed >> 30;
  mixed *= 0xBF58476D1CE4E5B9ull;
  mixed ^= mixed >> 27;
  mixed *= 0x94D049BB133111EBull;
  return mixed ^ (mixed >> 31);
}

// Matches `engine_core::speculative_decoding::keyed_sampling::keyed_gumbel`:
// `-ln(-ln u)` over 64-bit splitmix64 bits. Branches around `u = 0.5` and uses
// a 3-term log1p expansion near `u = 1` so float32 never rounds `u` to `1.0f`
// or emits NaN/inf for any 64-bit hash output.
inline float keyed_gumbel_f32(ulong seed, ulong absolute_position, uint token_id) {
  const ulong seed_base = keyed_splitmix64(seed + 0x9E3779B97F4A7C15ull);
  const ulong position_base =
      keyed_splitmix64(seed_base ^ (absolute_position * 0xD1B54A32D192ED03ull));
  const ulong bits = keyed_splitmix64(position_base ^ ulong(token_id));
  float neg_ln_u;
  if ((bits >> 63) == 0ull) {
    const float u = float(bits >> 40) * (1.0f / 16777216.0f) + (1.0f / 33554432.0f);
    neg_ln_u = -metal::precise::log(u);
  } else {
    const float one_minus_u =
        float((~bits) >> 40) * (1.0f / 16777216.0f) + (1.0f / 33554432.0f);
    if (one_minus_u < 1.0e-3f) {
      neg_ln_u = one_minus_u * (1.0f + one_minus_u * (0.5f + one_minus_u * 0.33333334f));
    } else {
      neg_ln_u = -metal::precise::log(1.0f - one_minus_u);
    }
  }
  return -metal::precise::log(neg_ln_u);
}

// Applies HF/MLX repetition penalty in float32 if `token_id` appears in the
// prior-context bitset or in the current verify row's inclusive tree ancestors.
template <typename BitsetPtr>
inline float apply_ancestor_repetition_penalty(
    float raw_logit,
    uint token_id,
    BitsetPtr seen_bitset,
    uint bitset_word_count,
    const threadgroup uint* row_ancestors,
    uint ancestor_count,
    float penalty,
    float inv_penalty) {
  const uint word_index = token_id >> 5;
  bool is_penalized =
      (word_index < bitset_word_count)
      && (((seen_bitset[word_index] >> (token_id & 31u)) & 1u) != 0u);
  if (ancestor_count != 0u && !is_penalized) {
    for (uint ancestor = 0u; ancestor < ancestor_count; ++ancestor) {
      if (token_id == row_ancestors[ancestor]) {
        is_penalized = true;
        break;
      }
    }
  }
  const float scale = is_penalized ? (raw_logit > 0.0f ? inv_penalty : penalty) : 1.0f;
  return raw_logit * scale;
}
