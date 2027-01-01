// Single-row fast path for the first pass of row-exact tree attention:
// computes the exact same matrix-unit tiles, online softmax, and chunk
// partials as the multi-row partials kernel for a one-token step, with zero
// threadgroup memory (no dead 16 KiB staged_tile or type-holder buffer), zero
// prefix_scratch device allocation (reading the token's contiguous key/value
// directly via tensor_inline extent bounds), no query padding copy, compact
// [kv_heads, QUERY_GROUP, chunk_count, 256] partial output layout, and no dead
// second-half softmax work when QUERY_GROUP <= 8 (issue #2651).
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries T
// @input key_slab T
// @input value_slab T
// @input total_keys_and_chunks int32_t always-small
// @input scale float always-small
// @output chunk_outputs float
// @output chunk_maxima float
// @output chunk_sums float
// @template T typename
// @template QUERY_GROUP int
// @template CHUNK_KEYS int
// @template PREFIX_KEYS int
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @contract direct_mlx::qwen3_5::row_exact_tree_attention
// @probe none, no capability probe exists for it yet

  constexpr int head_size = 256;
  // Exact power-of-two scaling matching the multi-row partials kernel so
  // half-precision probability weights never lose small weights to subnormals
  // and stay bit-identical to verified tree rows.
  constexpr float probability_scale = 16384.0f;
  // Base-2 exponentials (`fast::exp2` on `scale * log2(e)`) match the shared-
  // prefix, tail, and merge passes (issue #2917) bit-for-bit.
  constexpr float log2_of_e = 1.4426950408889634f;
  const ushort lane = thread_index_in_simdgroup;
  const ushort simdgroup = simdgroup_index_in_threadgroup;
  const bool upper_half = (simdgroup & 1) != 0;
  const int key_value_head = threadgroup_position_in_grid.x;
  const int chunk = threadgroup_position_in_grid.y;
  const int capacity = key_slab_shape[2];
  const int total_keys = total_keys_and_chunks[0];
  const int chunk_count = total_keys_and_chunks[1];
  const short quad = lane >> 2;
  const short fragment_row = (quad & 4) | ((lane >> 1) & 3);
  const short fragment_column = ((quad & 2) | (lane & 1)) * 4;
  const int first_vector = fragment_row;
  const int second_vector = first_vector + 8;
  const int first_key = chunk * CHUNK_KEYS;
  const int chunk_end = min(first_key + CHUNK_KEYS, total_keys);
  const int first_seen = first_vector < QUERY_GROUP ? chunk_end : 0;
  const int second_seen = second_vector < QUERY_GROUP ? chunk_end : 0;

  // For one row, [1, query_heads, 1, 256] is already contiguous as
  // [kv_heads, QUERY_GROUP, 256]; tensor_inline zero-pads rows QUERY_GROUP..15
  // in hardware without a separate zero-pad copy pass.
  tensor<device T, dextents<int32_t, 2>, tensor_inline> query_rows(
      (device T*)queries + (int64_t)key_value_head * QUERY_GROUP * head_size,
      dextents<int32_t, 2>(head_size, QUERY_GROUP));
  const size_t head_offset = (size_t)key_value_head * capacity * head_size;
  // Bounding the key/value tensor extents at total_keys lets the final partial
  // tile read directly from the slab with hardware zero-padding, matching the
  // multi-row kernel's zero-padded straddling scratch tile bit-for-bit.
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_keys(
      (device T*)key_slab + head_offset, dextents<int32_t, 2>(head_size, total_keys),
      array<int32_t, 2>({1, head_size}));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_values(
      (device T*)value_slab + head_offset, dextents<int32_t, 2>(head_size, total_keys),
      array<int32_t, 2>({1, head_size}));
  using ProbabilityTensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

  constexpr auto prefix_score_descriptor = matmul2d_descriptor(
      16, PREFIX_KEYS, head_size, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto prefix_output_descriptor = matmul2d_descriptor(
      16, 128, PREFIX_KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<prefix_score_descriptor, execution_simdgroup> prefix_score_operation;
  matmul2d<prefix_output_descriptor, execution_simdgroup> prefix_output_operation;

  auto prefix_value_origin = device_values.slice(upper_half ? 128 : 0, 0);
  auto prefix_rows = prefix_output_operation.template get_destination_cooperative_tensor<
      ProbabilityTensor, decltype(prefix_value_origin), float>();
  for (int element = 0; element < 64; ++element) prefix_rows[element] = 0.0f;

  float first_maximum = -INFINITY, second_maximum = -INFINITY;
  float first_sum = 0.0f, second_sum = 0.0f;
  const float log2_attention_scale = scale[0] * log2_of_e;

  for (int tile_start = first_key; tile_start < chunk_end; tile_start += PREFIX_KEYS) {
    auto scores = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(device_keys), float>();
    auto key_tile = device_keys.slice(0, tile_start);
    prefix_score_operation.run(query_rows, key_tile, scores);

    auto probabilities = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(device_keys), half>();

    if constexpr (QUERY_GROUP <= 8) {
      // Rows 8..15 of the 16-row matrix tile are padding for QUERY_GROUP <= 8;
      // skipping their softmax, exponentials, shuffles, and rescaling leaves
      // rows 0..QUERY_GROUP-1 bit-identical while cutting per-tile ALU in half.
      float first_tile_scores[PREFIX_KEYS / 4];
      float first_tile_maximum = -INFINITY;
      for (int key_block = 0; key_block < PREFIX_KEYS / 16; ++key_block) {
        const int base_key = tile_start + key_block * 16 + fragment_column;
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const int element = key_block * 8 + key_offset;
          const int key = base_key + key_offset;
          const float scaled_score = (key < first_seen) ? scores[element] * log2_attention_scale : -INFINITY;
          first_tile_scores[key_block * 4 + key_offset] = scaled_score;
          first_tile_maximum = max(first_tile_maximum, scaled_score);
        }
      }
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
      const float first_next_maximum = max(first_maximum, first_tile_maximum);
      const float first_rescale =
          first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next_maximum);
      float first_tile_sum = 0.0f;
      for (int key_block = 0; key_block < PREFIX_KEYS / 16; ++key_block) {
        float key_block_weights[4];
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const float scaled_score = first_tile_scores[key_block * 4 + key_offset];
          const float weight = scaled_score == -INFINITY ? 0.0f : fast::exp2(scaled_score - first_next_maximum);
          key_block_weights[key_offset] = weight;
          probabilities[key_block * 8 + key_offset] = half(weight * probability_scale);
          probabilities[key_block * 8 + 4 + key_offset] = half(0.0h);
        }
        first_tile_sum += (key_block_weights[0] + key_block_weights[1])
            + (key_block_weights[2] + key_block_weights[3]);
      }
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
      if (first_tile_maximum != -INFINITY) {
        first_sum = first_sum * first_rescale + first_tile_sum;
        first_maximum = first_next_maximum;
      }
      for (int element = 0; element < 64; element += 8) {
        prefix_rows[element] *= first_rescale;
        prefix_rows[element + 1] *= first_rescale;
        prefix_rows[element + 2] *= first_rescale;
        prefix_rows[element + 3] *= first_rescale;
      }
    } else {
      float tile_scores[PREFIX_KEYS / 2];
      for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
        const int key = tile_start + (element >> 3) * 16 + fragment_column + (element & 3);
        const bool is_second = (element & 4) != 0;
        const bool is_seen = is_second ? key < second_seen : key < first_seen;
        tile_scores[element] = is_seen ? scores[element] * log2_attention_scale : -INFINITY;
      }
      float first_tile_maximum = -INFINITY, second_tile_maximum = -INFINITY;
      for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
        if (element & 4) second_tile_maximum = max(second_tile_maximum, tile_scores[element]);
        else first_tile_maximum = max(first_tile_maximum, tile_scores[element]);
      }
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
      second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 1));
      second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 8));
      const float first_next_maximum = max(first_maximum, first_tile_maximum);
      const float second_next_maximum = max(second_maximum, second_tile_maximum);
      const float first_rescale =
          first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next_maximum);
      const float second_rescale =
          second_tile_maximum == -INFINITY ? 1.0f : fast::exp2(second_maximum - second_next_maximum);
      float weights[PREFIX_KEYS / 2];
      for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
        weights[element] = tile_scores[element] == -INFINITY ? 0.0f
            : fast::exp2(tile_scores[element] - ((element & 4) ? second_next_maximum : first_next_maximum));
      }
      float first_tile_sum = 0.0f, second_tile_sum = 0.0f;
      for (int key_block = 0; key_block < PREFIX_KEYS / 16; ++key_block) {
        first_tile_sum += (weights[key_block * 8] + weights[key_block * 8 + 1])
            + (weights[key_block * 8 + 2] + weights[key_block * 8 + 3]);
        second_tile_sum += (weights[key_block * 8 + 4] + weights[key_block * 8 + 5])
            + (weights[key_block * 8 + 6] + weights[key_block * 8 + 7]);
      }
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
      second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
      second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
      if (first_tile_maximum != -INFINITY) {
        first_sum = first_sum * first_rescale + first_tile_sum;
        first_maximum = first_next_maximum;
      }
      if (second_tile_maximum != -INFINITY) {
        second_sum = second_sum * second_rescale + second_tile_sum;
        second_maximum = second_next_maximum;
      }
      for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
        probabilities[element] = half(weights[element] * probability_scale);
      }
      for (int element = 0; element < 64; ++element) {
        prefix_rows[element] *= (element & 4) ? second_rescale : first_rescale;
      }
    }

    auto probability_input = prefix_output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    auto value_tile = device_values.slice(upper_half ? 128 : 0, tile_start);
    prefix_output_operation.run(probability_input, value_tile, prefix_rows);
  }

  const size_t head_base = (size_t)key_value_head * QUERY_GROUP;
  for (int output_quad = 0; output_quad < 16; ++output_quad) {
    if constexpr (QUERY_GROUP <= 8) {
      if ((output_quad & 1) != 0) continue;
    }
    const int vector = fragment_row + (output_quad & 1) * 8;
    if (vector >= QUERY_GROUP) continue;
    const size_t partial_row = (head_base + vector) * chunk_count + chunk;
    device float* destination = chunk_outputs + partial_row * head_size
        + (upper_half ? 128 : 0) + (output_quad >> 1) * 16 + fragment_column;
    *(device float4*)destination = float4(
        prefix_rows[4 * output_quad], prefix_rows[4 * output_quad + 1],
        prefix_rows[4 * output_quad + 2], prefix_rows[4 * output_quad + 3]) * (1.0f / probability_scale);
  }
  if (!upper_half && (lane & 9) == 0) {
    if (first_vector < QUERY_GROUP) {
      const size_t partial_row = (head_base + first_vector) * chunk_count + chunk;
      chunk_maxima[partial_row] = first_maximum;
      chunk_sums[partial_row] = first_sum;
    }
    if constexpr (QUERY_GROUP > 8) {
      if (second_vector < QUERY_GROUP) {
        const size_t partial_row = (head_base + second_vector) * chunk_count + chunk;
        chunk_maxima[partial_row] = second_maximum;
        chunk_sums[partial_row] = second_sum;
      }
    }
  }
