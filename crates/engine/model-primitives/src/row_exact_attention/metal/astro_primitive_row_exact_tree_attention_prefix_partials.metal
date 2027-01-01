// Pure shared-prefix partials pass of row-exact tree attention (issue #2917):
// scores every full CHUNK_KEYS-wide chunk strictly inside the shared prefix
// [0, full_prefix_chunks * CHUNK_KEYS) directly from device memory in
// PREFIX_KEYS-wide tiles, with zero threadgroup SRAM and zero scratch buffer.
//
// Two simdgroups share each 16-vector matrix tile (each holding one 64-float
// output cooperative tensor for 128 head dimensions — avoiding the register
// spills measured with one simdgroup holding 128 floats) and use base-2
// exponentials (`fast::exp2` on `scale * log2(e)`) matching the tail and merge
// passes bit-for-bit.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input packed_queries T
// @input key_slab T
// @input value_slab T
// @input scale float always-small
// @input chain_lengths int32_t may-be-small
// @input chunk_count_input int32_t always-small
// @output chunk_outputs float
// @output chunk_maxima float
// @output chunk_sums float
// @template T typename
// @template QUERY_GROUP int
// @template ROW_TILES int
// @template CHUNK_KEYS int
// @template PREFIX_KEYS int
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=1 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=2 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=3 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 ROW_TILES=4 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 ROW_TILES=2 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 ROW_TILES=2 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 ROW_TILES=2 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 ROW_TILES=8 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=1 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=3 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=3 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=3 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=3 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 ROW_TILES=6 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=1 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=4 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=4 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=4 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=8 CHUNK_KEYS=256 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=8 CHUNK_KEYS=512 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 ROW_TILES=8 CHUNK_KEYS=1024 PREFIX_KEYS=64
// @contract direct_mlx::qwen3_5::row_exact_tree_attention
// @probe none, no capability probe exists for it yet

  constexpr int head_size = 256;
  // Scale softmax weights by 2^14 before converting to half so small weights
  // keep 11 bits of mantissa down to ~4e-9 without overflowing half, then undo
  // with an exact power-of-two factor on output.
  constexpr float probability_scale = 16384.0f;
  constexpr float log2_of_e = 1.4426950408889634f;
  const ushort lane = thread_index_in_simdgroup;
  const ushort simdgroup = simdgroup_index_in_threadgroup;
  const int row_tile = int(threadgroup_position_in_grid.z) * ROW_TILES + (simdgroup >> 1);
  const bool upper_half = (simdgroup & 1) != 0;
  const int key_value_head = int(threadgroup_position_in_grid.x);
  const int chunk = int(threadgroup_position_in_grid.y);
  const int padded_vectors = packed_queries_shape[1];
  const int vector_count = chain_lengths_shape[0] * QUERY_GROUP;
  const int capacity = key_slab_shape[2];
  const int chunk_count = chunk_count_input[0];
  const float log2_attention_scale = scale[0] * log2_of_e;
  const short quad = lane >> 2;
  const short fragment_row = (quad & 4) | ((lane >> 1) & 3);
  const short fragment_column = ((quad & 2) | (lane & 1)) * 4;
  const int first_vector = row_tile * 16 + fragment_row;
  const int second_vector = first_vector + 8;
  const int first_key = chunk * CHUNK_KEYS;
  const int chunk_end = first_key + CHUNK_KEYS;
  const size_t head_offset = (size_t)key_value_head * capacity * head_size;

  tensor<device T, dextents<int32_t, 2>, tensor_inline> query_tensor(
      (device T*)packed_queries + (int64_t)key_value_head * padded_vectors * head_size,
      dextents<int32_t, 2>(head_size, padded_vectors));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_keys(
      (device T*)key_slab + head_offset, dextents<int32_t, 2>(head_size, capacity),
      array<int32_t, 2>({1, head_size}));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_values(
      (device T*)value_slab + head_offset, dextents<int32_t, 2>(head_size, capacity),
      array<int32_t, 2>({1, head_size}));

  constexpr auto prefix_score_descriptor = matmul2d_descriptor(
      16, PREFIX_KEYS, head_size, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto prefix_output_descriptor = matmul2d_descriptor(
      16, 128, PREFIX_KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<prefix_score_descriptor, execution_simdgroup> prefix_score_operation;
  matmul2d<prefix_output_descriptor, execution_simdgroup> prefix_output_operation;

  auto query_rows = query_tensor.slice(0, row_tile * 16);
  auto prefix_value_origin = device_values.slice(upper_half ? 128 : 0, 0);
  auto scores = prefix_score_operation.template get_destination_cooperative_tensor<
      decltype(query_rows), decltype(device_keys), float>();
  auto probabilities = prefix_score_operation.template get_destination_cooperative_tensor<
      decltype(query_rows), decltype(device_keys), half>();
  using probability_tensor_type = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  auto prefix_rows = prefix_output_operation.template get_destination_cooperative_tensor<
      probability_tensor_type, decltype(prefix_value_origin), float>();
  for (int element = 0; element < 64; ++element) prefix_rows[element] = 0.0f;

  float first_maximum = -INFINITY, second_maximum = -INFINITY;
  float first_sum = 0.0f, second_sum = 0.0f;

  for (int tile_start = first_key; tile_start < chunk_end; tile_start += PREFIX_KEYS) {
    auto key_tile = device_keys.slice(0, tile_start);
    prefix_score_operation.run(query_rows, key_tile, scores);
    float first_tile_maximum = -INFINITY, second_tile_maximum = -INFINITY;
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      const float scaled = scores[element] * log2_attention_scale;
      scores[element] = scaled;
      if (element & 4) second_tile_maximum = max(second_tile_maximum, scaled);
      else first_tile_maximum = max(first_tile_maximum, scaled);
    }
    first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
    first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
    second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 1));
    second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 8));
    const float first_next = max(first_maximum, first_tile_maximum);
    const float second_next = max(second_maximum, second_tile_maximum);
    const float first_rescale = first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next);
    const float second_rescale = second_tile_maximum == -INFINITY ? 1.0f : fast::exp2(second_maximum - second_next);
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      const float score_value = scores[element];
      const float weight = score_value == -INFINITY ? 0.0f
          : fast::exp2(score_value - ((element & 4) ? second_next : first_next));
      scores[element] = weight;
      probabilities[element] = half(weight * probability_scale);
    }
    float first_tile_sum = 0.0f, second_tile_sum = 0.0f;
    for (int block = 0; block < PREFIX_KEYS / 16; ++block) {
      first_tile_sum += (scores[block * 8] + scores[block * 8 + 1]) + (scores[block * 8 + 2] + scores[block * 8 + 3]);
      second_tile_sum += (scores[block * 8 + 4] + scores[block * 8 + 5]) + (scores[block * 8 + 6] + scores[block * 8 + 7]);
    }
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
    if (first_tile_maximum != -INFINITY) { first_sum = first_sum * first_rescale + first_tile_sum; first_maximum = first_next; }
    if (second_tile_maximum != -INFINITY) { second_sum = second_sum * second_rescale + second_tile_sum; second_maximum = second_next; }
    if (tile_start > first_key) {
      for (int element = 0; element < 64; ++element) {
        prefix_rows[element] *= (element & 4) ? second_rescale : first_rescale;
      }
    }
    auto probability_input = prefix_output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    auto value_tile = device_values.slice(upper_half ? 128 : 0, tile_start);
    prefix_output_operation.run(probability_input, value_tile, prefix_rows);
  }

  const size_t partial_base = ((size_t)key_value_head * chunk_count + chunk) * padded_vectors;
  for (int pair = 0; pair < 16; ++pair) {
    const int vector = row_tile * 16 + fragment_row + (pair & 1) * 8;
    if (vector >= vector_count) continue;
    device float* destination = chunk_outputs + (partial_base + vector) * head_size
        + (upper_half ? 128 : 0) + (pair >> 1) * 16 + fragment_column;
    *(device float4*)destination = float4(prefix_rows[4 * pair], prefix_rows[4 * pair + 1],
        prefix_rows[4 * pair + 2], prefix_rows[4 * pair + 3]) * (1.0f / probability_scale);
  }
  if (!upper_half && (lane & 9) == 0) {
    if (first_vector < vector_count) {
      chunk_maxima[partial_base + first_vector] = first_maximum;
      chunk_sums[partial_base + first_vector] = first_sum;
    }
    if (second_vector < vector_count) {
      chunk_maxima[partial_base + second_vector] = second_maximum;
      chunk_sums[partial_base + second_vector] = second_sum;
    }
  }
