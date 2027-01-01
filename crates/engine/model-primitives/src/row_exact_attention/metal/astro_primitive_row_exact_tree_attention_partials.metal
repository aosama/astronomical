// Ancestor-tail (and short single-row) partials pass of row-exact tree
// attention (issue #2917): scores chunks from `start_chunk` onward (1 or 2
// tail chunks for trees and long single-row steps, or all chunks when a
// single-row step skips the separate prefix dispatch below 4,096 keys). Each
// threadgroup owns one (key_value_head, local_chunk, tree_row) tuple with 2
// simdgroups (64 threads), so every tree row runs in parallel across GPU cores
// instead of looping serially across rows.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_row_exact_tree_attention_stage_tile.h
// @input packed_queries T
// @input key_slab T
// @input value_slab T
// @input context_length int32_t always-small
// @input scale float always-small
// @input row_chains int32_t may-be-small
// @input chain_lengths int32_t may-be-small
// @input chunk_count_input int32_t always-small
// @input start_chunk_input int32_t always-small
// @output chunk_outputs float
// @output chunk_maxima float
// @output chunk_sums float
// @output prefix_scratch T
// @template T typename
// @template QUERY_GROUP int
// @template CHUNK_KEYS int
// @template MAXIMUM_CHAIN int
// @template PREFIX_KEYS int
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=2 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=256 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=512 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=4 CHUNK_KEYS=1024 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=256 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=512 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=8 CHUNK_KEYS=1024 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=256 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=512 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=1024 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=256 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=512 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=1024 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=256 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=512 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=6 CHUNK_KEYS=1024 MAXIMUM_CHAIN=16 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=256 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=512 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=1024 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=256 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=512 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=float16_t QUERY_GROUP=6 CHUNK_KEYS=1024 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=256 MAXIMUM_CHAIN=1 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=256 MAXIMUM_CHAIN=4 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=256 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=512 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @compile-with T=bfloat16_t QUERY_GROUP=16 CHUNK_KEYS=1024 MAXIMUM_CHAIN=8 PREFIX_KEYS=64
// @contract direct_mlx::qwen3_5::row_exact_tree_attention
// @probe none, no capability probe exists for it yet

  constexpr int head_size = 256;
  constexpr int tile_keys = 32;
  constexpr int thread_count = 64;
  constexpr float probability_scale = 16384.0f;
  constexpr float log2_of_e = 1.4426950408889634f;
  const float log2_attention_scale = scale[0] * log2_of_e;
  const ushort lane = thread_index_in_simdgroup;
  const ushort simdgroup = simdgroup_index_in_threadgroup;
  const int thread_index = int(thread_position_in_threadgroup.x);
  const bool upper_half = (simdgroup & 1) != 0;
  const int key_value_head = int(threadgroup_position_in_grid.x);
  const int local_chunk = int(threadgroup_position_in_grid.y);
  const int tree_row = int(threadgroup_position_in_grid.z);
  const int chunk = start_chunk_input[0] + local_chunk;
  const int padded_vectors = packed_queries_shape[1];
  const int capacity = key_slab_shape[2];
  const int chunk_count = chunk_count_input[0];
  const int context = context_length[0];
  const short quad = lane >> 2;
  const short fragment_row = (quad & 4) | ((lane >> 1) & 3);
  const short fragment_column = ((quad & 2) | (lane & 1)) * 4;
  const int first_head = fragment_row < QUERY_GROUP ? int(fragment_row) : -1;
  const int second_head = (fragment_row + 8) < QUERY_GROUP ? int(fragment_row + 8) : -1;
  const int row_seen = context + chain_lengths[tree_row];
  const int first_key = chunk * CHUNK_KEYS;
  const int chunk_end = min(first_key + CHUNK_KEYS, row_seen);
  const size_t partial_base = ((size_t)key_value_head * chunk_count + local_chunk) * padded_vectors;
  const int row_vector_base = tree_row * QUERY_GROUP;

  if (first_key >= row_seen) {
    if (!upper_half && (lane & 9) == 0) {
      if (first_head >= 0) {
        chunk_maxima[partial_base + row_vector_base + first_head] = -INFINITY;
        chunk_sums[partial_base + row_vector_base + first_head] = 0.0f;
      }
      if (second_head >= 0) {
        chunk_maxima[partial_base + row_vector_base + second_head] = -INFINITY;
        chunk_sums[partial_base + row_vector_base + second_head] = 0.0f;
      }
    }
    return;
  }

  // Stage this single tree row's QUERY_GROUP query vectors (padded to 16 rows)
  // in threadgroup memory so matmul2d never reads past packed_queries when
  // row_count * QUERY_GROUP is not a multiple of 16.
  alignas(16) threadgroup T staged_queries[16 * head_size];
  alignas(16) threadgroup T staged_tile[tile_keys * head_size];
  const device T* head_queries = packed_queries + (size_t)key_value_head * padded_vectors * head_size;
  for (int element = thread_index; element < 16 * head_size / 8; element += thread_count) {
    const int query_row = element / (head_size / 8);
    const int column = (element % (head_size / 8)) * 8;
    vec<T, 8> query_values = vec<T, 8>(T(0.0f));
    if (query_row < QUERY_GROUP) {
      query_values = *(const device vec<T, 8>*)(head_queries + (size_t)(row_vector_base + query_row) * head_size + column);
    }
    *(threadgroup vec<T, 8>*)(staged_queries + query_row * head_size + column) = query_values;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline> query_rows(
      staged_queries, dextents<int32_t, 2>(head_size, 16));
  tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline> tile_tensor(
      staged_tile, dextents<int32_t, 2>(head_size, tile_keys));
  constexpr auto score_descriptor = matmul2d_descriptor(
      16, tile_keys, head_size, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto output_descriptor = matmul2d_descriptor(
      16, 128, tile_keys, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_descriptor, execution_simdgroup> score_operation;
  matmul2d<output_descriptor, execution_simdgroup> output_operation;
  auto value_half = tile_tensor.slice(upper_half ? 128 : 0, 0);
  using probability_tensor_type = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  auto output = output_operation.template get_destination_cooperative_tensor<
      probability_tensor_type, decltype(value_half), float>();
  for (int element = 0; element < 64; ++element) output[element] = 0.0f;

  float first_maximum = -INFINITY, second_maximum = -INFINITY;
  float first_sum = 0.0f, second_sum = 0.0f;
  const size_t head_offset = (size_t)key_value_head * capacity * head_size;
  const int key_value_head_count = key_slab_shape[1];
  const int scratch_slot = ((tree_row * chunk_count + local_chunk) * key_value_head_count)
      + key_value_head;
  const int prefix_span = PREFIX_KEYS * head_size;
  device T* scratch_keys = (device T*)prefix_scratch + (size_t)scratch_slot * 2 * prefix_span;
  device T* scratch_values = scratch_keys + prefix_span;
  constexpr auto prefix_score_descriptor = matmul2d_descriptor(
      16, PREFIX_KEYS, head_size, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto prefix_output_descriptor = matmul2d_descriptor(
      16, 128, PREFIX_KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<prefix_score_descriptor, execution_simdgroup> prefix_score_operation;
  matmul2d<prefix_output_descriptor, execution_simdgroup> prefix_output_operation;
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_keys(
      (device T*)key_slab + head_offset, dextents<int32_t, 2>(head_size, capacity),
      array<int32_t, 2>({1, head_size}));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> device_values(
      (device T*)value_slab + head_offset, dextents<int32_t, 2>(head_size, capacity),
      array<int32_t, 2>({1, head_size}));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> scratch_key_tensor(
      scratch_keys, dextents<int32_t, 2>(head_size, PREFIX_KEYS), array<int32_t, 2>({1, head_size}));
  tensor<device T, dextents<int32_t, 2>, tensor_inline> scratch_value_tensor(
      scratch_values, dextents<int32_t, 2>(head_size, PREFIX_KEYS), array<int32_t, 2>({1, head_size}));
  auto prefix_value_origin = device_values.slice(upper_half ? 128 : 0, 0);
  auto prefix_rows = prefix_output_operation.template get_destination_cooperative_tensor<
      probability_tensor_type, decltype(prefix_value_origin), float>();
  for (int element = 0; element < 64; ++element) prefix_rows[element] = 0.0f;

  const int prefix_limit = (context / PREFIX_KEYS) * PREFIX_KEYS;
  const int prefix_stop = min(chunk_end, prefix_limit);
  for (int tile_start = first_key; tile_start < prefix_stop; tile_start += PREFIX_KEYS) {
    auto scores = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(device_keys), float>();
    auto key_tile = device_keys.slice(0, tile_start);
    prefix_score_operation.run(query_rows, key_tile, scores);
    float tile_scores[PREFIX_KEYS / 2];
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      const int key = tile_start + (element >> 3) * 16 + fragment_column + (element & 3);
      const bool is_second = (element & 4) != 0;
      const bool is_seen = is_second ? (second_head >= 0 && key < row_seen)
                                     : (first_head >= 0 && key < row_seen);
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
    const float first_next = max(first_maximum, first_tile_maximum);
    const float second_next = max(second_maximum, second_tile_maximum);
    const float first_rescale = first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next);
    const float second_rescale = second_tile_maximum == -INFINITY ? 1.0f : fast::exp2(second_maximum - second_next);
    float weights[PREFIX_KEYS / 2];
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      weights[element] = tile_scores[element] == -INFINITY ? 0.0f
          : fast::exp2(tile_scores[element] - ((element & 4) ? second_next : first_next));
    }
    float first_tile_sum = 0.0f, second_tile_sum = 0.0f;
    for (int block = 0; block < PREFIX_KEYS / 16; ++block) {
      first_tile_sum += (weights[block * 8] + weights[block * 8 + 1]) + (weights[block * 8 + 2] + weights[block * 8 + 3]);
      second_tile_sum += (weights[block * 8 + 4] + weights[block * 8 + 5]) + (weights[block * 8 + 6] + weights[block * 8 + 7]);
    }
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
    if (first_tile_maximum != -INFINITY) { first_sum = first_sum * first_rescale + first_tile_sum; first_maximum = first_next; }
    if (second_tile_maximum != -INFINITY) { second_sum = second_sum * second_rescale + second_tile_sum; second_maximum = second_next; }
    auto probabilities = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(device_keys), half>();
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      probabilities[element] = half(weights[element] * probability_scale);
    }
    for (int element = 0; element < 64; ++element) {
      prefix_rows[element] *= (element & 4) ? second_rescale : first_rescale;
    }
    auto probability_input = prefix_output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    auto value_tile = device_values.slice(upper_half ? 128 : 0, tile_start);
    prefix_output_operation.run(probability_input, value_tile, prefix_rows);
  }

  // The straddling 64-key tile that starts in the prefix and reaches this
  // tree_row's ancestors. Each tree_row gathers only its own chain in parallel.
  const bool has_straddling_tile =
      prefix_stop >= first_key && prefix_stop < chunk_end && prefix_stop + PREFIX_KEYS > context;
  if (has_straddling_tile) {
    const int tile_start = prefix_stop;
    const int row_chain_length = chain_lengths[tree_row];
    for (int element = thread_index; element < PREFIX_KEYS * head_size / 8; element += thread_count) {
      const int tile_key = element / (head_size / 8);
      const int column = (element % (head_size / 8)) * 8;
      const int logical_key = tile_start + tile_key;
      int physical_key = -1;
      if (logical_key < context) physical_key = logical_key;
      else if (logical_key < context + row_chain_length) {
        physical_key = context + row_chains[tree_row * MAXIMUM_CHAIN + (logical_key - context)];
      }
      vec<T, 8> gathered_key_elements = vec<T, 8>(T(0.0f));
      vec<T, 8> gathered_value_elements = vec<T, 8>(T(0.0f));
      if (physical_key >= 0) {
        gathered_key_elements = *(const device vec<T, 8>*)(key_slab + head_offset + (size_t)physical_key * head_size + column);
        gathered_value_elements = *(const device vec<T, 8>*)(value_slab + head_offset + (size_t)physical_key * head_size + column);
      }
      *(device vec<T, 8>*)(scratch_keys + tile_key * head_size + column) = gathered_key_elements;
      *(device vec<T, 8>*)(scratch_values + tile_key * head_size + column) = gathered_value_elements;
    }
    threadgroup_barrier(mem_flags::mem_device);
    auto scores = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(scratch_key_tensor), float>();
    prefix_score_operation.run(query_rows, scratch_key_tensor, scores);
    float tile_scores[PREFIX_KEYS / 2];
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      const int key = tile_start + (element >> 3) * 16 + fragment_column + (element & 3);
      const bool is_second = (element & 4) != 0;
      const bool is_seen = key < chunk_end && (is_second ? (second_head >= 0 && key < row_seen)
                                                         : (first_head >= 0 && key < row_seen));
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
    const float first_next = max(first_maximum, first_tile_maximum);
    const float second_next = max(second_maximum, second_tile_maximum);
    const float first_rescale = first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next);
    const float second_rescale = second_tile_maximum == -INFINITY ? 1.0f : fast::exp2(second_maximum - second_next);
    float weights[PREFIX_KEYS / 2];
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      weights[element] = tile_scores[element] == -INFINITY ? 0.0f
          : fast::exp2(tile_scores[element] - ((element & 4) ? second_next : first_next));
    }
    float first_tile_sum = 0.0f, second_tile_sum = 0.0f;
    for (int block = 0; block < PREFIX_KEYS / 16; ++block) {
      first_tile_sum += (weights[block * 8] + weights[block * 8 + 1]) + (weights[block * 8 + 2] + weights[block * 8 + 3]);
      second_tile_sum += (weights[block * 8 + 4] + weights[block * 8 + 5]) + (weights[block * 8 + 6] + weights[block * 8 + 7]);
    }
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
    if (first_tile_maximum != -INFINITY) { first_sum = first_sum * first_rescale + first_tile_sum; first_maximum = first_next; }
    if (second_tile_maximum != -INFINITY) { second_sum = second_sum * second_rescale + second_tile_sum; second_maximum = second_next; }
    auto probabilities = prefix_score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(scratch_key_tensor), half>();
    for (int element = 0; element < PREFIX_KEYS / 2; ++element) {
      probabilities[element] = half(weights[element] * probability_scale);
    }
    for (int element = 0; element < 64; ++element) {
      prefix_rows[element] *= (element & 4) ? second_rescale : first_rescale;
    }
    auto probability_input = prefix_output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    auto gathered_values = scratch_value_tensor.slice(upper_half ? 128 : 0, 0);
    prefix_output_operation.run(probability_input, gathered_values, prefix_rows);
  }

  for (int element = 0; element < 64; ++element) output[element] = prefix_rows[element];
  const int staged_begin = max(first_key, min(chunk_end, prefix_stop + (has_straddling_tile ? PREFIX_KEYS : 0)));

  for (int tile_start = staged_begin; tile_start < chunk_end; tile_start += tile_keys) {
    const bool shared_tile = tile_start + tile_keys <= context;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage_tile(staged_tile, key_slab, head_offset, tile_start, context, shared_tile,
        tree_row, chain_lengths, row_chains, MAXIMUM_CHAIN, thread_index, thread_count);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto scores = score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(tile_tensor), float>();
    score_operation.run(query_rows, tile_tensor, scores);
    float tile_scores[tile_keys / 2];
    for (int element = 0; element < tile_keys / 2; ++element) {
      const int key = tile_start + (element >> 3) * 16 + fragment_column + (element & 3);
      const bool is_second = (element & 4) != 0;
      const bool is_seen = is_second ? (second_head >= 0 && key < row_seen)
                                     : (first_head >= 0 && key < row_seen);
      tile_scores[element] = is_seen ? scores[element] * log2_attention_scale : -INFINITY;
    }
    float first_tile_maximum = -INFINITY, second_tile_maximum = -INFINITY;
    for (int element = 0; element < tile_keys / 2; ++element) {
      if (element & 4) second_tile_maximum = max(second_tile_maximum, tile_scores[element]);
      else first_tile_maximum = max(first_tile_maximum, tile_scores[element]);
    }
    first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
    first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
    second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 1));
    second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 8));
    const float first_next = max(first_maximum, first_tile_maximum);
    const float second_next = max(second_maximum, second_tile_maximum);
    const float first_rescale = first_tile_maximum == -INFINITY ? 1.0f : fast::exp2(first_maximum - first_next);
    const float second_rescale = second_tile_maximum == -INFINITY ? 1.0f : fast::exp2(second_maximum - second_next);
    float weights[tile_keys / 2];
    for (int element = 0; element < tile_keys / 2; ++element) {
      weights[element] = tile_scores[element] == -INFINITY ? 0.0f
          : fast::exp2(tile_scores[element] - ((element & 4) ? second_next : first_next));
    }
    float first_tile_sum = 0.0f, second_tile_sum = 0.0f;
    for (int block = 0; block < tile_keys / 16; ++block) {
      first_tile_sum += (weights[block * 8] + weights[block * 8 + 1]) + (weights[block * 8 + 2] + weights[block * 8 + 3]);
      second_tile_sum += (weights[block * 8 + 4] + weights[block * 8 + 5]) + (weights[block * 8 + 6] + weights[block * 8 + 7]);
    }
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
    first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
    second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
    if (first_tile_maximum != -INFINITY) { first_sum = first_sum * first_rescale + first_tile_sum; first_maximum = first_next; }
    if (second_tile_maximum != -INFINITY) { second_sum = second_sum * second_rescale + second_tile_sum; second_maximum = second_next; }
    auto probabilities = score_operation.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(tile_tensor), half>();
    for (int element = 0; element < tile_keys / 2; ++element) {
      probabilities[element] = half(weights[element] * probability_scale);
    }
    for (int element = 0; element < 64; ++element) output[element] *= (element & 4) ? second_rescale : first_rescale;
    auto probability_input = output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage_tile(staged_tile, value_slab, head_offset, tile_start, context, shared_tile,
        tree_row, chain_lengths, row_chains, MAXIMUM_CHAIN, thread_index, thread_count);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    output_operation.run(probability_input, value_half, output);
  }

  for (int pair = 0; pair < 16; ++pair) {
    const int head_in_group = fragment_row + (pair & 1) * 8;
    if (head_in_group >= QUERY_GROUP) continue;
    const int vector = row_vector_base + head_in_group;
    device float* destination = chunk_outputs + (partial_base + vector) * head_size
        + (upper_half ? 128 : 0) + (pair >> 1) * 16 + fragment_column;
    *(device float4*)destination = float4(output[4 * pair], output[4 * pair + 1],
        output[4 * pair + 2], output[4 * pair + 3]) * (1.0f / probability_scale);
  }
  if (!upper_half && (lane & 9) == 0) {
    if (first_head >= 0) {
      chunk_maxima[partial_base + row_vector_base + first_head] = first_maximum;
      chunk_sums[partial_base + row_vector_base + first_head] = first_sum;
    }
    if (second_head >= 0) {
      chunk_maxima[partial_base + row_vector_base + second_head] = second_maximum;
      chunk_sums[partial_base + row_vector_base + second_head] = second_sum;
    }
  }
