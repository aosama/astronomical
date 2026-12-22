// Ancestor-tail (and short-context) M5 matrix-unit (`matmul2d`) quantized
// `astro_decoder_state_cache` attention partials (`INT8`, `K8V5`, `KV4`,
// issue #3176).
//
// Each threadgroup serves one `(kv_head, local_chunk, tree_row)` tuple with 2
// simdgroups (64 threads), reading `QUERY_GROUP` queries through a bounded
// `tensor_inline` view and cooperatively dequantizing each `TILE_K = 32` tile
// directly from device memory via
// `physical_key = logical_key < context ? logical_key : context + chains[row, ...]`.
//
// Uses the exact same `TILE_K = 32` cooperative dequantization, `matmul2d`,
// and base-2 tile online softmax (`fast::exp2`, `probability_scale = 16384`)
// as `astro_family_qwen_model_core_quantized_kv_prefix_partials`, guaranteeing 100%
// bit-identical outputs for every token across `T = 1, 2, 4, 8, 16`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_quantized_kv_codec.h
// @input packed_queries T
// @input key_slab uint8_t
// @input value_slab uint8_t
// @input chain_lengths int32_t may-be-small
// @input chains int32_t may-be-small
// @input context_length_input int32_t always-small
// @input scale float always-small
// @input start_chunk_input int32_t always-small
// @output partial_out float
// @output partial_m float
// @output partial_l float
// @template T typename
// @template QUERY_GROUP int
// @template D int
// @template KV_FORMAT int
// @template CHUNK_KEYS int
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 KV_FORMAT=1 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 KV_FORMAT=1 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 KV_FORMAT=2 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 KV_FORMAT=2 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t QUERY_GROUP=6 D=256 KV_FORMAT=3 CHUNK_KEYS=256
// @compile-with T=bfloat16_t QUERY_GROUP=8 D=256 KV_FORMAT=2 CHUNK_KEYS=512
// @compile-with T=bfloat16_t QUERY_GROUP=16 D=256 KV_FORMAT=1 CHUNK_KEYS=256
// @compile-with T=float16_t QUERY_GROUP=6 D=128 KV_FORMAT=2 CHUNK_KEYS=256
// @compile-with T=float16_t QUERY_GROUP=4 D=64 KV_FORMAT=3 CHUNK_KEYS=256
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

  constexpr int TILE_K = 32;
  constexpr int HALF_D = D / 2;
  constexpr int ACC_ELEMS = HALF_D / 2;
  constexpr int OUTPUT_QUADS = HALF_D / 8;
  constexpr int NUM_SG = 2;
  constexpr uint KEY_WORDS = astro_kv_packed_key_bytes<KV_FORMAT, D>() / 4u;
  constexpr uint VAL_WORDS = astro_kv_packed_value_bytes<KV_FORMAT, D>() / 4u;
  constexpr float probability_scale = 16384.0f;
  constexpr float log2_of_e = 1.4426950408889634f;

  const ushort lane = thread_index_in_simdgroup;
  const ushort simdgroup = simdgroup_index_in_threadgroup;
  const bool upper_half = (simdgroup & 1) != 0;
  const int kv_head = int(threadgroup_position_in_grid.x);
  const int local_chunk = int(threadgroup_position_in_grid.y);
  const int tree_row = int(threadgroup_position_in_grid.z);
  const int chunk_count = int(threadgroups_per_grid.y);
  const int chunk = start_chunk_input[0] + local_chunk;
  const int vector_count = packed_queries_shape[1];
  const int capacity = key_slab_shape[2];
  const int max_chain = chains_shape[1];
  const int context = context_length_input[0];
  const float log2_attention_scale = scale[0] * log2_of_e;

  const short quad = lane >> 2;
  const short fragment_row = (quad & 4) | ((lane >> 1) & 3);
  const short fragment_column = ((quad & 2) | (lane & 1)) * 4;
  const int first_head = (fragment_row < QUERY_GROUP) ? int(fragment_row) : -1;
  const int second_head = ((fragment_row + 8) < QUERY_GROUP) ? int(fragment_row + 8) : -1;
  const int row_chain_len = chain_lengths[tree_row];
  const int row_seen = context + row_chain_len;
  const int first_key = chunk * CHUNK_KEYS;
  const int chunk_end = min(first_key + CHUNK_KEYS, row_seen);
  const size_t partial_base = ((size_t)kv_head * chunk_count + local_chunk) * vector_count;
  const int row_vector_base = tree_row * QUERY_GROUP;

  if (first_key >= row_seen) {
    if (!upper_half && (lane & 9) == 0) {
      if (first_head >= 0) {
        partial_m[partial_base + row_vector_base + first_head] = -INFINITY;
        partial_l[partial_base + row_vector_base + first_head] = 0.0f;
      }
      if constexpr (QUERY_GROUP > 8) {
        if (second_head >= 0) {
          partial_m[partial_base + row_vector_base + second_head] = -INFINITY;
          partial_l[partial_base + row_vector_base + second_head] = 0.0f;
        }
      }
    }
    return;
  }

  alignas(16) threadgroup T staged_tile[TILE_K * D];
  // Bounding query_rows height to QUERY_GROUP lets tensor_inline hardware-zero
  // rows QUERY_GROUP..15 without allocating an extra 8 KiB query buffer,
  // keeping threadgroup SRAM at 16 KiB (`TILE_K = 32`, 2 TGs/core on M5).
  tensor<device T, dextents<int32_t, 2>, tensor_inline> query_rows(
      (device T*)packed_queries
          + ((int64_t)kv_head * vector_count + row_vector_base) * D,
      dextents<int32_t, 2>(D, QUERY_GROUP));
  tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline> tile_tensor(
      staged_tile, dextents<int32_t, 2>(D, TILE_K));
  constexpr auto score_descriptor = matmul2d_descriptor(
      16, TILE_K, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto output_descriptor = matmul2d_descriptor(
      16, HALF_D, TILE_K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_descriptor, execution_simdgroup> score_operation;
  matmul2d<output_descriptor, execution_simdgroup> output_operation;

  auto value_half = tile_tensor.slice(upper_half ? HALF_D : 0, 0);
  auto scores = score_operation.template get_destination_cooperative_tensor<
      decltype(query_rows), decltype(tile_tensor), float>();
  auto probabilities = score_operation.template get_destination_cooperative_tensor<
      decltype(query_rows), decltype(tile_tensor), half>();
  using ProbabilityTensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  auto output_acc = output_operation.template get_destination_cooperative_tensor<
      ProbabilityTensor, decltype(value_half), float>();
  for (int element = 0; element < ACC_ELEMS; ++element) {
    output_acc[element] = 0.0f;
  }

  float first_maximum = -INFINITY;
  float second_maximum = -INFINITY;
  float first_sum = 0.0f;
  float second_sum = 0.0f;

  const device uint* key_words =
      reinterpret_cast<const device uint*>(key_slab) + (size_t)kv_head * capacity * KEY_WORDS;
  const device uint* val_words =
      reinterpret_cast<const device uint*>(value_slab) + (size_t)kv_head * capacity * VAL_WORDS;

  for (int tile_start = first_key; tile_start < chunk_end; tile_start += TILE_K) {
    if (tile_start > first_key) {
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (int k = int(simdgroup); k < TILE_K; k += NUM_SG) {
      const int logical_key = tile_start + k;
      int phys_key = -1;
      if (logical_key < context) {
        phys_key = logical_key;
      } else if (logical_key < row_seen) {
        phys_key = context + chains[tree_row * max_chain + (logical_key - context)];
      }
      if (phys_key >= 0) {
        astro_kv_dequant_row_to_tg<T, KV_FORMAT, D, false>(
            key_words + (size_t)phys_key * KEY_WORDS, lane, staged_tile + k * D);
      } else {
        astro_kv_zero_row_tg<T, D>(staged_tile + k * D, lane);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    score_operation.run(query_rows, tile_tensor, scores);

    if constexpr (QUERY_GROUP <= 8) {
      float first_tile_scores[TILE_K / 4];
      float first_tile_maximum = -INFINITY;
      for (int key_block = 0; key_block < TILE_K / 16; ++key_block) {
        const int base_key = tile_start + key_block * 16 + fragment_column;
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const int key = base_key + key_offset;
          const float scaled =
              (first_head >= 0 && key < row_seen) ? scores[key_block * 8 + key_offset] * log2_attention_scale : -INFINITY;
          first_tile_scores[key_block * 4 + key_offset] = scaled;
          first_tile_maximum = max(first_tile_maximum, scaled);
        }
      }
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
      const float first_next = max(first_maximum, first_tile_maximum);
      const float first_rescale =
          (first_tile_maximum == -INFINITY) ? 1.0f : fast::exp2(first_maximum - first_next);
      float first_tile_sum = 0.0f;
      for (int key_block = 0; key_block < TILE_K / 16; ++key_block) {
        float w[4];
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const float sc = first_tile_scores[key_block * 4 + key_offset];
          const float weight = (sc == -INFINITY) ? 0.0f : fast::exp2(sc - first_next);
          w[key_offset] = weight;
          probabilities[key_block * 8 + key_offset] = half(weight * probability_scale);
          probabilities[key_block * 8 + 4 + key_offset] = half(0.0h);
        }
        first_tile_sum += (w[0] + w[1]) + (w[2] + w[3]);
      }
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
      if (first_tile_maximum != -INFINITY) {
        first_sum = first_sum * first_rescale + first_tile_sum;
        first_maximum = first_next;
      }
      if (tile_start > first_key) {
        for (int element = 0; element < ACC_ELEMS; element += 8) {
          output_acc[element] *= first_rescale;
          output_acc[element + 1] *= first_rescale;
          output_acc[element + 2] *= first_rescale;
          output_acc[element + 3] *= first_rescale;
        }
      }
    } else {
      float first_tile_maximum = -INFINITY;
      float second_tile_maximum = -INFINITY;
      for (int element = 0; element < TILE_K / 2; ++element) {
        const int key = tile_start + (element >> 3) * 16 + fragment_column + (element & 3);
        const bool is_second = (element & 4) != 0;
        const bool is_seen = is_second ? (second_head >= 0 && key < row_seen)
                                       : (first_head >= 0 && key < row_seen);
        const float scaled = is_seen ? scores[element] * log2_attention_scale : -INFINITY;
        scores[element] = scaled;
        if (is_second) {
          second_tile_maximum = max(second_tile_maximum, scaled);
        } else {
          first_tile_maximum = max(first_tile_maximum, scaled);
        }
      }
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
      second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 1));
      second_tile_maximum = max(second_tile_maximum, simd_shuffle_xor(second_tile_maximum, 8));
      const float first_next = max(first_maximum, first_tile_maximum);
      const float second_next = max(second_maximum, second_tile_maximum);
      const float first_rescale =
          (first_tile_maximum == -INFINITY) ? 1.0f : fast::exp2(first_maximum - first_next);
      const float second_rescale =
          (second_tile_maximum == -INFINITY) ? 1.0f : fast::exp2(second_maximum - second_next);
      for (int element = 0; element < TILE_K / 2; ++element) {
        const float sc = scores[element];
        const float weight = (sc == -INFINITY) ? 0.0f
            : fast::exp2(sc - ((element & 4) ? second_next : first_next));
        scores[element] = weight;
        probabilities[element] = half(weight * probability_scale);
      }
      float first_tile_sum = 0.0f;
      float second_tile_sum = 0.0f;
      for (int block = 0; block < TILE_K / 16; ++block) {
        first_tile_sum += (scores[block * 8] + scores[block * 8 + 1])
            + (scores[block * 8 + 2] + scores[block * 8 + 3]);
        second_tile_sum += (scores[block * 8 + 4] + scores[block * 8 + 5])
            + (scores[block * 8 + 6] + scores[block * 8 + 7]);
      }
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
      second_tile_sum += simd_shuffle_xor(second_tile_sum, 1);
      second_tile_sum += simd_shuffle_xor(second_tile_sum, 8);
      if (first_tile_maximum != -INFINITY) {
        first_sum = first_sum * first_rescale + first_tile_sum;
        first_maximum = first_next;
      }
      if (second_tile_maximum != -INFINITY) {
        second_sum = second_sum * second_rescale + second_tile_sum;
        second_maximum = second_next;
      }
      if (tile_start > first_key) {
        for (int element = 0; element < ACC_ELEMS; ++element) {
          output_acc[element] *= (element & 4) ? second_rescale : first_rescale;
        }
      }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int k = int(simdgroup); k < TILE_K; k += NUM_SG) {
      const int logical_key = tile_start + k;
      int phys_key = -1;
      if (logical_key < context) {
        phys_key = logical_key;
      } else if (logical_key < row_seen) {
        phys_key = context + chains[tree_row * max_chain + (logical_key - context)];
      }
      if (phys_key >= 0) {
        astro_kv_dequant_row_to_tg<T, KV_FORMAT, D, true>(
            val_words + (size_t)phys_key * VAL_WORDS, lane, staged_tile + k * D);
      } else {
        astro_kv_zero_row_tg<T, D>(staged_tile + k * D, lane);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    auto probability_input = output_operation.template get_left_input_cooperative_tensor<
        half, T, float>(probabilities);
    output_operation.run(probability_input, value_half, output_acc);
  }

  for (int output_quad = 0; output_quad < OUTPUT_QUADS; ++output_quad) {
    if constexpr (QUERY_GROUP <= 8) {
      if ((output_quad & 1) != 0) {
        continue;
      }
    }
    const int head_in_group = fragment_row + (output_quad & 1) * 8;
    if (head_in_group >= QUERY_GROUP) {
      continue;
    }
    device float* destination = partial_out + (partial_base + row_vector_base + head_in_group) * D
        + (upper_half ? HALF_D : 0) + (output_quad >> 1) * 16 + fragment_column;
    *(device float4*)destination = float4(
        output_acc[4 * output_quad],
        output_acc[4 * output_quad + 1],
        output_acc[4 * output_quad + 2],
        output_acc[4 * output_quad + 3]) * (1.0f / probability_scale);
  }
  if (!upper_half && (lane & 9) == 0) {
    if (first_head >= 0) {
      partial_m[partial_base + row_vector_base + first_head] = first_maximum;
      partial_l[partial_base + row_vector_base + first_head] = first_sum;
    }
    if constexpr (QUERY_GROUP > 8) {
      if (second_head >= 0) {
        partial_m[partial_base + row_vector_base + second_head] = second_maximum;
        partial_l[partial_base + row_vector_base + second_head] = second_sum;
      }
    }
  }
