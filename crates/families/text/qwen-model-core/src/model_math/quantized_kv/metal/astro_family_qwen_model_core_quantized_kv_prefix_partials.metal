// Shared-prefix M5 matrix-unit (`matmul2d`) quantized
// `astro_decoder_state_cache` attention partials (`INT8`, `K8V5`, `KV4`,
// issue #3176).
//
// Scores every full `CHUNK_KEYS`-wide chunk strictly inside the shared prefix
// `[0, prefix_chunks * CHUNK_KEYS)` in `TILE_K = 32` tiles. All `ROW_TILES`
// (2 simdgroups each, `ROW_TILES * 64` threads) share one 16 KiB `staged_tile`
// in threadgroup memory and cooperatively dequantize packed `uint8_t` K/V rows
// directly from device memory via coalesced simdgroup loads, reading the
// quantized astro_decoder_state_cache from DRAM only once across all query rows and GQA heads.
//
// Performance note (mlx-performance-profiler at 61,440 keys x 16 layers, D=256):
//   - TILE_K = 16 (8 KiB SRAM, 4 TGs/core): 1-row matches BF16 (16.8-17.4 ms),
//     but 16-row tree slows to 78-79 ms from doubled barriers and softmax passes.
//   - TILE_K = 32 (16 KiB SRAM, 2 TGs/core): 1-row 18.0-18.9 ms (+6-11% vs BF16),
//     16-row tree 60.1-62.0 ms (best combined 1-row + 16-row operating point).
//   - TILE_K = 64 (32 KiB SRAM, 1 TG/core): occupancy drops to 1 TG/core,
//     slowing 1-row to 33-34 ms and 16-row to 62-64 ms.
//
// Uses the exact same `TILE_K = 32` cooperative dequantization, `matmul2d`,
// and base-2 tile online softmax (`fast::exp2`, `probability_scale = 16384`)
// as `astro_family_qwen_model_core_quantized_kv_tree_attention_partials`, guaranteeing
// 100% bit-identical outputs across `T = 1, 2, 4, 8, 16`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_primitive_quantized_kv_codec.h
// @input packed_queries T
// @input key_slab uint8_t
// @input value_slab uint8_t
// @input scale float always-small
// @input chunk_count_input int32_t always-small
// @output partial_out float
// @output partial_m float
// @output partial_l float
// @template T typename
// @template D int
// @template KV_FORMAT int
// @template ROW_TILES int
// @template CHUNK_KEYS int
// @compile-with T=bfloat16_t D=256 KV_FORMAT=1 ROW_TILES=1 CHUNK_KEYS=256
// @compile-with T=bfloat16_t D=256 KV_FORMAT=1 ROW_TILES=6 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 ROW_TILES=1 CHUNK_KEYS=256
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 ROW_TILES=6 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t D=256 KV_FORMAT=3 ROW_TILES=1 CHUNK_KEYS=256
// @compile-with T=bfloat16_t D=256 KV_FORMAT=3 ROW_TILES=6 CHUNK_KEYS=1024
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 ROW_TILES=8 CHUNK_KEYS=512
// @compile-with T=float16_t D=128 KV_FORMAT=2 ROW_TILES=1 CHUNK_KEYS=256
// @compile-with T=float16_t D=64 KV_FORMAT=3 ROW_TILES=1 CHUNK_KEYS=256
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

  constexpr int TILE_K = 32;
  constexpr int HALF_D = D / 2;
  constexpr int ACC_ELEMS = HALF_D / 2;
  constexpr int OUTPUT_QUADS = HALF_D / 8;
  constexpr int NUM_SG = ROW_TILES * 2;
  constexpr uint KEY_WORDS = astro_kv_packed_key_bytes<KV_FORMAT, D>() / 4u;
  constexpr uint VAL_WORDS = astro_kv_packed_value_bytes<KV_FORMAT, D>() / 4u;
  constexpr float probability_scale = 16384.0f;
  constexpr float log2_of_e = 1.4426950408889634f;

  const ushort lane = thread_index_in_simdgroup;
  const ushort simdgroup = simdgroup_index_in_threadgroup;
  const int row_tile = int(threadgroup_position_in_grid.z) * ROW_TILES + (int(simdgroup) >> 1);
  const bool upper_half = (simdgroup & 1) != 0;
  const int kv_head = int(threadgroup_position_in_grid.x);
  const int chunk = int(threadgroup_position_in_grid.y);
  const int vector_count = packed_queries_shape[1];
  const int capacity = key_slab_shape[2];
  const int chunk_count = chunk_count_input[0];
  const float log2_attention_scale = scale[0] * log2_of_e;

  const short quad = lane >> 2;
  const short fragment_row = (quad & 4) | ((lane >> 1) & 3);
  const short fragment_column = ((quad & 2) | (lane & 1)) * 4;
  const int tile_vector_base = row_tile * 16;
  const bool active_row_tile = tile_vector_base < vector_count;
  const int first_vector = tile_vector_base + fragment_row;
  const int second_vector = first_vector + 8;
  const bool need_second = (tile_vector_base + 8) < vector_count;

  const int first_key = chunk * CHUNK_KEYS;
  const int chunk_end = first_key + CHUNK_KEYS;
  const device uint* key_words =
      reinterpret_cast<const device uint*>(key_slab) + (size_t)kv_head * capacity * KEY_WORDS;
  const device uint* val_words =
      reinterpret_cast<const device uint*>(value_slab) + (size_t)kv_head * capacity * VAL_WORDS;

  alignas(16) threadgroup T staged_tile[TILE_K * D];

  tensor<device T, dextents<int32_t, 2>, tensor_inline> query_tensor(
      (device T*)packed_queries + (int64_t)kv_head * vector_count * D,
      dextents<int32_t, 2>(D, vector_count));
  tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline> tile_tensor(
      staged_tile, dextents<int32_t, 2>(D, TILE_K));

  constexpr auto score_descriptor = matmul2d_descriptor(
      16, TILE_K, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto output_descriptor = matmul2d_descriptor(
      16, HALF_D, TILE_K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_descriptor, execution_simdgroup> score_operation;
  matmul2d<output_descriptor, execution_simdgroup> output_operation;

  // Clamp the slice origin for trailing inactive row_tiles (when total_row_tiles
  // is not divisible by ROW_TILES) so tensor::slice never forms a negative extent.
  // Inactive simdgroups still participate in cooperative K/V loads and barriers.
  const int clamped_query_base = min(tile_vector_base, max(0, vector_count - 1));
  auto query_rows = query_tensor.slice(0, clamped_query_base);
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

  for (int tile_start = first_key; tile_start < chunk_end; tile_start += TILE_K) {
    if (tile_start > first_key) {
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (int k = int(simdgroup); k < TILE_K; k += NUM_SG) {
      astro_kv_dequant_row_to_tg<T, KV_FORMAT, D, false>(
          key_words + (size_t)(tile_start + k) * KEY_WORDS,
          lane,
          staged_tile + k * D);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (active_row_tile) {
      score_operation.run(query_rows, tile_tensor, scores);

      if (!need_second) {
      float first_tile_scores[TILE_K / 4];
      float first_tile_maximum = -INFINITY;
      for (int key_block = 0; key_block < TILE_K / 16; ++key_block) {
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const float scaled = scores[key_block * 8 + key_offset] * log2_attention_scale;
          first_tile_scores[key_block * 4 + key_offset] = scaled;
          first_tile_maximum = max(first_tile_maximum, scaled);
        }
      }
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 1));
      first_tile_maximum = max(first_tile_maximum, simd_shuffle_xor(first_tile_maximum, 8));
      const float first_next = max(first_maximum, first_tile_maximum);
      const float first_rescale =
          (tile_start == first_key) ? 0.0f : fast::exp2(first_maximum - first_next);
      float first_tile_sum = 0.0f;
      for (int key_block = 0; key_block < TILE_K / 16; ++key_block) {
        float w[4];
        for (int key_offset = 0; key_offset < 4; ++key_offset) {
          const float weight = fast::exp2(first_tile_scores[key_block * 4 + key_offset] - first_next);
          w[key_offset] = weight;
          probabilities[key_block * 8 + key_offset] = half(weight * probability_scale);
          probabilities[key_block * 8 + 4 + key_offset] = half(0.0h);
        }
        first_tile_sum += (w[0] + w[1]) + (w[2] + w[3]);
      }
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 1);
      first_tile_sum += simd_shuffle_xor(first_tile_sum, 8);
      first_sum = first_sum * first_rescale + first_tile_sum;
      first_maximum = first_next;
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
        const float scaled = scores[element] * log2_attention_scale;
        scores[element] = scaled;
        if (element & 4) {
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
          (tile_start == first_key) ? 0.0f : fast::exp2(first_maximum - first_next);
      const float second_rescale =
          (tile_start == first_key) ? 0.0f : fast::exp2(second_maximum - second_next);
      for (int element = 0; element < TILE_K / 2; ++element) {
        const float weight =
            fast::exp2(scores[element] - ((element & 4) ? second_next : first_next));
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
      first_sum = first_sum * first_rescale + first_tile_sum;
      first_maximum = first_next;
      second_sum = second_sum * second_rescale + second_tile_sum;
      second_maximum = second_next;
        if (tile_start > first_key) {
          for (int element = 0; element < ACC_ELEMS; ++element) {
            output_acc[element] *= (element & 4) ? second_rescale : first_rescale;
          }
        }
      }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int k = int(simdgroup); k < TILE_K; k += NUM_SG) {
      astro_kv_dequant_row_to_tg<T, KV_FORMAT, D, true>(
          val_words + (size_t)(tile_start + k) * VAL_WORDS,
          lane,
          staged_tile + k * D);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (active_row_tile) {
      auto probability_input = output_operation.template get_left_input_cooperative_tensor<
          half, T, float>(probabilities);
      output_operation.run(probability_input, value_half, output_acc);
    }
  }

  if (!active_row_tile) {
    return;
  }

  const size_t partial_base = ((size_t)kv_head * chunk_count + chunk) * vector_count;
  for (int output_quad = 0; output_quad < OUTPUT_QUADS; ++output_quad) {
    if (!need_second && (output_quad & 1) != 0) {
      continue;
    }
    const int vector = tile_vector_base + fragment_row + (output_quad & 1) * 8;
    if (vector >= vector_count) {
      continue;
    }
    device float* destination = partial_out + (partial_base + vector) * D
        + (upper_half ? HALF_D : 0) + (output_quad >> 1) * 16 + fragment_column;
    *(device float4*)destination = float4(
        output_acc[4 * output_quad],
        output_acc[4 * output_quad + 1],
        output_acc[4 * output_quad + 2],
        output_acc[4 * output_quad + 3]) * (1.0f / probability_scale);
  }
  if (!upper_half && (lane & 9) == 0) {
    if (first_vector < vector_count) {
      partial_m[partial_base + first_vector] = first_maximum;
      partial_l[partial_base + first_vector] = first_sum;
    }
    if (need_second && second_vector < vector_count) {
      partial_m[partial_base + second_vector] = second_maximum;
      partial_l[partial_base + second_vector] = second_sum;
    }
  }
