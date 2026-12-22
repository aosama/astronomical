// Orthonormal involutory Fast Walsh-Hadamard Transform (FWHT-D) applied along
// the head dimension of `[1, H, T, D]` query/output tensors for Walsh-Hadamard
// quantized `astro_decoder_state_cache` (`K8V5` and `KV4`, issue #3176).
//
// Because `H_D / sqrt(D)` is orthonormal and involutory (`FWHT(FWHT(x)) == x`),
// rotating `Q`, `K`, and `V` preserves `Q K^T` exactly prior to quantization
// while dispersing post-RoPE and channel outliers uniformly across all `D`
// coordinates.
//
// @header astro_primitive_quantized_kv_codec.h
// @input input T
// @output output T
// @template T typename
// @template D int
// @compile-with T=bfloat16_t D=256
// @compile-with T=bfloat16_t D=128
// @compile-with T=float16_t D=256
// @compile-with T=float16_t D=128
// @compile-with T=float D=256
// @compile-with T=float D=64
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

    const uint vector_index = threadgroup_position_in_grid.y;
    const short tid = short(thread_position_in_threadgroup.x);
    const size_t base = (size_t)vector_index * uint(D);

    threadgroup float block_values[D];
    const uint elem_base = uint(tid) * 16u;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        block_values[elem_base + i] = float(input[base + elem_base + i]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    astro_kv_hadamard_transform_tg<D>(block_values, tid);

#pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        output[base + elem_base + i] = T(block_values[elem_base + i]);
    }
