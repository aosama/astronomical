// Zero-shuffle rank-a delta fold over the kept rows of a verified draft tree (#3573).
//
// Used only when a non-tree caller (turn completion, astro_ssd_prompt_cache
// persistence, or plain 1-token fallback) materializes a pending lazy draft-tree
// commit without running a subsequent draft-tree pass. Folds precomputed scalar
// prediction residuals `deltas` directly with zero `values`/`update_rates` loads
// and zero `simd_shuffle_xor` reductions.
//
// @prologue astro_family_qwen_model_core_gated_delta_thread_layout_body.metal
// @input keys InT
// @input decays bfloat16_t|float16_t|float may-be-small
// @input deltas float
// @input recurrent_state float
// @input kept_rows int32_t may-be-small
// @output next_recurrent_state float
// @template InT typename
// @template StT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=float16_t StT=float Dk=128 Dv=16 Hk=1 Hv=2
// @contract crates/families/text/qwen-model-core/src/model_math/gated_delta/gated_delta_tree_tests.rs
// @probe none, declared only when draft tree verification is enabled; proven bit-identical to replay

    const int kept_row_count = kept_rows_shape[0];
    const size_t state_offset = ((size_t)value_head_index * Dv + value_row) * Dk;
    const device float4* input_state = (const device float4*)(recurrent_state + state_offset);

    float4 s0 = input_state[key_segment_index + 0];
    float4 s1 = input_state[key_segment_index + 8];
    float4 s2 = input_state[key_segment_index + 16];
    float4 s3 = input_state[key_segment_index + 24];

    for (int kept_index = 0; kept_index < kept_row_count; ++kept_index) {
        const int row = kept_rows[kept_index];
        const auto key_row = keys + ((size_t)row * Hk + key_head_index) * Dk;
        const float4 k0 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 0)));
        const float4 k1 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 8)));
        const float4 k2 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 16)));
        const float4 k3 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 24)));
        const float current_decay = float(decays[(size_t)row * Hv + value_head_index]);
        const float current_delta = deltas[((size_t)row * Hv + value_head_index) * Dv + value_row];
        const float4 delta_vec = float4(current_delta);
        s0 *= current_decay;
        s1 *= current_decay;
        s2 *= current_decay;
        s3 *= current_decay;
        s0 = fma(k0, delta_vec, s0);
        s1 = fma(k1, delta_vec, s1);
        s2 = fma(k2, delta_vec, s2);
        s3 = fma(k3, delta_vec, s3);
    }

    device float4* output_state = (device float4*)(next_recurrent_state + state_offset);
    output_state[key_segment_index + 0] = s0;
    output_state[key_segment_index + 8] = s1;
    output_state[key_segment_index + 16] = s2;
    output_state[key_segment_index + 24] = s3;
