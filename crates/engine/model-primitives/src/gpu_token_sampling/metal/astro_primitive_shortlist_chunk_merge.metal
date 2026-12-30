// Single-pass merge of pre-reduced static output-head top-K chunks ([M, C, K]
// float32 values + uint32 local or global token IDs) with optional per-session
// dynamic shortlist logits ([1, M, D_dyn] + [D_dyn] uint32 global token IDs)
// into final sorted top-K global candidates ([M, K] each) with zero -inf
// padding, zero concatenate_axis, and zero follow-up take_axis (issue #3645).
//
// @body astro_primitive_vocabulary_top_k_body.metal
// @input chunk_values float
// @input chunk_ids uint32_t
// @input static_token_ids uint32_t may-be-small
// @input dynamic_logits T may-be-small
// @input dynamic_token_ids uint32_t may-be-small
// @output token_ids uint32_t
// @output values float
// @template T typename
// @template K int
// @template C int
// @template MAP_STATIC_IDS int
// @template HAS_DYNAMIC int
// @compile-with T=float K=16 C=8 MAP_STATIC_IDS=1 HAS_DYNAMIC=0
// @compile-with T=bfloat16_t K=16 C=8 MAP_STATIC_IDS=1 HAS_DYNAMIC=1
// @compile-with T=float16_t K=16 C=8 MAP_STATIC_IDS=1 HAS_DYNAMIC=1
// @compile-with T=float K=16 C=8 MAP_STATIC_IDS=1 HAS_DYNAMIC=1
// @compile-with T=float K=16 C=32 MAP_STATIC_IDS=1 HAS_DYNAMIC=0
// @compile-with T=bfloat16_t K=16 C=32 MAP_STATIC_IDS=1 HAS_DYNAMIC=1
// @compile-with T=float K=16 C=1 MAP_STATIC_IDS=0 HAS_DYNAMIC=0
// @compile-with T=bfloat16_t K=16 C=1 MAP_STATIC_IDS=1 HAS_DYNAMIC=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    const uint row = threadgroup_position_in_grid.y;
    const uint static_count = uint(C) * uint(K);
    const uint dynamic_count = (HAS_DYNAMIC != 0) ? uint(dynamic_logits_shape[2]) : 0u;
    const uint CANDIDATES = static_count + dynamic_count;
    const auto row_static_values = chunk_values + (size_t)row * static_count;
    const auto row_static_ids = chunk_ids + (size_t)row * static_count;
    const auto row_dynamic_logits = dynamic_logits + (size_t)row * dynamic_count;
    #define COMPUTE_LOGSUMEXP 0
    #define CANDIDATE_VALUE(index) \
        ((index) < static_count \
            ? row_static_values[index] \
            : float(row_dynamic_logits[(index) - static_count]))
    #define CANDIDATE_ID(index) \
        ((index) < static_count \
            ? ((MAP_STATIC_IDS != 0) \
                ? (row_static_ids[index] != 0xFFFFFFFFu \
                    ? static_token_ids[row_static_ids[index]] \
                    : 0xFFFFFFFFu) \
                : row_static_ids[index]) \
            : dynamic_token_ids[(index) - static_count])
    #define REDUCE_CHUNK_LOGSUMEXP(out_max, out_log_sum) \
        { (out_max) = 0.0f; (out_log_sum) = 0.0f; }
    #define WRITE_BEST(round, value, id, row_max, row_log_sum) { \
        const size_t output_offset = (size_t)row * K + (round); \
        token_ids[output_offset] = (id); \
        values[output_offset] = (value); \
    }
