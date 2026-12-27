// A row's best K token ids, float32 logits, and (when NEED_LSE != 0) exact
// full-vocabulary probabilities and row logsumexp in one launch, one
// threadgroup a row: logits [1, rows, V] in; token_ids [1, rows, K], values
// [1, rows, K], full_vocab_probs [1, rows, K], and row_logsumexp [1, rows, 1]
// out, best first. What one or two rows run.
//
// @body astro_primitive_vocabulary_top_k_body.metal
// @input logits bfloat16_t|float16_t|float
// @output token_ids uint32_t
// @output values float
// @output full_vocab_probs float
// @output row_logsumexp float
// @template K int
// @template V int
// @template NEED_LSE int
// @compile-with K=20 V=248320 NEED_LSE=0
// @compile-with K=20 V=248320 NEED_LSE=1
// @compile-with K=32 V=248320 NEED_LSE=1
// @compile-with K=40 V=248320 NEED_LSE=1
// @compile-with K=64 V=248320 NEED_LSE=1
// @compile-with K=16 V=33792 NEED_LSE=0
// @compile-with K=1 V=8 NEED_LSE=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    const uint row = threadgroup_position_in_grid.y;
    constexpr uint CANDIDATES = V;
    const auto row_logits = logits + (size_t)row * V;
    #define COMPUTE_LOGSUMEXP 1
    #define CANDIDATE_VALUE(index) float(row_logits[index])
    #define CANDIDATE_ID(index) (index)
    #define WRITE_LOGSUMEXP(lse) { row_logsumexp[row] = (lse); }
    #define WRITE_BEST(round, value, id, row_max, row_log_sum) { \
        const size_t output_offset = (size_t)row * K + (round); \
        token_ids[output_offset] = (id); \
        values[output_offset] = (value); \
        full_vocab_probs[output_offset] = \
            (NEED_LSE != 0 && (row_max) > -INFINITY && (value) > -INFINITY) \
                ? exp(((value) - (row_max)) - (row_log_sum)) \
                : 0.0f; \
    }
