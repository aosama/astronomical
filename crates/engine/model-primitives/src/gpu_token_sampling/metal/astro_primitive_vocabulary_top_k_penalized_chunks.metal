// Chunk pass of top-k + online logsumexp with inline ancestor-aware repetition
// penalty (#3645): applies prior-context bitset and per-row tree-ancestor
// penalties in registers before logsumexp and top-k selection, avoiding raw
// `[1, rows, V]` logit readbacks to the host.
//
// @header astro_primitive_keyed_gumbel.h
// @body astro_primitive_vocabulary_top_k_body.metal
// @input logits bfloat16_t|float16_t|float
// @input seen_bitset uint32_t may-be-small
// @input tree_token_ids uint32_t may-be-small
// @input row_ancestor_masks uint32_t may-be-small
// @input penalty_params float always-small
// @output chunk_values float
// @output chunk_ids uint32_t
// @output chunk_logsumexp float
// @template K int
// @template V int
// @template C int
// @template NEED_LSE int
// @compile-with K=20 V=248320 C=32 NEED_LSE=1
// @compile-with K=32 V=248320 C=8 NEED_LSE=1
// @compile-with K=64 V=248320 C=8 NEED_LSE=1
// @compile-with K=1 V=248320 C=32 NEED_LSE=0
// @compile-with K=4 V=64 C=1 NEED_LSE=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    const uint row = threadgroup_position_in_grid.y;
    const uint chunk = threadgroup_position_in_grid.x;
    constexpr uint SPAN = (V + C - 1) / C;
    const uint chunk_start = chunk * SPAN;
    const uint chunk_end = min(chunk_start + SPAN, uint(V));
    const uint CANDIDATES = chunk_end > chunk_start ? chunk_end - chunk_start : 0;
    const auto chunk_logits = logits + (size_t)row * V + chunk_start;
    const size_t list_base = ((size_t)row * C + chunk) * K;

    threadgroup uint row_ancestors[32];
    threadgroup uint row_ancestor_count;
    if (thread_position_in_threadgroup.x == 0u) {
        const uint mask = row_ancestor_masks[row];
        const uint tree_len = uint(tree_token_ids_shape[0]);
        uint count = 0u;
        for (uint a = 0u; a < tree_len && a < 32u; ++a) {
            if ((mask & (1u << a)) != 0u) {
                const uint tok = tree_token_ids[a];
                // Only keep ancestors falling in this chunk's [chunk_start,
                // chunk_end) slice: >97% of chunks get count == 0 and skip the
                // per-token ancestor scan completely.
                if (tok >= chunk_start && tok < chunk_end) {
                    row_ancestors[count++] = tok;
                }
            }
        }
        row_ancestor_count = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ancestor_count = row_ancestor_count;
    const uint bitset_word_count = uint(seen_bitset_shape[0]);
    const float rep_penalty = penalty_params[0];
    const float inv_rep_penalty = penalty_params[1];

    #define COMPUTE_LOGSUMEXP 1
    #define CANDIDATE_VALUE(index) apply_ancestor_repetition_penalty( \
        float(chunk_logits[index]), chunk_start + (index), seen_bitset, bitset_word_count, \
        row_ancestors, ancestor_count, rep_penalty, inv_rep_penalty)
    #define CANDIDATE_ID(index) (chunk_start + (index))
    #define WRITE_LOGSUMEXP(lse) { chunk_logsumexp[(size_t)row * C + chunk] = (lse); }
    #define WRITE_BEST(round, value, id, row_max, row_log_sum) \
        { chunk_values[list_base + (round)] = (value); chunk_ids[list_base + (round)] = (id); }
