// Fused sparse-attention boolean token-mask builder for Qwen4 / Flash-Next.
//
// Each 256-thread threadgroup owns one query row: scatters its KEPT selected
// block indices into a threadgroup bitset and streams out the coalesced
// [1, 1, Q, key_count] boolean mask (kept blocks + causal unfinished tail).
// Replaces ~55 MLX primitives per sub-block (kept_block_token_indices,
// ScatterAxis, unfinished_block_tokens, LogicalOr, Select).
//
// @input kept_blocks uint32_t
// @input past_token_count int32_t scalar
// @input key_count int32_t scalar
// @output token_mask bool
// @template KEPT int
// @template COMPRESS int
// @template BITSET_WORDS int
// @compile-with KEPT=512 COMPRESS=4 BITSET_WORDS=64
// @compile-with KEPT=512 COMPRESS=4 BITSET_WORDS=256
// @compile-with KEPT=512 COMPRESS=4 BITSET_WORDS=512
// @compile-with KEPT=2 COMPRESS=4 BITSET_WORDS=64
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    threadgroup metal::atomic_uint selected_block_bits[BITSET_WORDS];
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint query_index = threadgroup_position_in_grid.y;
    const int query_end = past_token_count + int(query_index) + 1;
    const int complete_count = query_end / COMPRESS;
    const int tail_start = complete_count * COMPRESS;
    const bool is_past_budget = (complete_count > KEPT);

    if (is_past_budget) {
        for (uint word_index = thread_index; word_index < uint(BITSET_WORDS); word_index += 256u) {
            metal::atomic_store_explicit(
                &selected_block_bits[word_index],
                0u,
                metal::memory_order_relaxed
            );
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const uint kept_row_base = query_index * uint(KEPT);
        for (uint slot_index = thread_index; slot_index < uint(KEPT); slot_index += 256u) {
            const uint block_id = kept_blocks[kept_row_base + slot_index];
            if (int(block_id) < complete_count) {
                const uint word_index = block_id >> 5u;
                const uint bit_mask = 1u << (block_id & 31u);
                metal::atomic_fetch_or_explicit(
                    &selected_block_bits[word_index],
                    bit_mask,
                    metal::memory_order_relaxed
                );
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const uint mask_row_base = query_index * uint(key_count);
    for (uint key_index = thread_index; key_index < uint(key_count); key_index += 256u) {
        bool keep_key = false;
        if (int(key_index) < query_end) {
            if (!is_past_budget || int(key_index) >= tail_start) {
                keep_key = true;
            } else {
                const uint block_id = key_index / uint(COMPRESS);
                const uint bit_word = metal::atomic_load_explicit(
                    &selected_block_bits[block_id >> 5u],
                    metal::memory_order_relaxed
                );
                keep_key = ((bit_word >> (block_id & 31u)) & 1u) != 0u;
            }
        }
        token_mask[mask_row_base + key_index] = keep_key;
    }
