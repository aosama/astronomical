// Prologue-fused lazy rank-a WY delta commit + DFS draft-tree verification (#3573).
//
// Eliminates the second-pass 60 MiB DRAM state read and 30 kernel launches of
// `gated_delta_replay` across consecutive speculative rounds: each 32-thread
// (4-value-row) threadgroup loads S^{(t-1)} once into scalar float4 registers,
// folds Round (t-1)'s kept rank-a delta updates with zero warp reductions,
// writes committed S^{(t)} once, and immediately walks Round t's DFS tree.
//
// @input queries InT
// @input keys InT
// @input values InT
// @input decays bfloat16_t|float16_t|float may-be-small
// @input update_rates bfloat16_t|float16_t|float may-be-small
// @input recurrent_state float
// @input dfs_rows int32_t may-be-small
// @input load_slots int32_t may-be-small
// @input save_slots int32_t may-be-small
// @input prev_keys InT
// @input prev_decays bfloat16_t|float16_t|float may-be-small
// @input prev_deltas float
// @input pending_kept_rows int32_t may-be-small
// @output outputs InT
// @output round_deltas float
// @output committed_base_state float
// @template InT typename
// @template StT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @template MULTI_ROOT int
// @template SAVED_SLOTS int
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=32 MULTI_ROOT=0 SAVED_SLOTS=0
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=32 MULTI_ROOT=0 SAVED_SLOTS=2
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 MULTI_ROOT=0 SAVED_SLOTS=0
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 MULTI_ROOT=0 SAVED_SLOTS=4
// @compile-with InT=float16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 MULTI_ROOT=0 SAVED_SLOTS=4
// @compile-with InT=float16_t StT=float Dk=128 Dv=16 Hk=1 Hv=2 MULTI_ROOT=1 SAVED_SLOTS=0
// @contract crates/families/text/qwen-model-core/src/model_math/gated_delta/gated_delta_tree_tests.rs
// @probe none, declared only when draft tree verification is enabled; proven bit-identical to two-pass replay

    constexpr int value_row_block_size = 4;
    const int thread_index = int(thread_position_in_threadgroup.x);
    const int value_head_index = int(threadgroup_position_in_grid.y);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int value_row = int(threadgroup_position_in_grid.x) * value_row_block_size + thread_index / 8;
    const int key_segment_index = thread_index % 8;
    const int tree_row_count = dfs_rows_shape[0];
    const int pending_kept_count = pending_kept_rows_shape[0];
    const size_t state_offset = ((size_t)value_head_index * Dv + value_row) * Dk;
    const device float4* input_state = (const device float4*)(recurrent_state + state_offset);

    float4 s0 = input_state[key_segment_index + 0];
    float4 s1 = input_state[key_segment_index + 8];
    float4 s2 = input_state[key_segment_index + 16];
    float4 s3 = input_state[key_segment_index + 24];

    for (int kept_step = 0; kept_step < pending_kept_count; ++kept_step) {
        const int prev_row = pending_kept_rows[kept_step];
        const auto prev_key_row = prev_keys + ((size_t)prev_row * Hk + key_head_index) * Dk;
        const float4 pk0 = float4(*(const device vec<InT, 4>*)(prev_key_row + 4 * (key_segment_index + 0)));
        const float4 pk1 = float4(*(const device vec<InT, 4>*)(prev_key_row + 4 * (key_segment_index + 8)));
        const float4 pk2 = float4(*(const device vec<InT, 4>*)(prev_key_row + 4 * (key_segment_index + 16)));
        const float4 pk3 = float4(*(const device vec<InT, 4>*)(prev_key_row + 4 * (key_segment_index + 24)));
        const float prev_decay = float(prev_decays[(size_t)prev_row * Hv + value_head_index]);
        const float prev_delta = prev_deltas[((size_t)prev_row * Hv + value_head_index) * Dv + value_row];
        const float4 delta_vec = float4(prev_delta);
        s0 *= prev_decay;
        s1 *= prev_decay;
        s2 *= prev_decay;
        s3 *= prev_decay;
        s0 = fma(pk0, delta_vec, s0);
        s1 = fma(pk1, delta_vec, s1);
        s2 = fma(pk2, delta_vec, s2);
        s3 = fma(pk3, delta_vec, s3);
    }

    device float4* committed_out = (device float4*)(committed_base_state + state_offset);
    committed_out[key_segment_index + 0] = s0;
    committed_out[key_segment_index + 8] = s1;
    committed_out[key_segment_index + 16] = s2;
    committed_out[key_segment_index + 24] = s3;

    threadgroup float4 saved_states[(SAVED_SLOTS > 0 ? SAVED_SLOTS : 1) * 32 * 4];

    for (int step_index = 0; step_index < tree_row_count; ++step_index) {
        const int row = dfs_rows[step_index];
        if constexpr (MULTI_ROOT != 0 || SAVED_SLOTS > 0) {
            const int load_slot = load_slots[step_index];
            if constexpr (MULTI_ROOT != 0) {
                if (load_slot == -2) {
                    s0 = committed_out[key_segment_index + 0];
                    s1 = committed_out[key_segment_index + 8];
                    s2 = committed_out[key_segment_index + 16];
                    s3 = committed_out[key_segment_index + 24];
                }
            }
            if constexpr (SAVED_SLOTS > 0) {
                if (load_slot >= 0) {
                    const int slot_base = (load_slot * 32 + thread_index) * 4;
                    s0 = saved_states[slot_base + 0];
                    s1 = saved_states[slot_base + 1];
                    s2 = saved_states[slot_base + 2];
                    s3 = saved_states[slot_base + 3];
                }
            }
        }
        const auto key_row = keys + ((size_t)row * Hk + key_head_index) * Dk;
        const float4 k0 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 0)));
        const float4 k1 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 8)));
        const float4 k2 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 16)));
        const float4 k3 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 24)));

        const float current_decay = float(decays[(size_t)row * Hv + value_head_index]);
        const float current_update_rate = float(update_rates[(size_t)row * Hv + value_head_index]);
        const size_t value_offset = ((size_t)row * Hv + value_head_index) * Dv + value_row;
        const float current_value = float(values[value_offset]);

        s0 *= current_decay;
        s1 *= current_decay;
        s2 *= current_decay;
        s3 *= current_decay;
        float2 state_key_dot_partials = 0.0f;
        state_key_dot_partials = fma(s0.xy, k0.xy, state_key_dot_partials);
        state_key_dot_partials = fma(s0.zw, k0.zw, state_key_dot_partials);
        state_key_dot_partials = fma(s1.xy, k1.xy, state_key_dot_partials);
        state_key_dot_partials = fma(s1.zw, k1.zw, state_key_dot_partials);
        state_key_dot_partials = fma(s2.xy, k2.xy, state_key_dot_partials);
        state_key_dot_partials = fma(s2.zw, k2.zw, state_key_dot_partials);
        state_key_dot_partials = fma(s3.xy, k3.xy, state_key_dot_partials);
        state_key_dot_partials = fma(s3.zw, k3.zw, state_key_dot_partials);

        float remembered_value = state_key_dot_partials.x + state_key_dot_partials.y;
        remembered_value += simd_shuffle_xor(remembered_value, 4);
        remembered_value += simd_shuffle_xor(remembered_value, 2);
        remembered_value += simd_shuffle_xor(remembered_value, 1);

        const float delta = (current_value - remembered_value) * current_update_rate;
        const float4 delta_vec = float4(delta);
        s0 = fma(k0, delta_vec, s0);
        s1 = fma(k1, delta_vec, s1);
        s2 = fma(k2, delta_vec, s2);
        s3 = fma(k3, delta_vec, s3);

        const auto query_row = queries + ((size_t)row * Hk + key_head_index) * Dk;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(query_row + 4 * (key_segment_index + 0)));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(query_row + 4 * (key_segment_index + 8)));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(query_row + 4 * (key_segment_index + 16)));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(query_row + 4 * (key_segment_index + 24)));

        float2 state_query_dot_partials = 0.0f;
        state_query_dot_partials = fma(s0.xy, q0.xy, state_query_dot_partials);
        state_query_dot_partials = fma(s0.zw, q0.zw, state_query_dot_partials);
        state_query_dot_partials = fma(s1.xy, q1.xy, state_query_dot_partials);
        state_query_dot_partials = fma(s1.zw, q1.zw, state_query_dot_partials);
        state_query_dot_partials = fma(s2.xy, q2.xy, state_query_dot_partials);
        state_query_dot_partials = fma(s2.zw, q2.zw, state_query_dot_partials);
        state_query_dot_partials = fma(s3.xy, q3.xy, state_query_dot_partials);
        state_query_dot_partials = fma(s3.zw, q3.zw, state_query_dot_partials);

        float reduced_query_partial = state_query_dot_partials.x + state_query_dot_partials.y;
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 4);
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 2);
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 1);
        if (key_segment_index == 0) {
            outputs[value_offset] = (InT)reduced_query_partial;
            round_deltas[value_offset] = delta;
        }
        if constexpr (SAVED_SLOTS > 0) {
            const int save_slot = save_slots[step_index];
            if (save_slot >= 0) {
                const int slot_base = (save_slot * 32 + thread_index) * 4;
                saved_states[slot_base + 0] = s0;
                saved_states[slot_base + 1] = s1;
                saved_states[slot_base + 2] = s2;
                saved_states[slot_base + 3] = s3;
            }
        }
    }
