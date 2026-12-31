// The gated-delta recurrence over the rows of a draft tree: every row starts
// from its parent's state, not the previous row's.
//
// Walks the draft tree in DFS pre-order so every tree row runs its gated-delta
// step exactly once (zero ancestor replays, -56.9% GPU time across 12
// interleaved profiler rounds on 16-row trees vs chain replay). Each
// threadgroup is one 32-lane simdgroup covering 4 value rows (8 lanes per row);
// only branching internal nodes save their post-step state into per-thread
// threadgroup SRAM slots (2 KiB/slot, zero barriers because threads never cross-
// read slots), and a node's first child continues directly from registers.
// Each step is the sequence kernel's step, operation for operation, so every
// row's output is bit-identical to feeding its ancestor chain alone.
//
// Inputs as the sequence kernel takes them, [1, rows, ...], plus the host-
// planned DFS schedule: dfs_rows [rows], load_slots [rows] (-1 = continue from
// registers, -2 = reload starting recurrent_state for a separate root, >=0 =
// restore saved slot), and save_slots [rows] (-1 = do not save, >=0 = save
// post-step state into slot). Output outputs [1, rows, Hv, Dv]. The row step,
// from the key load to the reduction of remembered_value, is the same text in
// the replay kernel, and a unit test compares the two.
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
// @output outputs InT
// @output round_deltas float
// @template InT typename
// @template StT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @template SAVED_SLOTS int
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=32 SAVED_SLOTS=0
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=32 SAVED_SLOTS=2
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 SAVED_SLOTS=0
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 SAVED_SLOTS=4
// @compile-with InT=bfloat16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 SAVED_SLOTS=8
// @compile-with InT=float16_t StT=float Dk=128 Dv=128 Hk=16 Hv=48 SAVED_SLOTS=4
// @compile-with InT=float16_t StT=float Dk=128 Dv=16 Hk=1 Hv=2 SAVED_SLOTS=0
// @contract crates/families/text/qwen35/src/qwen3_5_core/model_math/gated_delta/gated_delta_tree_tests.rs
// @probe none, declared only when draft tree verification is enabled, so no worker-start probe runs it; its tests compare it with the sequence kernel bit for bit

    constexpr int value_row_block_size = 4;
    const int thread_index = int(thread_position_in_threadgroup.x);
    const int value_head_index = int(threadgroup_position_in_grid.y);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int value_row = int(threadgroup_position_in_grid.x) * value_row_block_size + thread_index / 8;
    const int key_segment_index = thread_index % 8;
    const int tree_row_count = dfs_rows_shape[0];
    const device float4* input_state = (const device float4*)(recurrent_state +
        ((size_t)value_head_index * Dv + value_row) * Dk);

    float4 state_fragment[4];
    for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
        state_fragment[fragment_index] =
            input_state[key_segment_index + 8 * fragment_index];
    }

    threadgroup float4 saved_states[(SAVED_SLOTS > 0 ? SAVED_SLOTS : 1) * 32 * 4];

    for (int step_index = 0; step_index < tree_row_count; ++step_index) {
        const int row = dfs_rows[step_index];
        const int load_slot = load_slots[step_index];
        if (load_slot == -2) {
            for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
                state_fragment[fragment_index] =
                    input_state[key_segment_index + 8 * fragment_index];
            }
        } else if constexpr (SAVED_SLOTS > 0) {
            if (load_slot >= 0) {
                const int slot_base = (load_slot * 32 + thread_index) * 4;
                for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
                    state_fragment[fragment_index] = saved_states[slot_base + fragment_index];
                }
            }
        }
        auto key_row = keys + ((size_t)row * Hk + key_head_index) * Dk;
        auto query_row = queries + ((size_t)row * Hk + key_head_index) * Dk;

        float4 current_keys[4];
        for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
            current_keys[fragment_index] = float4(*(const device vec<InT, 4>*)(
                key_row + 4 * (key_segment_index + 8 * fragment_index)));
        }
        const float current_decay = decays[(size_t)row * Hv + value_head_index];
        const float current_update_rate = update_rates[(size_t)row * Hv + value_head_index];
        const float current_value =
            float(values[((size_t)row * Hv + value_head_index) * Dv + value_row]);
        float2 state_key_dot_partials = 0.0f;
        for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
            state_fragment[fragment_index] *= current_decay;
            state_key_dot_partials = fma(state_fragment[fragment_index].xy,
                current_keys[fragment_index].xy, state_key_dot_partials);
            state_key_dot_partials = fma(state_fragment[fragment_index].zw,
                current_keys[fragment_index].zw, state_key_dot_partials);
        }
        float remembered_value = state_key_dot_partials.x + state_key_dot_partials.y;
        remembered_value += simd_shuffle_xor(remembered_value, 4);
        remembered_value += simd_shuffle_xor(remembered_value, 2);
        remembered_value += simd_shuffle_xor(remembered_value, 1);

        // Retire current_keys before loading current_queries so live float4 vectors
        // stay at 32 floats instead of 48 floats, preserving full SIMD occupancy (#3573).
        const float delta = (current_value - remembered_value) * current_update_rate;
        for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
            state_fragment[fragment_index] = fma(current_keys[fragment_index],
                float4(delta), state_fragment[fragment_index]);
        }
        float4 current_queries[4];
        for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
            current_queries[fragment_index] = float4(*(const device vec<InT, 4>*)(
                query_row + 4 * (key_segment_index + 8 * fragment_index)));
        }
        float2 state_query_dot_partials = 0.0f;
        for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
            state_query_dot_partials = fma(state_fragment[fragment_index].xy,
                current_queries[fragment_index].xy, state_query_dot_partials);
            state_query_dot_partials = fma(state_fragment[fragment_index].zw,
                current_queries[fragment_index].zw, state_query_dot_partials);
        }
        // The sequence kernel's reduction of a step's query partials across
        // the row's 8 lanes, in the same order.
        float reduced_query_partial = state_query_dot_partials.x + state_query_dot_partials.y;
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 4);
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 2);
        reduced_query_partial += simd_shuffle_down(reduced_query_partial, 1);
        if (key_segment_index == 0) {
            const size_t value_offset = ((size_t)row * Hv + value_head_index) * Dv + value_row;
            outputs[value_offset] = (InT)reduced_query_partial;
            round_deltas[value_offset] = delta;
        }
        if constexpr (SAVED_SLOTS > 0) {
            const int save_slot = save_slots[step_index];
            if (save_slot >= 0) {
                const int slot_base = (save_slot * 32 + thread_index) * 4;
                for (int fragment_index = 0; fragment_index < 4; ++fragment_index) {
                    saved_states[slot_base + fragment_index] = state_fragment[fragment_index];
                }
            }
        }
    }
