// Fused bilinear candidate-selector lattice over full-precision codebooks:
// computes anchor_edges [K] and slot_edges [max(slots - 1, 1), K, K] in float32
// in one GPU launch, replacing per-slot gathers, casts, slices, and matmuls.
//
// @input projected bfloat16_t|float16_t|float
// @input predecessor_codebook bfloat16_t|float16_t|float
// @input successor_codebook bfloat16_t|float16_t|float
// @input candidate_ids uint32_t
// @input anchor_token_id uint32_t
// @output anchor_edges float
// @output slot_edges float
// @template K int
// @template R int
// @template V int
// @compile-with K=16 R=256 V=512
// @compile-with K=16 R=64 V=512
// @contract model-primitives dflash_bilinear_lattice::dflash_bilinear_lattice_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    const uint slot = threadgroup_position_in_grid.y;
    const uint parent_index = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;

    if (slot == 0 && parent_index > 0) {
        return;
    }

    const uint parent_token_id = (slot == 0)
        ? anchor_token_id[0]
        : candidate_ids[(size_t)(slot - 1) * K + parent_index];

    const auto projected_row = projected + (size_t)slot * R;
    const bool parent_in_bounds = parent_token_id < uint(V);
    const auto pred_row = parent_in_bounds
        ? (predecessor_codebook + (size_t)parent_token_id * R)
        : predecessor_codebook;

    constexpr int CHUNKS = (R + 31) / 32;
    float weighted[CHUNKS];
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const int rank_index = chunk * 32 + (int)lane;
        weighted[chunk] = (parent_in_bounds && rank_index < R)
            ? (float(pred_row[rank_index]) * float(projected_row[rank_index]))
            : 0.0f;
    }

    const auto slot_candidates = candidate_ids + (size_t)slot * K;
    for (int child_index = 0; child_index < K; ++child_index) {
        const uint child_token_id = slot_candidates[child_index];
        float partial = 0.0f;
        if (parent_in_bounds && child_token_id < uint(V)) {
            const auto succ_row = successor_codebook + (size_t)child_token_id * R;
            for (int chunk = 0; chunk < CHUNKS; ++chunk) {
                const int rank_index = chunk * 32 + (int)lane;
                if (rank_index < R) {
                    partial = fma(weighted[chunk], float(succ_row[rank_index]), partial);
                }
            }
        }
        const float score = simd_sum(partial);
        if (lane == 0) {
            if (slot == 0) {
                anchor_edges[child_index] = score;
            } else {
                slot_edges[((size_t)(slot - 1) * K + parent_index) * K + child_index] = score;
            }
        }
    }
