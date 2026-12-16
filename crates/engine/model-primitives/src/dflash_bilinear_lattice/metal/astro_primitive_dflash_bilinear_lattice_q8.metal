// Fused bilinear candidate-selector lattice over 8-bit group-64 affine
// quantized codebooks: dequantizes only the gathered candidate rows in
// registers and writes anchor_edges [K] and slot_edges [max(slots - 1, 1), K, K]
// in float32 in one GPU launch.
//
// @input projected bfloat16_t|float16_t|float
// @input pred_packed uint32_t
// @input pred_scales bfloat16_t|float16_t|float
// @input pred_biases bfloat16_t|float16_t|float
// @input succ_packed uint32_t
// @input succ_scales bfloat16_t|float16_t|float
// @input succ_biases bfloat16_t|float16_t|float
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

    constexpr int WORDS_PER_ROW = R / 4;
    constexpr int GROUPS_PER_ROW = R / 64;
    constexpr int WORD_CHUNKS = (WORDS_PER_ROW + 31) / 32;

    const uint parent_token_id = (slot == 0)
        ? anchor_token_id[0]
        : candidate_ids[(size_t)(slot - 1) * K + parent_index];

    const auto projected_row = projected + (size_t)slot * R;
    const bool parent_in_bounds = parent_token_id < uint(V);
    const auto pred_word_row = parent_in_bounds
        ? (pred_packed + (size_t)parent_token_id * WORDS_PER_ROW)
        : pred_packed;
    const auto pred_scale_row = parent_in_bounds
        ? (pred_scales + (size_t)parent_token_id * GROUPS_PER_ROW)
        : pred_scales;
    const auto pred_bias_row = parent_in_bounds
        ? (pred_biases + (size_t)parent_token_id * GROUPS_PER_ROW)
        : pred_biases;

    float4 weighted[WORD_CHUNKS];
    for (int chunk = 0; chunk < WORD_CHUNKS; ++chunk) {
        const int word_index = chunk * 32 + (int)lane;
        if (parent_in_bounds && word_index < WORDS_PER_ROW) {
            const uint packed = pred_word_row[word_index];
            const int group = word_index >> 4;
            const float scale = float(pred_scale_row[group]);
            const float bias = float(pred_bias_row[group]);
            const int rank_offset = word_index * 4;
            const float p0 = fma(float(packed & 0xFFu), scale, bias);
            const float p1 = fma(float((packed >> 8) & 0xFFu), scale, bias);
            const float p2 = fma(float((packed >> 16) & 0xFFu), scale, bias);
            const float p3 = fma(float((packed >> 24) & 0xFFu), scale, bias);
            weighted[chunk] = float4(
                p0 * float(projected_row[rank_offset]),
                p1 * float(projected_row[rank_offset + 1]),
                p2 * float(projected_row[rank_offset + 2]),
                p3 * float(projected_row[rank_offset + 3])
            );
        } else {
            weighted[chunk] = float4(0.0f);
        }
    }

    const auto slot_candidates = candidate_ids + (size_t)slot * K;
    for (int child_index = 0; child_index < K; ++child_index) {
        const uint child_token_id = slot_candidates[child_index];
        float partial = 0.0f;
        if (parent_in_bounds && child_token_id < uint(V)) {
            const auto succ_word_row = succ_packed + (size_t)child_token_id * WORDS_PER_ROW;
            const auto succ_scale_row = succ_scales + (size_t)child_token_id * GROUPS_PER_ROW;
            const auto succ_bias_row = succ_biases + (size_t)child_token_id * GROUPS_PER_ROW;
            for (int chunk = 0; chunk < WORD_CHUNKS; ++chunk) {
                const int word_index = chunk * 32 + (int)lane;
                if (word_index < WORDS_PER_ROW) {
                    const uint packed = succ_word_row[word_index];
                    const int group = word_index >> 4;
                    const float scale = float(succ_scale_row[group]);
                    const float bias = float(succ_bias_row[group]);
                    const float4 weighted_chunk = weighted[chunk];
                    partial = fma(weighted_chunk.x, fma(float(packed & 0xFFu), scale, bias), partial);
                    partial = fma(weighted_chunk.y, fma(float((packed >> 8) & 0xFFu), scale, bias), partial);
                    partial = fma(weighted_chunk.z, fma(float((packed >> 16) & 0xFFu), scale, bias), partial);
                    partial = fma(weighted_chunk.w, fma(float((packed >> 24) & 0xFFu), scale, bias), partial);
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
