// Pass 3a (Metal 3 `simdgroup_matrix` Tier) of Dual Query-Tile x Key-Superblock
// L2-Ball Convex Branch-and-Bound QSA Prefill (issue #3589): scores ONLY the
// surviving `[Q_TILE = 16, B_TILE = 32]` `(query_tile, superblock)` tiles using
// hardware `metal::simdgroup_float8x8` matrix units (`1` simdgroup = 32 threads,
// `4,160 B` SRAM -> 7+ concurrent simdgroups/core, `0` stack allocas).
//
// Grid: `[total_superblocks * 32, T_q, 1]`, threadgroup `[32, 1, 1]`.
//
// @input queries T
// @input block_keys T
// @input surviving_sbs int32_t may-be-small
// @input surviving_counts int32_t may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output candidate_scores float
// @template T typename
// @template Q_TILE int
// @compile-with T=bfloat16_t Q_TILE=16
// @contract qwen4_exp::sparse_attention_prefill_bnb::sparse_attention_prefill_bnb_tests
// @probe none, verified against flat prefill QSA at model load (proven_sparse_attention_kernels)

    constexpr int B_TILE = 32;
    constexpr int H_IDX = 4;
    constexpr int D = 128;

    const uint lane = thread_position_in_threadgroup.x;
    const uint surv_idx = threadgroup_position_in_grid.x;
    const int tile_idx = int(threadgroup_position_in_grid.y);
    const int total_query_stride = dims[0];
    const int query_offset = dims[1];
    const int batch_query_count = dims[2];
    const int block_count = dims[3];
    const int total_superblocks = dims[4];
    const int local_q_base = tile_idx * Q_TILE;
    if (total_query_stride <= 0
        || batch_query_count <= 0
        || block_count <= 0
        || total_superblocks <= 0
        || local_q_base >= batch_query_count)
    {
        return;
    }

    const int raw_surv_count = surviving_counts[tile_idx];
    if (raw_surv_count <= 0 || surv_idx >= uint(raw_surv_count)) {
        return;
    }

    const int sb_id =
        surviving_sbs[size_t(tile_idx) * size_t(total_superblocks) + size_t(surv_idx)];
    const int block_base = sb_id * B_TILE;
    const int valid_queries = metal::min(Q_TILE, batch_query_count - local_q_base);
    const int valid_blocks = metal::max(0, metal::min(B_TILE, block_count - block_base));
    const int global_q_base = query_offset + local_q_base;

    threadgroup float head_dots[Q_TILE * B_TILE]; // 2,048 B
    threadgroup float relu_sum[Q_TILE * B_TILE];  // 2,048 B
    threadgroup int tile_comp[Q_TILE];            // 64 B

    if (int(lane) < valid_queries) {
        tile_comp[lane] = complete_counts[global_q_base + int(lane)];
    }
    for (uint idx = lane; idx < uint(Q_TILE * B_TILE); idx += 32u) {
        relu_sum[idx] = 0.0f;
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Handle rare partial trailing query/block tiles safely without OOB loads.
    if (valid_queries == Q_TILE && valid_blocks == B_TILE) {
        // Apple M1 (Apple7) and paravirtual Metal 3 GPUs lack native hardware
        // simdgroup_bfloat8x8 MMA; widen T -> float directly into simdgroup_float8x8
        // tiles using Apple GPU's 8x8 lane coordinates (zero stack allocas,
        // exact float32 dot products across M1-M5).
        const int qid = int(lane) >> 2;
        const int fm = (qid & 4) + ((int(lane) >> 1) & 3);
        const int fn = ((qid & 2) << 1) + ((int(lane) & 1) << 1);
        const device T* k_base = block_keys + size_t(block_base) * size_t(D);
        for (int head_idx = 0; head_idx < H_IDX; ++head_idx) {
            const device T* q_base_ptr = queries
                + (size_t(head_idx) * size_t(total_query_stride) + size_t(global_q_base))
                    * size_t(D);
            metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
            metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
            for (int step = 0; step < D / 8; ++step) {
                const int k_col = step * 8;
                metal::simdgroup_float8x8 q0, q1, b0, b1, b2, b3;
                const device T* q0_ptr = q_base_ptr + (0 + fm) * D + k_col + fn;
                const device T* q1_ptr = q_base_ptr + (8 + fm) * D + k_col + fn;
                q0.thread_elements()[0] = float(q0_ptr[0]);
                q0.thread_elements()[1] = float(q0_ptr[1]);
                q1.thread_elements()[0] = float(q1_ptr[0]);
                q1.thread_elements()[1] = float(q1_ptr[1]);
                const device T* b0_ptr = k_base + (0 + fn) * D + k_col + fm;
                const device T* b1_ptr = k_base + (8 + fn) * D + k_col + fm;
                const device T* b2_ptr = k_base + (16 + fn) * D + k_col + fm;
                const device T* b3_ptr = k_base + (24 + fn) * D + k_col + fm;
                b0.thread_elements()[0] = float(b0_ptr[0]);
                b0.thread_elements()[1] = float(b0_ptr[D]);
                b1.thread_elements()[0] = float(b1_ptr[0]);
                b1.thread_elements()[1] = float(b1_ptr[D]);
                b2.thread_elements()[0] = float(b2_ptr[0]);
                b2.thread_elements()[1] = float(b2_ptr[D]);
                b3.thread_elements()[0] = float(b3_ptr[0]);
                b3.thread_elements()[1] = float(b3_ptr[D]);
                metal::simdgroup_multiply_accumulate(c00, q0, b0, c00);
                metal::simdgroup_multiply_accumulate(c01, q0, b1, c01);
                metal::simdgroup_multiply_accumulate(c02, q0, b2, c02);
                metal::simdgroup_multiply_accumulate(c03, q0, b3, c03);
                metal::simdgroup_multiply_accumulate(c10, q1, b0, c10);
                metal::simdgroup_multiply_accumulate(c11, q1, b1, c11);
                metal::simdgroup_multiply_accumulate(c12, q1, b2, c12);
                metal::simdgroup_multiply_accumulate(c13, q1, b3, c13);
            }
            metal::simdgroup_store(c00, head_dots + 0 * B_TILE + 0, B_TILE);
            metal::simdgroup_store(c01, head_dots + 0 * B_TILE + 8, B_TILE);
            metal::simdgroup_store(c02, head_dots + 0 * B_TILE + 16, B_TILE);
            metal::simdgroup_store(c03, head_dots + 0 * B_TILE + 24, B_TILE);
            metal::simdgroup_store(c10, head_dots + 8 * B_TILE + 0, B_TILE);
            metal::simdgroup_store(c11, head_dots + 8 * B_TILE + 8, B_TILE);
            metal::simdgroup_store(c12, head_dots + 8 * B_TILE + 16, B_TILE);
            metal::simdgroup_store(c13, head_dots + 8 * B_TILE + 24, B_TILE);
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint idx = lane; idx < uint(Q_TILE * B_TILE); idx += 32u) {
                const float d = head_dots[idx];
                relu_sum[idx] += (d > 0.0f) ? d : 0.0f;
            }
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    } else {
        const device vec<T, 4>* q_vec_all = reinterpret_cast<const device vec<T, 4>*>(queries);
        const device vec<T, 4>* k_vec_all = reinterpret_cast<const device vec<T, 4>*>(block_keys);
        for (int lq = 0; lq < valid_queries; ++lq) {
            const size_t qg = size_t(global_q_base + lq);
            const vec<T, 4> rq0 = q_vec_all[(0ul * size_t(total_query_stride) + qg) * 32ul + lane];
            const vec<T, 4> rq1 = q_vec_all[(1ul * size_t(total_query_stride) + qg) * 32ul + lane];
            const vec<T, 4> rq2 = q_vec_all[(2ul * size_t(total_query_stride) + qg) * 32ul + lane];
            const vec<T, 4> rq3 = q_vec_all[(3ul * size_t(total_query_stride) + qg) * 32ul + lane];
            const float4 fq0 = float4(float(rq0[0]), float(rq0[1]), float(rq0[2]), float(rq0[3]));
            const float4 fq1 = float4(float(rq1[0]), float(rq1[1]), float(rq1[2]), float(rq1[3]));
            const float4 fq2 = float4(float(rq2[0]), float(rq2[1]), float(rq2[2]), float(rq2[3]));
            const float4 fq3 = float4(float(rq3[0]), float(rq3[1]), float(rq3[2]), float(rq3[3]));
            for (int lb = 0; lb < valid_blocks; ++lb) {
                const vec<T, 4> rk = k_vec_all[size_t(block_base + lb) * 32ul + lane];
                const float4 fk = float4(float(rk[0]), float(rk[1]), float(rk[2]), float(rk[3]));
                const float s0 = metal::max(metal::simd_sum(metal::dot(fq0, fk)), 0.0f);
                const float s1 = metal::max(metal::simd_sum(metal::dot(fq1, fk)), 0.0f);
                const float s2 = metal::max(metal::simd_sum(metal::dot(fq2, fk)), 0.0f);
                const float s3 = metal::max(metal::simd_sum(metal::dot(fq3, fk)), 0.0f);
                if (lane == 0u) {
                    relu_sum[lq * B_TILE + lb] = s0 + s1 + s2 + s3;
                }
            }
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const size_t cand_row_stride = size_t(total_superblocks) * 32ul;
    const size_t cand_col_base = size_t(surv_idx) * 32ul;
    for (uint idx = lane; idx < uint(valid_queries * B_TILE); idx += 32u) {
        const int lq = int(idx) / B_TILE;
        const int lb = int(idx) % B_TILE;
        const int global_b = block_base + lb;
        const bool valid = (lb < valid_blocks) && (global_b < tile_comp[lq]);
        const float sc = valid ? (relu_sum[lq * B_TILE + lb] * inv_sqrt_d) : -INFINITY;
        candidate_scores[size_t(local_q_base + lq) * cand_row_stride + cand_col_base + size_t(lb)] =
            sc;
    }
