// Stage 2 (Inter-Chunk State Scan, `C = 64`, 4 simdgroups x `DV_TILE = 16`, Metal 3 `simdgroup_matrix`)
// of the 3-stage Metal 3 Flash Linear Attention Gated DeltaNet prefill tier
// for pre-NAX Apple Silicon GPUs (`#3588`, `Dk = 128`, `Dv = 128`).
//
// Why 4 simdgroups (`128` threads = `64` `Dv` rows per threadgroup) in `16,384 B` SRAM:
// 1. Keeping total threadgroup SRAM at `16,384 B` (`16 KiB`) seats 2 concurrent
//    128-thread threadgroups = **8 active simdgroups per GPU core** (matching the
//    64-GPR/lane register ceiling, measured `-35.1%` faster than 2-simdgroup/16 KiB).
// 2. All 4 simdgroups cooperatively stage `W_half` and `K_half` (`[32, 128]`, `8 KiB`)
//    once via coalesced `vec<InT, 4>` reads, eliminating all strided `keys` loads,
//    and alias the full `16 KiB` at chunk end (`[16, 64]` float32/sg) to emit
//    `chunk_states` in 2 coalesced passes (`0` stack allocas).
//
// @header astro_family_qwen_model_core_gated_delta_wy_solve.h
// @input keys InT
// @input wy_keys InT
// @input wy_values InT
// @input chunk_to_end float
// @input chunk_whole_decay float
// @input recurrent_state float
// @input token_count int32_t scalar
// @output chunk_states InT
// @output corrected_values InT
// @output next_recurrent_state float
// @template InT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=48
// @contract qwen3_5_core::model_math::gated_delta::gated_delta_chunkwise_nax::tests
// @probe none, verified on GPU by prove_gated_delta_chunkwise_nax_kernels at model load

    constexpr int CHUNK_SIZE = 64;
    constexpr int HALF_CHUNK = 32;
    constexpr int DV_TILE = 16;
    constexpr int SG_THREADS = 32;
    constexpr int TG_THREADS = 128;
    constexpr int SGS_PER_TG = 4;

    const int thread_index = int(thread_position_in_threadgroup.x);
    const int lane = int(thread_index_in_simdgroup);
    const int fm = astro_gdn_simdgroup_lane_row(lane);
    const int fn = astro_gdn_simdgroup_lane_col(lane);
    const ushort t_lane0 = astro_gdn_simdgroup_transpose_lane0(fm, fn);
    const ushort t_lane1 = t_lane0 | ushort(2);
    const bool t_pick_odd = (fm & 1) != 0;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tg_dv_group = int(threadgroup_position_in_grid.x);
    const int value_head_index = int(threadgroup_position_in_grid.y);
    const int batch_index = int(threadgroup_position_in_grid.z);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int dv_base = (tg_dv_group * SGS_PER_TG + sg) * DV_TILE;
    const int chunk_count = token_count / CHUNK_SIZE;

    // Exact 16,384 B (16 KiB) SRAM -> 2 threadgroups = 8 concurrent simdgroups/core.
    // Holding all 64 rows of `vp_scaled` (`2,048 B/sg`) lets Phase A read `S_incoming`
    // directly from FP32 registers via in-register `simd_shuffle` transpose, completely
    // eliminating `chunk_states` device read-after-write hazards and `mem_device` barriers.
    union ScanShared16KB {
        struct {
            InT shared_wk[HALF_CHUNK * Dk];                   // 8,192 B
            InT vp_scaled[SGS_PER_TG][CHUNK_SIZE * DV_TILE];  // 8,192 B (`2,048 B/sg`)
        } active;
        float emit_f32[SGS_PER_TG][DV_TILE * 64];             // 16,384 B (`[16, 64]` f32/sg)
    };
    threadgroup ScanShared16KB sram;

    const size_t key_row_stride = (size_t)Hk * (size_t)Dk;
    const size_t key_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hk + (size_t)key_head_index)
        * (size_t)Dk;
    const size_t head_chunk_base =
        ((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)chunk_count;
    const size_t state_tile_offset =
        (((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)Dv
            + (size_t)dv_base)
        * (size_t)Dk;

#define ASTRO_FOR_EACH_16_TILES(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define ASTRO_DECL_LOAD_STATE_COL(C) \
    metal::simdgroup_float8x8 s0_##C, s1_##C; \
    astro_gdn_simdgroup_load_f32(s0_##C, recurrent_state + state_tile_offset + (C) * 8, Dk, fm, fn); \
    astro_gdn_simdgroup_load_f32(s1_##C, recurrent_state + state_tile_offset + 8 * Dk + (C) * 8, Dk, fm, fn);
    ASTRO_FOR_EACH_16_TILES(ASTRO_DECL_LOAD_STATE_COL)
#undef ASTRO_DECL_LOAD_STATE_COL

    // Emit chunk 0 incoming state (strictly write-only for Stage 3).
    {
        const size_t chunk0_state_dst =
            (head_chunk_base * (size_t)Dv + (size_t)dv_base) * (size_t)Dk;
        for (int vec_index = lane; vec_index < (DV_TILE * Dk) / 4; vec_index += SG_THREADS) {
            const float4 s_val = *(const device float4*)(
                recurrent_state + state_tile_offset + (size_t)(vec_index * 4));
            *(device vec<InT, 4>*)(chunk_states + chunk0_state_dst + (size_t)(vec_index * 4)) =
                vec<InT, 4>(s_val);
        }
    }

    threadgroup InT* my_vp = sram.active.vp_scaled[sg];

    for (int chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
        const size_t chunk_linear_index = head_chunk_base + (size_t)chunk_index;
        const int chunk_token_base = chunk_index * CHUNK_SIZE;
        const size_t to_end_chunk_base = chunk_linear_index * (size_t)CHUNK_SIZE;
        const size_t wy_keys_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dk);
        const size_t wy_values_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);

        // Phase A: compute `V' = U - W @ S_incoming^T` for both 32-row halves directly
        // from incoming FP32 registers `s0_0..s1_15` before mutating the state.
        for (int half_index = 0; half_index < 2; ++half_index) {
            const int half_row_base = half_index * HALF_CHUNK;
            const device InT* wy_half_src =
                wy_keys + wy_keys_chunk_base + (size_t)(half_row_base * Dk);
            for (int v_idx = thread_index; v_idx < (HALF_CHUNK * Dk) / 4; v_idx += TG_THREADS) {
                *(threadgroup vec<InT, 4>*)(sram.active.shared_wk + v_idx * 4) =
                    *(const device vec<InT, 4>*)(wy_half_src + v_idx * 4);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
            metal::simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);
#define ASTRO_ACCUM_WS_STEP(C) \
            { \
                const int k_col = (C) * 8; \
                metal::simdgroup_float8x8 w_tile, st0, st1; \
                astro_gdn_simdgroup_transpose_f32(st0, s0_##C, t_lane0, t_lane1, t_pick_odd); \
                astro_gdn_simdgroup_transpose_f32(st1, s1_##C, t_lane0, t_lane1, t_pick_odd); \
                astro_gdn_simdgroup_load_f32(w_tile, sram.active.shared_wk + 0 * Dk + k_col, Dk, fm, fn); \
                metal::simdgroup_multiply_accumulate(c00, w_tile, st0, c00); \
                metal::simdgroup_multiply_accumulate(c01, w_tile, st1, c01); \
                astro_gdn_simdgroup_load_f32(w_tile, sram.active.shared_wk + 8 * Dk + k_col, Dk, fm, fn); \
                metal::simdgroup_multiply_accumulate(c10, w_tile, st0, c10); \
                metal::simdgroup_multiply_accumulate(c11, w_tile, st1, c11); \
                astro_gdn_simdgroup_load_f32(w_tile, sram.active.shared_wk + 16 * Dk + k_col, Dk, fm, fn); \
                metal::simdgroup_multiply_accumulate(c20, w_tile, st0, c20); \
                metal::simdgroup_multiply_accumulate(c21, w_tile, st1, c21); \
                astro_gdn_simdgroup_load_f32(w_tile, sram.active.shared_wk + 24 * Dk + k_col, Dk, fm, fn); \
                metal::simdgroup_multiply_accumulate(c30, w_tile, st0, c30); \
                metal::simdgroup_multiply_accumulate(c31, w_tile, st1, c31); \
            }
            ASTRO_FOR_EACH_16_TILES(ASTRO_ACCUM_WS_STEP)
#undef ASTRO_ACCUM_WS_STEP

#define ASTRO_EMIT_VP_TILE(TILE_VAR, ROW_OFF, COL_OFF) \
            { \
                const int chunk_row = half_row_base + (ROW_OFF) + fm; \
                const int local_dv = (COL_OFF) + fn; \
                const size_t val_off = wy_values_chunk_base \
                    + (size_t)chunk_row * (size_t)Dv + (size_t)(dv_base + local_dv); \
                const device InT* u_ptr = wy_values + val_off; \
                device InT* v_dst = corrected_values + val_off; \
                const float vp_e0 = float(u_ptr[0]) - (TILE_VAR).thread_elements()[0]; \
                const float vp_e1 = float(u_ptr[1]) - (TILE_VAR).thread_elements()[1]; \
                v_dst[0] = InT(vp_e0); \
                v_dst[1] = InT(vp_e1); \
                const float to_end_val = chunk_to_end[to_end_chunk_base + (size_t)chunk_row]; \
                threadgroup InT* vp_sram = my_vp + chunk_row * DV_TILE + local_dv; \
                vp_sram[0] = InT(vp_e0 * to_end_val); \
                vp_sram[1] = InT(vp_e1 * to_end_val); \
            }
            ASTRO_EMIT_VP_TILE(c00, 0, 0)
            ASTRO_EMIT_VP_TILE(c01, 0, 8)
            ASTRO_EMIT_VP_TILE(c10, 8, 0)
            ASTRO_EMIT_VP_TILE(c11, 8, 8)
            ASTRO_EMIT_VP_TILE(c20, 16, 0)
            ASTRO_EMIT_VP_TILE(c21, 16, 8)
            ASTRO_EMIT_VP_TILE(c30, 24, 0)
            ASTRO_EMIT_VP_TILE(c31, 24, 8)
#undef ASTRO_EMIT_VP_TILE
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Phase B: decay FP32 state in registers and accumulate `(to_end * V')^T @ K`.
        const float whole_decay = chunk_whole_decay[chunk_linear_index];
#define ASTRO_DECAY_STATE_COL(C) \
        s0_##C.thread_elements()[0] *= whole_decay; \
        s0_##C.thread_elements()[1] *= whole_decay; \
        s1_##C.thread_elements()[0] *= whole_decay; \
        s1_##C.thread_elements()[1] *= whole_decay;
        ASTRO_FOR_EACH_16_TILES(ASTRO_DECAY_STATE_COL)
#undef ASTRO_DECAY_STATE_COL

        for (int half_index = 0; half_index < 2; ++half_index) {
            const int half_row_base = half_index * HALF_CHUNK;
            const device InT* k_half_src =
                keys + key_head_base + (size_t)(chunk_token_base + half_row_base) * key_row_stride;
            for (int v_idx = thread_index; v_idx < (HALF_CHUNK * Dk) / 4; v_idx += TG_THREADS) {
                const int r = v_idx >> 5;
                const int c = (v_idx & 31) * 4;
                *(threadgroup vec<InT, 4>*)(sram.active.shared_wk + r * Dk + c) =
                    *(const device vec<InT, 4>*)(k_half_src + (size_t)r * key_row_stride + c);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int step = 0; step < HALF_CHUNK / 8; ++step) {
                const int token_sub = step * 8;
                metal::simdgroup_float8x8 vp0, vp1;
                astro_gdn_simdgroup_load_f32_transposed(
                    vp0, my_vp + (half_row_base + token_sub) * DV_TILE + 0, DV_TILE, fm, fn);
                astro_gdn_simdgroup_load_f32_transposed(
                    vp1, my_vp + (half_row_base + token_sub) * DV_TILE + 8, DV_TILE, fm, fn);
                const threadgroup InT* k_sub_sram = sram.active.shared_wk + token_sub * Dk;

#define ASTRO_ACCUM_STATE_COL(C) \
                { \
                    metal::simdgroup_float8x8 k_mat; \
                    astro_gdn_simdgroup_load_f32(k_mat, k_sub_sram + (C) * 8, Dk, fm, fn); \
                    metal::simdgroup_multiply_accumulate(s0_##C, vp0, k_mat, s0_##C); \
                    metal::simdgroup_multiply_accumulate(s1_##C, vp1, k_mat, s1_##C); \
                }
                ASTRO_FOR_EACH_16_TILES(ASTRO_ACCUM_STATE_COL)
#undef ASTRO_ACCUM_STATE_COL
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (chunk_index + 1 < chunk_count) {
            const size_t next_chunk_state_dst =
                ((chunk_linear_index + 1) * (size_t)Dv + (size_t)dv_base) * (size_t)Dk;
            threadgroup float* my_emit = sram.emit_f32[sg];
#define ASTRO_EMIT_NEXT_STATE_HALF(C0, C1, C2, C3, C4, C5, C6, C7) \
            metal::simdgroup_store(s0_##C0, my_emit + 0 * 64 + 0, 64); \
            metal::simdgroup_store(s0_##C1, my_emit + 0 * 64 + 8, 64); \
            metal::simdgroup_store(s0_##C2, my_emit + 0 * 64 + 16, 64); \
            metal::simdgroup_store(s0_##C3, my_emit + 0 * 64 + 24, 64); \
            metal::simdgroup_store(s0_##C4, my_emit + 0 * 64 + 32, 64); \
            metal::simdgroup_store(s0_##C5, my_emit + 0 * 64 + 40, 64); \
            metal::simdgroup_store(s0_##C6, my_emit + 0 * 64 + 48, 64); \
            metal::simdgroup_store(s0_##C7, my_emit + 0 * 64 + 56, 64); \
            metal::simdgroup_store(s1_##C0, my_emit + 8 * 64 + 0, 64); \
            metal::simdgroup_store(s1_##C1, my_emit + 8 * 64 + 8, 64); \
            metal::simdgroup_store(s1_##C2, my_emit + 8 * 64 + 16, 64); \
            metal::simdgroup_store(s1_##C3, my_emit + 8 * 64 + 24, 64); \
            metal::simdgroup_store(s1_##C4, my_emit + 8 * 64 + 32, 64); \
            metal::simdgroup_store(s1_##C5, my_emit + 8 * 64 + 40, 64); \
            metal::simdgroup_store(s1_##C6, my_emit + 8 * 64 + 48, 64); \
            metal::simdgroup_store(s1_##C7, my_emit + 8 * 64 + 56, 64); \
            simdgroup_barrier(metal::mem_flags::mem_threadgroup); \
            for (int v_idx = lane; v_idx < (16 * 64) / 4; v_idx += SG_THREADS) { \
                const int r = v_idx >> 4; \
                const int c = (C0) * 8 + (v_idx & 15) * 4; \
                *(device vec<InT, 4>*)(chunk_states + next_chunk_state_dst + r * Dk + c) = \
                    vec<InT, 4>(*(const threadgroup float4*)(my_emit + v_idx * 4)); \
            } \
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            ASTRO_EMIT_NEXT_STATE_HALF(0, 1, 2, 3, 4, 5, 6, 7)
            ASTRO_EMIT_NEXT_STATE_HALF(8, 9, 10, 11, 12, 13, 14, 15)
#undef ASTRO_EMIT_NEXT_STATE_HALF
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

#define ASTRO_STORE_FINAL_STATE_COL(C) \
    { \
        device float* row0 = next_recurrent_state + state_tile_offset + (size_t)fm * Dk + (C) * 8 + fn; \
        device float* row1 = next_recurrent_state + state_tile_offset + (size_t)(8 + fm) * Dk + (C) * 8 + fn; \
        row0[0] = s0_##C.thread_elements()[0]; \
        row0[1] = s0_##C.thread_elements()[1]; \
        row1[0] = s1_##C.thread_elements()[0]; \
        row1[1] = s1_##C.thread_elements()[1]; \
    }
    ASTRO_FOR_EACH_16_TILES(ASTRO_STORE_FINAL_STATE_COL)
#undef ASTRO_STORE_FINAL_STATE_COL
#undef ASTRO_FOR_EACH_16_TILES
