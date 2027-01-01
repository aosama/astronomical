// Stage 3 (100%-Parallel Chunk Output, `C = 64`, 4 simdgroups = 4 row-blocks, Metal 3 `simdgroup_matrix`)
// of the 3-stage Metal 3 Flash Linear Attention Gated DeltaNet prefill tier
// for pre-NAX Apple Silicon GPUs (`#3588`, `Dk = 128`, `Dv = 128`).
//
// Why 4 simdgroups (`128` threads = all 4 16-row sub-chunks of a `(chunk, value_head)`)
// sharing `shared_tile_8kb` (`16,384 B` -> 2 threadgroups = 8 simdgroups/core):
// 1. `H_c` (`32 KiB` per `(chunk, value_head)`) is cooperatively streamed into
//    `shared_tile_8kb` once across all 4 row-blocks instead of 4x from DRAM/SLC,
//    cutting `chunk_states` memory traffic by 4x (`128 MiB -> 32 MiB/layer`;
//    measured `862 us` vs `969 us` single-simdgroup and `-9.7%` at `T = 4,096`).
// 2. `K_kb` and `V'_kb` (`[16, 128]` each = `8 KiB` combined) are cooperatively
//    staged once per `key_block = 0..3`, off-diagonal causal decays factorize
//    NaN-free as `col_to_row_base[c] * row_from_row_base[r]`, and dead buffers
//    alias as `[4][16 * 64]` float32 at kernel end to emit `[64, 128]` outputs
//    in 2 coalesced passes instead of 8 (`0` stack allocas).
//
// @header astro_primitive_gated_delta_wy_solve.h
// @input queries InT
// @input keys InT
// @input decays float
// @input chunk_states InT
// @input corrected_values InT
// @input chunk_gamma float
// @input token_count int32_t scalar
// @output outputs InT
// @template InT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=16
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=64
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=16
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=64
// @contract qwen3_5_core::model_math::gated_delta::gated_delta_chunkwise_nax::tests
// @probe none, verified on GPU by prove_gated_delta_chunkwise_nax_kernels at model load

    constexpr int CHUNK_SIZE = 64;
    constexpr int ROW_BLOCK_SIZE = 16;
    constexpr int SG_THREADS = 32;
    constexpr int TG_THREADS = 128;
    constexpr int SGS_PER_TG = 4;

    const int thread_index = int(thread_position_in_threadgroup.x);
    const int lane = int(thread_index_in_simdgroup);
    const int fm = astro_gdn_simdgroup_lane_row(lane);
    const int fn = astro_gdn_simdgroup_lane_col(lane);
    const int row_block = int(simdgroup_index_in_threadgroup);
    const int combined_chunk_head = int(threadgroup_position_in_grid.y);
    const int batch_index = int(threadgroup_position_in_grid.z);

    const int chunk_count = token_count / CHUNK_SIZE;
    const int chunk_index = combined_chunk_head % chunk_count;
    const int value_head_index = combined_chunk_head / chunk_count;
    const int key_head_index = value_head_index / (Hv / Hk);
    const int chunk_token_base = chunk_index * CHUNK_SIZE;
    const int row_base = row_block * ROW_BLOCK_SIZE;

    // Exact 16,384 B (16 KiB) SRAM -> 2 threadgroups = 8 concurrent simdgroups/core.
    // Storing block decay prefixes in SRAM avoids cross-lane `simd_shuffle` after
    // divergent `lane < 16` loops; rounding `P` through `InT` matches `chunk_output_nax`.
    union OutputShared16KB {
        struct {
            InT shared_tile_8kb[32 * 128];              // 8,192 B
            float sg_f32[SGS_PER_TG][16 * 16];          // 4,096 B
            float row_from_base[SGS_PER_TG][16];        // 256 B
            float col_to_base[SGS_PER_TG][16];          // 256 B
            float chunk_decays[CHUNK_SIZE];             // 256 B
            float chunk_gammas_sram[CHUNK_SIZE];        // 256 B
        } active;
        float out_cast_f32[SGS_PER_TG][16 * 64];        // 16,384 B (`[16, 64]` f32/sg)
    };
    threadgroup OutputShared16KB sram;

    const size_t key_row_stride = (size_t)Hk * (size_t)Dk;
    const size_t output_row_stride = (size_t)Hv * (size_t)Dv;
    const size_t key_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hk + (size_t)key_head_index)
        * (size_t)Dk;
    const size_t output_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hv + (size_t)value_head_index)
        * (size_t)Dv;
    const size_t rate_batch_base = (size_t)batch_index * (size_t)token_count * (size_t)Hv;
    const size_t chunk_linear_index =
        ((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)chunk_count
        + (size_t)chunk_index;
    const size_t gamma_chunk_base = chunk_linear_index * (size_t)CHUNK_SIZE;
    const size_t chunk_state_base = chunk_linear_index * (size_t)(Dv * Dk);
    const size_t v_prime_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);

    if (thread_index < CHUNK_SIZE) {
        sram.active.chunk_decays[thread_index] = decays[rate_batch_base
            + (size_t)(chunk_token_base + thread_index) * (size_t)Hv + (size_t)value_head_index];
        sram.active.chunk_gammas_sram[thread_index] =
            chunk_gamma[gamma_chunk_base + (size_t)thread_index];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    threadgroup float* my_f32 = sram.active.sg_f32[row_block];
    threadgroup float* my_row_scales = sram.active.row_from_base[row_block];
    threadgroup float* my_col_scales = sram.active.col_to_base[row_block];

#define ASTRO_FOR_EACH_16_DV(OP) \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) \
    OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)

#define ASTRO_DECL_ZERO_OUT(C) \
    metal::simdgroup_float8x8 out0_##C(0.0f), out1_##C(0.0f);
    ASTRO_FOR_EACH_16_DV(ASTRO_DECL_ZERO_OUT)
#undef ASTRO_DECL_ZERO_OUT

    const device InT* q_rows_ptr =
        queries + key_head_base + (size_t)(chunk_token_base + row_base) * key_row_stride;
    const device InT* h_state_ptr = chunk_states + chunk_state_base;

#define ASTRO_ACCUM_H_QUAD(C0, C1, C2, C3, TILE_IDX) \
    { \
        const device InT* h_src = h_state_ptr + (TILE_IDX) * (32 * Dk); \
        for (int v_idx = thread_index; v_idx < (32 * Dk) / 4; v_idx += TG_THREADS) { \
            *(threadgroup vec<InT, 4>*)(sram.active.shared_tile_8kb + v_idx * 4) = \
                *(const device vec<InT, 4>*)(h_src + v_idx * 4); \
        } \
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
        for (int step = 0; step < Dk / 8; ++step) { \
            const int k_col = step * 8; \
            metal::simdgroup_float8x8 q0, q1, h_t; \
            astro_gdn_simdgroup_load_f32(q0, q_rows_ptr + 0 * key_row_stride + k_col, key_row_stride, fm, fn); \
            astro_gdn_simdgroup_load_f32(q1, q_rows_ptr + 8 * key_row_stride + k_col, key_row_stride, fm, fn); \
            astro_gdn_simdgroup_load_f32_transposed(h_t, sram.active.shared_tile_8kb + 0 * Dk + k_col, Dk, fm, fn); \
            metal::simdgroup_multiply_accumulate(out0_##C0, q0, h_t, out0_##C0); \
            metal::simdgroup_multiply_accumulate(out1_##C0, q1, h_t, out1_##C0); \
            astro_gdn_simdgroup_load_f32_transposed(h_t, sram.active.shared_tile_8kb + 8 * Dk + k_col, Dk, fm, fn); \
            metal::simdgroup_multiply_accumulate(out0_##C1, q0, h_t, out0_##C1); \
            metal::simdgroup_multiply_accumulate(out1_##C1, q1, h_t, out1_##C1); \
            astro_gdn_simdgroup_load_f32_transposed(h_t, sram.active.shared_tile_8kb + 16 * Dk + k_col, Dk, fm, fn); \
            metal::simdgroup_multiply_accumulate(out0_##C2, q0, h_t, out0_##C2); \
            metal::simdgroup_multiply_accumulate(out1_##C2, q1, h_t, out1_##C2); \
            astro_gdn_simdgroup_load_f32_transposed(h_t, sram.active.shared_tile_8kb + 24 * Dk + k_col, Dk, fm, fn); \
            metal::simdgroup_multiply_accumulate(out0_##C3, q0, h_t, out0_##C3); \
            metal::simdgroup_multiply_accumulate(out1_##C3, q1, h_t, out1_##C3); \
        } \
        threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
    }

    ASTRO_ACCUM_H_QUAD(0, 1, 2, 3, 0)
    ASTRO_ACCUM_H_QUAD(4, 5, 6, 7, 1)
    ASTRO_ACCUM_H_QUAD(8, 9, 10, 11, 2)
    ASTRO_ACCUM_H_QUAD(12, 13, 14, 15, 3)
#undef ASTRO_ACCUM_H_QUAD

    const float gamma_row0 = sram.active.chunk_gammas_sram[row_base + fm];
    const float gamma_row1 = sram.active.chunk_gammas_sram[row_base + 8 + fm];

#define ASTRO_SCALE_GAMMA(C) \
    out0_##C.thread_elements()[0] *= gamma_row0; \
    out0_##C.thread_elements()[1] *= gamma_row0; \
    out1_##C.thread_elements()[0] *= gamma_row1; \
    out1_##C.thread_elements()[1] *= gamma_row1;
    ASTRO_FOR_EACH_16_DV(ASTRO_SCALE_GAMMA)
#undef ASTRO_SCALE_GAMMA

    if (lane < ROW_BLOCK_SIZE) {
        float row_prod = 1.0f;
        for (int m = 1; m <= lane; ++m) {
            row_prod *= sram.active.chunk_decays[row_base + m];
        }
        my_row_scales[lane] = row_prod;
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    threadgroup InT* shared_k_kb = sram.active.shared_tile_8kb;
    threadgroup InT* shared_vp_kb = sram.active.shared_tile_8kb + (ROW_BLOCK_SIZE * Dk);

    for (int key_block = 0; key_block < SGS_PER_TG; ++key_block) {
        const int key_col_base = key_block * ROW_BLOCK_SIZE;
        const device InT* k_kb_src =
            keys + key_head_base + (size_t)(chunk_token_base + key_col_base) * key_row_stride;
        const device InT* vp_kb_src =
            corrected_values + v_prime_chunk_base + (size_t)key_col_base * (size_t)Dv;

        for (int v_idx = thread_index; v_idx < (ROW_BLOCK_SIZE * Dk) / 4; v_idx += TG_THREADS) {
            const int r = v_idx >> 5;
            const int c = (v_idx & 31) * 4;
            *(threadgroup vec<InT, 4>*)(shared_k_kb + v_idx * 4) =
                *(const device vec<InT, 4>*)(k_kb_src + (size_t)r * key_row_stride + c);
            *(threadgroup vec<InT, 4>*)(shared_vp_kb + v_idx * 4) =
                *(const device vec<InT, 4>*)(vp_kb_src + v_idx * 4);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (key_block <= row_block) {
            metal::simdgroup_float8x8 p00_f(0.0f), p01_f(0.0f), p10_f(0.0f), p11_f(0.0f);
            for (int step = 0; step < Dk / 8; ++step) {
                const int k_col = step * 8;
                metal::simdgroup_float8x8 q0, q1, k_t;
                astro_gdn_simdgroup_load_f32(q0, q_rows_ptr + 0 * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32(q1, q_rows_ptr + 8 * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32_transposed(k_t, shared_k_kb + 0 * Dk + k_col, Dk, fm, fn);
                metal::simdgroup_multiply_accumulate(p00_f, q0, k_t, p00_f);
                metal::simdgroup_multiply_accumulate(p10_f, q1, k_t, p10_f);
                astro_gdn_simdgroup_load_f32_transposed(k_t, shared_k_kb + 8 * Dk + k_col, Dk, fm, fn);
                metal::simdgroup_multiply_accumulate(p01_f, q0, k_t, p01_f);
                metal::simdgroup_multiply_accumulate(p11_f, q1, k_t, p11_f);
            }
            metal::simdgroup_store(p00_f, my_f32 + 0 * 16 + 0, 16);
            metal::simdgroup_store(p01_f, my_f32 + 0 * 16 + 8, 16);
            metal::simdgroup_store(p10_f, my_f32 + 8 * 16 + 0, 16);
            metal::simdgroup_store(p11_f, my_f32 + 8 * 16 + 8, 16);
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (key_block < row_block) {
                if (lane < ROW_BLOCK_SIZE) {
                    float col_prod = 1.0f;
                    for (int m = key_col_base + lane + 1; m <= row_base; ++m) {
                        col_prod *= sram.active.chunk_decays[m];
                    }
                    my_col_scales[lane] = col_prod;
                }
                simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                for (int base_idx = 0; base_idx < 256; base_idx += SG_THREADS) {
                    const int idx = base_idx + lane;
                    const int local_row = idx >> 4;
                    const int local_col = idx & 15;
                    my_f32[idx] = float(InT(my_f32[idx] * (my_col_scales[local_col] * my_row_scales[local_row])));
                }
            } else {
                if (lane < ROW_BLOCK_SIZE) {
                    const int local_row = lane;
                    float running_prod = 1.0f;
                    my_f32[local_row * 16 + local_row] = float(InT(my_f32[local_row * 16 + local_row]));
                    for (int local_col = local_row + 1; local_col < ROW_BLOCK_SIZE; ++local_col) {
                        my_f32[local_row * 16 + local_col] = 0.0f;
                    }
                    for (int local_col = local_row - 1; local_col >= 0; --local_col) {
                        running_prod *= sram.active.chunk_decays[row_base + local_col + 1];
                        my_f32[local_row * 16 + local_col] =
                            float(InT(my_f32[local_row * 16 + local_col] * running_prod));
                    }
                }
            }
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            metal::simdgroup_float8x8 p00, p01, p10, p11;
            astro_gdn_simdgroup_load_f32(p00, my_f32 + 0 * 16 + 0, 16, fm, fn);
            astro_gdn_simdgroup_load_f32(p01, my_f32 + 0 * 16 + 8, 16, fm, fn);
            astro_gdn_simdgroup_load_f32(p10, my_f32 + 8 * 16 + 0, 16, fm, fn);
            astro_gdn_simdgroup_load_f32(p11, my_f32 + 8 * 16 + 8, 16, fm, fn);

#define ASTRO_ACCUM_PV(C) \
            { \
                metal::simdgroup_float8x8 v_tile; \
                astro_gdn_simdgroup_load_f32(v_tile, shared_vp_kb + 0 * Dv + (C) * 8, Dv, fm, fn); \
                metal::simdgroup_multiply_accumulate(out0_##C, p00, v_tile, out0_##C); \
                metal::simdgroup_multiply_accumulate(out1_##C, p10, v_tile, out1_##C); \
                astro_gdn_simdgroup_load_f32(v_tile, shared_vp_kb + 8 * Dv + (C) * 8, Dv, fm, fn); \
                metal::simdgroup_multiply_accumulate(out0_##C, p01, v_tile, out0_##C); \
                metal::simdgroup_multiply_accumulate(out1_##C, p11, v_tile, out1_##C); \
            }
            ASTRO_FOR_EACH_16_DV(ASTRO_ACCUM_PV)
#undef ASTRO_ACCUM_PV
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // 3. Emit `[16, 128]` per simdgroup in 2 coalesced passes via `sram.out_cast_f32[row_block]` (`[16, 64]`).
    threadgroup float* my_out_cast = sram.out_cast_f32[row_block];
#define ASTRO_WRITE_OUT_HALF(C0, C1, C2, C3, C4, C5, C6, C7) \
    metal::simdgroup_store(out0_##C0, my_out_cast + 0 * 64 + 0, 64); \
    metal::simdgroup_store(out0_##C1, my_out_cast + 0 * 64 + 8, 64); \
    metal::simdgroup_store(out0_##C2, my_out_cast + 0 * 64 + 16, 64); \
    metal::simdgroup_store(out0_##C3, my_out_cast + 0 * 64 + 24, 64); \
    metal::simdgroup_store(out0_##C4, my_out_cast + 0 * 64 + 32, 64); \
    metal::simdgroup_store(out0_##C5, my_out_cast + 0 * 64 + 40, 64); \
    metal::simdgroup_store(out0_##C6, my_out_cast + 0 * 64 + 48, 64); \
    metal::simdgroup_store(out0_##C7, my_out_cast + 0 * 64 + 56, 64); \
    metal::simdgroup_store(out1_##C0, my_out_cast + 8 * 64 + 0, 64); \
    metal::simdgroup_store(out1_##C1, my_out_cast + 8 * 64 + 8, 64); \
    metal::simdgroup_store(out1_##C2, my_out_cast + 8 * 64 + 16, 64); \
    metal::simdgroup_store(out1_##C3, my_out_cast + 8 * 64 + 24, 64); \
    metal::simdgroup_store(out1_##C4, my_out_cast + 8 * 64 + 32, 64); \
    metal::simdgroup_store(out1_##C5, my_out_cast + 8 * 64 + 40, 64); \
    metal::simdgroup_store(out1_##C6, my_out_cast + 8 * 64 + 48, 64); \
    metal::simdgroup_store(out1_##C7, my_out_cast + 8 * 64 + 56, 64); \
    simdgroup_barrier(metal::mem_flags::mem_threadgroup); \
    for (int v_idx = lane; v_idx < (16 * 64) / 4; v_idx += SG_THREADS) { \
        const int local_row = v_idx >> 4; \
        const int col = (C0) * 8 + (v_idx & 15) * 4; \
        const size_t dst_offset = output_head_base \
            + (size_t)(chunk_token_base + row_base + local_row) * output_row_stride \
            + (size_t)col; \
        *(device vec<InT, 4>*)(outputs + dst_offset) = \
            vec<InT, 4>(*(const threadgroup float4*)(my_out_cast + v_idx * 4)); \
    } \
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    ASTRO_WRITE_OUT_HALF(0, 1, 2, 3, 4, 5, 6, 7)
    ASTRO_WRITE_OUT_HALF(8, 9, 10, 11, 12, 13, 14, 15)
#undef ASTRO_WRITE_OUT_HALF
#undef ASTRO_FOR_EACH_16_DV
