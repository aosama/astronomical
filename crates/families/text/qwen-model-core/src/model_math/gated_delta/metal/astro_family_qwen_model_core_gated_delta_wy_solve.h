#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

// Apple M1 (Apple7), M2 (Apple8), and paravirtual Metal 3 GPUs lack native
// hardware `simdgroup_bfloat8x8` MMA. Widen `InT` (`bfloat16_t` or `float16_t`)
// directly into `metal::simdgroup_float8x8` via Apple GPU's 8x8 lane coordinate
// layout (`fm`/`fn`) so Metal 3 chunkwise kernels emit zero `bfloat16_t` MMA
// ops and zero stack allocas across M1-M5.
inline int astro_gdn_simdgroup_lane_row(const int lane) {
    const int qid = lane >> 2;
    return (qid & 4) + ((lane >> 1) & 3);
}

inline int astro_gdn_simdgroup_lane_col(const int lane) {
    const int qid = lane >> 2;
    return ((qid & 2) << 1) + ((lane & 1) << 1);
}

inline ushort astro_gdn_simdgroup_transpose_lane0(const int fm, const int fn) {
    return ushort(((fn & 4) << 2) | ((fm & 4) << 1) | ((fn & 3) << 1) | ((fm & 2) >> 1));
}

// Transposes an 8x8 `simdgroup_float8x8` tile purely in registers across the
// 32 lanes of a simdgroup using Apple GPU's 8x8 lane coordinate bijection.
inline void astro_gdn_simdgroup_transpose_f32(
    thread metal::simdgroup_float8x8& dst,
    const thread metal::simdgroup_float8x8& src,
    const ushort lane0,
    const ushort lane1,
    const bool pick_odd
) {
    const float e0_0 = metal::simd_shuffle(src.thread_elements()[0], lane0);
    const float e1_0 = metal::simd_shuffle(src.thread_elements()[1], lane0);
    const float e0_1 = metal::simd_shuffle(src.thread_elements()[0], lane1);
    const float e1_1 = metal::simd_shuffle(src.thread_elements()[1], lane1);
    dst.thread_elements()[0] = pick_odd ? e1_0 : e0_0;
    dst.thread_elements()[1] = pick_odd ? e1_1 : e0_1;
}

inline void astro_gdn_simdgroup_multiply_f32(
    thread metal::simdgroup_float8x8& dst,
    const thread metal::simdgroup_float8x8& lhs,
    const thread metal::simdgroup_float8x8& rhs
) {
    dst = metal::simdgroup_float8x8(0.0f);
    metal::simdgroup_multiply_accumulate(dst, lhs, rhs, dst);
}

template <typename SrcPtr>
inline void astro_gdn_simdgroup_load_f32(
    thread metal::simdgroup_float8x8& mat,
    SrcPtr src,
    const size_t row_stride,
    const int fm,
    const int fn
) {
    const SrcPtr row_ptr = src + (size_t)fm * row_stride + fn;
    mat.thread_elements()[0] = float(row_ptr[0]);
    mat.thread_elements()[1] = float(row_ptr[1]);
}

template <typename SrcPtr>
inline void astro_gdn_simdgroup_load_f32_transposed(
    thread metal::simdgroup_float8x8& mat,
    SrcPtr src,
    const size_t row_stride,
    const int fm,
    const int fn
) {
    const SrcPtr col_ptr = src + (size_t)fn * row_stride + fm;
    mat.thread_elements()[0] = float(col_ptr[0]);
    mat.thread_elements()[1] = float(col_ptr[row_stride]);
}

// Stack-free blocked unit-lower-triangular inversion of `(I - (-A))` in place
// (`my_a` holds `-A_{r, c}` on strictly lower entries `r > c` and `0` on `r <= c`,
// stride `32`, `#3574, #3588`, arXiv:2605.21325).
//
// Requires Metal 3 (`<metal_simdgroup_matrix>`):
// 1. 4-way parallel 8x8 diagonal blocks across all 32 SIMD lanes in explicit
//    scalar registers `t0..t7` (`0` stack allocas, 28 unrolled FMAs).
// 2. Hardware `metal::simdgroup_float8x8` block-causal `8 -> 16 -> 32` merges
//    keeping `L_0` and `L_1` live in matrix registers across both merge stages.
inline void astro_gdn_invert_unit_lower_32x32(
    threadgroup float* my_a,
    const int lane
) {
    constexpr int HALF_CHUNK = 32;
    {
        const int diag_block = lane >> 3;
        const int local_col = lane & 7;
        const int block_base = diag_block * 8;
        const threadgroup float* diag_ptr = my_a + block_base * HALF_CHUNK + block_base;

        const float t0 = (local_col == 0) ? 1.0f : 0.0f;
        const float t1 = (local_col == 1) ? 1.0f
            : ((local_col < 1) ? (diag_ptr[1 * HALF_CHUNK + 0] * t0) : 0.0f);
        const float t2 = (local_col == 2) ? 1.0f : ((local_col < 2)
            ? metal::fma(diag_ptr[2 * HALF_CHUNK + 1], t1, diag_ptr[2 * HALF_CHUNK + 0] * t0)
            : 0.0f);
        const float t3 = (local_col == 3) ? 1.0f : ((local_col < 3)
            ? metal::fma(diag_ptr[3 * HALF_CHUNK + 2], t2,
              metal::fma(diag_ptr[3 * HALF_CHUNK + 1], t1, diag_ptr[3 * HALF_CHUNK + 0] * t0))
            : 0.0f);
        const float t4 = (local_col == 4) ? 1.0f : ((local_col < 4)
            ? metal::fma(diag_ptr[4 * HALF_CHUNK + 3], t3,
              metal::fma(diag_ptr[4 * HALF_CHUNK + 2], t2,
              metal::fma(diag_ptr[4 * HALF_CHUNK + 1], t1, diag_ptr[4 * HALF_CHUNK + 0] * t0)))
            : 0.0f);
        const float t5 = (local_col == 5) ? 1.0f : ((local_col < 5)
            ? metal::fma(diag_ptr[5 * HALF_CHUNK + 4], t4,
              metal::fma(diag_ptr[5 * HALF_CHUNK + 3], t3,
              metal::fma(diag_ptr[5 * HALF_CHUNK + 2], t2,
              metal::fma(diag_ptr[5 * HALF_CHUNK + 1], t1, diag_ptr[5 * HALF_CHUNK + 0] * t0))))
            : 0.0f);
        const float t6 = (local_col == 6) ? 1.0f : ((local_col < 6)
            ? metal::fma(diag_ptr[6 * HALF_CHUNK + 5], t5,
              metal::fma(diag_ptr[6 * HALF_CHUNK + 4], t4,
              metal::fma(diag_ptr[6 * HALF_CHUNK + 3], t3,
              metal::fma(diag_ptr[6 * HALF_CHUNK + 2], t2,
              metal::fma(diag_ptr[6 * HALF_CHUNK + 1], t1, diag_ptr[6 * HALF_CHUNK + 0] * t0)))))
            : 0.0f);
        const float t7 = (local_col == 7) ? 1.0f : (
              metal::fma(diag_ptr[7 * HALF_CHUNK + 6], t6,
              metal::fma(diag_ptr[7 * HALF_CHUNK + 5], t5,
              metal::fma(diag_ptr[7 * HALF_CHUNK + 4], t4,
              metal::fma(diag_ptr[7 * HALF_CHUNK + 3], t3,
              metal::fma(diag_ptr[7 * HALF_CHUNK + 2], t2,
              metal::fma(diag_ptr[7 * HALF_CHUNK + 1], t1, diag_ptr[7 * HALF_CHUNK + 0] * t0)))))));
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        threadgroup float* diag_out = my_a + block_base * HALF_CHUNK + block_base + local_col;
        diag_out[0 * HALF_CHUNK] = t0;
        diag_out[1 * HALF_CHUNK] = t1;
        diag_out[2 * HALF_CHUNK] = t2;
        diag_out[3 * HALF_CHUNK] = t3;
        diag_out[4 * HALF_CHUNK] = t4;
        diag_out[5 * HALF_CHUNK] = t5;
        diag_out[6 * HALF_CHUNK] = t6;
        diag_out[7 * HALF_CHUNK] = t7;
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    {
        const int fm = astro_gdn_simdgroup_lane_row(lane);
        const int fn = astro_gdn_simdgroup_lane_col(lane);
        metal::simdgroup_float8x8 d0, d1, d2, d3, sub_a, prod_tmp, t10_blk, t32_blk;
        astro_gdn_simdgroup_load_f32(d0, my_a + 0 * HALF_CHUNK + 0, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(d1, my_a + 8 * HALF_CHUNK + 8, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(sub_a, my_a + 8 * HALF_CHUNK + 0, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_multiply_f32(prod_tmp, d1, sub_a);
        astro_gdn_simdgroup_multiply_f32(t10_blk, prod_tmp, d0);
        metal::simdgroup_store(t10_blk, my_a + 8 * HALF_CHUNK + 0, HALF_CHUNK);

        astro_gdn_simdgroup_load_f32(d2, my_a + 16 * HALF_CHUNK + 16, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(d3, my_a + 24 * HALF_CHUNK + 24, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(sub_a, my_a + 24 * HALF_CHUNK + 16, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_multiply_f32(prod_tmp, d3, sub_a);
        astro_gdn_simdgroup_multiply_f32(t32_blk, prod_tmp, d2);
        metal::simdgroup_store(t32_blk, my_a + 24 * HALF_CHUNK + 16, HALF_CHUNK);

        metal::simdgroup_float8x8 n00, n01, n10, n11, m00, m01, m10, m11;
        astro_gdn_simdgroup_load_f32(n00, my_a + 16 * HALF_CHUNK + 0, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(n01, my_a + 16 * HALF_CHUNK + 8, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(n10, my_a + 24 * HALF_CHUNK + 0, HALF_CHUNK, fm, fn);
        astro_gdn_simdgroup_load_f32(n11, my_a + 24 * HALF_CHUNK + 8, HALF_CHUNK, fm, fn);

        astro_gdn_simdgroup_multiply_f32(m00, d2, n00);
        astro_gdn_simdgroup_multiply_f32(m01, d2, n01);
        astro_gdn_simdgroup_multiply_f32(m10, d3, n10);
        metal::simdgroup_multiply_accumulate(m10, t32_blk, n00, m10);
        astro_gdn_simdgroup_multiply_f32(m11, d3, n11);
        metal::simdgroup_multiply_accumulate(m11, t32_blk, n01, m11);

        astro_gdn_simdgroup_multiply_f32(prod_tmp, m00, d0);
        metal::simdgroup_multiply_accumulate(prod_tmp, m01, t10_blk, prod_tmp);
        metal::simdgroup_store(prod_tmp, my_a + 16 * HALF_CHUNK + 0, HALF_CHUNK);

        astro_gdn_simdgroup_multiply_f32(prod_tmp, m01, d1);
        metal::simdgroup_store(prod_tmp, my_a + 16 * HALF_CHUNK + 8, HALF_CHUNK);

        astro_gdn_simdgroup_multiply_f32(prod_tmp, m10, d0);
        metal::simdgroup_multiply_accumulate(prod_tmp, m11, t10_blk, prod_tmp);
        metal::simdgroup_store(prod_tmp, my_a + 24 * HALF_CHUNK + 0, HALF_CHUNK);

        astro_gdn_simdgroup_multiply_f32(prod_tmp, m11, d1);
        metal::simdgroup_store(prod_tmp, my_a + 24 * HALF_CHUNK + 8, HALF_CHUNK);
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}
