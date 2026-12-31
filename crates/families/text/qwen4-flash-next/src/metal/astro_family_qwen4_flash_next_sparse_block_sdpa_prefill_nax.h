// Register-to-register M5 NAX matrix-unit fragment helpers for
// `astro_family_qwen4_flash_next_sparse_block_sdpa_prefill_nax.metal`
// (`D = 256`, `D_SPLITS = 4` -> `D_SLICE = 64`, `TDh = 4` 16x16 fragments).
//
// Why this header exists:
// - Keeps `Q` fragments and `O` accumulators in explicit named vector members
//   (`f0..f3`) so Metal Clang `-O2` emits `0 B` of thread-memory `alloca` and
//   keeps `Q + O` at 48 GPRs/thread (2x higher occupancy than `D_SPLITS = 2`).
// - Loads scattered K and V blocks directly from `key_slab` / `value_slab` into
//   16x16 NAX register fragments using 4 physical row pointers per lane,
//   eliminating `16 KiB` of `staged_tile` threadgroup SRAM and 4 of 6 barriers.

#pragma once

#include <metal_simdgroup>
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <typename T>
struct AstroSparseNaxSlice4 {
    metal::vec<T, 8> f0;
    metal::vec<T, 8> f1;
    metal::vec<T, 8> f2;
    metal::vec<T, 8> f3;
};

template <typename T>
inline void astro_sparse_nax_zero_slice(thread AstroSparseNaxSlice4<T>& slice) {
    const metal::vec<T, 8> zero_vec = metal::vec<T, 8>(T(0.0f));
    slice.f0 = zero_vec;
    slice.f1 = zero_vec;
    slice.f2 = zero_vec;
    slice.f3 = zero_vec;
}

template <typename T>
inline metal::vec<T, 8> astro_sparse_nax_load_pair_vec4(
    const device T* row_a,
    const device T* row_b,
    const bool valid_a,
    const bool valid_b,
    const int col_offset) {
    const metal::vec<T, 4> lo = valid_a
        ? *(const device metal::vec<T, 4>*)(row_a + col_offset)
        : metal::vec<T, 4>(T(0.0f));
    const metal::vec<T, 4> hi = valid_b
        ? *(const device metal::vec<T, 4>*)(row_b + col_offset)
        : metal::vec<T, 4>(T(0.0f));
    return metal::vec<T, 8>(lo, hi);
}

template <typename T>
inline metal::vec<T, 8> astro_sparse_nax_load_pair_vec4_valid(
    const device T* row_a,
    const device T* row_b,
    const int col_offset) {
    return metal::vec<T, 8>(
        *(const device metal::vec<T, 4>*)(row_a + col_offset),
        *(const device metal::vec<T, 4>*)(row_b + col_offset));
}

template <typename T>
inline void astro_sparse_nax_load_q_slice(
    thread AstroSparseNaxSlice4<T>& q_slice,
    const device T* qa_ptr,
    const device T* qb_ptr,
    const bool has_qa,
    const bool has_qb) {
    q_slice.f0 = astro_sparse_nax_load_pair_vec4(qa_ptr, qb_ptr, has_qa, has_qb, 0);
    q_slice.f1 = astro_sparse_nax_load_pair_vec4(qa_ptr, qb_ptr, has_qa, has_qb, 16);
    q_slice.f2 = astro_sparse_nax_load_pair_vec4(qa_ptr, qb_ptr, has_qa, has_qb, 32);
    q_slice.f3 = astro_sparse_nax_load_pair_vec4(qa_ptr, qb_ptr, has_qa, has_qb, 48);
}

template <bool TRANSPOSE_B, typename AType, typename BType>
inline void astro_sparse_nax_mma(
    thread metal::vec<float, 8>& acc0,
    thread metal::vec<float, 8>& acc1,
    const thread metal::vec<AType, 8>& left_frag,
    const thread metal::vec<BType, 8>& right_frag0,
    const thread metal::vec<BType, 8>& right_frag1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        false,
        TRANSPOSE_B,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma unroll
    for (short element = 0; element < 8; ++element) {
        ct_a[element] = left_frag[element];
        ct_b[element] = right_frag0[element];
        ct_b[8 + element] = right_frag1[element];
        ct_c[element] = acc0[element];
        ct_c[8 + element] = acc1[element];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    #pragma unroll
    for (short element = 0; element < 8; ++element) {
        acc0[element] = ct_c[element];
        acc1[element] = ct_c[8 + element];
    }
}

template <typename T>
inline void astro_sparse_nax_qk_step_valid(
    thread metal::vec<float, 8>& s0,
    thread metal::vec<float, 8>& s1,
    const thread metal::vec<T, 8>& q_frag,
    const device T* k0,
    const device T* k1,
    const device T* k2,
    const device T* k3,
    const int col_offset) {
    const metal::vec<T, 8> kf0 = astro_sparse_nax_load_pair_vec4_valid(k0, k1, col_offset);
    const metal::vec<T, 8> kf1 = astro_sparse_nax_load_pair_vec4_valid(k2, k3, col_offset);
    astro_sparse_nax_mma<true>(s0, s1, q_frag, kf0, kf1);
}

template <typename T>
inline void astro_sparse_nax_qk_step_guarded(
    thread metal::vec<float, 8>& s0,
    thread metal::vec<float, 8>& s1,
    const thread metal::vec<T, 8>& q_frag,
    const device T* k0,
    const device T* k1,
    const device T* k2,
    const device T* k3,
    const bool v0,
    const bool v1,
    const bool v2,
    const bool v3,
    const int col_offset) {
    const metal::vec<T, 8> kf0 = astro_sparse_nax_load_pair_vec4(k0, k1, v0, v1, col_offset);
    const metal::vec<T, 8> kf1 = astro_sparse_nax_load_pair_vec4(k2, k3, v2, v3, col_offset);
    astro_sparse_nax_mma<true>(s0, s1, q_frag, kf0, kf1);
}

template <typename T>
inline void astro_sparse_nax_score_slice_valid(
    thread metal::vec<float, 8>& s0,
    thread metal::vec<float, 8>& s1,
    const thread AstroSparseNaxSlice4<T>& q_slice,
    const device T* k0,
    const device T* k1,
    const device T* k2,
    const device T* k3) {
    astro_sparse_nax_qk_step_valid(s0, s1, q_slice.f0, k0, k1, k2, k3, 0);
    astro_sparse_nax_qk_step_valid(s0, s1, q_slice.f1, k0, k1, k2, k3, 16);
    astro_sparse_nax_qk_step_valid(s0, s1, q_slice.f2, k0, k1, k2, k3, 32);
    astro_sparse_nax_qk_step_valid(s0, s1, q_slice.f3, k0, k1, k2, k3, 48);
}

template <typename T>
inline void astro_sparse_nax_score_slice_guarded(
    thread metal::vec<float, 8>& s0,
    thread metal::vec<float, 8>& s1,
    const thread AstroSparseNaxSlice4<T>& q_slice,
    const device T* k0,
    const device T* k1,
    const device T* k2,
    const device T* k3,
    const bool v0,
    const bool v1,
    const bool v2,
    const bool v3) {
    astro_sparse_nax_qk_step_guarded(s0, s1, q_slice.f0, k0, k1, k2, k3, v0, v1, v2, v3, 0);
    astro_sparse_nax_qk_step_guarded(s0, s1, q_slice.f1, k0, k1, k2, k3, v0, v1, v2, v3, 16);
    astro_sparse_nax_qk_step_guarded(s0, s1, q_slice.f2, k0, k1, k2, k3, v0, v1, v2, v3, 32);
    astro_sparse_nax_qk_step_guarded(s0, s1, q_slice.f3, k0, k1, k2, k3, v0, v1, v2, v3, 48);
}

inline void astro_sparse_nax_rescale_frag(
    thread metal::vec<float, 8>& frag,
    const float first_scale,
    const float second_scale) {
    frag[0] *= first_scale;
    frag[1] *= first_scale;
    frag[2] *= first_scale;
    frag[3] *= first_scale;
    frag[4] *= second_scale;
    frag[5] *= second_scale;
    frag[6] *= second_scale;
    frag[7] *= second_scale;
}

inline void astro_sparse_nax_rescale_slice(
    thread AstroSparseNaxSlice4<float>& o_slice,
    const float first_scale,
    const float second_scale) {
    astro_sparse_nax_rescale_frag(o_slice.f0, first_scale, second_scale);
    astro_sparse_nax_rescale_frag(o_slice.f1, first_scale, second_scale);
    astro_sparse_nax_rescale_frag(o_slice.f2, first_scale, second_scale);
    astro_sparse_nax_rescale_frag(o_slice.f3, first_scale, second_scale);
}

template <typename ProbT, typename T>
inline void astro_sparse_nax_pv_half_valid(
    thread AstroSparseNaxSlice4<float>& o_slice,
    const thread metal::vec<ProbT, 8>& p_frag,
    const device T* v_a,
    const device T* v_b) {
    const metal::vec<T, 8> vf0 = astro_sparse_nax_load_pair_vec4_valid(v_a, v_b, 0);
    const metal::vec<T, 8> vf1 = astro_sparse_nax_load_pair_vec4_valid(v_a, v_b, 16);
    astro_sparse_nax_mma<false>(o_slice.f0, o_slice.f1, p_frag, vf0, vf1);
    const metal::vec<T, 8> vf2 = astro_sparse_nax_load_pair_vec4_valid(v_a, v_b, 32);
    const metal::vec<T, 8> vf3 = astro_sparse_nax_load_pair_vec4_valid(v_a, v_b, 48);
    astro_sparse_nax_mma<false>(o_slice.f2, o_slice.f3, p_frag, vf2, vf3);
}

template <typename ProbT, typename T>
inline void astro_sparse_nax_pv_half_guarded(
    thread AstroSparseNaxSlice4<float>& o_slice,
    const thread metal::vec<ProbT, 8>& p_frag,
    const device T* v_a,
    const device T* v_b,
    const bool ok_a,
    const bool ok_b) {
    const metal::vec<T, 8> vf0 = astro_sparse_nax_load_pair_vec4(v_a, v_b, ok_a, ok_b, 0);
    const metal::vec<T, 8> vf1 = astro_sparse_nax_load_pair_vec4(v_a, v_b, ok_a, ok_b, 16);
    astro_sparse_nax_mma<false>(o_slice.f0, o_slice.f1, p_frag, vf0, vf1);
    const metal::vec<T, 8> vf2 = astro_sparse_nax_load_pair_vec4(v_a, v_b, ok_a, ok_b, 32);
    const metal::vec<T, 8> vf3 = astro_sparse_nax_load_pair_vec4(v_a, v_b, ok_a, ok_b, 48);
    astro_sparse_nax_mma<false>(o_slice.f2, o_slice.f3, p_frag, vf2, vf3);
}

template <typename T>
inline void astro_sparse_nax_store_frag(
    const thread metal::vec<float, 8>& frag,
    device T* oa_ptr,
    device T* ob_ptr,
    const bool has_qa,
    const bool has_qb,
    const float first_inv,
    const float second_inv,
    const int col_offset) {
    if (has_qa) {
        *(device metal::vec<T, 4>*)(oa_ptr + col_offset) = metal::vec<T, 4>(
            T(frag[0] * first_inv),
            T(frag[1] * first_inv),
            T(frag[2] * first_inv),
            T(frag[3] * first_inv));
    }
    if (has_qb) {
        *(device metal::vec<T, 4>*)(ob_ptr + col_offset) = metal::vec<T, 4>(
            T(frag[4] * second_inv),
            T(frag[5] * second_inv),
            T(frag[6] * second_inv),
            T(frag[7] * second_inv));
    }
}

template <typename T>
inline void astro_sparse_nax_store_o_slice(
    const thread AstroSparseNaxSlice4<float>& o_slice,
    device T* oa_ptr,
    device T* ob_ptr,
    const bool has_qa,
    const bool has_qb,
    const float first_inv,
    const float second_inv) {
    astro_sparse_nax_store_frag(o_slice.f0, oa_ptr, ob_ptr, has_qa, has_qb, first_inv, second_inv, 0);
    astro_sparse_nax_store_frag(o_slice.f1, oa_ptr, ob_ptr, has_qa, has_qb, first_inv, second_inv, 16);
    astro_sparse_nax_store_frag(o_slice.f2, oa_ptr, ob_ptr, has_qa, has_qb, first_inv, second_inv, 32);
    astro_sparse_nax_store_frag(o_slice.f3, oa_ptr, ob_ptr, has_qa, has_qb, first_inv, second_inv, 48);
}
