// SPDX-License-Identifier: Apache-2.0
//
// Shared zero-alloca register-to-register M5 NAX helpers for multi-row
// hyper-connection decode kernels (`hc_decode_down_splitk_nax` and
// `hc_decode_up_mix_nax`, #3702).
//
// Adapts Apple MLX's `affine_qmv_nax` K-permuted register layout on top of
// public `mpp::tensor_ops::matmul2d(16, 32, 16)`: each simdgroup lane reads
// contiguous weight chunks inside one quantization group (`GS >= 32`), unpacks
// directly into `ct_b` registers, and runs register-to-register NAX MMAs with
// zero threadgroup weight staging, zero K-loop barriers, and 0 B `-O2` array
// `alloca`. For 8-bit weights, the `BK = 128` step splits into two 16-byte
// `uint4` halves (`64` elements each) to halve live weight & activation GPRs
// and preserve high Apple GPU occupancy.
//
// Attribution: K-permuted register-NAX layout adapted from Apple MLX
// `quantized_nax.h` / `steel/gemm/nax.h` (MIT).

using namespace metal;

__attribute__((always_inline)) inline short2 astro_hc_nax_coord(ushort simd_lane_id) {
    const short qid = short(simd_lane_id >> 2);
    const short fm = short((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = short(((qid & 2) | (simd_lane_id & 1)) * 4);
    return short2(fn, fm);
}

template <typename T>
struct AstroHcNaxActHalf {
    vec<T, 8> v0;
    vec<T, 8> v1;
};

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_load_act_half_device(
    const device T* src,
    thread AstroHcNaxActHalf<T>& dst
) {
    dst.v0 = *(const device vec<T, 8>*)(src + 0);
    dst.v1 = *(const device vec<T, 8>*)(src + 8);
}

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_load_act_half_tg(
    const threadgroup T* src,
    thread AstroHcNaxActHalf<T>& dst
) {
    dst.v0 = *(const threadgroup vec<T, 8>*)(src + 0);
    dst.v1 = *(const threadgroup vec<T, 8>*)(src + 8);
}

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_zero_act_half(
    thread AstroHcNaxActHalf<T>& dst
) {
    const vec<T, 8> z = vec<T, 8>(T(0.0f));
    dst.v0 = z;
    dst.v1 = z;
}

template <int F_LOCAL, typename T>
__attribute__((always_inline)) inline vec<T, 4> astro_hc_nax_act_half_quad(
    thread const AstroHcNaxActHalf<T>& src
) {
    if constexpr (F_LOCAL == 0) {
        return vec<T, 4>(src.v0[0], src.v0[1], src.v0[2], src.v0[3]);
    } else if constexpr (F_LOCAL == 1) {
        return vec<T, 4>(src.v0[4], src.v0[5], src.v0[6], src.v0[7]);
    } else if constexpr (F_LOCAL == 2) {
        return vec<T, 4>(src.v1[0], src.v1[1], src.v1[2], src.v1[3]);
    } else {
        return vec<T, 4>(src.v1[4], src.v1[5], src.v1[6], src.v1[7]);
    }
}

template <typename T>
struct AstroHcNaxActRow {
    AstroHcNaxActHalf<T> lo;
    AstroHcNaxActHalf<T> hi;
};

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_load_act_device(
    const device T* src,
    thread AstroHcNaxActRow<T>& dst
) {
    astro_hc_nax_load_act_half_device(src + 0, dst.lo);
    astro_hc_nax_load_act_half_device(src + 16, dst.hi);
}

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_load_act_tg(
    const threadgroup T* src,
    thread AstroHcNaxActRow<T>& dst
) {
    astro_hc_nax_load_act_half_tg(src + 0, dst.lo);
    astro_hc_nax_load_act_half_tg(src + 16, dst.hi);
}

template <typename T>
__attribute__((always_inline)) inline void astro_hc_nax_zero_act(
    thread AstroHcNaxActRow<T>& dst
) {
    astro_hc_nax_zero_act_half(dst.lo);
    astro_hc_nax_zero_act_half(dst.hi);
}

template <int F, typename T>
__attribute__((always_inline)) inline vec<T, 4> astro_hc_nax_act_quad(
    thread const AstroHcNaxActRow<T>& src
) {
    if constexpr (F < 4) {
        return astro_hc_nax_act_half_quad<F>(src.lo);
    } else {
        return astro_hc_nax_act_half_quad<F - 4>(src.hi);
    }
}

// 16-byte half-step (16 weights) for 8-bit weights: holds only 4 uint32 GPRs
// per row instead of 8 so all 4 rows take 16 GPRs total instead of 32.
struct AstroHcNax8BitHalf {
    uint32_t w0, w1, w2, w3;
};

__attribute__((always_inline)) inline void astro_hc_nax_load_8bit_half(
    const device uint32_t* src,
    thread AstroHcNax8BitHalf& dst
) {
    const uint4 v = *(const device uint4*)(src);
    dst.w0 = v.x;
    dst.w1 = v.y;
    dst.w2 = v.z;
    dst.w3 = v.w;
}

template <int F_LOCAL>
__attribute__((always_inline)) inline uint32_t astro_hc_nax_8bit_half_word(
    thread const AstroHcNax8BitHalf& pkt
) {
    if constexpr (F_LOCAL == 0) return pkt.w0;
    else if constexpr (F_LOCAL == 1) return pkt.w1;
    else if constexpr (F_LOCAL == 2) return pkt.w2;
    else return pkt.w3;
}

template <int F_LOCAL, typename T, typename CtB>
__attribute__((always_inline)) inline void astro_hc_nax_fill_b_8bit_half(
    thread const AstroHcNax8BitHalf& pkt,
    float s,
    float b,
    bool valid,
    thread CtB& ct_b,
    int offset
) {
    if (valid) {
        const uint32_t q = astro_hc_nax_8bit_half_word<F_LOCAL>(pkt);
        ct_b[offset + 0] = static_cast<T>(s * float(q & 0xFFu) + b);
        ct_b[offset + 1] = static_cast<T>(s * float((q >> 8) & 0xFFu) + b);
        ct_b[offset + 2] = static_cast<T>(s * float((q >> 16) & 0xFFu) + b);
        ct_b[offset + 3] = static_cast<T>(s * float((q >> 24) & 0xFFu) + b);
    } else {
        ct_b[offset + 0] = T(0.0f);
        ct_b[offset + 1] = T(0.0f);
        ct_b[offset + 2] = T(0.0f);
        ct_b[offset + 3] = T(0.0f);
    }
}

template <
    int F_LOCAL,
    typename T,
    bool HAS_HI_ROWS,
    bool ALL_VALID,
    typename MmaOp,
    typename CtA,
    typename CtB,
    typename CtC>
__attribute__((always_inline)) inline void astro_hc_nax_mma_8bit_substep(
    thread const AstroHcNaxActHalf<T>& x_lo,
    thread const AstroHcNaxActHalf<T>& x_hi,
    thread const AstroHcNax8BitHalf& w00,
    thread const AstroHcNax8BitHalf& w01,
    thread const AstroHcNax8BitHalf& w10,
    thread const AstroHcNax8BitHalf& w11,
    float s00,
    float b00,
    float s01,
    float b01,
    float s10,
    float b10,
    float s11,
    float b11,
    bool valid00,
    thread MmaOp& mma_op,
    thread CtA& ct_a,
    thread CtB& ct_b,
    thread CtC& ct_c
) {
    const vec<T, 4> a_lo = astro_hc_nax_act_half_quad<F_LOCAL>(x_lo);
    ct_a[0] = a_lo[0];
    ct_a[1] = a_lo[1];
    ct_a[2] = a_lo[2];
    ct_a[3] = a_lo[3];
    if constexpr (HAS_HI_ROWS) {
        const vec<T, 4> a_hi = astro_hc_nax_act_half_quad<F_LOCAL>(x_hi);
        ct_a[4] = a_hi[0];
        ct_a[5] = a_hi[1];
        ct_a[6] = a_hi[2];
        ct_a[7] = a_hi[3];
    } else {
        ct_a[4] = T(0.0f);
        ct_a[5] = T(0.0f);
        ct_a[6] = T(0.0f);
        ct_a[7] = T(0.0f);
    }
    if constexpr (ALL_VALID) {
        astro_hc_nax_fill_b_8bit_half<F_LOCAL, T>(w00, s00, b00, true, ct_b, 0);
        astro_hc_nax_fill_b_8bit_half<F_LOCAL, T>(w01, s01, b01, true, ct_b, 4);
        astro_hc_nax_fill_b_8bit_half<F_LOCAL, T>(w10, s10, b10, true, ct_b, 8);
        astro_hc_nax_fill_b_8bit_half<F_LOCAL, T>(w11, s11, b11, true, ct_b, 12);
    } else {
        astro_hc_nax_fill_b_8bit_half<F_LOCAL, T>(w00, s00, b00, valid00, ct_b, 0);
        ct_b[4] = T(0.0f);
        ct_b[5] = T(0.0f);
        ct_b[6] = T(0.0f);
        ct_b[7] = T(0.0f);
        ct_b[8] = T(0.0f);
        ct_b[9] = T(0.0f);
        ct_b[10] = T(0.0f);
        ct_b[11] = T(0.0f);
        ct_b[12] = T(0.0f);
        ct_b[13] = T(0.0f);
        ct_b[14] = T(0.0f);
        ct_b[15] = T(0.0f);
    }
    mma_op.run(ct_a, ct_b, ct_c);
}

template <
    typename T,
    bool HAS_HI_ROWS,
    bool ALL_VALID,
    typename MmaOp,
    typename CtA,
    typename CtB,
    typename CtC>
__attribute__((always_inline)) inline void astro_hc_nax_mma_8bit_64(
    thread const AstroHcNaxActHalf<T>& x_lo,
    thread const AstroHcNaxActHalf<T>& x_hi,
    thread const AstroHcNax8BitHalf& w00,
    thread const AstroHcNax8BitHalf& w01,
    thread const AstroHcNax8BitHalf& w10,
    thread const AstroHcNax8BitHalf& w11,
    float s00,
    float b00,
    float s01,
    float b01,
    float s10,
    float b10,
    float s11,
    float b11,
    bool valid00,
    thread MmaOp& mma_op,
    thread CtA& ct_a,
    thread CtB& ct_b,
    thread CtC& ct_c
) {
    astro_hc_nax_mma_8bit_substep<0, T, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_8bit_substep<1, T, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_8bit_substep<2, T, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_8bit_substep<3, T, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
}

template <int BITS>
struct AstroHcNaxWordPacket;

template <>
struct AstroHcNaxWordPacket<4> {
    uint32_t w0, w1, w2, w3;
};

template <>
struct AstroHcNaxWordPacket<5> {
    uint32_t w0, w1, w2, w3, w4;
};

template <>
struct AstroHcNaxWordPacket<6> {
    uint32_t w0, w1, w2, w3, w4, w5;
};

template <>
struct AstroHcNaxWordPacket<8> {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
};

template <int BITS>
__attribute__((always_inline)) inline void astro_hc_nax_load_words(
    const device uint32_t* src,
    thread AstroHcNaxWordPacket<BITS>& dst
) {
    if constexpr (BITS == 4) {
        const uint4 v = *(const device uint4*)(src);
        dst.w0 = v.x;
        dst.w1 = v.y;
        dst.w2 = v.z;
        dst.w3 = v.w;
    } else if constexpr (BITS == 5) {
        dst.w0 = src[0];
        dst.w1 = src[1];
        dst.w2 = src[2];
        dst.w3 = src[3];
        dst.w4 = src[4];
    } else if constexpr (BITS == 6) {
        dst.w0 = src[0];
        dst.w1 = src[1];
        dst.w2 = src[2];
        dst.w3 = src[3];
        dst.w4 = src[4];
        dst.w5 = src[5];
    } else if constexpr (BITS == 8) {
        const uint4 v0 = *(const device uint4*)(src);
        const uint4 v1 = *(const device uint4*)(src + 4);
        dst.w0 = v0.x;
        dst.w1 = v0.y;
        dst.w2 = v0.z;
        dst.w3 = v0.w;
        dst.w4 = v1.x;
        dst.w5 = v1.y;
        dst.w6 = v1.z;
        dst.w7 = v1.w;
    }
}

template <int F, int BITS>
__attribute__((always_inline)) inline uint32_t astro_hc_nax_quad_bits(
    thread const AstroHcNaxWordPacket<BITS>& pkt
) {
    if constexpr (BITS == 8) {
        if constexpr (F == 0) return pkt.w0;
        else if constexpr (F == 1) return pkt.w1;
        else if constexpr (F == 2) return pkt.w2;
        else if constexpr (F == 3) return pkt.w3;
        else if constexpr (F == 4) return pkt.w4;
        else if constexpr (F == 5) return pkt.w5;
        else if constexpr (F == 6) return pkt.w6;
        else return pkt.w7;
    } else if constexpr (BITS == 4) {
        if constexpr (F == 0) return pkt.w0;
        else if constexpr (F == 1) return pkt.w0 >> 16;
        else if constexpr (F == 2) return pkt.w1;
        else if constexpr (F == 3) return pkt.w1 >> 16;
        else if constexpr (F == 4) return pkt.w2;
        else if constexpr (F == 5) return pkt.w2 >> 16;
        else if constexpr (F == 6) return pkt.w3;
        else return pkt.w3 >> 16;
    } else if constexpr (BITS == 5) {
        if constexpr (F == 0) return pkt.w0;
        else if constexpr (F == 1) return (pkt.w0 >> 20) | (pkt.w1 << 12);
        else if constexpr (F == 2) return pkt.w1 >> 8;
        else if constexpr (F == 3) return (pkt.w1 >> 28) | (pkt.w2 << 4);
        else if constexpr (F == 4) return (pkt.w2 >> 16) | (pkt.w3 << 16);
        else if constexpr (F == 5) return pkt.w3 >> 4;
        else if constexpr (F == 6) return (pkt.w3 >> 24) | (pkt.w4 << 8);
        else return pkt.w4 >> 12;
    } else {
        if constexpr (F == 0) return pkt.w0;
        else if constexpr (F == 1) return (pkt.w0 >> 24) | (pkt.w1 << 8);
        else if constexpr (F == 2) return (pkt.w1 >> 16) | (pkt.w2 << 16);
        else if constexpr (F == 3) return pkt.w2 >> 8;
        else if constexpr (F == 4) return pkt.w3;
        else if constexpr (F == 5) return (pkt.w3 >> 24) | (pkt.w4 << 8);
        else if constexpr (F == 6) return (pkt.w4 >> 16) | (pkt.w5 << 16);
        else return pkt.w5 >> 8;
    }
}

template <int F, typename T, int BITS, typename CtB>
__attribute__((always_inline)) inline void astro_hc_nax_fill_b_quad(
    thread const AstroHcNaxWordPacket<BITS>& pkt,
    float s,
    float b,
    bool valid,
    thread CtB& ct_b,
    int offset
) {
    if (valid) {
        constexpr uint32_t MASK = (1u << BITS) - 1u;
        const uint32_t q = astro_hc_nax_quad_bits<F, BITS>(pkt);
        ct_b[offset + 0] = static_cast<T>(s * float(q & MASK) + b);
        ct_b[offset + 1] = static_cast<T>(s * float((q >> BITS) & MASK) + b);
        ct_b[offset + 2] = static_cast<T>(s * float((q >> (2 * BITS)) & MASK) + b);
        ct_b[offset + 3] = static_cast<T>(s * float((q >> (3 * BITS)) & MASK) + b);
    } else {
        ct_b[offset + 0] = T(0.0f);
        ct_b[offset + 1] = T(0.0f);
        ct_b[offset + 2] = T(0.0f);
        ct_b[offset + 3] = T(0.0f);
    }
}

template <
    int F,
    typename T,
    int BITS,
    bool HAS_HI_ROWS,
    bool ALL_VALID,
    typename MmaOp,
    typename CtA,
    typename CtB,
    typename CtC>
__attribute__((always_inline)) inline void astro_hc_nax_mma_substep(
    thread const AstroHcNaxActRow<T>& x_lo,
    thread const AstroHcNaxActRow<T>& x_hi,
    thread const AstroHcNaxWordPacket<BITS>& w00,
    thread const AstroHcNaxWordPacket<BITS>& w01,
    thread const AstroHcNaxWordPacket<BITS>& w10,
    thread const AstroHcNaxWordPacket<BITS>& w11,
    float s00,
    float b00,
    float s01,
    float b01,
    float s10,
    float b10,
    float s11,
    float b11,
    bool valid00,
    thread MmaOp& mma_op,
    thread CtA& ct_a,
    thread CtB& ct_b,
    thread CtC& ct_c
) {
    const vec<T, 4> a_lo = astro_hc_nax_act_quad<F>(x_lo);
    ct_a[0] = a_lo[0];
    ct_a[1] = a_lo[1];
    ct_a[2] = a_lo[2];
    ct_a[3] = a_lo[3];
    if constexpr (HAS_HI_ROWS) {
        const vec<T, 4> a_hi = astro_hc_nax_act_quad<F>(x_hi);
        ct_a[4] = a_hi[0];
        ct_a[5] = a_hi[1];
        ct_a[6] = a_hi[2];
        ct_a[7] = a_hi[3];
    } else {
        ct_a[4] = T(0.0f);
        ct_a[5] = T(0.0f);
        ct_a[6] = T(0.0f);
        ct_a[7] = T(0.0f);
    }
    if constexpr (ALL_VALID) {
        astro_hc_nax_fill_b_quad<F, T, BITS>(w00, s00, b00, true, ct_b, 0);
        astro_hc_nax_fill_b_quad<F, T, BITS>(w01, s01, b01, true, ct_b, 4);
        astro_hc_nax_fill_b_quad<F, T, BITS>(w10, s10, b10, true, ct_b, 8);
        astro_hc_nax_fill_b_quad<F, T, BITS>(w11, s11, b11, true, ct_b, 12);
    } else {
        astro_hc_nax_fill_b_quad<F, T, BITS>(w00, s00, b00, valid00, ct_b, 0);
        ct_b[4] = T(0.0f);
        ct_b[5] = T(0.0f);
        ct_b[6] = T(0.0f);
        ct_b[7] = T(0.0f);
        ct_b[8] = T(0.0f);
        ct_b[9] = T(0.0f);
        ct_b[10] = T(0.0f);
        ct_b[11] = T(0.0f);
        ct_b[12] = T(0.0f);
        ct_b[13] = T(0.0f);
        ct_b[14] = T(0.0f);
        ct_b[15] = T(0.0f);
    }
    mma_op.run(ct_a, ct_b, ct_c);
}

template <
    typename T,
    int BITS,
    bool HAS_HI_ROWS,
    bool ALL_VALID,
    typename MmaOp,
    typename CtA,
    typename CtB,
    typename CtC>
__attribute__((always_inline)) inline void astro_hc_nax_mma_128(
    thread const AstroHcNaxActRow<T>& x_lo,
    thread const AstroHcNaxActRow<T>& x_hi,
    thread const AstroHcNaxWordPacket<BITS>& w00,
    thread const AstroHcNaxWordPacket<BITS>& w01,
    thread const AstroHcNaxWordPacket<BITS>& w10,
    thread const AstroHcNaxWordPacket<BITS>& w11,
    float s00,
    float b00,
    float s01,
    float b01,
    float s10,
    float b10,
    float s11,
    float b11,
    bool valid00,
    thread MmaOp& mma_op,
    thread CtA& ct_a,
    thread CtB& ct_b,
    thread CtC& ct_c
) {
    astro_hc_nax_mma_substep<0, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<1, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<2, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<3, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<4, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<5, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<6, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
    astro_hc_nax_mma_substep<7, T, BITS, HAS_HI_ROWS, ALL_VALID>(
        x_lo, x_hi, w00, w01, w10, w11, s00, b00, s01, b01, s10, b10, s11, b11, valid00,
        mma_op, ct_a, ct_b, ct_c
    );
}
