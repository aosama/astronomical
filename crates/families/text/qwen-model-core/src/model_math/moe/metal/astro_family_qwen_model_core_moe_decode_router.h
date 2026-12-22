// SPDX-License-Identifier: Apache-2.0
//
// Shared Metal helpers for fused MoE router GEMV, block softmax, and top-k
// expert selection across 1..16 decode and speculative verification rows.
//
// Attribution: adapted from Apple MLX (`gemv.h`, `softmax.h`, MIT License) and
// oMLX (`omlx/patches/qwen35_moe_router.py`, Apache-2.0 License).

using namespace metal;

template <typename T, int K, int R>
METAL_FUNC void astro_router_gemv_rows(
    const device T* mat,
    const device T* x,
    uint lane,
    thread float* result
) {
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++) {
        result[r] = 0.0f;
    }
    for (int i = 0; i < K / 128; i++) {
        const int bn = int(lane) * 4 + i * 128;
        const float4 v_coeff = float4(*(const device vec<T, 4>*)(x + bn));
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; r++) {
            const device T* wl = mat + size_t(r) * size_t(K) + bn;
            const vec<T, 4> inter = *(const device vec<T, 4>*)wl;
            result[r] += float(inter[0]) * v_coeff[0];
            result[r] += float(inter[1]) * v_coeff[1];
            result[r] += float(inter[2]) * v_coeff[2];
            result[r] += float(inter[3]) * v_coeff[3];
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; r++) {
        _Pragma("clang loop unroll(full)")
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            result[r] += simd_shuffle_down(result[r], sn);
        }
    }
}

template <typename T, int TOPK, int NORMALIZE>
METAL_FUNC void astro_router_topk_store(
    thread const float* sel_p,
    thread const uint* sel_i,
    uint lane,
    device uint32_t* indices,
    device T* scores
) {
    if (lane == 0) {
        if constexpr (NORMALIZE == 1) {
            float total = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(TOPK); ++j) {
                total += sel_p[j];
            }
            const float denom = float(static_cast<T>(total));
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(TOPK); ++j) {
                indices[j] = sel_i[j];
                scores[j] = static_cast<T>(sel_p[j] / denom);
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(TOPK); ++j) {
                indices[j] = sel_i[j];
                scores[j] = static_cast<T>(sel_p[j]);
            }
        }
    }
}

template <typename T, int NE>
METAL_FUNC void astro_router_softmax_row(
    const device T* logits,
    uint lane,
    thread float* vals
) {
    constexpr int S = NE / 128;
    float ld[S][4];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < S; s++) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; i++) {
            ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
        }
    }
    float lane_max = -metal::numeric_limits<float>::infinity();
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < S; s++) {
        float m = -metal::numeric_limits<float>::max();
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; i++) {
            m = (m < ld[s][i]) ? ld[s][i] : m;
        }
        m = simd_max(m);
        lane_max = (int(lane) == s) ? m : lane_max;
    }
    const float maxval = simd_max(lane_max);
    float lane_sum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < S; s++) {
        float n = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; i++) {
            const float e = metal::fast::exp(ld[s][i] - maxval);
            ld[s][i] = e;
            n += e;
        }
        n = simd_sum(n);
        lane_sum = (int(lane) == s) ? n : lane_sum;
    }
    const float normalizer = 1.0f / simd_sum(lane_sum);
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < S; s++) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; i++) {
            vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
        }
    }
}

template <typename T, int NE>
struct astro_router_topk {
    enum : uint { PER = uint(NE) / 32 };

    static METAL_FUNC void select(
        thread const float* vals,
        thread bool* taken,
        uint lane,
        thread float& p,
        thread uint& idx
    ) {
        float best = -INFINITY;
        uint best_i = uint(NE);
        uint best_k = 0;
        for (uint k = 0; k < PER; ++k) {
            if (!taken[k] && vals[k] >= best) {
                best = vals[k];
                best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
                best_k = k;
            }
        }
        float gbest = simd_max(best);
        uint cand = (best == gbest) ? best_i : 0u;
        uint gbest_i = simd_max(cand);
        if (best == gbest && best_i == gbest_i) {
            taken[best_k] = true;
        }
        p = gbest;
        idx = gbest_i;
    }

    static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
        float vals[PER];
        astro_router_softmax_row<T, NE>(logits, lane, vals);
        bool taken[PER];
        for (uint k = 0; k < PER; ++k) {
            taken[k] = false;
        }
        float p = 0.0f;
        uint idx = uint(NE);
        for (int j = 0; j <= n; ++j) {
            select(vals, taken, lane, p, idx);
        }
        return idx;
    }

    template <int TOPK, int NORMALIZE>
    static METAL_FUNC void write(
        const device T* logits,
        uint lane,
        device uint32_t* indices,
        device T* scores
    ) {
        float vals[PER];
        astro_router_softmax_row<T, NE>(logits, lane, vals);
        bool taken[PER];
        for (uint k = 0; k < PER; ++k) {
            taken[k] = false;
        }
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            select(vals, taken, lane, sel_p[j], sel_i[j]);
        }
        astro_router_topk_store<T, TOPK, NORMALIZE>(sel_p, sel_i, lane, indices, scores);
    }
};

// Packed uint32 top-K specialization for non-negative bf16 softmax scores:
// key = (((bf16_bits + 1) << 16) | expert), where `+ 1` separates `+0.0` from
// NaN sentinel `0u` and placing `expert` in the low 16 bits preserves MLX
// argpartition's higher-expert tie-breaking under `simd_max`. Keeping each
// lane's top-3 keys in registers avoids rescanning all `PER` keys on every
// pick and refills `top_keys` whenever a single lane supplies 3 winners.
template <int NE>
struct astro_router_topk<bfloat16_t, NE> {
    static_assert(NE <= 65536, "packed 16-bit expert index requires NE <= 65536");
    enum : uint { PER = uint(NE) / 32 };

    static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
        float vals[PER];
        astro_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PER; ++k) {
            const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
            key[k] = metal::isnan(vals[k])
                ? 0u
                : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
        }
    }

    static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* top_keys) {
        uint a = 0u, b = 0u, c = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PER; ++k) {
            const uint v = key[k] < below ? key[k] : 0u;
            const bool ga = v > a, gb = v > b, gc = v > c;
            c = gb ? b : (gc ? v : c);
            b = ga ? a : (gb ? v : b);
            a = ga ? v : a;
        }
        top_keys[0] = a;
        top_keys[1] = b;
        top_keys[2] = c;
    }

    static METAL_FUNC uint step(
        thread const uint* key,
        thread uint* top_keys,
        thread int& remaining_top_keys
    ) {
        const uint sel = simd_max(top_keys[0]);
        if (sel != 0u && top_keys[0] == sel) {
            top_keys[0] = top_keys[1];
            top_keys[1] = top_keys[2];
            top_keys[2] = 0u;
            if (--remaining_top_keys == 0) {
                top3(key, sel, top_keys);
                remaining_top_keys = 3;
            }
        }
        return sel;
    }

    static METAL_FUNC uint nth(const device bfloat16_t* logits, uint lane, int n) {
        uint key[PER];
        keys(logits, lane, key);
        uint top_keys[3];
        top3(key, 0xffffffffu, top_keys);
        int remaining_top_keys = 3;
        uint sel = 0u;
        for (int j = 0; j <= n; ++j) {
            sel = step(key, top_keys, remaining_top_keys);
        }
        return sel == 0u ? uint(NE) : (sel & 0xffffu);
    }

    template <int TOPK, int NORMALIZE>
    static METAL_FUNC void write(
        const device bfloat16_t* logits,
        uint lane,
        device uint32_t* indices,
        device bfloat16_t* scores
    ) {
        uint key[PER];
        keys(logits, lane, key);
        uint top_keys[3];
        top3(key, 0xffffffffu, top_keys);
        int remaining_top_keys = 3;
        float sel_p[TOPK];
        uint sel_i[TOPK];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < TOPK; ++j) {
            const uint sel = step(key, top_keys, remaining_top_keys);
            sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
        }
        astro_router_topk_store<bfloat16_t, TOPK, NORMALIZE>(sel_p, sel_i, lane, indices, scores);
    }
};
