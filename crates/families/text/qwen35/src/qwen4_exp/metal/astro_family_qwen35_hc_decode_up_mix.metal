// SPDX-License-Identifier: Apache-2.0
// Fused Launch 2 of Qwen4 / Flash-Next hyper-connection decode & verify:
// combines K-split partial sums for `mix_down` (applying `silu(v / HC)`) and
// `write_back` (applying `2 * sigmoid(v / HC)`), computes quantized `mix_up`
// in chunk-parallel threadgroup memory, and reduces weighted streams via
// `simd_shuffle_down` into the single `[rows, H]` block input.
//
// Attribution: adapted from oMLX `mlx_vlm/models/qwen4_exp/hc_fused.py`
// (Apache-2.0) and Apple MLX `quantized.h` (MIT).
//
// @header astro_family_qwen35_hc_decode.h
// @input xn T
// @input parts float
// @input up_w uint32_t
// @input up_s T
// @input up_b T
// @output mixed T
// @output inj T
// @template T typename
// @template BITS_U int
// @template GS_U int
// @template K int
// @template R int
// @template HC int
// @template H int
// @template INJ int
// @template NO int
// @template TGS int
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 NO=32 TGS=320
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 NO=128 TGS=320
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=0 NO=32 TGS=320
// @compile-with T=bfloat16_t BITS_U=4 GS_U=64 K=10240 R=256 HC=4 H=2560 INJ=1 NO=32 TGS=320
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    constexpr int PF = astro_hc_pack_factor<BITS_U>();
    constexpr int BP = astro_hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = int(threadgroup_position_in_grid.z);
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3u);
    const int h = h0 + int(t >> 2u);
    const int n = s * H + h;
    const float xnv = int(t) < NO ? float(xn[size_t(r) * size_t(K) + size_t(n)]) : 0.0f;
    const device float* pp = parts + size_t(r) * size_t(KS) * size_t(PR);
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = static_cast<T>(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = (INJ != 0) && (threadgroup_position_in_grid.y == 0) && (int(t) < HC);
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = astro_hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + (j % HB);
            const device uint8_t* w = (const device uint8_t*)up_w + size_t(nj) * size_t(ROW_BYTES);
            const float sc = float(up_s[size_t(nj) * size_t(GROUPS_R) + size_t(gq)]);
            const float bi = float(up_b[size_t(nj) * size_t(GROUPS_R) + size_t(gq)]);
            q[j * NCP + c] = astro_hc_qdot<CH, BITS_U>(w + size_t(e * BP / PF), xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) {
        return;
    }
    const threadgroup float* qp = q + (s * HB + int(t >> 2u)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    const float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) {
        mixed[size_t(r) * size_t(H) + size_t(h)] = static_cast<T>(v / float(HC));
    }
    if (inj_thread) {
        inj[size_t(r) * size_t(HC) + size_t(t)] = injv;
    }
