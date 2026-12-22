// SPDX-License-Identifier: Apache-2.0
// Fused Launch 1 of Qwen4 / Flash-Next hyper-connection decode & verify WITH
// pending residual write-back folded in: applies `lanes + branch * gate` into
// `y_out` while computing grouped float32 RMS norm and K-split quantized
// down/inject partial projections in one Metal launch.
//
// Attribution: adapted from oMLX `mlx_vlm/models/qwen4_exp/hc_fused.py`
// (Apache-2.0) and Apple MLX `quantized.h` (MIT).
//
// @header astro_family_qwen4_flash_next_hc_decode.h
// @input x T
// @input branch T
// @input gate T
// @input norm_scale float
// @input down_w uint32_t
// @input down_s T
// @input down_b T
// @input inject_w uint32_t
// @input inject_s T
// @input inject_b T
// @output y_out T
// @output xn T
// @output parts float
// @template T typename
// @template BITS_D int
// @template BITS_I int
// @template GS_D int
// @template GS_I int
// @template K int
// @template H int
// @template R int
// @template HC int
// @template INJ int
// @template INJ_ROW_OFFSET int
// @template RPS int
// @define EPSILON
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 H=2048 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 RPS=1 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 H=2048 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 RPS=2 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 H=2048 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 RPS=4 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 H=2048 R=256 HC=4 INJ=0 INJ_ROW_OFFSET=0 RPS=1 EPSILON=1.000000000e-06f
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    // Dispatch `row` on the faster-varying `grid.y` axis and `(s, g)` on `grid.z`
    // so all verify rows sharing one 64 KB `down_w` tile execute together and hit L2.
    const uint row = threadgroup_position_in_grid.y;
    const uint gz = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gz & 3u;
    const uint g = gz >> 2u;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = size_t(row) * size_t(K) + size_t(s) * size_t(H);
    const device float* wp = norm_scale + size_t(s) * size_t(H);
    float wv[PER];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < PER; ++i) {
        const int k = int(t) + i * 256;
        wv[i] = (k < H) ? wp[k] : 0.0f;
    }
    const device T* bq = branch + size_t(row) * size_t(H);
    const T g_s = gate[size_t(row) * size_t(HC) + size_t(s)];
    float ss = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < PER; ++i) {
        const int k = int(t) + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T injected = bq[k] * g_s;
            const T y = x[base + size_t(k)] + injected;
            if (i == int(g)) {
                y_mine = y;
            }
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) {
        npart[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 8; ++i) {
        tot += npart[i];
    }
    const float inv = metal::rsqrt(tot / float(H) + float(EPSILON));
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < PER; ++i) {
        const int k = int(t) + i * 256;
        if (k < H) {
            const T y = static_cast<T>((v[i] * inv) * wv[i]);
            xs[k] = y;
            if (i == int(g)) {
                n_mine = y;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* pp = parts + (size_t(row) * size_t(KS) + size_t(s)) * size_t(PR);
    astro_hc_down_and_inject_slice<T, BITS_D, BITS_I, GS_D, GS_I, K, H, R, HC, INJ, INJ_ROW_OFFSET, RPS>(
        xs, down_w, down_s, down_b, inject_w, inject_s, inject_b, pp, g, s, sg, lane
    );
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + size_t(t) + size_t(g) * 256u;
        xn[at] = n_mine;
        y_out[at] = y_mine;
    }
