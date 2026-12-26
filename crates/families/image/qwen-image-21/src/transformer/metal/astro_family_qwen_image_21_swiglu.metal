// Fused vectorized SwiGLU (`silu(gated) * projected`) for Qwen-Image-2.1
// feed-forward layers (#3536).
//
// Replaces 3 separate elementwise kernels (`sigmoid` -> `multiply` -> `multiply`,
// 768 MiB DRAM traffic per block at 1024x1024) with one `vec<T, 4>` pass (288 MiB),
// matching `runtime.silu(&gated)` followed by `runtime.multiply` bit-for-bit.
//
// @input gated T
// @input projected T
// @input vec4_count int32_t always-small
// @output combined T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float
// @contract qwen-image-21 transformer::fused_kernels::fused_kernels_tests
// @probe none, uses only standard Metal exp and vector loads

    const uint vec_index = thread_position_in_grid.x;
    if (vec_index >= uint(vec4_count[0])) {
        return;
    }

    const device vec<T, 4>* gate_vec = reinterpret_cast<const device vec<T, 4>*>(gated);
    const device vec<T, 4>* proj_vec = reinterpret_cast<const device vec<T, 4>*>(projected);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(combined);

    const float4 g = float4(gate_vec[vec_index]);
    const vec<T, 4> p = proj_vec[vec_index];

    const float y0 = 1.0f / (1.0f + metal::exp(-metal::abs(g.x)));
    const float y1 = 1.0f / (1.0f + metal::exp(-metal::abs(g.y)));
    const float y2 = 1.0f / (1.0f + metal::exp(-metal::abs(g.z)));
    const float y3 = 1.0f / (1.0f + metal::exp(-metal::abs(g.w)));

    const T s0 = T(g.x * (g.x < 0.0f ? 1.0f - y0 : y0));
    const T s1 = T(g.y * (g.y < 0.0f ? 1.0f - y1 : y1));
    const T s2 = T(g.z * (g.z < 0.0f ? 1.0f - y2 : y2));
    const T s3 = T(g.w * (g.w < 0.0f ? 1.0f - y3 : y3));

    dst_vec[vec_index] = vec<T, 4>(
        T(float(s0) * float(p.x)),
        T(float(s1) * float(p.y)),
        T(float(s2) * float(p.z)),
        T(float(s3) * float(p.w)));
