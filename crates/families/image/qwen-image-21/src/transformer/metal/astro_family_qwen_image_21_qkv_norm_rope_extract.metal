// Fused zero-copy QKV split + FP32 per-head QK RMSNorm + 3-axis adjacent-pair
// RoPE + head-major `[B, H, S, D]` transpose for Qwen-Image-2.1 step-0 Extract
// and Prefill passes (#3536).
//
// Replaces 38 unfused ops per block (~15.1 ms GPU on M5 Pro at 1024x1024) with
// one zero-SRAM, zero-barrier 32-lane SIMD launch (`1 x vec<T, 4>` per lane for
// `D = 128`) writing contiguous head-major Q, K, and V directly for FlashAttention.
//
// @input combined_qkv T
// @input norm_query T
// @input norm_key T
// @input rope_cos_pairs float
// @input rope_sin_pairs float
// @input eps float always-small
// @output rotated_queries T
// @output rotated_keys T
// @output transposed_values T
// @template T typename
// @template H int
// @template D int
// @compile-with T=bfloat16_t H=32 D=128
// @compile-with T=float H=32 D=128
// @contract qwen-image-21 transformer::fused_kernels::fused_kernels_tests
// @probe none, uses only standard Metal simd_sum

    const uint lane = thread_index_in_simdgroup;
    const uint token_index = threadgroup_position_in_grid.y;
    const uint token_count = threadgroups_per_grid.y;
    const uint batch_slot = threadgroup_position_in_grid.z;
    const uint slots_per_batch = 3u * uint(H);
    const uint batch_index = batch_slot / slots_per_batch;
    const uint head_slot = batch_slot - batch_index * slots_per_batch;

    const size_t total_qkv_cols = 3ul * size_t(H) * size_t(D);
    const size_t row_base = ((size_t)batch_index * (size_t)token_count + (size_t)token_index) * total_qkv_cols;

    if (head_slot >= 2u * uint(H)) {
        const uint value_head = head_slot - 2u * uint(H);
        const size_t src_offset = row_base + (2ul * size_t(H) + (size_t)value_head) * size_t(D);
        const size_t dst_offset = (((size_t)batch_index * size_t(H) + (size_t)value_head)
            * (size_t)token_count + (size_t)token_index) * size_t(D);
        const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(combined_qkv + src_offset);
        device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(transposed_values + dst_offset);
        dst_vec[lane] = src_vec[lane];
        return;
    }

    const bool is_query = head_slot < uint(H);
    const uint head_index = is_query ? head_slot : (head_slot - uint(H));
    const size_t src_offset = row_base + (size_t)head_slot * size_t(D);
    const size_t dst_offset = (((size_t)batch_index * size_t(H) + (size_t)head_index)
        * (size_t)token_count + (size_t)token_index) * size_t(D);

    const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(combined_qkv + src_offset);
    const device vec<T, 4>* weight_vec = reinterpret_cast<const device vec<T, 4>*>(
        is_query ? norm_query : norm_key);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(
        (is_query ? rotated_queries : rotated_keys) + dst_offset);

    const float4 x = float4(src_vec[lane]);
    const float local_sq = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
    const float inv_rms = metal::rsqrt(simd_sum(local_sq) * (1.0f / float(D)) + eps[0]);

    const vec<T, 4> w = weight_vec[lane];
    const float r0 = float(T(float(T(x.x * inv_rms)) * float(w.x)));
    const float i0 = float(T(float(T(x.y * inv_rms)) * float(w.y)));
    const float r1 = float(T(float(T(x.z * inv_rms)) * float(w.z)));
    const float i1 = float(T(float(T(x.w * inv_rms)) * float(w.w)));

    const size_t rope_pair_offset = (size_t)token_index * (size_t)(D / 2) + (size_t)(2u * lane);
    const float2 cos01 = *reinterpret_cast<const device float2*>(rope_cos_pairs + rope_pair_offset);
    const float2 sin01 = *reinterpret_cast<const device float2*>(rope_sin_pairs + rope_pair_offset);

    dst_vec[lane] = vec<T, 4>(
        T(r0 * cos01.x + (-i0) * sin01.x),
        T(i0 * cos01.x + r0 * sin01.x),
        T(r1 * cos01.y + (-i1) * sin01.y),
        T(i1 * cos01.y + r1 * sin01.y));
