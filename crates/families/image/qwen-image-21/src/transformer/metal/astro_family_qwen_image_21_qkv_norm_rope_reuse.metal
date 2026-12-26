// Fused zero-copy target QKV split + FP32 per-head QK RMSNorm + 3-axis
// adjacent-pair RoPE + head-major `[prefix_kv, target_kv]` assembly for
// Qwen-Image-2.1 steps 1..N (`AstroImagePrefixKeyValueCacheMode::Reuse`, #3536).
//
// Reads cached `prefix_keys` and `prefix_values` `[B, H, P, D]` from
// `astro_image_prefix_key_value_cache` alongside target `combined_qkv [B, T, 3*H*D]`
// and writes contiguous head-major `rotated_queries [B, H, T, D]`,
// `full_keys [B, H, P+T, D]`, and `full_values [B, H, P+T, D]` in one launch,
// eliminating both the 38-op norm/RoPE chain and separate KV `Concatenate` ops.
//
// @input combined_qkv T
// @input prefix_keys T
// @input prefix_values T
// @input norm_query T
// @input norm_key T
// @input rope_cos_pairs float
// @input rope_sin_pairs float
// @input geometry int32_t always-small
// @input eps float always-small
// @output rotated_queries T
// @output full_keys T
// @output full_values T
// @template T typename
// @template H int
// @template D int
// @compile-with T=bfloat16_t H=32 D=128
// @compile-with T=float H=32 D=128
// @contract qwen-image-21 transformer::fused_kernels::fused_kernels_tests
// @probe none, uses only standard Metal simd_sum

    const uint lane = thread_index_in_simdgroup;
    const uint seq_pos = threadgroup_position_in_grid.y;
    const uint prefix_len = uint(geometry[0]);
    const uint target_len = uint(geometry[1]);
    const uint full_len = prefix_len + target_len;
    if (seq_pos >= full_len) {
        return;
    }

    const uint batch_slot = threadgroup_position_in_grid.z;
    const uint slots_per_batch = 3u * uint(H);
    const uint batch_index = batch_slot / slots_per_batch;
    const uint head_slot = batch_slot - batch_index * slots_per_batch;
    const size_t total_qkv_cols = 3ul * size_t(H) * size_t(D);

    if (head_slot < uint(H)) {
        if (seq_pos >= target_len) {
            return;
        }
        const uint query_head = head_slot;
        const size_t row_base = ((size_t)batch_index * (size_t)target_len + (size_t)seq_pos) * total_qkv_cols;
        const size_t src_offset = row_base + (size_t)query_head * size_t(D);
        const size_t dst_offset = (((size_t)batch_index * size_t(H) + (size_t)query_head)
            * (size_t)target_len + (size_t)seq_pos) * size_t(D);

        const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(combined_qkv + src_offset);
        const device vec<T, 4>* weight_vec = reinterpret_cast<const device vec<T, 4>*>(norm_query);
        device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(rotated_queries + dst_offset);

        const float4 x = float4(src_vec[lane]);
        const float local_sq = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
        const float inv_rms = metal::rsqrt(simd_sum(local_sq) * (1.0f / float(D)) + eps[0]);

        const vec<T, 4> w = weight_vec[lane];
        const float r0 = float(T(float(T(x.x * inv_rms)) * float(w.x)));
        const float i0 = float(T(float(T(x.y * inv_rms)) * float(w.y)));
        const float r1 = float(T(float(T(x.z * inv_rms)) * float(w.z)));
        const float i1 = float(T(float(T(x.w * inv_rms)) * float(w.w)));

        const size_t rope_pair_offset = (size_t)seq_pos * (size_t)(D / 2) + (size_t)(2u * lane);
        const float2 cos01 = *reinterpret_cast<const device float2*>(rope_cos_pairs + rope_pair_offset);
        const float2 sin01 = *reinterpret_cast<const device float2*>(rope_sin_pairs + rope_pair_offset);

        dst_vec[lane] = vec<T, 4>(
            T(r0 * cos01.x + (-i0) * sin01.x),
            T(i0 * cos01.x + r0 * sin01.x),
            T(r1 * cos01.y + (-i1) * sin01.y),
            T(i1 * cos01.y + r1 * sin01.y));
        return;
    }

    if (head_slot >= 2u * uint(H)) {
        const uint value_head = head_slot - 2u * uint(H);
        const size_t dst_offset = (((size_t)batch_index * size_t(H) + (size_t)value_head)
            * (size_t)full_len + (size_t)seq_pos) * size_t(D);
        device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(full_values + dst_offset);
        if (seq_pos < prefix_len) {
            const size_t prefix_offset = (((size_t)batch_index * size_t(H) + (size_t)value_head)
                * (size_t)prefix_len + (size_t)seq_pos) * size_t(D);
            const device vec<T, 4>* prefix_vec = reinterpret_cast<const device vec<T, 4>*>(
                prefix_values + prefix_offset);
            dst_vec[lane] = prefix_vec[lane];
        } else {
            const uint target_index = seq_pos - prefix_len;
            const size_t row_base = ((size_t)batch_index * (size_t)target_len + (size_t)target_index) * total_qkv_cols;
            const size_t src_offset = row_base + (2ul * size_t(H) + (size_t)value_head) * size_t(D);
            const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(combined_qkv + src_offset);
            dst_vec[lane] = src_vec[lane];
        }
        return;
    }

    const uint key_head = head_slot - uint(H);
    const size_t dst_offset = (((size_t)batch_index * size_t(H) + (size_t)key_head)
        * (size_t)full_len + (size_t)seq_pos) * size_t(D);
    device vec<T, 4>* dst_vec = reinterpret_cast<device vec<T, 4>*>(full_keys + dst_offset);

    if (seq_pos < prefix_len) {
        const size_t prefix_offset = (((size_t)batch_index * size_t(H) + (size_t)key_head)
            * (size_t)prefix_len + (size_t)seq_pos) * size_t(D);
        const device vec<T, 4>* prefix_vec = reinterpret_cast<const device vec<T, 4>*>(
            prefix_keys + prefix_offset);
        dst_vec[lane] = prefix_vec[lane];
        return;
    }

    const uint target_index = seq_pos - prefix_len;
    const size_t row_base = ((size_t)batch_index * (size_t)target_len + (size_t)target_index) * total_qkv_cols;
    const size_t src_offset = row_base + (size_t(H) + (size_t)key_head) * size_t(D);
    const device vec<T, 4>* src_vec = reinterpret_cast<const device vec<T, 4>*>(combined_qkv + src_offset);
    const device vec<T, 4>* weight_vec = reinterpret_cast<const device vec<T, 4>*>(norm_key);

    const float4 x = float4(src_vec[lane]);
    const float local_sq = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
    const float inv_rms = metal::rsqrt(simd_sum(local_sq) * (1.0f / float(D)) + eps[0]);

    const vec<T, 4> w = weight_vec[lane];
    const float r0 = float(T(float(T(x.x * inv_rms)) * float(w.x)));
    const float i0 = float(T(float(T(x.y * inv_rms)) * float(w.y)));
    const float r1 = float(T(float(T(x.z * inv_rms)) * float(w.z)));
    const float i1 = float(T(float(T(x.w * inv_rms)) * float(w.w)));

    const size_t rope_pair_offset = (size_t)target_index * (size_t)(D / 2) + (size_t)(2u * lane);
    const float2 cos01 = *reinterpret_cast<const device float2*>(rope_cos_pairs + rope_pair_offset);
    const float2 sin01 = *reinterpret_cast<const device float2*>(rope_sin_pairs + rope_pair_offset);

    dst_vec[lane] = vec<T, 4>(
        T(r0 * cos01.x + (-i0) * sin01.x),
        T(i0 * cos01.x + r0 * sin01.x),
        T(r1 * cos01.y + (-i1) * sin01.y),
        T(i1 * cos01.y + r1 * sin01.y));
