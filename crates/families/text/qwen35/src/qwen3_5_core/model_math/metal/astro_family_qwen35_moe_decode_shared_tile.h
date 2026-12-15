// SPDX-License-Identifier: Apache-2.0
// Shared-expert multi-row tiling helpers used by both `moe_decode_gate_up` and
// `moe_decode_gate_up_topk`.

// Exact divisor of `row_count` in `{2, 3, 4}` used to tile shared-expert QMV
// across multiple rows without exceeding the 4-row register budget (must match
// `fused_moe_decode_plan::shared_expert_row_tile` in Rust).
constexpr int astro_shared_expert_row_tile(int row_count) {
    return (row_count <= 1) ? 1
        : ((row_count <= 4) ? row_count
        : ((row_count % 4 == 0) ? 4
        : ((row_count % 3 == 0) ? 3
        : ((row_count % 2 == 0) ? 2 : 1))));
}

template <typename T, int BITS_S, int GS_S, int FAST_S, int K, int NI, int NS, int TOPK, int M, int NSG, int RPS>
METAL_FUNC void astro_shared_expert_gate_up_swiglu(
    const device T* x,
    const device uint32_t* sg_w,
    const device T* sg_s,
    const device T* sg_b,
    const device uint32_t* su_w,
    const device T* su_s,
    const device T* su_b,
    device T* y,
    int shared_threadgroup_offset,
    uint simd_gid,
    uint simd_lid
) {
    constexpr int ROWS = NSG * RPS;
    constexpr int YW = TOPK * NI + NS + 1;
    constexpr int SHARE_TILE = astro_shared_expert_row_tile(M);
    constexpr int SHARE_ROW_TILES = M / SHARE_TILE;
    if constexpr (SHARE_TILE > 1) {
        const int row_tile_index = shared_threadgroup_offset % SHARE_ROW_TILES;
        const int block_index = shared_threadgroup_offset / SHARE_ROW_TILES;
        const int tile_row_base = row_tile_index * SHARE_TILE;
        const int output_row = block_index * ROWS + int(simd_gid) * RPS;
        float tile_projection_accumulators[SHARE_TILE][2 * RPS];
        astro_qmv_rows_multi_m<T, BITS_S, GS_S, FAST_S, K, RPS, RPS, SHARE_TILE>(
            (const device uint8_t*)sg_w, sg_s, sg_b, size_t(output_row),
            (const device uint8_t*)su_w, su_s, su_b, size_t(output_row),
            x + size_t(tile_row_base) * size_t(K), simd_lid, tile_projection_accumulators
        );
        for (int tile_row_offset = 0; tile_row_offset < SHARE_TILE; ++tile_row_offset) {
            astro_swiglu_store<T, RPS>(
                tile_projection_accumulators[tile_row_offset],
                y + size_t(tile_row_base + tile_row_offset) * size_t(YW)
                    + size_t(TOPK * NI + output_row),
                simd_lid
            );
        }
    } else {
        const int window_row = shared_threadgroup_offset % M;
        const int block_index = shared_threadgroup_offset / M;
        const int output_row = block_index * ROWS + int(simd_gid) * RPS;
        const device T* x_row = x + size_t(window_row) * size_t(K);
        device T* y_row = y + size_t(window_row) * size_t(YW);
        float projection_accumulators[2 * RPS];
        astro_qmv_rows<T, BITS_S, GS_S, FAST_S, K, RPS, RPS>(
            (const device uint8_t*)sg_w, sg_s, sg_b, size_t(output_row),
            (const device uint8_t*)su_w, su_s, su_b, size_t(output_row),
            x_row, simd_lid, projection_accumulators
        );
        astro_swiglu_store<T, RPS>(
            projection_accumulators, y_row + size_t(TOPK * NI + output_row), simd_lid
        );
    }
}
