// SPDX-License-Identifier: Apache-2.0
// Multi-row (`SHARE_TILE = 2..4`) tiled `shared_expert_down_projection` QMV
// reusing each DRAM weight/scale/bias load across `SHARE_TILE` verify rows
// (issue #3174). Cuts shared-expert down DRAM reads by `SHARE_TILE`x
// (`M - M / SHARE_TILE` fewer matrix reads per MoE layer across all supported
// shared bit widths) while remaining bit-identical to `M = 1`.
//
// @header astro_family_qwen_model_core_moe_decode_qmv.h astro_family_qwen_model_core_moe_decode_shared_tile.h
// @input x T
// @input sd_w uint32_t
// @input sd_s T
// @input sd_b T
// @output shared_down T
// @template T typename
// @template K int
// @template KS int
// @template N int
// @template TOPK int
// @template M int
// @template BITS_S int
// @template GS_S int
// @template FAST_S int
// @template NSG int
// @template RPS int
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=4 BITS_S=8 GS_S=128 FAST_S=1 NSG=2 RPS=4
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=6 BITS_S=8 GS_S=128 FAST_S=1 NSG=2 RPS=4
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=8 BITS_S=8 GS_S=128 FAST_S=1 NSG=2 RPS=4
// @compile-with T=half K=512 KS=512 N=2048 TOPK=8 M=4 BITS_S=8 GS_S=128 FAST_S=1 NSG=2 RPS=4
// @compile-with T=bfloat16_t K=640 KS=640 N=2560 TOPK=10 M=4 BITS_S=4 GS_S=64 FAST_S=0 NSG=2 RPS=4
// @contract direct_mlx::fused_moe_decode
// @probe none, the model compares it with the composed steps when it loads (enable_fused_moe_decode)

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    constexpr int X_STRIDE = TOPK * K + KS + 4;
    constexpr int SHARE_TILE = astro_shared_expert_row_tile(M);
    constexpr int SHARE_ROW_TILES = M / SHARE_TILE;
    const int tg_id = int(threadgroup_position_in_grid.y);
    const int row_tile_index = tg_id % SHARE_ROW_TILES;
    const int block_index = tg_id / SHARE_ROW_TILES;
    const int tile_row_base = row_tile_index * SHARE_TILE;
    const int out_row = block_index * ROWS + int(simd_gid) * RPS;
    const device T* x_tile = x + size_t(tile_row_base) * size_t(X_STRIDE) + size_t(TOPK * K);

    float tile_result[SHARE_TILE][RPS];
    astro_qmv_rows_multi_m_strided<T, BITS_S, GS_S, FAST_S, KS, X_STRIDE, RPS, 0, SHARE_TILE>(
        (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
        (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
        x_tile, simd_lid, tile_result
    );
    if (simd_lid == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int tile_row_offset = 0; tile_row_offset < SHARE_TILE; ++tile_row_offset) {
            device T* destination_row = shared_down
                + size_t(tile_row_base + tile_row_offset) * size_t(N)
                + size_t(out_row);
            _Pragma("clang loop unroll(full)")
            for (int output_row_offset = 0; output_row_offset < RPS; ++output_row_offset) {
                destination_row[output_row_offset] =
                    static_cast<T>(tile_result[tile_row_offset][output_row_offset]);
            }
        }
    }
