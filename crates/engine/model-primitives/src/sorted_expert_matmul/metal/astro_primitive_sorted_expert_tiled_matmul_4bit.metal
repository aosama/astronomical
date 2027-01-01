// The tiled sorted-expert 4-bit affine matmul over rows already sorted by
// expert, which a prompt chunk's routed down projection takes: X [M, K]
// bf16, MLX's packed Wq [E, N, K / 8] uint32 with bf16 scales S and biases B
// [E, N, K / GS] for GS in {32, 64}, tiles / tile_count from
// astro_primitive_sorted_expert_tile_list; Y [M, N] bf16 with MLX's bits.
//
// @header astro_primitive_sorted_expert_matmul.h astro_primitive_sorted_expert_tiled_matmul.h
// @body astro_primitive_sorted_expert_tiled_matmul_body.metal
// @input X bfloat16_t
// @input Wq uint32_t
// @input S bfloat16_t
// @input B bfloat16_t
// @input tiles uint32_t
// @input tile_count uint32_t always-small
// @output Y bfloat16_t
// @template N int
// @template K int
// @template GX int
// @template GS int
// @compile-with N=2048 K=512 GX=0 GS=64
// @compile-with N=128 K=128 GX=32 GS=64
// @compile-with N=2560 K=640 GX=0 GS=32
// @compile-with N=128 K=128 GX=32 GS=32
// @contract direct_mlx::sorted_expert_tiled_matmul
// @probe sorted_expert_tiled_matmul
#define SOURCE_ROW(sorted_row) long(sorted_row)
#define PAIRED 0
#define WEIGHT_BITS 4
#define GROUP_SIZE GS
#define WEIGHT_PACKED(reads_up) Wq
#define WEIGHT_SCALES(reads_up) S
#define WEIGHT_BIASES(reads_up) B
