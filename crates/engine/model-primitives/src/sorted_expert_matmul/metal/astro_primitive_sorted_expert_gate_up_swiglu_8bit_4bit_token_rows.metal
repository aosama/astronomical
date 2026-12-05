// A prompt chunk's routed mixed-precision (8-bit gate, 4-bit up) projections
// and their SwiGLU in one tiled sorted-expert kernel: X [tokens, K] bf16 holds
// one row per token, order [M] is the sort of the token-major assignments,
// Wq/S/B are the 8-bit gate stack ([E, N, K / 4] uint32) and Wu/Su/Bu are the
// 4-bit up stack ([E, N, K / 8] uint32), both with bf16 [E, N, K / 64] scales
// and biases. Y [M, N] bf16 is MLX's compiled gate * sigmoid(gate) * up, bit
// for bit, without writing gate or up.
//
// @header astro_primitive_sorted_expert_matmul.h astro_primitive_sorted_expert_tiled_matmul.h
// @body astro_primitive_sorted_expert_tiled_matmul_body.metal
// @input X bfloat16_t
// @input Wq uint32_t
// @input S bfloat16_t
// @input B bfloat16_t
// @input Wu uint32_t
// @input Su bfloat16_t
// @input Bu bfloat16_t
// @input tiles uint32_t
// @input tile_count uint32_t always-small
// @input order uint32_t|int32_t may-be-small
// @output Y bfloat16_t
// @template N int
// @template K int
// @template GX int
// @template TOPK int
// @compile-with N=512 K=2048 GX=32 TOPK=8
// @compile-with N=64 K=128 GX=0 TOPK=2
// @contract direct_mlx::sorted_expert_tiled_matmul
// @probe sorted_expert_tiled_matmul_8bit
#define SOURCE_ROW(sorted_row) long(uint(order[sorted_row]) / uint(TOPK))
#define PAIRED 1
#define GATE_BITS 8
#define UP_BITS 4
#define WEIGHT_PACKED(reads_up) ((reads_up) ? Wu : Wq)
#define WEIGHT_SCALES(reads_up) ((reads_up) ? Su : S)
#define WEIGHT_BIASES(reads_up) ((reads_up) ? Bu : B)
