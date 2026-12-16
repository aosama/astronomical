// The per-group sums of the rows a row-batched projection reads: X [M, K]
// half or bf16 in, XS [K / GS, MP] float32 out, the sum of each row over each
// group; rows from M up to the padded MP are zero. Every projection reading
// the same rows shares them, since the affine dequantization is applied after
// the product: y += scale * (x . q) + bias * sum(x).
//
// @header astro_primitive_pairwise_group_sum.h
// @input X T
// @input row_dimensions int32_t always-small
// @output XS float
// @template T typename
// @template K int
// @template GS int
// @compile-with T=bfloat16_t K=5120 GS=64
// @compile-with T=bfloat16_t K=64 GS=64
// @compile-with T=float16_t K=5120 GS=128
// @compile-with T=float16_t K=128 GS=128
// @contract direct_mlx::row_batched_matmul
// @probe row_batched_matmul

  const int M = row_dimensions[0];
  const int MP = row_dimensions[1];
  const uint row = thread_position_in_grid.y;
  const uint group = thread_position_in_grid.x;
  if (group >= K / GS || int(row) >= MP) return;
  float group_sum = 0.0f;
  if (int(row) < M) {
    const device T* group_base = X + (size_t)row * K + (size_t)group * GS;
    if constexpr (GS == 64) {
      group_sum = pairwise_sum_64_device(group_base);
    } else if constexpr (GS == 128) {
      group_sum = pairwise_sum_128_device(group_base);
    } else {
      for (int value_index = 0; value_index < GS; value_index++) {
        group_sum += float(group_base[value_index]);
      }
    }
  }
  XS[group * MP + row] = group_sum;
