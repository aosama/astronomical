// Body shared by the tiled sorted-expert 2-bit, 4-bit, 5-bit, 6-bit and 8-bit
// matmuls (including mixed 4/8 and 8/4 paired gate/up kernels), which declare
// their inputs and template integers in their signature blocks and define:
// - WEIGHT_BITS (or GATE_BITS and UP_BITS separately): 2, 4, 5, 6 or 8;
// - GROUP_SIZE (optional, defaults to 64): 32 or 64;
// - SOURCE_ROW(sorted_row): the row of X a sorted row is read from;
// - PAIRED: 1 when the 64-row weight tile pairs gate and up rows of the same
//   32 output columns and the epilogue writes MLX's compiled SwiGLU of them,
//   0 for a plain multiply;
// - WEIGHT_PACKED / WEIGHT_SCALES / WEIGHT_BIASES(reads_up): the expert stack
//   a weight row is read from.
//
// Every product is MLX's: weights dequantized with MLX's bits
// (HeldHalfGroup<WEIGHT_BITS>), the 16x32x16 matrix-unit operations of
// astro_primitive_sorted_expert_matmul.h in the same K order, accumulators
// rounded to bf16 as MLX stores them. Rows past a tile's own are clamped to
// its last row and never stored, so they change no stored value.
//
// Uses explicit scalar/vector locals (`acc_00..acc_11`, `b00..b11`, `row_off_*`)
// so Metal Clang `-O2` emits `0 B` of thread-memory array `alloca` across all
// 12 tiled sorted-expert kernels (#3706).
//
// Requirements the source does not check: the M5 matrix units, K and N
// multiples of 64 (32 for a paired N), and inputs on 16-byte boundaries.

  using namespace astro_sorted_expert;
  using namespace astro_sorted_expert_tiled;
  constexpr int COLUMNS_PER_TILE = PAIRED ? kTileColumns / 2 : kTileColumns;
  constexpr int COLUMN_BLOCKS = N / COLUMNS_PER_TILE;
  constexpr int STEPS = K / kStepDepth;
  constexpr int STEP_ELEMENTS = kTileColumns * kPaddedStep;
  threadgroup bfloat weight_steps[2 * STEP_ELEMENTS];

  uint4 tile;
  int column_block;
  if (!tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, COLUMN_BLOCKS, tile, column_block)) {
    return;
  }
  const int tile_first_row = int(tile.x);
  const int expert = int(tile.y);
  const int tile_rows = int(tile.z);
  const uint lane = thread_index_in_simdgroup;
  const uint simdgroup = simdgroup_index_in_threadgroup;
  const int thread_in_group = int(simdgroup) * 32 + int(lane);
  const int simdgroup_first_row = 32 * int(simdgroup / 2);
  const int simdgroup_column = 32 * int(simdgroup % 2);
  const int live_rows = clamp(tile_rows - simdgroup_first_row, 0, 32);
  const int live_fragments = (live_rows + 15) / 16;
  const short2 home = frag_home(ushort(lane));

#ifndef GATE_BITS
#define GATE_BITS WEIGHT_BITS
#endif
#ifndef UP_BITS
#define UP_BITS WEIGHT_BITS
#endif
// Kept distinct from the C++ template parameter `GS` declared by 4-bit `.metal`
// files: MLX wraps `@template GS int` as `template <..., int GS>`, so an
// `#ifndef GS / #define GS 64` macro in the body would shadow the template
// parameter with 64. Kernels with `@template GS int` alias `#define GROUP_SIZE GS`.
#ifndef GROUP_SIZE
#define GROUP_SIZE 64
#endif

  // Loader thread t dequantizes half (t % 2) of weight tile row t / 2.
  const bool loads = thread_in_group < kLoaderThreads;
  PairWeightStepLoader<GATE_BITS, UP_BITS, GROUP_SIZE> loader;
  if (loads) {
    const int tile_row = thread_in_group / 2;
    const bool reads_up = PAIRED && paired_row_reads_up(tile_row);
    const int operand_row = PAIRED ? paired_operand_row(tile_row) : tile_row;
    const long weight_row = long(expert) * N + long(column_block) * COLUMNS_PER_TILE + operand_row;
    loader.init(
        reads_up,
        (const device uchar*)WEIGHT_PACKED(reads_up),
        (const device bfloat*)WEIGHT_SCALES(reads_up),
        (const device bfloat*)WEIGHT_BIASES(reads_up),
        weight_row,
        K,
        thread_in_group % 2,
        tile_row * kPaddedStep + 32 * (thread_in_group % 2));
  }

  // Element offsets of this lane's two rows of each 16-row fragment, held in
  // explicit scalar registers for the whole K loop (zero array alloca).
  const int last_live_row = max(live_rows, 1) - 1;
  const long row_off_00 = SOURCE_ROW(tile_first_row + simdgroup_first_row + min(int(home.y), last_live_row)) * K + home.x;
  const long row_off_01 = SOURCE_ROW(tile_first_row + simdgroup_first_row + min(8 + int(home.y), last_live_row)) * K + home.x;
  const long row_off_10 = SOURCE_ROW(tile_first_row + simdgroup_first_row + min(16 + int(home.y), last_live_row)) * K + home.x;
  const long row_off_11 = SOURCE_ROW(tile_first_row + simdgroup_first_row + min(24 + int(home.y), last_live_row)) * K + home.x;

  frag<float> acc_00 = frag<float>(0);
  frag<float> acc_01 = frag<float>(0);
  frag<float> acc_10 = frag<float>(0);
  frag<float> acc_11 = frag<float>(0);
  if (loads) {
    loader.fetch(0);
    loader.store(weight_steps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device bfloat* rows = (const device bfloat*)X;
  for (int step = 0; step < STEPS; step++) {
    const bool more = step + 1 < STEPS;
    if (more && loads) {
      loader.fetch(step + 1);
    }
    const threadgroup bfloat* step_weights = weight_steps + (step & 1) * STEP_ELEMENTS;
    _Pragma("clang loop unroll(full)")
    for (short kk = 0; kk < kStepDepth; kk += 32) {
      frag<bfloat> b00, b10, b01, b11;
      frag_get_threadgroup(b00, step_weights, kPaddedStep, simdgroup_column, kk, home);
      frag_get_threadgroup(b10, step_weights, kPaddedStep, simdgroup_column, kk + 16, home);
      frag_get_threadgroup(b01, step_weights, kPaddedStep, simdgroup_column + 16, kk, home);
      frag_get_threadgroup(b11, step_weights, kPaddedStep, simdgroup_column + 16, kk + 16, home);
      // A 16-row fragment with no live row is skipped: its rows are never
      // stored, and every stored row depends on its own fragment only.
      if (0 < live_fragments) {
        const long col0 = long(step) * kStepDepth + kk;
        const long col1 = col0 + 16;
        const frag<bfloat> a0 = frag<bfloat>(*(const device vec<bfloat, 4>*)(rows + row_off_00 + col0),
                                             *(const device vec<bfloat, 4>*)(rows + row_off_01 + col0));
        const frag<bfloat> a1 = frag<bfloat>(*(const device vec<bfloat, 4>*)(rows + row_off_00 + col1),
                                             *(const device vec<bfloat, 4>*)(rows + row_off_01 + col1));
        mma_16x32<false, true>(acc_00, acc_01, a0, b00, b01);
        mma_16x32<false, true>(acc_00, acc_01, a1, b10, b11);
      }
      if (1 < live_fragments) {
        const long col0 = long(step) * kStepDepth + kk;
        const long col1 = col0 + 16;
        const frag<bfloat> a0 = frag<bfloat>(*(const device vec<bfloat, 4>*)(rows + row_off_10 + col0),
                                             *(const device vec<bfloat, 4>*)(rows + row_off_11 + col0));
        const frag<bfloat> a1 = frag<bfloat>(*(const device vec<bfloat, 4>*)(rows + row_off_10 + col1),
                                             *(const device vec<bfloat, 4>*)(rows + row_off_11 + col1));
        mma_16x32<false, true>(acc_10, acc_11, a0, b00, b01);
        mma_16x32<false, true>(acc_10, acc_11, a1, b10, b11);
      }
    }
    if (more && loads) {
      loader.store(weight_steps + ((step + 1) & 1) * STEP_ELEMENTS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live_rows > 0) {
    const long first_output_row = long(tile_first_row + simdgroup_first_row);
    if (PAIRED) {
      // acc_m0 holds gate and acc_m1 up of the same 16 output columns.
      device bfloat* out = (device bfloat*)Y + first_output_row * N + long(column_block) * COLUMNS_PER_TILE +
                           simdgroup_column / 2;
      _Pragma("clang loop unroll(full)")
      for (short e = 0; e < 8; e++) {
        const int row = home.y + (e >> 2) * 8;
        if (row < live_rows) {
          out[long(row) * N + home.x + (e & 3)] =
              mlx_compiled_swiglu(bfloat(acc_00[e]), bfloat(acc_01[e]));
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short e = 0; e < 8; e++) {
        const int row = 16 + home.y + (e >> 2) * 8;
        if (row < live_rows) {
          out[long(row) * N + home.x + (e & 3)] =
              mlx_compiled_swiglu(bfloat(acc_10[e]), bfloat(acc_11[e]));
        }
      }
    } else {
      device bfloat* out =
          (device bfloat*)Y + first_output_row * N + long(column_block) * COLUMNS_PER_TILE + simdgroup_column;
      frag_put_rows_below(acc_00, out, N, 0, 0, home, live_rows);
      frag_put_rows_below(acc_01, out, N, 0, 16, home, live_rows);
      frag_put_rows_below(acc_10, out, N, 16, 0, home, live_rows);
      frag_put_rows_below(acc_11, out, N, 16, 16, home, live_rows);
    }
  }
