// Helpers of the tiled sorted-expert 2-bit, 4-bit, 5-bit, 6-bit, and 8-bit matmuls
// (the gate/up kernel with its SwiGLU epilogue, including mixed 4/8 and 8/4
// gate/up pairs, and the plain kernel the down projection takes; 4-bit kernels
// support both group-64 and group-32 affine quantization). They follow
// astro_primitive_sorted_expert_matmul.h, whose fragments and matrix-unit
// operation they reuse. Each width dequantizes here as MLX's own `dequantize`
// does for that width, so a staged weight is MLX's to the bit.
//
// The schedule follows oMLX's tensor-unit sorted gather_qmm
// (omlx/patches/m5_gather_qmm_nax.py, Apache-2.0, Copyright the oMLX
// contributors), which on an M5 Pro ran one Ornith 35B-A3B prompt layer's
// routed experts in 6.28 ms against 7.42 ms for MLX's own sorted kernels
// (2,048 tokens, measured 2026-11-27):
// - a tile list built once per multiply (astro_primitive_sorted_expert_tile_list)
//   instead of every threadgroup searching the experts for its tile;
// - 64-column output tiles, each simdgroup owning a 32 x 32 block;
// - double-buffered weight steps: the packed words of the next 64-deep step
//   are read before this step's matrix-unit operations and dequantized into
//   the other buffer after them, so a step has one barrier, not two. Keeping
//   kPaddedStep = 72 (18 KiB) beats a 16 KiB XOR-swizzled layout by 1.4-3.5%
//   on M5 Pro because XOR address arithmetic on every fragment load outweighs
//   the 2 KiB SRAM reduction when GPR pressure already sets occupancy (#3706);
// - activation rows read straight from device memory through precomputed
//   per-lane row offsets, never staged;
// - optionally the row tile on the grid's x axis in groups of GX tiles, so a
//   row tile's column blocks run next to each other and share its rows in the
//   GPU's caches.

namespace astro_sorted_expert_tiled {
using namespace metal;
using namespace astro_sorted_expert;

// Output columns a threadgroup computes, in two 32-column simdgroups.
constant constexpr int kTileColumns = 64;
// K depth of one weight step: 64 weights (one group-64 block or two group-32 blocks).
constant constexpr int kStepDepth = 64;
// A staged weight row: 16 bytes of padding, as MLX pads its tiles.
constant constexpr int kPaddedStep = kStepDepth + 8;
// Threads that dequantize a step's 64 x 64 weight tile, 32 values each.
constant constexpr int kLoaderThreads = 128;

// The row tile and output column block of this threadgroup, false past the
// last tile. GX == 0: grid (column block, tile). GX > 0: tile t on grid x
// t % GX and (t / GX, column block) on y.
template <int GX>
inline bool tile_of(const device uint* tiles, uint tile_count, uint3 threadgroup_position, int column_blocks,
                    thread uint4& tile, thread int& column_block) {
  uint tile_index;
  uint block;
  if (GX > 0) {
    tile_index = (threadgroup_position.y / uint(column_blocks)) * uint(GX) + threadgroup_position.x;
    block = threadgroup_position.y % uint(column_blocks);
  } else {
    tile_index = threadgroup_position.y;
    block = threadgroup_position.x;
  }
  if (tile_index >= tile_count) {
    return false;
  }
  tile = *((const device uint4*)tiles + tile_index);
  column_block = int(block);
  return true;
}

// Gate/up pairing: in a 64-row weight tile, 16-row blocks alternate the gate
// rows and the up rows of the same 16 output columns, so a simdgroup's two
// 16-column fragments accumulate gate and up of the same columns in the same
// lanes. Tile row r reads the up stack when this is true...
inline bool paired_row_reads_up(int tile_row) {
  return ((tile_row >> 4) & 1) != 0;
}

// ...and this row of the tile's 32 output columns, in whichever stack.
inline int paired_operand_row(int tile_row) {
  return ((tile_row >> 5) << 4) + (tile_row & 15);
}

// The 16 packed bytes (32 weights of one group) a loader thread holds,
// dequantized exactly as dequantize_16_bytes does from device memory.
inline void dequantize_held_bytes(vec<uchar, 16> packed_bytes, bfloat scale, bfloat bias, threadgroup bfloat* out) {
  const float s = float(scale), b = float(bias), s_hi = s / 16.0f;
  _Pragma("clang loop unroll(full)")
  for (short quarter = 0; quarter < 4; quarter++) {
    vec<bfloat, 8> weights;
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; i++) {
      const uchar q = packed_bytes[4 * quarter + i];
      weights[2 * i] = bfloat(s * (q & 0x0f) + b);
      weights[2 * i + 1] = bfloat(s_hi * (q & 0xf0) + b);
    }
    *(threadgroup vec<bfloat, 8>*)(out + 8 * quarter) = weights;
  }
}

// The packed half group (32 weights) a loader thread holds between reading
// it and dequantizing it, for one weight bit width. Each specialization keeps
// its payload in explicit scalar/vector registers (zero C arrays) and
// dequantizes exactly as MLX's `dequantize` in metal/kernels/quantized.h does
// for that width, so a staged weight is MLX's to the bit.
template <int BITS>
struct HeldHalfGroup;

// 2 bits: 8 bytes. MLX multiplies the masked byte by s, s/4, s/16 and s/64
// instead of shifting the code out first. Shifting rounds differently, and
// the gather uses the masked form.
template <>
struct HeldHalfGroup<2> {
  vec<uchar, 8> packed_bytes;

  inline void fetch(const device uchar* half_group) thread {
    packed_bytes = *(const device vec<uchar, 8>*)half_group;
  }

  inline void dequantize_into(bfloat scale, bfloat bias, threadgroup bfloat* out) const thread {
    const float s = float(scale), b = float(bias);
    const float scale_shift_2 = s / 4.0f, scale_shift_4 = s / 16.0f, scale_shift_6 = s / 64.0f;
    _Pragma("clang loop unroll(full)")
    for (short pair = 0; pair < 4; pair++) {
      vec<bfloat, 8> weights;
      _Pragma("clang loop unroll(full)")
      for (short byte = 0; byte < 2; byte++) {
        const uchar packed_byte = packed_bytes[2 * pair + byte];
        weights[4 * byte] = bfloat(s * (packed_byte & 0x03) + b);
        weights[4 * byte + 1] = bfloat(scale_shift_2 * (packed_byte & 0x0c) + b);
        weights[4 * byte + 2] = bfloat(scale_shift_4 * (packed_byte & 0x30) + b);
        weights[4 * byte + 3] = bfloat(scale_shift_6 * (packed_byte & 0xc0) + b);
      }
      *(threadgroup vec<bfloat, 8>*)(out + 8 * pair) = weights;
    }
  }
};

// 4 bits: 16 bytes, one 128-bit load.
template <>
struct HeldHalfGroup<4> {
  vec<uchar, 16> packed_bytes;

  inline void fetch(const device uchar* half_group) thread {
    packed_bytes = *(const device vec<uchar, 16>*)half_group;
  }

  inline void dequantize_into(bfloat scale, bfloat bias, threadgroup bfloat* out) const thread {
    dequantize_held_bytes(packed_bytes, scale, bias, out);
  }
};

// 5 bits: 20 bytes (five 4-byte aligned uint32 words = 160 bits = 32 weights).
// Direct uint32 bitfield extraction replaces 16 cross-byte shift/OR seams with
// 4 cross-word seams and keeps the payload in 5 scalar GPRs, cutting 5-bit
// down_proj GPU time ~4% on M5 Pro while matching MLX's `dequantize` to the bit.
template <>
struct HeldHalfGroup<5> {
  uint u0;
  uint u1;
  uint u2;
  uint u3;
  uint u4;

  inline void fetch(const device uchar* half_group) thread {
    const device uint* words = (const device uint*)half_group;
    u0 = words[0];
    u1 = words[1];
    u2 = words[2];
    u3 = words[3];
    u4 = words[4];
  }

  inline void dequantize_into(bfloat scale, bfloat bias, threadgroup bfloat* out) const thread {
    const float s = float(scale), b = float(bias);
    vec<bfloat, 8> w0;
    w0[0] = bfloat(float(u0 & 0x1fu) * s + b);
    w0[1] = bfloat(float((u0 >> 5) & 0x1fu) * s + b);
    w0[2] = bfloat(float((u0 >> 10) & 0x1fu) * s + b);
    w0[3] = bfloat(float((u0 >> 15) & 0x1fu) * s + b);
    w0[4] = bfloat(float((u0 >> 20) & 0x1fu) * s + b);
    w0[5] = bfloat(float((u0 >> 25) & 0x1fu) * s + b);
    w0[6] = bfloat(float(((u0 >> 30) | (u1 << 2)) & 0x1fu) * s + b);
    w0[7] = bfloat(float((u1 >> 3) & 0x1fu) * s + b);
    *(threadgroup vec<bfloat, 8>*)(out + 0) = w0;

    vec<bfloat, 8> w1;
    w1[0] = bfloat(float((u1 >> 8) & 0x1fu) * s + b);
    w1[1] = bfloat(float((u1 >> 13) & 0x1fu) * s + b);
    w1[2] = bfloat(float((u1 >> 18) & 0x1fu) * s + b);
    w1[3] = bfloat(float((u1 >> 23) & 0x1fu) * s + b);
    w1[4] = bfloat(float(((u1 >> 28) | (u2 << 4)) & 0x1fu) * s + b);
    w1[5] = bfloat(float((u2 >> 1) & 0x1fu) * s + b);
    w1[6] = bfloat(float((u2 >> 6) & 0x1fu) * s + b);
    w1[7] = bfloat(float((u2 >> 11) & 0x1fu) * s + b);
    *(threadgroup vec<bfloat, 8>*)(out + 8) = w1;

    vec<bfloat, 8> w2;
    w2[0] = bfloat(float((u2 >> 16) & 0x1fu) * s + b);
    w2[1] = bfloat(float((u2 >> 21) & 0x1fu) * s + b);
    w2[2] = bfloat(float((u2 >> 26) & 0x1fu) * s + b);
    w2[3] = bfloat(float(((u2 >> 31) | (u3 << 1)) & 0x1fu) * s + b);
    w2[4] = bfloat(float((u3 >> 4) & 0x1fu) * s + b);
    w2[5] = bfloat(float((u3 >> 9) & 0x1fu) * s + b);
    w2[6] = bfloat(float((u3 >> 14) & 0x1fu) * s + b);
    w2[7] = bfloat(float((u3 >> 19) & 0x1fu) * s + b);
    *(threadgroup vec<bfloat, 8>*)(out + 16) = w2;

    vec<bfloat, 8> w3;
    w3[0] = bfloat(float((u3 >> 24) & 0x1fu) * s + b);
    w3[1] = bfloat(float(((u3 >> 29) | (u4 << 3)) & 0x1fu) * s + b);
    w3[2] = bfloat(float((u4 >> 2) & 0x1fu) * s + b);
    w3[3] = bfloat(float((u4 >> 7) & 0x1fu) * s + b);
    w3[4] = bfloat(float((u4 >> 12) & 0x1fu) * s + b);
    w3[5] = bfloat(float((u4 >> 17) & 0x1fu) * s + b);
    w3[6] = bfloat(float((u4 >> 22) & 0x1fu) * s + b);
    w3[7] = bfloat(float((u4 >> 27) & 0x1fu) * s + b);
    *(threadgroup vec<bfloat, 8>*)(out + 24) = w3;
  }
};

// 6 bits: 24 bytes (three 8-byte aligned loads in explicit vector registers).
template <>
struct HeldHalfGroup<6> {
  vec<uchar, 8> w0;
  vec<uchar, 8> w1;
  vec<uchar, 8> w2;

  inline void fetch(const device uchar* half_group) thread {
    w0 = *(const device vec<uchar, 8>*)half_group;
    w1 = *(const device vec<uchar, 8>*)(half_group + 8);
    w2 = *(const device vec<uchar, 8>*)(half_group + 16);
  }

  inline uchar byte_at(short byte_index) const thread {
    if (byte_index < 8) {
      return w0[byte_index];
    }
    if (byte_index < 16) {
      return w1[byte_index - 8];
    }
    return w2[byte_index - 16];
  }

  // MLX's 6-bit `dequantize`, value for value: (q * s + b) in float, then bf16.
  inline void dequantize_into(bfloat scale, bfloat bias, threadgroup bfloat* out) const thread {
    const float s = float(scale), b = float(bias);
    _Pragma("clang loop unroll(full)")
    for (short eighth = 0; eighth < 4; eighth++) {
      vec<bfloat, 8> weights;
      _Pragma("clang loop unroll(full)")
      for (short pack = 0; pack < 2; pack++) {
        const short first_byte = 6 * eighth + 3 * pack;
        const uchar b0 = byte_at(first_byte), b1 = byte_at(first_byte + 1), b2 = byte_at(first_byte + 2);
        weights[4 * pack] = bfloat((b0 & 0x3f) * s + b);
        weights[4 * pack + 1] = bfloat((((b0 >> 6) & 0x03) + ((b1 & 0x0f) << 2)) * s + b);
        weights[4 * pack + 2] = bfloat((((b1 >> 4) & 0x0f) + ((b2 & 0x03) << 4)) * s + b);
        weights[4 * pack + 3] = bfloat(((b2 >> 2) & 0x3f) * s + b);
      }
      *(threadgroup vec<bfloat, 8>*)(out + 8 * eighth) = weights;
    }
  }
};

// 8 bits: 32 bytes, two 128-bit loads in explicit vector registers.
template <>
struct HeldHalfGroup<8> {
  vec<uchar, 16> w0;
  vec<uchar, 16> w1;

  inline void fetch(const device uchar* half_group) thread {
    w0 = *(const device vec<uchar, 16>*)half_group;
    w1 = *(const device vec<uchar, 16>*)(half_group + 16);
  }

  inline void dequantize_into(bfloat scale, bfloat bias, threadgroup bfloat* out) const thread {
    const float s = float(scale), b = float(bias);
    _Pragma("clang loop unroll(full)")
    for (short octet_index = 0; octet_index < 2; octet_index++) {
      vec<bfloat, 8> weights0;
      vec<bfloat, 8> weights1;
      _Pragma("clang loop unroll(full)")
      for (short lane = 0; lane < 8; lane++) {
        weights0[lane] = bfloat(float(w0[8 * octet_index + lane]) * s + b);
        weights1[lane] = bfloat(float(w1[8 * octet_index + lane]) * s + b);
      }
      *(threadgroup vec<bfloat, 8>*)(out + 8 * octet_index) = weights0;
      *(threadgroup vec<bfloat, 8>*)(out + 16 + 8 * octet_index) = weights1;
    }
  }
};

// Bytes of one 64-value K step of a weight row at BITS bits.
template <int BITS>
inline constexpr int group_bytes() {
  return 8 * BITS;
}

// One loader thread's share of every weight step: half (thread % 2) of tile
// row thread / 2, from the stack and row the caller chose. Because each loader
// thread already holds one 32-weight half-step (HeldHalfGroup<BITS>), supporting
// GS == 32 alongside GS == 64 only shifts the initial scale/bias pointer by
// half_index and advances by 2 groups per 64-deep step — zero extra registers,
// zero extra threadgroup SRAM, and zero inner-loop changes.
template <int BITS, int GS = 64>
struct WeightStepLoader {
  const device uchar* packed;
  const device bfloat* scales;
  const device bfloat* biases;
  int slot_offset;
  HeldHalfGroup<BITS> held;
  bfloat held_scale;
  bfloat held_bias;

  inline void fetch(int step) thread {
    constexpr int kGroupsPerStep = kStepDepth / GS;
    held.fetch(packed + step * group_bytes<BITS>());
    held_scale = scales[step * kGroupsPerStep];
    held_bias = biases[step * kGroupsPerStep];
  }

  inline void store(threadgroup bfloat* weight_buffer) thread {
    held.dequantize_into(held_scale, held_bias, weight_buffer + slot_offset);
  }
};

// Loader that selects between GATE_BITS and UP_BITS per simdgroup when a
// paired gate/up layer mixes quantization widths (for example 4-bit gate with
// 8-bit up on OptiQ layers 1-2, or 8-bit gate with 4-bit up on layer 3).
template <int GATE_BITS, int UP_BITS, int GS = 64>
struct PairWeightStepLoader {
  bool reads_up;
  const device uchar* packed;
  const device bfloat* scales;
  const device bfloat* biases;
  int slot_offset;
  union {
    HeldHalfGroup<GATE_BITS> gate;
    HeldHalfGroup<UP_BITS> up;
  } held;
  bfloat held_scale;
  bfloat held_bias;

  inline void init(bool is_up, const device uchar* base_packed, const device bfloat* base_scales,
                   const device bfloat* base_biases, long weight_row, int k_width,
                   int half_index, int tile_slot_offset) thread {
    reads_up = is_up;
    const int bits = is_up ? UP_BITS : GATE_BITS;
    const int step_bytes = 8 * bits;
    const int half_group_offset = (GS == 32) ? half_index : 0;
    packed = base_packed + weight_row * (k_width * bits / 8) + (step_bytes / 2) * half_index;
    scales = base_scales + weight_row * (k_width / GS) + half_group_offset;
    biases = base_biases + weight_row * (k_width / GS) + half_group_offset;
    slot_offset = tile_slot_offset;
  }

  inline void fetch(int step) thread {
    constexpr int kGroupsPerStep = kStepDepth / GS;
    if (reads_up) {
      held.up.fetch(packed + step * group_bytes<UP_BITS>());
    } else {
      held.gate.fetch(packed + step * group_bytes<GATE_BITS>());
    }
    held_scale = scales[step * kGroupsPerStep];
    held_bias = biases[step * kGroupsPerStep];
  }

  inline void store(threadgroup bfloat* weight_buffer) thread {
    if (reads_up) {
      held.up.dequantize_into(held_scale, held_bias, weight_buffer + slot_offset);
    } else {
      held.gate.dequantize_into(held_scale, held_bias, weight_buffer + slot_offset);
    }
  }
};

template <int BITS, int GS>
struct PairWeightStepLoader<BITS, BITS, GS> {
  WeightStepLoader<BITS, GS> inner;

  inline void init(bool /*is_up*/, const device uchar* base_packed, const device bfloat* base_scales,
                   const device bfloat* base_biases, long weight_row, int k_width,
                   int half_index, int tile_slot_offset) thread {
    const int half_group_offset = (GS == 32) ? half_index : 0;
    inner.packed = base_packed + weight_row * (k_width * BITS / 8) +
                   (group_bytes<BITS>() / 2) * half_index;
    inner.scales = base_scales + weight_row * (k_width / GS) + half_group_offset;
    inner.biases = base_biases + weight_row * (k_width / GS) + half_group_offset;
    inner.slot_offset = tile_slot_offset;
  }

  inline void fetch(int step) thread {
    inner.fetch(step);
  }

  inline void store(threadgroup bfloat* weight_buffer) thread {
    inner.store(weight_buffer);
  }
};

// MLX's compiled silu(gate) * up on two bf16 projections, op for op: the
// sigmoid is MLX's Sigmoid::operator() (metal/kernels/unary_ops.h) evaluated
// on bfloat16, then two bfloat16 multiplies, as the compiled graph
// gate * sigmoid(gate) * up runs them. Any other formulation, even an equal
// one, rounds differently in bfloat16.
inline bfloat mlx_compiled_swiglu(bfloat gate, bfloat up) {
  auto sigmoid_of_negative_magnitude = 1 / (1 + metal::precise::exp(metal::abs(gate)));
  bfloat sigmoid_gate = (gate < 0) ? sigmoid_of_negative_magnitude : 1 - sigmoid_of_negative_magnitude;
  bfloat activated_gate = gate * sigmoid_gate;
  return activated_gate * up;
}

}  // namespace astro_sorted_expert_tiled
