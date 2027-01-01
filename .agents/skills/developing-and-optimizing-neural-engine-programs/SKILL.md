---
name: developing-and-optimizing-neural-engine-programs
description: Measured Apple Neural Engine (ANE) engineering laws, numeric physics, compiler traps, quantization rules, and Dual ANE+GPU overlap practices for Astronomical. Use before designing, authoring, packaging, verifying, debugging, or optimizing Core ML MIL programs, ANE vision towers, concurrent ANE+GPU prompt prefill, W8A8 or 4-bit LUT palettized ANE packages, MLState graphs, astro_neural_engine_program_cache, or cross-chip Apple Silicon (M1–M6) ANE behavior.
---

# Developing and optimizing Apple Neural Engine programs

Follow `AGENTS.md`, `docs/glossary.md`, `profiling-and-measuring-llm-gpu-performance`, and `developing-and-optimizing-gpu-kernels-and-operations`. This skill captures the physical limits, compiler invariants, numeric cliffs, quantization rules, and verification gates that govern Apple Neural Engine (ANE) code in Astronomical so every new ANE program starts from verified hardware truth instead of guesswork.

## Non-negotiable boundaries

1. **Public APIs & stock macOS SIP only in shipping code:** Everything that ships in Astronomical (direct Sparkle builds and sandboxed Mac App Store builds) MUST run with stock macOS SIP enabled using 100% public Core ML (`iOS18` MLProgram / `.mlpackage` + `MLModel` / `MLState` / `MLComputePlan`) or public Core AI (`crates/hardware/neural-engine/src/core_ai/` on supported OS/SDKs). Never depend on private frameworks (`AppleNeuralEngine.framework`, `Espresso.framework`, `_ANEInMemoryModel`, `e5rt_*`), undocumented private MIL attributes, or SIP relaxation (`csrutil enable --without fs`) in shipping code.
2. **Compilation is not placement:** Core ML can compile, load, and return exact numerical outputs while silently running 100% of your ops on CPU. Always load with `CpuAndNeuralEngine` (never `.all`) and fail closed unless `MLComputePlan` reports `operations_off_neural_engine == 0` and `gpu == 0`.
3. **Hosted CI has no ANE passthrough:** Hosted macOS GitHub Actions runners cannot execute ANE silicon paths. Never claim numeric parity, hardware placement, or wall-clock speedups without running locally on real Apple Silicon.
4. **Formal names and binary gigabytes:** Use exact memory/cache names from `docs/glossary.md` (`astro_neural_engine_program_cache`, `neural_engine_wired_bytes`, `astro_ssd_prompt_cache`, `mlx_working_buffers`) and binary gigabytes (`1 GiB = 2^30 bytes`) in code, logs, and tests.

## Where Astronomical's ANE primitives live

| Primitive | Role | Where it lives |
|---|---|---|
| Core ML & Core AI bridges | Compile `.mlpackage`, inspect `MLComputePlan`, manage `MLModel` / `MLState` / `CoreAI`, track `neural_engine_wired_bytes` | `crates/hardware/neural-engine/src/core_ml/`, `core_ai/` |
| Compiled artifact lifecycle | Compile to final path, move/discard `.mlmodelc` in `astro_neural_engine_program_cache` | `crates/hardware/neural-engine/src/core_ml/compiled_model_files.rs` |
| MLX ↔ IOSurface hand-off | Zero-copy/minimal-copy `Float16`/`BFloat16` transfer and page-aligned staging pool | `mlx_hand_off.rs`, `page_aligned_fp16_pool.rs`, `core_ml/tiled_surface_pair.rs` |
| Concurrent prefill branch runners | Async ANE overlap for Shared Expert / output gates alongside GPU kernels | `decoder_run/mixer_out_runner.rs`, `attention_in_runner.rs`, `async_tile_runner.rs` |
| Parallel warm load | Bounded-parallel `MLModel` attach with fail-closed cleanup | `decoder_run/parallel_layer_loading.rs` |
| Vision tower runners | Multi-bucket ANE vision encoder and async multi-image GPU-prefill pipelining | `decoder_run/vision_encoder_runner.rs`, `async_vision_encoder_runner.rs` |
| Stateful ANE decoder / drafter | `MLState`-backed ANE layers, snapshot/verify, and DFlash selector codebooks | `decoder_run/stateful_decoder_*.rs`, `dflash_drafter_runner.rs` |

## Hardware physics & accumulator model (M1–M6)

### 1. Weight-stationary `1×1 conv` beats dynamic `matmul` by ~5–6×

- Keep tensors 4D in `BC1S` layout (`[1, C, 1, S]`) and express static-weight projections as baked `BLOBFILE` `1×1 conv` (`ios18.conv`) rather than activation×activation `matmul`.
- Static `1×1 conv` hits ANE's systolic array (`~16–18 TFLOP/s` FP16, `25–31.4 TOPS` INT8 `W8A8` on M5-class Silicon), whereas dynamic `matmul(W, X)` with both operands on IOSurfaces drops to `~3.2 TFLOP/s`.
- Split deep contractions at `contraction_part_width = 2048` (`~18.6` vs `~9.6 TFLOP/s` at `4096`) and align projection widths to **multiples of 64** to avoid compiler retries.

### 2. Respect the ~32 MiB on-chip SRAM cliff

- ANE's on-chip SRAM holds roughly **32 MiB** of concurrent live activations. Exceeding that working set spills intermediates to unified DRAM and collapses throughput (often `> 10×` slower).
- Tile spatial length to stay SRAM-resident (`S = 256..512` is the `W8A8` sweet spot). Always benchmark realistic multi-layer/full-chunk working sets rather than isolated tiny tensors.

### 3. The M2+ `Q15.16` (`1/65,536`) fixed-point MAC accumulator vs. M1

Understanding the underlying MAC accumulator explains both ANE FP16 numeric cliffs and cross-chip parity differences:

- **M2 and newer (`A14/H14+`):** Every FP16 product is mapped onto a **`1/65,536` (`2^-16`) fixed-point grid** and accumulated in a 32-bit signed fixed-point accumulator (default `Q15.16`: 1 sign bit + 15 integer bits + 16 fractional bits) before converting back to FP16:
  - **Overflow cliff at `~32,752` (`2^15`), not `65,504`:** Intermediate sums reaching `2^15` saturate to `±inf` even though FP16 max is `65,504`.
  - **Underflow / flush-to-zero:** Products smaller than `2^-16` (and FP16 subnormals below `6.1e-5`) round/flush to zero.
  - **No floating-point mantissa swamping:** Adding many small terms to a large value (e.g., `4096 + 1024 × 1 = 5120`) is exact in `Q15.16` fixed point.
- **M1 (`A13/H13`):** Uses a floating-point-style accumulator that **does** suffer mantissa swamping on large + many-small sums (e.g., `4096 + 1024 × 1 = 5116`). Do not assume M2+ exactness guarantees M1 exactness on long high-dynamic-range FP16 contractions.
- **Private `ANEBinaryPoint` caveat:** Research has shown an undocumented private MIL attribute (`ANEBinaryPoint`, tracked in #3775) can shift the accumulator's fractional bit count on private ANE runtimes, but shipping Astronomical builds must **not** rely on private attributes. Instead, keep activations and weights scaled cleanly into the default `Q15.16` sweet spot using public ops.

### 4. Cross-chip Apple Silicon capability ladder (`M1–M6`)

Detect chip family from the CPU brand string, never from `MacXX,Y` model identifiers.

| Chip family | Compressed-weight DMA streaming | Geometry & op notes |
|---|---|---|
| **M1 (`A13/H13`)** | `int4-LUT` (`constexpr_lut_to_dense`) and `sparse` only (`int8` and `blockwise` fold to FP16 with zero speed gain) | Spatial/contraction max `16,384`; conv `kW <= 13`; floating-point accumulator swamping; `slice_by_size` on last axis can clamp `\|v\| > 4094` |
| **M2 (`A14/H14`)** | Adds native `int8` streaming | Adds `Q15.16` fixed-point accumulator, `topk`, `sort`, `dynamic_slice`; `slice_by_size` last-axis clamp still applies |
| **M3 (`A15/H15`)** | Adds `blockwise` streaming (all 4 formats) | Adds `sin`/`cos` and `global_argmax`; `slice_by_size` last-axis clamp still applies |
| **M4–M5 (`A16/H16–H17s`)** | All 4 formats; `25–31.4 TOPS` `W8A8` | Spatial/contraction max `65,536`; conv `kW <= 15` (M5); M5 GPU adds Metal 4 NAX; Core AI bonded compile mode `1` on M5 (`H17`) |
| **M6 (`H18+`, `macOS 27+`)** | 4-bit LUT `constexpr_lut_to_dense` verified exact vs CPU FP32 (`cos = 1.000000`); `~2×` ANE throughput vs M5 + 8-bit attention (`INT8` scores, `FP8` softmax/`P·V`) | Core AI bonded compile mode `2` on M6 (`H18+`); GPU gains Metal 4.1 `2×` hardware FP8 (`E4M3`) NAX — re-check GPU-vs-ANE crossover ceilings before offloading to ANE on M6+ |

## Quantization & numeric fidelity rules

### 1. Public CoreML8 Dynamic `W8A8` (`25–31.4 TOPS`) — zero calibration

- Pair per-channel signed `int8` weights (`constexpr_affine_dequantize`, `zero_point = int8(0)`) with `quantize(int8) -> dequantize(fp16)` activations.
- **Never ship static-scale `W8A8` on unbounded LLM activations:** Core ML MIL `quantize` requires a compile-time constant scale, which collapses catastrophically on deep-layer magnitude swings (measured `cosine = 0.0000` on `0.02×` quiet layers and `0.6217` on `40×` outlier layers).
- **Fix with Dynamic Per-Token Rescaling:**
  - `peak_t = max(reduce_max(|x|, axis=1), 2^-10)` → `x * reciprocal(peak_t)` → `quantize_dequantize_int8(scale = 1/127)` → `conv_int8` → `* peak_t` (`cosine >= 0.9991`).
  - For peak throughput (`28–31 TOPS`), fuse `x / peak_t` into the preceding GPU Metal kernel and pass `peak_t` as a `[1, 1, 1, T]` IOSurface input.
  - For severe channel outliers, an offline orthogonal block-128 Walsh-Hadamard transform (`X H^T @ H W^T = X W^T`) can further reduce peak-to-RMS ratio (`~3×`).
- **Never use per-tensor INT8 on wide MoE/FFN matrices:** A single outlier channel inflates the global scale for millions of weights; per-layer error compounds multiplicatively across `N` layers (`(1 + delta)^N`). Always use per-channel scales.

### 2. Small-block FP16 crossover

- When a block's FP16 weights are compact (`<= 6 MiB/layer` at `T = 512`, e.g., an MoE Shared Expert `2048 -> 512 -> 2048`), benchmark plain **FP16** against `DynW8`. Dynamic per-token rescaling overhead can outweigh INT8 bandwidth savings — plain FP16 often wins simultaneously on eval latency, cold load (`-33%`), op count, and precision (`0.99998` vs `0.9991`).
- Keep tiny scalar gates (e.g., `2048 -> 1`) in FP16 and fuse `gate + up`. Reserve `DynW8` for weight-heavy projections (`>= 16 MiB/layer` or `T >= 2,048`).

### 3. Low-bit compression: LUT palettization & paired-codebook VQ win, linear per-block falls to CPU

- **DO NOT use linear INT4 per-block (`constexpr_blockwise_shift_scale`) on small shards:** On 2–8 layer shards (and non-stateful graphs), Core ML's cost model silently schedules **100% of `ios18.conv` ops on CPU** with zero warnings.
- **DO use LUT palettization (`constexpr_lut_to_dense`)** when 4-bit or sub-4-bit weight compression is needed on ANE:
  - **4-bit per-grouped-channel LUT (`nbits = 4`, `group_size = 32`):** stays 100% ANE-resident (`MLComputePlan`), preserves high fidelity (`cos >= 0.9994`), halves shard size vs INT8, and streams natively across the full M1–M6 ladder.
  - **3-bit / Ternary-to-VQ paired-codebook LUTs:** Packing ternary or 3-bit weights into paired-codebook LUTs with per-output-channel scales (plus online Hadamard rotations / GPTQ / QAT where applicable) fits 27B-class models into `~6.4–9.7 GiB` on ANE (tracked in #3770 and #3779).
  - **Drafter LM-head sharing:** When pairing an ANE target with an ANE DFlash2 drafter, sharing the target's output head avoids duplicating a ~0.8–1.0 GiB LM-head table on ANE.

### 4. FP16 numeric peepholes & residual scaling

- **Native ANE hardware `LayerNorm` trick for exact `RMSNorm` (`[x, -x]`):** ANE has hardware-accelerated `LayerNorm` but no dedicated `RMSNorm` op. Concatenating `[x, -x]` along the normalized channel axis guarantees exact zero mean (`mean([x, -x]) == 0`), allowing ANE's built-in `LayerNorm` to compute exact `RMSNorm` on-accelerator without falling back to CPU/GPU or risking `x²` FP16 overflow.
- **Safe FP16 RMSNorm peephole (when decomposing manually):** Squaring `x` directly overflows FP16 and `Q15.16` on wide/outlier channels. Rewrite RMSNorm to scale by `1 / sqrt(d)` *before* squaring:
  ```text
  xs  = x * (1.0 / sqrt(d))
  rms = (mean(xs * xs, axis=channel) + eps / d).rsqrt()
  out = xs * rms * weight
  ```
  Mathematically identical, numerically safe on ANE.
- **Weight-only residual scaling:** For post-norm BF16 models whose residual stream exceeds `~32,752` (such as Gemma-family stacks), fold a constant scale `alpha < 1` into weights offline (`embed *= alpha`, `post_norm = alpha * (1 + w) - 1`) with zero runtime op overhead.
- **Norm & embedding convention sanity check:** If a newly converted model lands at `cosine ~ 0.92–0.97`, audit RMSNorm `(1 + gamma)` vs `gamma`, embedding `sqrt(d_model)` scaling, softcap placement, and residual downcast points before blaming quantization.

### 5. Known CoreML8 silent corruption bugs & vision attention rooflines

1. **Causal `scaled_dot_product_attention` silently drops the causal mask:** CoreML8's built-in `scaled_dot_product_attention` compiles cleanly (`off_ane = 0`) while **ignoring additive causal masks** on ANE (`cosine ~ 0.38`). Always decompose causal attention manually (`matmul -> mask -> softmax -> matmul`) in split-head 4D layout.
2. **Non-causal ViT `scaled_dot_product_attention` honors key-padding masks on ANE, yet is `2.66×` slower and breaks multifunction `BLOBFILE` packages (`#3799`):** At real Qwen4 ViT sizes (`H = 16, D = 72, P >= 576`), non-causal `ios18.scaled_dot_product_attention` with `[1, 1, 1, P]` key-padding masks runs on ANE (`off_ane = 0`, `cos >= 0.995`) ONLY in single-function (`main`) `.mlpackage` bundles (multifunction `functionName != nil` + `BLOBFILE` + SDPA fails `MLModel` load on `CpuAndNeuralEngine`), and runs **`2.66×` slower (`401.7 ms` vs `151.0 ms` baseline, `0.38×`)** at `P = 4,096`.
3. **High-patch pure-ANE Vision Self-Attention law (`#3799`):** On real 27-block Qwen4 ViT weights (`H = 16, D = 72, hidden = 1,152, padded_intermediate = 4,352`, `off_ane = 0`, `non_finite = 0`), **`SplitHead4dQueryTiled { minimum_patch_count: 1024, query_tile_size: 2048 }`** with upfront transposes placing `D = 72` contiguous on the last axis of both `Q` and `K` (`matmul(K [P, D], Q_tile [tile, D], false, true)`, `B = 1` `BC1S` `softmax(axis = 1)`, `16 MiB` score tiles) beats `QueryTiled(512)` by **`1.53×` at `4,096p`** (`1,984.8 ms -> 1,299.5 ms`, `cos = 0.9905`), **`1.44×` at `2,304p`** (`662.3 ms -> 459.4 ms`, `cos = 0.9966`), and **`1.20×` at `1,024p`** (`175.1 ms -> 147.1 ms`, `cos = 0.9967`) with one-time 3-bucket cold compile `170.9 s -> 294.8 s` (amortized by `astro_neural_engine_program_cache` + idle prewarming).
   - Do **not** "optimize away" the upfront `Q` transpose via divisible-tile reshaping (`matmul(K [D, P], Q_tile [D, tile], true, false)`): leaving `D = 72` strided regresses ANE latency by `+12%`.
   - Do **not** use batched `[H, P, 1, tile]` channel-axis softmax (`1.14×`), 2D online-softmax FlashAttention in FP16 MIL (`1.02×`, `4.4×` compile cost), or `W8A8`/`Lut4` expecting `4,096p` speedups (`< 0.3%` diff because attention dominates `4,096p`).
4. **`W8A8 conv_int8 -> silu` fusion emits garbage:** Feeding static `W8A8` `conv_int8` directly into MIL built-in `silu` compiles (`off_ane = 0`, `non_finite = 0`) yet produces uncorrelated noise (`cosine ~ 0.002–0.015`). Always emit `accurate_silu` (`x / (1 + exp(-x))`, clamped to `[-11, 11]`).
5. **Coarse activation LUTs:** Built-in `silu` (`4.6%` error), `sigmoid` (`1.7e-3`), and large-`x` `softplus` use coarse LUTs. Use `accurate_silu` and `relu(x) + softplus(-|x|)` where accuracy matters; note Core ML re-fuses `x * sigmoid(x)` back into inaccurate `silu`.

## Compiler ceilings, packaging, `MLState`, and cache hygiene

- **Weight & segment ceilings:**
  - Practical `.mlpackage` weight ceiling is **`~250 MiB`** (`~223 MiB` validated; `>= ~1 GiB` fails with `ANEF error -14`).
  - Max **`16` `BLOBFILE` weights** per ANE segment (`15` if scalar-operand binary ops like `pow` / `add(scalar)` / `mul(scalar)` exist).
  - Tensor rank `<= 5`; `<= 255` ports; `4 GiB - 1` packed weight bundle hash cap; `~119` process-wide ANE compile slots (`~128` e5rt).
  - Avoid sub-threshold toy graphs (`< [1, 256, 1, 64]` or very small standalone conv graphs), which can fail eval or silently route to CPU.
  - `concat` expects 2 inputs (decompose `> 2`); `dynamic_conv` compiles only at `B = 1`; on M1–M3, route `slice_by_size` off the last axis to avoid `|v| > 4094` clamping.
- **Known `ANECCompile` crashers & blocked ops:**
  - Never emit `mul(reduce_output, 0.0)` (construct zeros via `(t - t) + c`).
  - Apply `layer_norm` affine at rank 2 *after* reshaping back (inner rank-4 non-uniform affine fails at `D >= 1024`).
  - Never emit hardware-blocked ops: `non_zero`, `sliding_windows`, `reduce_prod`, `cumsum`, `bitwise_*`, `logical_*`, `nan_to_num` (ANE does not propagate NaN).
- **`MLState`, segmented KV (`KV_SEG`), & `RangeDim` invariants:**
  - `MLState` last axis must be a multiple of **`32` FP16 elements** (64-byte IOSurface row alignment); max `64` states/function; allocate `makeState()` once per sequence, never per token.
  - For long-context ANE (`64K–192K`), grow history lazily via **zero-copy segmented KV (`KV_SEG`)** (binding additional KV segments as context grows rather than allocating or copying one giant buffer) and evaluate `INT8` KV storage (`~1/3` smaller than FP16).
  - When combining `RangeDim` (`T = 1..max`) with `MLState`, always **trace at `T = max`** (never `T = 1`), verify `MLComputePlan` at both `T = 1` and `T = max`, and compare `T > 1` state writes against a sequential `T = 1` loop (`RangeDim` + `MLState` can pass `T = 1` and silently corrupt write addresses at `T >= 2`).
- **Multifunction weight deduplication:** When merging multifunction Core ML packages, overwrite semantically identical LUT/index blobs (`cosine >= 0.9999`) to share one blob and re-save with `PassPipeline.EMPTY` so Core ML's constant-folding passes do not break deduplication (`41%–50%` smaller packages).
- **`astro_neural_engine_program_cache` & macOS upgrades:**
  - Upgrading macOS can invalidate previously compiled `.mlmodelc` / Core AI ANE plans with Core ML `error -14` or load failures until recompiled from source packages. Key compile caches by **`(model/format digest, macOS build, app bundle ID)`**, make multi-package cold compilation **resumable** with live ETA progress, and **auto-purge + retry once** if loading a cached package fails.
  - Compile independent packages concurrently (`std::thread::scope`) and warm-load layer handles with bounded parallelism, cleaning up handles fail-closed on any error so `aned` stays healthy across repeated load/unload cycles.
  - Watch Core ML's per-binary-name system compile cache footprint when running local experiments (do not proliferate throwaway binary names that each accumulate gigabytes of stale ANE plans).

## Dual ANE + GPU routing & IOSurface hand-off rules

1. **Route by measured roofline, never by intuition:**
   - **Keep on GPU (M5+):** Causal/sparse SDPA (`2.6×–6×` faster on GPU), Gated DeltaNet chunked recurrence (`7.3×–49×` faster on GPU Metal 4 NAX), routed MoE experts, standalone `SwiGLU` (`~11×` slower E2E on ANE), standalone `Conv1d + SiLU` (`~4.2×` slower E2E), narrow-output hyper-connections, and memory-bandwidth-bound `T = 1` decode.
   - **Offload to ANE:** Compute-dense `W8A8` static projections, fused SwiGLU MLPs, and full multi-block vision encoders — especially when launched **concurrently** alongside heavy GPU kernels (e.g., Shared Expert or `in_proj_z` / `q_gate` alongside routed MoE / GDN / full attention, or multi-image vision encoding pipelined behind GPU prompt prefill).
2. **Count IOSurface & host staging costs explicitly:**
   - A synchronous GPU → ANE → GPU round-trip costs `~0.6–2.8 ms`. Concurrent ANE‖GPU pipelining only beats GPU-only when CPU/IOSurface staging and synchronization stay small relative to the overlapped window.
   - On MLX IOSurface readback, **never call `copy` after `astype`** when converting `Float16 -> BFloat16` (`astype` already allocates an owned buffer; `copy` is only required for same-dtype `Float16`).
   - Emit channel-major `[1, C, 1, T]` FP16 (and `PreScaledW8A8` peaks) directly from preceding Metal kernels into `PageAlignedFp16Pool` rather than dispatching standalone transpose kernels.
3. **Prevent `aned` contention:**
   - Pause concurrent text-prefill ANE slices while multi-image ANE vision encoding is in flight (`AsyncOverlapCore` pause guard) so vision and text programs never contend on `aned`.
4. **Memory governance:**
   - Account active ANE programs in `neural_engine_wired_bytes` inside `MemoryLedger` and release warm idle buckets / overlap handles cleanly when `maximum_mlx_memory_gb` drops.

## Verification, parity & measurement protocol

1. **Placement gate (mandatory before every benchmark):**
   - Load with `CpuAndNeuralEngine`, assert `operations_off_neural_engine == 0` and `gpu == 0` via `MLComputePlan`.
   - When diagnosing unexpected latency or heat, confirm real ANE silicon activity (`~1.4 W` on the ANE rail vs `0 W` CPU fallback) via `powermetrics --samplers gpu_power,ane_power`.
2. **Numeric stress & parity oracle:**
   - Stress-test `0.02×` quiet activations, `40×` outlier activations, and real checkpoint tensors (`cosine >= 0.999` per layer, `non_finite == 0`).
   - Build reference greedy oracles with an explicit raw-logit `argmax` loop (never `model.generate(do_sample=False)`, which still applies `repetition_penalty`) and forward hooks (never `output_hidden_states[-1]`, which includes final norm).
   - **Sparse MoE FP16 control protocol:** On high-expert-count MoE models, even lossless FP16 ANE (`0.99998` per-layer cosine) can drift to `~0.99` chained logit cosine from top-k router tie flips while keeping `32/32` exact greedy matches. Always pair quantized ANE chained checks with a lossless **FP16 ANE control**.
3. **End-to-end A–B–A serving verdict:**
   - Verify GPU quiescence (no active daemon requests or background GPU workloads).
   - Disable `astro_ssd_prompt_cache` for prompt-prefill measurements; enable it for long-prompt decode measurements at the model's real sampling temperature (`temperature > 0`, never greedy `T = 0`).
   - Report GPU reference ms, ANE compute-only ms (TOPS), full GPU↔ANE↔GPU E2E ms, cosine, max abs error, and same-sitting A–B–A served prompt/decode throughput before promoting any change.
