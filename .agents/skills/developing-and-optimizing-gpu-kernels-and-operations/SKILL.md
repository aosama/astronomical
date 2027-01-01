---
name: developing-and-optimizing-gpu-kernels-and-operations
description: The lessons that really moved Astronomical's GPU speed, and the ideas that measured as dead ends. Use before writing or changing a Metal kernel, fusing MLX operations, changing how a model's graph is submitted, tuning tile sizes or prompt chunk sizes, or proposing any GPU speed-up for prompt reading or replies.
---

# Developing and optimizing GPU kernels and operations

Follow `AGENTS.md` (the "Metal Kernels Are First-Class Files" rules), `docs/glossary.md` and the `profiling-and-measuring-llm-gpu-performance` skill. This skill records what actually changed speed on Apple GPUs in this codebase, with the numbers, so the next kernel starts from what is known instead of from a guess. Every lesson below was measured; several ideas that sounded certain were measured as losses, and those are recorded too.

## First principles (what actually moves speed)

Speed work in this repository rests on a short set of physical and structural facts. Everything else is a specialization of these.

1. **A kernel can only remove time the hardware is not already using.** Compare arithmetic (TFLOP/s) and memory bandwidth (bytes/s). At either ceiling, stop. Below both is headroom.
2. **Prefill and decode have different bounds.** A held-model reply token is GPU-busy ~96–98% of its time and weight-read near bandwidth: further kernel wins are rare; drafting that shares weight reads across kept tokens is the remaining multiplier. A prompt chunk is often short of both ceilings on MoE gathers, and that is where custom kernels won.
3. **Removing traffic beats rearranging arithmetic.** The wins that shipped fused away large intermediates (gate/up never written) or deleted reorder copies (read through a sort index). Fusions that leave the GPU already full (gate+up joined while MLX already overlaps them) look great alone and disappear in serving.
4. **Host↔GPU hand-offs are first-class cost.** A blocking mid-token eval is ~150 µs; shared-event hand-offs are ~20× a fast synch. Count crossings before writing shaders. Bookkeeping that must happen mid-layer belongs on the GPU inside the graph when possible.
5. **Serving, not the kernel alone, is the verdict.** A primitive measured in isolation overstates the served gain. Confirm through the served engine (`load_paging_experiment_engine` + profiler's `compare_procedures`) with bit-identical logits before shipping.
6. **Shape is a performance parameter.** Rows per expert (prompt chunk size), tile geometry, and launch order change the same arithmetic's wall time. Race candidates at the model's real shapes and at more than one token count; never pick by reasoning alone.
7. **Exact bits are the model.** A faster path with different bits is a different model. Match the right bit reference (see `profiling-and-measuring-llm-gpu-performance`), prove hard shapes, probe at load, and refuse cleanly.

## The primitives prompt prefill actually rests on

For a Qwen3.5 MoE pack such as **Tiel-Coder-35B-A3B-oQ6e-vision-MTP** (oQ6e, vision, MTP head), prompt reading is these pieces. MTP drafting and the draft vocabulary are **decode** primitives and are out of scope for prefill speed.

| Primitive | Role on the prompt path | Where it lives |
|---|---|---|
| Layer-major prefill | One decoder layer across every prompt span before the next layer's weights | `layer_major_prefill.rs`, `layer_at_a_time_prefill.rs` |
| Per-layer prompt submit | Finish each multi-token layer before starting the next (`LayerSubmission::PromptLayer`) so `mlx_working_buffers` do not stack; measured 5–23% faster prompts (#2221) | `layer_submission.rs` |
| Prompt chunk size | Rows per expert for gathers/tiles. Automatic: **4,096** in-memory for MoE on M5+, else 2,048; SSD streaming uses its own fixed size when the model is not wholly held | `prompt_processing_chunk_choice.rs` |
| Sorted routing without row copy | Sort indices; next op reads token rows in place | `token_row_gate_up.rs`, tiled gate/up |
| Tiled sorted-expert stack (2/4/6-bit) | `astro_primitive_sorted_expert_gate_up_swiglu_*` then `astro_primitive_sorted_expert_tiled_matmul_*`, tile list on GPU | `model-primitives/sorted_expert_matmul/`, `tiled_routed_experts.rs` |
| MLX sorted `gather_qmm` fallback | Sorted copy + gather for gate/up/down + compiled SwiGLU when probes fail, rotation present, or chunk too short | `paged_execution.rs` |
| Shared-expert combination | Weighted sum / shared expert Metal helpers after routed experts | `paged_shared_expert_combination.rs` |
| GDN multi-token path | Linear-attention layers: `gated_delta_sequence` (+ boundary checkpoints for astro SSD); fused `gdn_decode_prework` when eligible (despite the name, used for multi-token spans including prefill chunks up to `MAX_FUSED_TOKEN_COUNT`) | `gated_delta.rs`, `gdn_decode_prework_kernel.rs` |
| Full attention | MLX attention over the active KV prefix on full-attention layers | `full_attention.rs` |
| Dense quantized linears / norms | MLX affine QMM and `rms_norm` for non-expert projections | `quantized_linear` / decoder layer |
| Capability probes | Keep custom kernels only where bits match; silent fallback cannot be measured | `streaming_expert_runtime_loading.rs`, `custom_metal_kernels_in_use.rs` |
| Astro SSD prompt cache publish | After the last layer of a span; must not block the GPU path (background publish removed ~450 ms on a 15K prompt) | `prefill_advance.rs` |
| Expert residency during prefill | Held whole model: no SSD expert pages. Streaming: operation-local pages; a complete layer may be held when the chunk routes all experts (#2221) | `forward.rs`, `held_prompt_expert_layer.rs`, `phase_aware_expert_residency.rs` |
| Vision tower (when images present) | Runs once before layer-major text prefill; injects embeddings at image pads | `prefill_forward.rs`, vision path |

**oQ6e Tiel on a probed M5 (held weights, typical 2,048–4,096 spans):** the prompt MoE path prefers the **6-bit tiled astro kernels** when average rows/expert meet the minimum. It does **not** take the 4-bit-only token-row gate/up split. MLX `gather_qmm` is the fallback, not the default on that Mac.

Standing measurements: `cargo measure prefill-chunk-breakdown`, `measure prefill-served-chunk`, `measure prefill-between-layers`, `measure sorted-expert-tiled-layer-verdict`, `measure sorted-expert-matmul-served-chunk` (needs `--configuration` with the pack), `measure paged-prefill` for SSD streaming.

## First: is there anything to win?

Before writing a kernel, find out how far the operation is from its ceiling.

- **Compare the kernel with both ceilings**: arithmetic (TFLOP/s) and memory bandwidth (bytes moved per second). `cargo measure prefill-chunk-breakdown` reports which one a kernel is near.
- **Read the alone-time, not the in-graph window, when they disagree.** `arithmetic_share` and `limited_by` divide the ceiling by `compute_us`, the GPU window while the node sits in the whole graph. On the wide 2-bit projections that window was about 29 ms because it overlapped the neighbors, so the report said `limited_by: neither` at about half the arithmetic ceiling. The same kernel synchronized alone (`serial_duration_us`) was about 15 ms, 21-25 TFLOP/s. The other trap is a host timer around one `eval`: launch and allocation made the same kernel look like 11-17 TFLOP/s. For a short kernel the alone-time swings the other way, because synchronizing it costs more than the kernel; there `compute_us` was the one that matched the ceiling. Take the reading that matches the arithmetic ceiling's own microseconds, and throw away a verdict that came from the inflated one.
- **At a ceiling, stop.** Bonsai 2.5 27B's 2-bit prompt projections run at 22-25 TFLOP/s, and the attention projections of Ornith 35B-A3B at about 95% of the arithmetic ceiling. A one-token 4-bit expert multiply reads at 240-255 GB/s, the Mac's bandwidth. No shader beats those numbers. The same band was measured again on the Qwen3.8 27B ternary pack at 2,048 rows: every prompt projection was `affine_qmm_t_nax` with the staged tile (`wm=4`, `wn=1`, `bm=64`, `bn=64`), and the alone-time sat on that ceiling for the wide projections and for the narrow ones.
- **Below both ceilings is headroom.** Ornith 35B-A3B's gathered expert multiplies were about 80% of a prompt layer and reached only 30-60% of either ceiling. That is where the tiled kernels below won.
- **Decode on a held model is bandwidth-bound.** A reply token is GPU-busy 96-98% of its time and reads its weights near the bandwidth limit. The multiplier left for replies is drafting, which shares one pass's weight reads across several kept tokens, not a faster kernel.
- **Small-batch MoE verify (4–8 rows) multiplies are already near bandwidth too.** On Ornith 122B mixed-2bit (`cargo measure ornith-122b-verify-ceilings`), MLX's 4-bit dense `affine_qmv_nax` is already `limited_by="data_movement"` and nearly flat from 4 to 8 rows (358 vs 362 µs/layer), and MLX's 2-bit routed-expert `affine_gather_qmv_fast` already takes only 11.4–12.1 ms GPU across all 48 layers at 4 rows (with duplicate experts across rows hitting GPU L2/SLC). Check non-multiply overhead, KV slab rereads, and `astro_expert_cache` / memory-governance policy before writing small-batch verify matmul shaders.

## The lessons that moved the needle

### 1. Fuse so intermediates never reach memory

The biggest win came from a kernel that computes gate, up and SwiGLU in one pass and writes only the activated row. The two projection outputs never touch device memory. Together with lesson 2, a prompt layer's routed experts took 17.2% less GPU time than the **4-bit** route before it (token-row matmul for gate and up, MLX compiled SwiGLU, MLX sorted `gather_qmm` for down; 12 of 12 rounds, same bits), and a served 2,048-token chunk on that 4-bit path ran about 3.8% faster. At **6 bits**, against MLX's full sorted gather route (the baseline 6-bit used before the tiled kernels shipped), the same kernels took 23-26% less GPU time, and a served 2,048-token **Tiel-Coder oQ6e** chunk ran **7.1%** faster with identical logits (`cargo measure sorted-expert-matmul-served-chunk`).

Do not conflate those figures: 17.2% / ~3.8% are the 4-bit baseline race; 23-26% / 7.1% are the 6-bit (Tiel) race. Layer GPU time is not served-chunk wall time.

Fusion pays when the fused-away intermediate is large and is written then read straight back. It does not pay when the GPU is already full (see "Ideas that measured as losses").

The same "remove memory traffic" principle applies to **draft-tree full attention**: MLX's vector attention kernel only stays row-exact while `rows × query_group ≤ 32` (`most_tree_rows_an_exact_attention_call_takes`), so wide-GQA models (`query_group = 16`, e.g. Ornith 122B's 32Q/2KV) fall back to 2-row groups and reread the entire KV slab twice at 4 rows (four times at 8 rows). `row_exact_tree_attention` (M5 matrix units, 16 query vectors per tile, `SUPPORTED_QUERY_GROUPS = [6, 8, 16]`, up to 8 tiles) reads the KV slab once for every row while preserving 1-row bit-exactness (`cargo measure row-exact-tree-attention`).

### 2. Read through an index instead of copying to reorder

MLX's sorted gather route first copies every token row into expert order, then multiplies. Our gate/up kernel reads the token rows in place through the sort order (`row = order[i] / TOPK`). The copy is gone, and with it most of the transient memory: about 40 KB a prompt token instead of about 88 KB. On a large prompt that saves time and `mlx_working_buffers` together.

Whenever an operation exists only to put data in a convenient order for the next operation, try making the next operation read through the order.

### 3. Do the bookkeeping on the GPU, inside the graph

- The tiled kernels need a list of (first row, expert, row count) tiles. One threadgroup of 1,024 threads builds it on the GPU (`astro_primitive_sorted_expert_tile_list.metal`), so the host never reads routing back mid-layer.
- In-graph route lookups (`crates/engine/graph-host-step`, a host step that runs as an MLX primitive on MLX's CPU stream) removed per-layer host round trips on SSD streaming: Flash-Next 34 GB rose from 17.8 to 19.3 tokens a second, Ornith OptiQ 16 GB from 48.6 to 56.0.
- A blocking evaluation in the middle of a token costs about 150 µs. Under Metal shared events, a hand-off costs about twenty times what it costs under fast synch.

Count hand-offs before writing arithmetic. A wait between the host and the GPU is often worth more than a faster kernel.

### 4. Tile size and launch order are tuning knobs, so race them

The same arithmetic ran at different speeds depending on how the grid handed out work:

| Change | Result |
|---|---|
| Gate/up row tiles of 96 rows | Kept for chunks below ~96 rows an expert |
| Gate/up 128-row tiles + served 64-row down | On 6-bit 35B-A3B (Tiel) at 4,096 tokens / 128 rows an expert: **−2.5% to −3.2%** wall vs 96/64, 11–12 of 12 rounds, same bits (`cargo measure tiel-6bit-tile-rows`). At 2,048 / 64 rows: **slower** (~+4%); at 8,192: within spread. Served path picks 128 only from `gate_up_schedule_for_average_rows_per_expert` (≥96). Widening both multiplies to 128 was only −1.8%. Served Tiel chunk logits matched MLX at 2,048 and 4,096 (`cargo measure sorted-expert-matmul-served-chunk` and `cargo measure sorted-expert-matmul-served-chunk-4096`). |
| Row tiles of 128 on a 2,048-token 35B prompt (earlier whole-prompt race) | Slower (6,127-6,335 ms against 5,995 ms), reverted as a global constant |
| Down projection: 64-row tiles in groups of 32 on the grid's x axis | One layer's routed experts 6.16 ms against 6.43 ms at 2,048 tokens; 19.31 against 20.02 ms at 8,192 |
| `tiles_per_grid_group` 16 or 64 vs 32 (6-bit 35B at 2,048) | Within spread |
| Double-buffered 64-deep weight steps, one barrier a step | Part of the 17.2% kernel win |

Never pick a tile shape by reasoning alone. Race the candidates at the model's real shapes and at more than one token count. A schedule that wins at Automatic's MoE chunk (4,096 on M5) can lose at 2,048 — make it depend on rows per expert.

### 5. The prompt chunk size is a kernel parameter

Wider spans give each expert more rows, so the tiles fill. At real 35B-A3B shapes, routed-expert cost fell from 3.0 µs to 2.4 µs a token between 2,048 and 8,192 tokens (oMLX's kernels showed the same curve).

Served on an M5 Pro, 4,096-token chunks read a 15K prompt 7.6% faster than 2,048 (30K: 2.3%) for 0.35 GB more peak memory. A dense 9B showed no difference beyond run-to-run drift.

The engine now picks this itself: the in-memory chunk's Automatic size is 4,096 for models with experts on an M5 or newer and 2,048 elsewhere (`prompt_processing_chunk_choice`). That gain is from filling expert work (more rows per expert), not from one particular kernel family: when the chunk-size race was run, the 6-bit 35B-A3B still used **MLX's sorted gather route** and still read the same prompt 6.4% faster at 4,096 (alternated runs). Those tiled 6-bit kernels have since shipped; on a probed M5, oQ6e packs such as Tiel prefer them. The chunk-size lesson still stands; the "6-bit uses only MLX kernels" wording does not describe today's default path.

When a kernel's efficiency depends on rows per expert, measure the chunk size with it. Memory, macOS's roughly 10-second limit on a GPU command buffer, and how often a request can be cancelled set the upper bound.

### 6. Let multi-token fused kernels serve prompt spans too

The gated-delta prework kernel (rolling window, conv1d, SiLU, split, both RMS norms and scales in one launch) had been capped at 4 tokens, so longer spans ran the composed operations. Raising the cap to 16,384 (`MAX_FUSED_TOKEN_COUNT`) and proving the bits at 2,048 rows and an uneven 37-row tail gave about 50 ms on a 15K prompt. Despite the `gdn_decode_prework` name, eligibility is by token count and dtype: multi-token prefill chunks on linear-attention layers take it when the probe kept the kernel.

That was less than predicted: estimates of a fusion's gain are routinely too high. Look for fused kernels that already exist before writing new ones.

### 7. Learn from the fastest implementation available, then race it in one process

The tiled schedule follows oMLX's tensor-unit sorted `gather_qmm` (Apache-2.0, credited in the commit). Reading the fastest competing code saved days. Build both kernels from source in one process and race them using the protocol in `profiling-and-measuring-llm-gpu-performance` (bits first, alternating order, and rotating across multiple layers to exceed GPU L2/SLC for weight-streaming kernels).

### 8. Look outside the kernels before blaming them

Split the whole prompt or token budget with `profiling-and-measuring-llm-gpu-performance` first; twice, the biggest measured gap was not a multiply kernel:

- **Prefill (`astro_ssd_prompt_cache`)**: Synchronous block publishing after the last layer cost ~450 ms on a 15K prompt (fixed by publishing on a background thread); odd block boundaries split spans (fixed by aligning blocks to the chunk).
- **Streaming decode/verify (Ornith 122B mixed-2bit + DFlash-2 at 36 GB)**: Served 4-row verify took 65–72 ms/forward while all 48 layers of GPU multiplies were only 28.6–29.3 ms. Stale macOS `host_statistics64` readings (355–717 ms lag vs a 300 ms window, plus allocation-lag dips) caused `system_wired_governance` to evict 43–129 whole expert tables (9–26 GB) per reply and trigger 12–24 in-graph refusals. Fixing those control-loop bugs plus enabling `query_group = 16` in `row_exact_tree_attention` lifted drafted decode from 30.9–37.0 to 46.8–48.5 tok/s (short) and 25.3–35.5 to 41.9–43.3 tok/s (long) with zero refusals and zero new multiply shaders.

## Ideas that measured as losses

Do not rebuild these without new evidence.

| Idea | What happened | Why |
|---|---|---|
| Joining gate and up weights into one gathered multiply | Kernel alone: 23.6% less GPU time. Served engine: within spread, at 11 GB extra memory. Joining inside the graph: +33% | MLX already runs the gate and up gathers concurrently in a real layer, so the GPU was already full. A single-kernel verdict does not see that overlap. |
| Fusing Flash-Next's lane mixers | 9,678 → 8,135 primitives a token for +1% (bit for bit) | A primitive costs about 0.3 µs in a real token, not the 3-4 µs that dividing unexplained time by primitive count suggested. Small proven gains are still kept. |
| Raising MLX's ops or megabytes per command buffer | Slower | MLX's own split points are tuned; leave its limits. |
| One graph per reply token instead of submitting every 3 layers | +3% on 9B, +1.5% on 27B (slower) | MLX then splits on its own limits and the GPU waits more. |
| A custom ternary matmul for Bonsai | No headroom | MLX's 2-bit kernel is already at the arithmetic ceiling and 3-20% faster than float16. Re-measured on the Qwen3.8 27B ternary pack: the prompt path is the staged NAX tile, and a bit-plane decode would be working on a kernel that is already arithmetic-bound. The in-graph `limited_by: neither` on those nodes was the overlapped `compute_us`, not spare arithmetic. |
| Zero-copy mapped buffers for expert pages | 2.8× slower cold, 2.9× warm | Faulting pages in during the kernel costs more than the copy it saves. |
| Computing missed experts on the CPU | 0.38 ms an expert on a core against 0.012 ms on the GPU | The read still has to happen; the CPU only adds compute. |
| Custom grouped small-batch 2-bit routed-expert kernel (4–8 rows, Ornith 122B) | 2.2×–2.8× slower than MLX (26.5–32.2 ms vs 11.4–12.1 ms GPU scaled to 48 layers) | Holding multi-row accumulators + dequantized weights raised register pressure and cut occupancy; MLX's `affine_gather_qmv_fast` already streams near bandwidth and hits GPU L2/SLC on duplicate experts across rows. |
| Register-ordered dense projections (`RowBatchedMatmulKernels`) on MoE 4-row verify | Tied MLX at 4 rows (352 vs 358 µs/layer), slower at 1 row (`cargo measure ornith-122b-verify-ceilings`) | MLX's 4-bit `affine_qmv_nax` is already `limited_by="data_movement"` at 4–8 rows; dense-model 16-row wins do not transfer to 4-row MoE verify. |
| Fusing in-SRAM tile top-16 inside 4-bit register-ordered draft output-head matmul (`#3645`) | Slower +7.0% to +23.3% GPU (`C=60` 4-simdgroup) and +32% GPU (`C=320` 1-simdgroup `noinline`) on `37,504` and `98,304` shortlists; within spread on `248,320` | `register_ordered_matmul_4bit` (`SK=1`) already streams at 250–284 GB/s DRAM ceiling with 0 B threadgroup SRAM and 0 barriers; keeping it untouched and eliminating `-inf` padding + `concatenate_axis` + `take_axis` via `shortlist_logits_top_k_with_dynamic_merge` won 12/12 rounds GPU faster (`-3.6%` to `-4.8%` GPU, `-4.9%` to `-8.2%` wall, bit-exact) across all head quantizations. |
| Deduplicated multi-row grouped routed-MoE decode (`4–8` rows, Qwen4-35B-A3B 4-bit/5-bit, `#3701`) | Slower `+0.06` to `+1.98 ms` across 5 schedules (`0/12`–`4/12` rounds) on 40 real layers despite 0 B `alloca` and bit-exact (`0.00e0`) outputs | On real coding traffic (`37.7 / 64` unique experts/layer at `M = 8`), GPU L2 + SLC already absorbs ~26.3 duplicate expert accesses so ungrouped `moe_decode_gate_up` + `moe_decode_down_combine` already hit the 37.7-unique-expert DRAM floor (`~10.0 ms`); grouping adds single-TG routing sort overhead (`+0.30 ms`) and multi-row accumulator register pressure. |
| `16 KiB` XOR-swizzled weight SRAM, `kk += 16` inner loop, and `BM = 96/128` on 5-bit `down_proj` (`#3706`) | Slower on M5 Pro across 4 layers: XOR-swizzled `16 KiB` SRAM `+1.4%` to `+3.5%` on 4-bit `gate_up`; `kk += 16` `+9.3%` to `+12.0%`; `BM = 96/128` on 5-bit `down_proj` `+2.9%` to `+4.3%` (`0–2/12` rounds) | GPR pressure already sets occupancy in the tiled sorted-expert kernels, so XOR address arithmetic and extra loader GPRs (`row_offset`/`half_chunk`/`swizzle_mask` vs one `slot_offset`) cost more than saving 2 KiB SRAM, while `kk += 32` is needed to hide threadgroup/device load latency. Keeping `kPaddedStep = 72` with `0 B` `alloca` explicit locals + `uint32` UBFX `HeldHalfGroup<5>` won `-2.4%` GPU on 2K 4-bit `gate_up` and `-3.3%` to `-4.0%` on 5-bit `down_proj` with `0` differing bits. |
| Dense 27B (`qwen35-dense`) long-context (`52K`) prefill tweaks: submission interval `1 → 4`, chunk size `2×2,048 → 1×4,096`, pre-sized KV slabs (`0` realloc vs `256` growth), and SIMT `quantized_kv_prefill_sdpa` (`Int8`/`K8V5`) | Cadence `1 → 4` (`3,788 → 3,785 ms`, `8/12`), chunk `2×2,048 → 1×4,096` (`4,787 → 4,650 ms`, `5/12`), and pre-sized KV (`4,388 → 4,390 ms`, `6/12`) were all `WithinSpread`; `quantized_kv_prefill_sdpa` was **`10.5×` slower** (`167 → 1,750 ms`) | At `52K` on a 64-layer dense 27B (`H = 5,120`), dense `affine_qmm_t_nax` (`58.1%`) already runs at `88–95%` of M5 NAX arithmetic ceiling and the GPU is `99.7%` busy, so cadence/chunk/KV-realloc (`2.06 ms/layer` overlapped) have zero headroom, while SIMT quantized-KV SDPA lacks NAX matrix units. The remaining pure-GPU headroom was `D = 256` `steel_attention_dsplit` (`41.1%` of `52K` prefill, `16 KiB` SRAM, Q-first grid), where `astro_primitive_causal_prefill_sdpa_d256_nax` (`4 KiB` `half4` SRAM, `WM = 2`, `GQA_IN_TG`) beat MLX `10–12/12` rounds (`-10%` to `-18.5%` across `2K–100K`, `+3.5%` full-model at `52K`, `12/12`). Note: on M5 NAX `D = 256` SDPA, crossing `4 KiB → 8 KiB → 16 KiB` threadgroup SRAM (ping-pong or `BK = 64`) or allocating Pass-2 accumulator tensors (`+64` regs) hurts occupancy far more than saving a barrier (`148 ms → 158 ms → 231 ms`). |

The pattern: a kernel or primitive measured alone overstates what serving gains. Confirm any fusion through the served engine (`load_paging_experiment_engine` with the profiler's `compare_procedures`) before shipping it.

## Exactness: kernel-specific pitfalls

Follow the bit-exactness reference rules in `profiling-and-measuring-llm-gpu-performance` (drop-in replacements match MLX's route bit-for-bit, including SwiGLU sigmoid and accumulation order; row-exact draft-tree verify kernels match their own 1-row step bit-for-bit). In Metal kernels and contracts, also guard against:

- **Hard kernel shapes**: cover an uneven tail (37 rows), every row routed to one expert, large spans (8,192 tokens), and inputs the kernel must refuse.
- **Shape-dependent MLX kernel selection**: MLX's `GatherQMM` picks a tiled or a per-row kernel by row count and expert count, and the two round differently. Paged and fully held expert tables once gave different replies for that reason, and it looked like an `astro_expert_cache` bug for days. When two paths disagree, compare greedy replies first, then suspect a shape-dependent kernel choice.
- **Load-time capability probes**: run the kernel once at model load, keep it only where bits match, and count every refusal with its reason.
- **Fixture index overflow**: a 32-bit index product in a fixture once produced negative expert ids and all-zero outputs. Use 64-bit arithmetic for index math in fixtures.

## Hardware generations

- **M5 tensor units (NAX).** MLX enables its NAX kernels from the real device generation. `MLX_METAL_GPU_ARCH` only changes which metallib is loaded; the kernels can only be switched off by building MLX without them. An M5 cannot stand in for an M1-M4.
- **Older Macs take MLX's route.** On a Mac without NAX the probe refuses the tiled kernels, and MLX's gather route runs, with its sorted copy and roughly twice the transient memory a token.
- **Tuning is per generation.** A tile shape, grid layout or chunk size tuned on M5 is a verdict about M5. Mark per-generation choices in code, and measure on real older hardware before changing what they run.

## Mechanics in this repository

- Kernels live in `.metal` files under a `metal/` folder beside their launcher, named `astro_<scope>_[<owner>_]<operation>`, each opening with its `// @` signature block. Shared helpers go in `.h` files, and shared bodies in `<name>_body.metal`.
- Add a `@compile-with` line for every template combination you launch. `cargo xtask check-metal-kernels` compiles each one offline exactly as MLX wraps it.
- Declare only through `declare_metal_kernel` with the build-script constant. Helpers several crates share go in `crates/engine/model-primitives/src/metal_common/`.
- Metal reserves type names, so a variable named `half` does not compile.
- Every kernel ships with:
  - its exactness contract kept as an entry of `verification/contracts.yaml` (for example `cargo contract sorted-expert-tiled-matmul`);
  - a capability probe where serving depends on it;
  - a speed verdict kept as an entry of `verification/measurements.yaml` (for example `cargo measure sorted-expert-tiled-layer-verdict`), so the answer can be checked again in seconds.
- GPU tests under `crates/` and `apps/` take `#[file_serial]`.

## Checklist before proposing a kernel or fusion

1. Split the time budget. Name the operation's share and its distance from both ceilings.
2. Look for an existing fused kernel, or a faster implementation elsewhere (MLX, oMLX, mlx-lm), and read it.
3. Ask whether the idea removes memory traffic (intermediates, reordering copies) or hand-offs. Those are what moved the needle. Fewer primitives alone did not.
4. Prove the bits against the right reference, then race and confirm through the served engine following `profiling-and-measuring-llm-gpu-performance` (including a guard model and a `verification/measurements.yaml` measurement entry).
