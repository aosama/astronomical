---
name: model-onboarding-checklist
description: End-to-end 360-degree architecture, correctness, and performance checklist for onboarding a new model family, architecture variant, or quantization pack into Astronomical. Use whenever onboarding, integrating, validating, profiling, optimizing, or adding a model (chat, vision, MoE, speculative/MTP/DFlash2, image, speech, embedding, decision, or Apple Neural Engine) to the engine or download catalog. Enforces crate layering, zero-duplication reuse of model-primitives and shared engine crates, first-class Metal shader practices, profiler-driven prefill and decode optimization, astro_ssd_prompt_cache persistence, SSD expert streaming, speculative rewind safety, vision, tool calling, thinking controls, and acceptance testing.
---

# Model onboarding checklist (360°)

Follow `AGENTS.md`, `docs/glossary.md`, `profiling-and-measuring-llm-gpu-performance`, `developing-and-optimizing-gpu-kernels-and-operations`, and `developing-and-optimizing-neural-engine-programs`. This skill is the complete engineering standard for bringing a model from raw weights to production-grade serving in Astronomical — without architectural drift, duplicated code, left-on-the-table GPU performance, or silent capability gaps.

## Core principles

1. **No silent gaps.** Every checklist area closes in the onboarding issue/PR as **Pass** (verified with evidence), **N/A** (one-sentence reason), or **Deferred (#issue)** (public issue linked + fail-closed runtime behavior). Never ship a model with a capability quietly turned off (such as `astro_ssd_prompt_cache` disabled) or a fallback firing silently without standing telemetry.
2. **Reuse and promote shared primitives before writing family code.** Astronomical serves many model families; duplicated math, kernels, state bridges, or paging loops across families are architectural defects (and fail `cargo xtask check-duplication`). Put general math and Metal kernels in `crates/engine/model-primitives`, family-kind loops in the kind's shell crate (`text-generation`, `image-generation`, `speech`, `decision-models`), and keep family crates thin.
3. **Separation of concerns and small functions.** Each module and function does one job: artifact discovery, config parsing, shard-index tensor validation, weight binding, kernel launching, request state, and REST translation live in separate modules. Target ~40 lines per function (hard pre-commit cap: 80 lines via `cargo xtask function-length-budget`, zero `#[allow(clippy::too_many_lines)]`), keep cyclomatic complexity within the CRAP ratchet (`crap-complexity-ratchet`), put zero logic/functions in `mod.rs`, minimize closures, use domain-specific variable names, and never introduce ad-hoc environment variables for configuration.
4. **Profiler-first performance, with custom Metal shaders where headroom exists.** Profile both prompt prefill and decode with `crates/tooling/mlx-performance-profiler` at the model's real shapes before declaring onboarding done. Even a **1% proven GPU win** is worth keeping and building a custom Metal shader for — memorialized with "why" code comments and a standing entry in `verification/measurements.yaml`.

---

## 1. Architecture, crate layering, and zero-duplication reuse

`cargo xtask check-architecture` and `cargo xtask check-duplication` enforce strict one-way boundaries across the Cargo dependency graph. Design the onboarding around them from day one:

- [ ] **Choose the right home (new family vs variant vs weight-format crate):**
  - **New model family:** `crates/families/<kind>/<family>/` (registered in `crates/families/registry/model-family-registry/` and `crates/foundation/model-discovery/src/families/`, and wired behind an optional `family-<name>` feature in `crates/serving/model-serving/`). For text families, follow the four isolated Qwen-lineage family crates created by Epic #3721:
    - `crates/families/text/prism-ternary` (Prism Hadamard folded-ternary models; zero dependency on `astro-expert-cache`, `expert-atlas`, or `neural-engine`).
    - `crates/families/text/qwen35-dense` (dense Qwen 3.5 models).
    - `crates/families/text/qwen35-moe` (sparse Qwen 3.5 MoE models).
    - `crates/families/text/qwen4-hybrid` (Qwen 4 hybrid MoE + n-gram models).
  - **New architecture variant in an existing family:** isolate variant-specific layers and per-request state cleanly (e.g. `Qwen4ExpRequestState`) rather than scattering boolean flags through unrelated modules.
  - **Shared text format/config/vision helpers:** place family-neutral Qwen format, config, tokenizer, and vision traits in the narrow support crate `crates/families/text/qwen-format` (`family-role = "support"`), never inside another family crate.
  - **New quantization / weight layout:** place reusable format decoding in `crates/weight-formats/` or `crates/engine/model-primitives`, never entangled with `model-serving`.
- [ ] **Respect the hard layering rules (`cargo xtask check-architecture`):**
  1. `family-without-other-family`: a family crate must **never** depend on another family crate—within the same kind or across kinds—with zero exceptions. Shared logic between families of the same kind belongs in the kind's shell crate (e.g. `crates/families/text/text-generation`) or an explicit `family-role = "support"` crate (`crates/families/text/qwen-format`, `crates/families/decision/qwen-decision-backbone`).
  2. `support-crate-dependency-ceiling`: narrow support crates (`qwen-format`, `text-generation`) must **never** transitively reach architecture-specific hardware or weight-format crates (`astro-expert-cache`, `expert-atlas`, `neural-engine`, `prism-hadamard`, `qwen4-ngram-store`).
  3. `family-without-serving` / `model-primitives-without-serving` / `engine-core-without-serving`: lower crates never reach upward into `model-serving`.
  4. `model-discovery-without-mlx-bindings` / `policy-without-mlx-bindings`: `astronomicald` links `model-discovery` and `memory-policy`, and `astronomicald` **never links MLX**. No discovery or policy crate may reach `mlx-bridge` or `mlx-c-fork`, even transitively via build or dev dependencies.
  5. `check-crates-alone` & `model-serving-default-features`: every crate compiles cleanly in isolation with proper `direct-mlx` feature gating, and `cargo xtask check-crates-alone` checks `model-serving` with `--no-default-features --features <family>` (and `direct-mlx,<family>`) for every `family-*` feature declared by `model-serving`.
- [ ] **Audit and reuse existing shared crates before authoring new code:**
  - **`crates/engine/model-primitives`** (and `src/metal_common/`):
    - `affine_quantized_linear` & `affine_quantization_scheme` for quantized linears.
    - `attention` for default/YaRN RoPE frequencies and causal/sliding-window masks.
    - `sorted_expert_matmul` & `sparse_experts` for MoE routing sort, GPU tile-list building, 2/4/6/8-bit and mixed `4bit_8bit` / `8bit_4bit` tiled `gate_up_swiglu` + `down` Metal kernels, and weighted expert reductions.
    - `row_batched_matmul` for register-ordered 2-bit/4-bit multi-row verify projections.
    - `gpu_token_sampling` & `sampling_seed` for on-GPU token sampling and speculative coin draws.
    - `fp32_layers`, `linear_adapters`, `forward_pass_memory`, `live_memory_ceiling`, `performance_attribution`, and `synthetic_weights_test_support`.
  - **`crates/engine/astro-expert-cache`**, **`expert-atlas`**, **`expert-record-reader`**, **`graph-host-step`**: reuse `AstroExpertCache<Page>` (decayed-frequency & demand-weighted budgets, persisted warm history), expert record direct SSD reader, and MLX CPU-stream in-graph route lookup — never build a family-private expert paging table.
  - **`crates/engine/engine-core`**: reuse `astro_decoder_state_cache`, `astro_ssd_prompt_cache`, `speculative_decoding`, `structured_generation`, and `kernel_capability_registry`.
  - **`crates/families/text/text-generation`**: reuse the shared `generation_loop`, `FamilyDecoderState` (including its `astro_ssd_prompt_cache` persistence hooks), `astro_ssd_prompt_cache_visual_identity`, boundary checkpoint collector, and request memory release.
  - **`crates/foundation/` & `crates/tooling/vision-tower`**: reuse `artifact-validation`, `chat-template`, `memory-policy`, and `vision-tower`.
  - **Promote, don't clone:** when a new model needs a generalized version of an existing primitive (for example, a new bit-width combination in `sorted_expert_matmul`, a new `query_group` in row-exact tree attention, or a shared Metal header in `model-primitives/src/metal_common/`), extend the shared primitive so every family benefits.

---

## 2. Discovery, tokenizer, artifact validation, and memory admission

- [ ] **Folder discovery & download preflight:**
  - Discovery recognizes the folder deterministically without false-matching sibling families.
  - Check `apps/daemon/src/library/download/executable_preflight.rs`: legitimate checkpoint files (e.g. `tiktoken.model`, BPE ranks, safetensors, JSON configs) pass preflight while unsafe executable/pickle payloads remain refused.
- [ ] **Tokenizer & vocabulary parity:**
  - Support the checkpoint's exact tokenizer format (`tokenizer.json` BPE/Unigram or native `tiktoken` / `tiktoken.model` + `tokenizer_config.json`).
  - Verify BOS, EOS, pad, chat-turn, reasoning, vision-pad, and tool-call special token IDs, plus streaming byte-fallback UTF-8 decoding.
- [ ] **Strict config & shard-index tensor-spec validation (fail closed):**
  - Validate every required and optional `config.json` field (layer counts, head counts, RoPE parameters, nested MTP/drafter configs, n-gram/indexer fields, vision configs).
  - Validate every tensor name, shape, and dtype against `model.safetensors.index.json` (or single-shard header) before loading weights, including heterogeneous per-layer/per-projection quantization (`oQ4e`, `oQ6e`, mixed 4/8-bit, folded ternary, unquantized attention or MTP fusion projections, optional scale tensors).
- [ ] **Memory accounting & admission (`docs/glossary.md`, 1 GB = `1,073,741,824` bytes):**
  - Accurately account core weights, routed expert payload, `astro_decoder_state_cache` per-token growth, and `FamilyDecoderState::payload_byte_count()`.
  - Verify `complete_residency_decision` (resident vs SSD-streamed) and `memory-policy` ledger division (`mlx_working_buffers`, `mlx_buffer_cache`, `astro_expert_cache`, `system_wired_reserve_bytes`).

---

## 3. Numerical exactness, cross-backend safety, and first-class Metal kernels

- [ ] **Reference parity:** prove greedy tokens and logits match the upstream reference on short prompts, long prompts (`verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt`), and uneven chunk tails (e.g. 37 rows).
- [ ] **Cross-backend semantics:**
  - Apple Silicon Metal GPU: BF16/FP16 stability verified (no overflow/NaN in norms, RoPE, gates, or attention).
  - Linux CPU & NVIDIA CUDA (`docs/development.md`): `cargo check --workspace --all-targets` passes; custom Metal kernels demote cleanly via capability probes to public-MLX fallbacks; CPU float32 widening is applied if half-precision drifts; TF32 remains forbidden.
- [ ] **First-class Metal kernel rules (`AGENTS.md`):**
  - Every Metal shader lives in a `.metal` file under `metal/` beside its Rust launcher (zero C/C++/Metal source strings in Rust; shared helpers in `.h` or `<name>_body.metal`, cross-crate helpers in `crates/engine/model-primitives/src/metal_common/`).
  - Naming follows scope ownership: `astro_primitive_*` in `model-primitives`, `astro_family_<family>_*` in a family crate, `astro_format_<format>_*` in a weight-format crate.
  - Complete `// @` signature block (`@input`, `@output`, `@template`, `@compile-with` for every launched specialization, `@contract`, `@probe`), launched exclusively via `declare_metal_kernel` with build-script-generated constants.
  - `cargo xtask check-metal-kernels` compiles every specialization offline.
  - Ship every kernel with (a) a GPU exactness contract on non-zero/extreme inputs and hard shapes (37-row tail, all rows to one expert, 8,192-row span, invalid-input refusal; 64-bit fixture index math), and (b) a load-time capability probe registered in `kernel_capability_report` that logs active vs demoted status.

---

## 4. `astro_ssd_prompt_cache` (SSD prompt persistence)

- [ ] **Startup admission:** `astro_ssd_prompt_cache_serves_artifact` (or family equivalent) admits the model, and worker logs confirm `astro_ssd_prompt_cache_is_available=true`.
- [ ] **Complete state persistence via `FamilyDecoderState` (do not reinvent storage):**
  - Full-attention `astro_decoder_state_cache` keys/values and linear-attention/recurrent checkpoints round-trip through the shell's persistence bridge.
  - Any extra per-request state implements `FamilyDecoderState`'s four persistence methods (`astro_ssd_prompt_cache_sequence_tensors` for state that grows per block, `astro_ssd_prompt_cache_boundary_tensors` for rolling windows/histories at boundaries, plus `restore_astro_ssd_prompt_cache_sequence` and `absorb_astro_ssd_prompt_cache_boundary`), with tensor names disjoint from `layer_<index>_<role>`.
  - Also verify `FamilyDecoderState::append_evaluation_arrays` includes every array updated in-place that no forward output depends on, preventing unbounded lazy-graph growth across steps.
- [ ] **Restore exactness:** a prefix restored from `astro_ssd_prompt_cache` followed by new tokens produces identical greedy continuations (and logits within BF16 tolerance) to a cold full prefill.
- [ ] **Edge cases & resilience:** test full-prefix hit, partial-prefix hit, block alignment with prefill chunks, common-prefix stride, visual prefix identity (`astro_ssd_prompt_cache_visual_identity` so multimodal turns never poison text prefixes), quota eviction under `maximum_size_gb`, live rewrite if on-disk blocks were removed mid-process, and non-blocking background disk publication.
- [ ] **Multi-turn proof:** verify `astro_ssd_prompt_cache_restored_token_count > 0` on turn 2 of a real long-context conversation.

---

## 5. Memory governance and SSD expert streaming

- [ ] **Resident mode:**
  - Load-time `mlx_working_buffers` probe runs on a real prompt chunk and bounds `mlx_buffer_cache` (`measured_mlx_buffer_cache_limit_bytes`, at least 1 GB).
  - `system_wired_governance` tracks `vm.global_user_wire_limit` without wire-lag phantom evictions or `overflow_count > 0`.
  - Per-request buffers release cleanly at request end (`request_memory_release`) while `astro_expert_cache` remains warm across requests.
- [ ] **SSD streaming mode (when model exceeds 8 / 16 / 24 / 32 GB ladder rungs):**
  - Test under memory limits with cold `macos_file_cache` (`cargo xtask keep-model-cold`).
  - Verify `astro_expert_cache` capacity sizing, persisted demand-history warm seeding, and phase-aware prefill→decode handoff (`held_prompt_expert_layer`, `phase_aware_expert_residency`).
  - Verify `graph-host-step` in-graph route lookups, refusal tallies (`in-graph lookup counts`), and clean state snapshot rollback + retry on `MissedExperts`.
- [ ] **Lifecycle & long-load resilience:** verify model swap, `idle_model_unload_seconds` worker replacement, live `maximum_mlx_memory_gb` config reload, and SSE keep-alives (`apps/daemon/src/rest/sse_keep_alive.rs`) + truthful `/v1/status` phase reporting if cold load or Neural Engine compilation can take multiple seconds.

---

## 6. Speculative decoding, drafting, and rewind safety

- [ ] **Drafter integration:** verify MTP head, DFlash2 draft tree, wide context-copy windows (`supports_wide_context_copy_window`), fused target-pick verification (`verify_drafted_rows_for_token_choice`), and `registry/draft_vocabulary/` head slicing where applicable.
- [ ] **Exhaustive rewind matrix (mandatory for every multi-row verify path):**
  - Test partial acceptance across **the entire kept-row range** `1..=max_forwarded_rows`: `1` (all drafts rejected), below rolling-window length, exact rolling-window boundary, above rolling-window length, and `max_forwarded_rows` (all drafts kept).
  - Specifically check every fixed-size rolling window (such as an n-gram dilated convolution window of 9 rows or a short conv1d state) against the **widest possible verify block** (such as a 16-row wide context-copy draft!). Retain temporary verify inputs only for wide verify forwards and release them immediately on rewind or full acceptance.
  - Confirm every state piece rewinds identically to forwarding only the kept tokens: full-attention KV offset, linear-attention row-boundary checkpoints, all `FamilyDecoderState` tensors/histories, and draft-head state.
  - Confirm `MissedExperts` rollback during a multi-row verify attempt restores pre-forward state cleanly.
- [ ] **Row-exactness:** multi-row verify kernels (`row_exact_tree_attention`, `gated_delta_tree`, register-ordered projections) match their 1-row decode step bit-for-bit (`cargo measure dflash2-row-exactness` / `batched-kernel-row-exactness`).

---

## 7. Vision and multimodal support (when applicable)

- [ ] **Vision tower & pad injection:** validate vision tensor spec, weight binding, image preprocessing/tiling (`crates/tooling/vision-tower/`), dtype alignment when joining language embeddings, and pad-token injection before layer-major prefill.
- [ ] **Multimodal matrix:** single image, multi-image turn, multi-turn interleaved images + text, high-aspect-ratio/large images, and **tool-result images** (`apps/daemon/src/rest/tool_result_images.rs`).
- [ ] **Surface parity:** test across OpenAI Chat Completions, OpenAI Responses API, Anthropic Messages, and Thin Talk attachments.
- [ ] **Text-only fail-closed behavior:** models without vision reject image inputs with a clear validation error and do not advertise vision in catalog or `/v1/models`.

---

## 8. Chat template, tool calling, thinking controls, and structured outputs

- [ ] **Chat template (`crates/foundation/chat-template/`):** verify system/developer/user/assistant/tool message rendering, multi-turn history, tool-definition formatting, and special token boundaries.
- [ ] **Tool calling across OpenAI Chat, OpenAI Responses, and Anthropic Messages:**
  - Single tool call, parallel tool calls, `tool_choice` (`auto`, `none`, `required`, named tool), streaming argument deltas, graceful handling of malformed tool JSON, and 50K+ token multi-turn coding-agent tool loops.
- [ ] **Thinking / reasoning plumbing end to end:**
  - Wire model-specific thinking tags/controls through `crates/contracts/rest-contract/src/thinking_controls.rs`, `ipc-protocol`, OpenAI Chat (`reasoning_effort`), OpenAI Responses, Anthropic Messages (`thinking` budget/effort), Anthropic `/v1/messages/count_tokens`, and `apps/astronomical-cli` (`astronomical respond`).
  - Ensure streaming and non-streaming parsers separate reasoning content cleanly from assistant text and tool calls, and `"reasoning_effort": "none"` suppresses thinking tokens cleanly.
- [ ] **Structured outputs, budgets & cancellation:** verify `response_format` (`json_object` and `json_schema` grammar-constrained decoding), custom `stop` sequences, context reservation, and prompt mid-prefill / mid-decode client cancellation.

---

## 9. Non-chat modalities (when applicable)

- [ ] **Image generation:** `astro_image_prefix_key_value_cache`, steps/guidance/dimensions/seed, PNG output, `/v1/images/generations`.
- [ ] **Speech / TTS:** voice catalog, English number/phoneme normalization (`english-number-words`, `english-phonemes`), `/v1/audio/speech`, `astronomical speak`.
- [ ] **Embeddings:** single + batch inputs, vector dimension and norm bounds across GPUs, `/v1/embeddings`.
- [ ] **Decision models:** inference + LoRA/adapter training (`crates/tooling/decision-training/`).
- [ ] **Apple Neural Engine:** Follow `developing-and-optimizing-neural-engine-programs` — public CoreML8 multifunction/stateful compilation, `MLComputePlan` `off_ane == 0` / `gpu == 0` residency proof, `astro_neural_engine_program_cache` weight-fingerprint keying, SSE keep-alives during first compile, and clean non-macOS unavailability reporting.

---

## 10. Performance profiling and optimization (prompt prefill AND decode)

Follow `profiling-and-measuring-llm-gpu-performance` and `developing-and-optimizing-gpu-kernels-and-operations`. **Never guess, and never diagnose or tune from end-to-end REST/app wall times.** Always start in `crates/tooling/mlx-performance-profiler` (`cargo measure --list`).

### How to decide when to build a custom Metal shader (and where to put it)
1. **Profile against physical ceilings first (`measure_job`):** inspect each op's arithmetic (TFLOP/s) and bandwidth (GB/s) share. Check `serial_duration_us` (alone-time) alongside in-graph `compute_us` so overlapped ops are not misread as `limited_by="neither"`. If stock MLX is already at the hardware ceiling (e.g. 2-bit NAX prompt matmuls at 22–25 TFLOP/s, 1-row 4-bit QMV at 240–255 GB/s, or 4-row MoE `affine_gather_qmv_fast` hitting GPU L2/SLC), stop — do not write a redundant matmul shader.
2. **Write or extend a custom Metal shader when profiler evidence shows headroom in:**
   - **Large device-memory intermediates written and immediately read back:** fuse the producer/consumer chain in registers/threadgroup memory (e.g. tiled `gate + up + SwiGLU` never writing projection intermediates; fused `gdn_decode_prework` rolling window + conv1d + SiLU + split + dual RMSNorm; fused hyper-connection lane-mixing / centered-norm / residual projections).
   - **Reorder or gather copies:** read rows in place through a sort permutation (`row = order[i] / TOPK`) and build tile descriptors on the GPU (`astro_primitive_sorted_expert_tile_list.metal`).
   - **Repeated KV-slab or weight reads in multi-row verify:** e.g. `row_exact_tree_attention` reading the `astro_decoder_state_cache` KV slab once for wide GQA (`query_group = 6, 8, 16`) while preserving 1-row bit-exactness, register-ordered multi-row dense projections, or fused 1..16-row MoE decode/verify kernels.
   - **Host↔GPU synchronizations (~150 µs per blocking eval, ~20× under shared events):** move routing, tile-building, token picking/argmax, and state updates inside the GPU graph (or onto MLX's CPU stream via `graph-host-step`).
3. **Prefer reusable `astro_primitive_*` shaders over one-off family shaders:** when a shader solves a general pattern (new bit-width or mixed bit-width in `sorted_expert_matmul`, new `query_group`, grouped norm, weighted sum, register-ordered projection), add it to `crates/engine/model-primitives` (sharing C++/Metal headers in `src/metal_common/`) so every family gains it. Reserve `astro_family_<family>_*` for architecture-unique math.
4. **Race properly and keep even 1% wins:** compare with interleaved `compare_jobs` / `compare_procedures`, rotate across enough layers to exceed GPU L2/SLC on weight-streaming kernels, confirm in the served engine with identical bits, keep even a **1% proven improvement**, explain the lesson in code comments, and add reusable guards to `verification/measurements.yaml` (never `.cargo/config.toml` aliases for single measurements).

### 10a. Prompt prefill checklist
- [ ] Profile a full prompt chunk (`2,048` and `4,096` tokens + uneven `37`-row tail from `synthetic_coding_fixture.txt`) with `astro_ssd_prompt_cache` **disabled** and `skill.declare_to_models` **disabled**.
- [ ] Confirm layer-major prefill + `LayerSubmission::PromptLayer` (prevents `mlx_working_buffers` stacking across layers).
- [ ] Confirm optimal prompt chunk choice (`prompt_processing_chunk_choice`: 4,096 for MoE on M5+, 2,048 otherwise) and race tile row schedules across token counts (`gate_up_schedule_for_average_rows_per_expert`).
- [ ] Confirm custom prefill kernels (2/4/6/8-bit or mixed-bit tiled sorted-expert kernels, fused multi-token prework up to `MAX_FUSED_TOKEN_COUNT`) pass their capability probes and are actually selected at runtime (not falling back to MLX `gather_qmm` copy+gather unexpectedly).
- [ ] Confirm `astro_ssd_prompt_cache` publishing is asynchronous and off the GPU critical path.

### 10b. Decode & speculative-verify checklist
- [ ] Read standing worker telemetry (`the reply's stages`) on `--release` with attribution off:
  - Check `gpu_primitives_per_forward`, `blocking_evaluations_per_forward`, `asynchronous_evaluations_per_forward`, `cross_stream_waits_per_forward`, `draft_milliseconds`, `verify_milliseconds`, `pick_milliseconds`, `keep_milliseconds`, and `lookup_read_milliseconds_per_forward`.
- [ ] Confirm every applicable decode optimization is active in startup logs:
  - Fused decode/verify kernels (lane-mixing, 1..16-row MoE decode/verify, shared-input projections, `gdn_decode_prework`, `row_exact_tree_attention`).
  - Fused on-GPU token pick (`pick_milliseconds=0`) and draft-vocabulary output-head slicing (`registry/draft_vocabulary/`).
- [ ] Profile 1-row decode and multi-row verify in `mlx-performance-profiler`: verify multiply kernels sit near DRAM bandwidth, audit non-multiply overhead (norms, RoPE, sparse-indexer/n-gram lookups, attention KV reads), and verify drafting delivers a net tok/s speedup over 1-row decode on both short and 5,000-token coding prompts.
- [ ] For SSD-streamed runs, audit `in-graph lookup counts` and `system_wired_governance` logs to ensure zero wire-lag thrashing or avoidable expert reads before blaming GPU kernels.
- [ ] Measure decode with `astro_ssd_prompt_cache` **enabled** (saves prefill time), `skill.declare_to_models` **disabled**, warmup completed, 500-token code replies at temperature 0.7 on `synthetic_coding_fixture.txt`.

---

## 11. Catalog, desktop UI, CLI, coding harnesses, and embedded skill

- [ ] **Download catalog (`registry/download_catalog.json`):**
  - Verify the repo ID, the pinned revision, `approximate_size_bytes` (stored in bytes, shown in `2^30` GB), `approximate_memory_bytes` and `minimum_memory_bytes`, the capability flags (`supports_vision`, `supports_tool_calls`, `supports_reasoning`) and `context_window`, and `upstream_license`. The parser refuses any field the schema does not name.
  - Derive the numeric fields with `cargo xtask catalog-numbers HUGGINGFACE_ID --revision SHA --model-directory PATH` instead of re-deriving them by hand; `catalog-numbers.md` in this skill's folder is the playbook (conventions, the one measured term, worked examples for both Qwen4-35B quantizations).
  - Add catalog contract tests to the family's existing `*_tests.rs` module under `crates/tooling/download-catalog/src/` (avoid touching `src/lib.rs` on catalog-only PRs so CI stays in the fast `catalog_only` lane) and check `model_suggestions.rs`.
  - Gotchas from the oQ6e addition (#3135, #3136):
    - Capabilities come from the artifact, not the sibling entry: the context window is `text_config.max_position_embeddings`, vision is the `vision_config`'s presence.
    - Shard count, n-gram table size, and draft-vocabulary bytes differ per quantization — never reuse the sibling entry's shard names or constants; the tool prints every figure for the artifact at hand.
    - Extend the family's existing catalog test module rather than adding a new one: a new module needs a `src/lib.rs` declaration, which takes the PR out of the fast `catalog_only` lane.
    - If the addition extends xtask with a new path dependency, extend the provision-xtask workflow's binary cache key with the full transitive path-dependency closure — `workflow_xtask_binary_contract` fails otherwise, and its walk counts optional dependencies even when the binary never compiles them.
    - Create the tracking issue before the PR: the template's issue-compliance check fails a PR whose Linked issue section carries no keyword-bearing issue.
- [ ] **Thin Talk, Menu Bar & Observatory (`apps/thin-talk`, `apps/astronomical-menu`, `/v1/status`):**
  - Verify model picker presentation, capability badges, residency & memory-ledger breakdown, reading/writing tok/s, reasoning disclosure blocks, tool-call cards, and image attachments.
- [ ] **CLI & external coding harnesses (`apps/astronomical-cli`):**
  - Verify `astronomical models list` context window advertisement and `astronomical launch` (Claude Code, Codex, OpenCode, Zed, Pi) end-to-end tool-calling sessions.
- [ ] **Embedded Astronomical skill (`skill/astronomical/`):** review `skill/README.md`; if the onboarding adds a new modality, CLI verb/flag, or user workflow, update `skill/astronomical`, increment `skill_version` in `skill/release.json`, and run `cargo xtask skill-site`.

---

## 12. Testing, verification gates, and release readiness

- [ ] **Unit & component tests:** negative, boundary/edge, and positive cases; named `should_*`; GPU tests under `crates/` and `apps/` annotated with `#[file_serial]` (never `#[serial]`); any test that launches a custom Metal kernel or compiles Core ML carries `#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]` (or `"needs Core ML, which only macOS has"`) so the nightly Linux workspace build skips it instead of failing on a missing back-end; synthetic fixtures preferred over disk models where possible (`model_primitives::synthetic_weights_test_support`).
- [ ] **Repository ratchets & contracts:**
  - `cargo xtask check-architecture`
  - `cargo xtask check-duplication`
  - `cargo xtask function-length-budget`
  - `cargo xtask check-metal-kernels`
  - `cargo test-rest-api`
  - `cargo xtask lint-acceptance-features`
- [ ] **Real-model Development acceptance (never test against Stable):**
  - Reuse a model already on this Mac through the instance's configuration: list `~/.astronomical/models` in `model_directories` of `~/.astronomical-dev/config.json`, so Development reads the model in place.
  - Run `cargo xtask app dev --background` and `cargo xtask app smoke-test --app-bundle ... --real-model MODEL_ID` (prefix loopback commands with `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost` when a proxy is configured).
  - Execute a multi-turn real conversation proving: (1) turn-2 `astro_ssd_prompt_cache` restore (`astro_ssd_prompt_cache_restored_token_count > 0`), (2) tool calling + thinking separation, (3) vision (if supported), (4) long-context wide-draft partial-acceptance rewind without worker errors, and (5) clean idle unload.
  - Move `~/.astronomical-dev/cache` contents (and any temporary files) to Trash when finished.
- [ ] **Release speed reference set:** ask the maintainer whether the model belongs in `registry/release_speed/reference_set.json` (never edit `reference_set.json` unilaterally).
- [ ] **Pre-PR review:** complete a read-only `code-review` pass before committing and opening the PR.

---

## Onboarding sign-off matrix

Copy into the tracking issue or final PR description — every row must be `Pass`, `N/A (reason)`, or `Deferred (#issue)`:

| Area | Status (`Pass` / `N/A` / `Deferred #N`) | Evidence / Notes |
|---|---|---|
| Crate layering & `model-primitives` / shell reuse (zero duplication) | | |
| Discovery, tokenizer, download preflight & strict tensor-spec validation | | |
| Numerical parity, cross-backend safety & Metal capability probes | | |
| `astro_ssd_prompt_cache` (`FamilyDecoderState` save, restore & visual identity) | | |
| Memory governance & SSD expert streaming (`astro_expert_cache`, cold `macos_file_cache`) | | |
| Speculative decoding & full-range `1..=max_rows` rewind safety | | |
| Vision & multimodal (incl. tool-result images & all 3 REST APIs) | | |
| Chat template, tool calling, thinking plumbing & structured outputs | | |
| Non-chat modalities (image / speech / embeddings / decision / ANE) | | |
| Prompt prefill profiler breakdown, chunk/tile schedule & custom Metal shaders | | |
| Decode & verify profiler breakdown, standing stage telemetry & custom Metal shaders | | |
| Download catalog, Thin Talk/Observatory UI, CLI harnesses & embedded skill | | |
| Unit (`#[file_serial]`), REST, ratchets & real-model Development acceptance | | |
