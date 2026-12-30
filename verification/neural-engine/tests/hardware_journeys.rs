//! Neural Engine journeys, by what they need.
//!
//! The founding operation is the `qwen3_5` MoE mixer output projection (DeltaNet
//! `out_proj` / attention `o_proj`) for one 2,048-token prefill chunk: 4,096 →
//! 2,048 channels, 34.4 GFLOP. Each hardware journey loads a program through public
//! Core ML and records where `MLComputePlan` placed it, how far its numbers sit
//! from the Accelerate fp32 reference, and how long one prediction takes.
//!
//! - `integration`: Core ML contracts on the CPU, with no Neural Engine, no MLX
//!   runtime, and no real model. These are not ignored, so the integration lane
//!   runs them.
//! - `acceptance`: `#[ignore]`d contracts that serving relies on, on real hardware
//!   or needing the MLX runtime.
//! - `measurement`: `#[ignore]`d journeys whose main output is the numbers they print.
//!
//! Run the ignored ones with `cargo test-neural-engine-journeys`, which gives each
//! its own process so an earlier load cannot blur a memory reading. Narrow with
//! `--filter`:
//!
//! - `mlx_hand_off`: passing data between MLX and a loaded program; seconds.
//! - `operation_is_placed`: where the Neural Engine places each kind of operation
//!   Ternary-Bonsai-2-2B needs (issue #2900), as 15 small synthetic programs at
//!   its shapes; no model needed, about a second.
//! - `gated_delta_recurrence`: rung 2 of #2900, the chunked DeltaNet recurrence at
//!   the 2B's shapes over 512 and 2,048 tokens and the one-token step chained over
//!   64 tokens, against the exact fp32 recurrence; 10 to 25 seconds.
//!   `matmul_accumulation_width` reads whether the Neural Engine sums a matmul in
//!   fp16 or wider; under a second.
//! - `bonsai_layer_primitive_journeys` and `bonsai_inexact_form_journeys`: rung 3
//!   of #2900, one step below the layer.
//!   `should_run_each_bonsai_layer_primitive` runs each of a DeltaNet layer's 16
//!   primitives alone over the real layer's exact values and holds each to a
//!   bar; `should_compare_inexact_forms` prints the forms that were inexact
//!   beside their replacements. Needs `--configuration` naming
//!   Ternary-Bonsai-2-2B as `model_directory`; under ten seconds each.
//! - `should_run_one_bonsai_attention_layer` and
//!   `should_run_each_bonsai_attention_primitive`: rung 3b of #2900, layer 3
//!   (full attention) as a 512-token prompt program and a one-token reply
//!   program over 1,024 context slots against today's GPU engine, and each
//!   primitive attention adds alone. Same `--configuration`; about ten
//!   seconds each.
//! - `should_match_the_gpu_on_bonsai_layers`: rung 4 of #2900, every one of
//!   the 24 layers alone against today's GPU engine over 1,025 fixture tokens
//!   (two prompt blocks and a reply token), in three journeys of eight layers;
//!   same configuration, about 45 seconds each.
//!   `should_look_up_and_score_bonsai_tokens` checks the embedding lookup on
//!   the CPU and the output head on the Neural Engine; about 15 seconds.
//!   `should_read_a_prompt_and_write_a_reply_on_the_neural_engine` loads all
//!   49 programs, reads a fixture prompt and writes a reply at temperature
//!   0.7, then compares speed, logits and layer outputs with the GPU engine;
//!   about two and a half minutes, nearly all of it loading.
//!   `should_time_stacked_bonsai_reply_layers_against_one_layer_each` times
//!   one reply program of four DeltaNet layers against one layer, the four
//!   ternary projections against the whole layer, and a lookup-table weight
//!   against the same weight stored dense. Synthetic weights at the 2B's
//!   shapes, no checkpoint.
//!   `should_time_staged_hadamard_against_the_matmul` times the four rotations
//!   in one DeltaNet layer as a matmul and as add/subtract stages, at one
//!   token and at 512. `should_time_a_deltanet_layer_with_staged_hadamard_against_the_matmul`
//!   times that choice inside the whole layer.
//! - `should_run_one_bonsai_deltanet_layer`: rung 3 itself, layer 0 as a
//!   512-token prompt program and a one-token reply program against today's GPU
//!   engine; same configuration, about six seconds.
//! - `deltanet`: the split journeys on the DeltaNet projections, running one
//!   projection's output channels on both engines at once.
//! - `compressed_weight`: the probe matrix (shift-scale and lookup-table weights, 4
//!   and 8 bits, block shapes) with placement, speed, and fidelity to the 4-bit
//!   checkpoint. `footprint_of_mlp_gate_and_up_as_<form>` measures one
//!   100-million-weight load's process-footprint growth.
//! - `first_load_of_a_dense_mlp`: what one 9B-shaped MLP program's first load costs
//!   as fp16 and as 8-bit lookup tables, against a second load; seconds.
//!   `shared_lookup_tables_move_dense_weights` reads how far the table builder moves
//!   dense weights at 16, 4 and 1 rows per table, with no Neural Engine involved; about a
//!   minute.
//! - `discarding_the_compiled_model`: a program keeps predicting after its compiled
//!   copy leaves the temporary directory, which serving relies on.
//! - `model_hand_off`: one whole two-engine call per projection, with the
//!   activation conversion, the host copy, and the merge; about three minutes.
//! - `whole_mlp_split_by_token`: a whole dense MLP on the Neural Engine for a slice
//!   of tokens; half a minute. `one_mlp_program_per_layer` adds memory and cycling
//!   speed across distinct programs: about 90 seconds and roughly 18 GiB at its
//!   peak, and it stops loading at half of the Mac's memory.
//! - `one_real_ternary_mlp_layer`: placement, speed, and accuracy against the GPU on
//!   real Ternary-Bonsai-2-27B weights; about 15 seconds per weight form.
//!   `memory_of_real_ternary_mlp_programs` measures eight programs; about 80 seconds
//!   per form. `load_every_real_ternary_mlp_program` loads all 64 layers: about 11
//!   minutes and over 20 GiB, and it stops early if memory or disk runs low. All of
//!   these need `--configuration PATH` naming the checkpoint as `model_directory`.

//! - `qwen4_ane_vision_journeys`: compares a packaged hybrid Qwen4 27-layer
//!   Apple Neural Engine vision sidecar (`reference_artifact_path`) against the
//!   source GPU BF16 `Qwen3_5VisionModel` (`model_directory`) across all five
//!   patch buckets (`256`–`4,096`), checking `off_ane == 0`, cosine parity, and
//!   lazy bucket release without loading the 33 GB language model.

mod acceptance;
mod integration;
mod measurement;
mod support;
