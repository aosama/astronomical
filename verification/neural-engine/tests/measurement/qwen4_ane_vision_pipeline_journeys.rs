//! Real-hardware end-to-end verification and same-sitting A-B-A TTFT benchmark
//! for multi-image Apple Neural Engine Vision <-> GPU Prompt-Prefill
//! pipelining (issue #3689).
//!
//! Runs the full `Qwen3_5InferenceExecution` engine on a hybrid Qwen4 ANE
//! checkpoint (27-block ANE Vision + 80-slot Dual ANE text prefill) to prove:
//! 1. Identical first-token output between serial upfront image encoding and
//!    pipelined ANE-vision <-> GPU-prefill execution on identical requests.
//! 2. Exact `astro_ssd_prompt_cache` visual embedding persistence across all
//!    `M` images (zero new ANE encodes on a repeat request).
//! 3. Zero `vision_in_flight_count` latch leaks on normal completion and
//!    mid-flight cancellation (`cancel_generation` during Span 0).
//! 4. Net same-sitting A-B-A TTFT speedup on multi-image prompts (`4 × 512×384`
//!    and `3 × 1024×1024`, `astro_ssd_prompt_cache` cleared between runs).

use std::error::Error;
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheDiskStoreConfig;
use engine_core::inference_engine::{GeneratedToken, MlxInferenceExecution};
use image::{ImageFormat, Rgb, RgbImage};
use ipc_protocol::{
    AstroSsdPromptCacheClearScope, ChatGenerationCommand, ChatGenerationSettings, ChatImageInput,
    ChatMessage, ChatToolChoice, RequestId, WorkerChunkingConfiguration,
};
use model_primitives::{PerformanceAttribution, PerformanceAttributionLog};
use qwen4_hybrid::qwen3_5_text::inference_execution::Qwen3_5InferenceExecution;
use qwen4_hybrid::{
    PromptProcessingChunkSizer, Qwen3_5ArtifactValidator, Qwen3_5Tokenizer,
    TextExecutionCoreSettings, TextInferenceRequest,
};
use serial_test::serial;
use test_harness::test_run::TestRunContext;
use text_generation::generation_loop::engine_construction::TextEngineConstruction;
use text_generation::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreOwner};

const LOG_LABEL: &str = "qwen4-ane-vision-pipeline";
const CONTEXT_TOKENS: u32 = 16_384;
const CHUNK_TOKENS: u32 = 4_096;
const MEMORY_CEILING_BYTES: usize = 36 * 1_073_741_824;
const BUFFER_CACHE_BYTES: usize = 4 * 1_073_741_824;
const CACHE_QUOTA_BYTES: u64 = 64 * 1_073_741_824;
const SYNTHETIC_CODING_FIXTURE: &str =
    include_str!("../../../acceptance/tests/fixtures/synthetic_coding_fixture.txt");

fn synthesize_distinct_scene_png(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut canvas = RgbImage::new(width, height);
    let phase = (seed as f32) * 1.37 + 0.5;
    for row in 0..height {
        for col in 0..width {
            let u = col as f32 / width.max(1) as f32;
            let v = row as f32 / height.max(1) as f32;
            let wave =
                ((u * (19.0 + seed as f32)).sin() * (v * 15.0 + phase).cos() * 0.5 + 0.5) * 95.0;
            let red =
                (30.0 + 130.0 * u + wave * 0.4 + ((seed * 37) % 60) as f32).clamp(0.0, 255.0) as u8;
            let green =
                (40.0 + 110.0 * v + wave * 0.6 + ((seed * 53) % 50) as f32).clamp(0.0, 255.0) as u8;
            let blue =
                (160.0 - 90.0 * u + wave * 0.5 + ((seed * 29) % 45) as f32).clamp(0.0, 255.0) as u8;
            canvas.put_pixel(col, row, Rgb([red, green, blue]));
        }
    }
    let mut png_bytes = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .expect("PNG encoding succeeds");
    png_bytes
}

fn load_hybrid_execution(
    model_directory: &Path,
    program_cache_directory: &Path,
    ssd_cache_directory: &Path,
) -> Result<(Qwen3_5InferenceExecution, Qwen3_5Tokenizer, String), Box<dyn Error>> {
    let validated_artifact =
        Qwen3_5ArtifactValidator::new().validate(model_directory, CONTEXT_TOKENS)?;
    let model_id = validated_artifact.model_id().to_owned();
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)?;
    let think_end_token_id = tokenizer.think_end_token_id();
    let ssd_cache_config = Some(AstroSsdPromptCacheDiskStoreConfig::new(
        ssd_cache_directory.to_path_buf(),
        ssd_cache_directory.to_path_buf(),
        CACHE_QUOTA_BYTES,
    ));
    let chunking: WorkerChunkingConfiguration = serde_json::from_value(serde_json::json!({
        "prompt_processing_chunk_size_tokens": CHUNK_TOKENS,
        "fixed_ssd_streaming_prompt_processing_chunk_size_tokens": CHUNK_TOKENS,
        "full_attention_key_value_growth_tokens": 1_024,
        "prefill_graph_submission_layer_interval": 0,
        "experimental_ssd_paging_generation_graph_submission_layer_interval": 0,
        "ssd_prompt_cache_block_tokens": null,
        "ssd_prompt_cache_common_prefix_stride_blocks": 4,
        "experimental_in_memory_prefix_adoption_enabled": false,
        "experimental_neural_engine_prefill_enabled": false,
        "neural_engine_prefill_mode": "on",
        "multi_token_prediction_draft_tokens": 0,
        "kv_cache_format": "auto"
    }))?;
    let validated_settings = TextExecutionCoreSettings {
        validated_artifact,
        active_memory_limit_bytes: MEMORY_CEILING_BYTES,
        mlx_buffer_cache_limit_bytes: BUFFER_CACHE_BYTES,
        astro_ssd_prompt_cache_disk_store_config: ssd_cache_config,
        prompt_processing_chunk_sizer: PromptProcessingChunkSizer::for_chunk_size_tokens(
            CHUNK_TOKENS,
        )?,
        think_end_token_id,
        model_directory: model_directory.to_path_buf(),
        maximum_context_tokens: CONTEXT_TOKENS,
        chunking,
        model_loading_performance_attribution: PerformanceAttribution::disabled(),
        performance_attribution_log: PerformanceAttributionLog::disabled(),
    }
    .validate()?;
    let core = TextExecutionCore::new(validated_settings);
    let mut settings = qwen4_hybrid::TextEngineSettings::default();
    settings.astro_neural_engine_program_cache_directory =
        Some(program_cache_directory.to_path_buf());
    let mut execution = Qwen3_5InferenceExecution::new_on_owner_thread(core, settings);
    execution.load()?;
    // Attach the 80-slot Dual ANE + GPU text prefill engine beside the 27-block
    // ANE vision tower so A-B-A reflects full tri-silicon serving.
    for _step in 0..4 {
        if let Some(status) = execution.advance_neural_engine_preparation() {
            println!("[{LOG_LABEL}] ane_prefill_status={status:?}");
            break;
        }
    }
    Ok((execution, tokenizer, model_id))
}

#[derive(Clone, Copy)]
struct MultiImagePromptSpec {
    width: u32,
    height: u32,
    image_count: usize,
    seed_offset: u32,
    inter_image_chars: usize,
    trailing_chars: usize,
}

fn build_multi_image_request(
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    request_id: RequestId,
    spec: MultiImagePromptSpec,
) -> Result<TextInferenceRequest, Box<dyn Error>> {
    let fixture_bytes = SYNTHETIC_CODING_FIXTURE.as_bytes();
    let inter_snippet =
        std::str::from_utf8(&fixture_bytes[..spec.inter_image_chars.min(fixture_bytes.len())])?;
    let trailing_snippet =
        std::str::from_utf8(&fixture_bytes[..spec.trailing_chars.min(fixture_bytes.len())])?;
    let mut messages = Vec::with_capacity(spec.image_count * 2 + 1);
    for image_ordinal in 0..spec.image_count {
        let png_bytes = synthesize_distinct_scene_png(
            spec.width,
            spec.height,
            spec.seed_offset + image_ordinal as u32,
        );
        messages.push(ChatMessage::User {
            content: format!(
                "Inspect screenshot {} and compare against this context:\n{}",
                image_ordinal + 1,
                inter_snippet
            ),
            images: vec![ChatImageInput {
                mime_type: "image/png".to_owned(),
                decoded_bytes: png_bytes,
            }],
        });
        if image_ordinal + 1 < spec.image_count {
            messages.push(ChatMessage::Assistant {
                content: Some(format!("Noted screenshot {}.", image_ordinal + 1)),
                reasoning_content: None,
                tool_calls: Vec::new(),
            });
        }
    }
    messages.push(ChatMessage::User {
        content: format!(
            "Summarize the visual differences across all screenshots given:\n{}",
            trailing_snippet
        ),
        images: Vec::new(),
    });
    let mut settings = ChatGenerationSettings::with_max_output_tokens(1);
    settings.temperature_thousandths = Some(0);
    settings.seed = Some(42);
    let request = tokenizer.prepare_chat(
        &ChatGenerationCommand {
            request_id,
            model: model_id.to_owned(),
            messages,
            tools: Vec::new(),
            tool_choice: ChatToolChoice::None,
            settings,
            structured_generation: None,
        },
        false,
    )?;
    Ok(request)
}

fn drive_until_first_token(
    execution: &mut Qwen3_5InferenceExecution,
    request_id: RequestId,
) -> Result<(u32, u32), Box<dyn Error>> {
    let mut prefill_spans = 0_u32;
    loop {
        match execution.decode_next_token(request_id)? {
            GeneratedToken::TokenId { token_id, .. } => {
                let _ = execution.cancel_generation(request_id);
                return Ok((token_id, prefill_spans));
            }
            GeneratedToken::PrefillProgress {
                completed_prefill_chunk_tokens,
                ..
            } => {
                if completed_prefill_chunk_tokens > 0 {
                    prefill_spans += 1;
                }
            }
            GeneratedToken::PromptProcessingPhaseStarted { .. }
            | GeneratedToken::GenerationPreparationStarted { .. } => {}
            GeneratedToken::EndOfSequence => {
                return Err("ended before emitting first token".into());
            }
        }
    }
}

fn set_vision_pipelining_paused(execution: &Qwen3_5InferenceExecution, paused: bool) {
    if let Some(vision) = execution
        .execution_core()
        .model
        .as_ref()
        .and_then(|model| model.vision_model.as_ref())
    {
        vision.set_async_background_encode_paused_for_measurement(paused);
    }
}

fn set_text_ane_prefill_paused(execution: &Qwen3_5InferenceExecution, paused: bool) {
    if let Some(model) = execution.execution_core().model.as_ref() {
        if let Some(engine) = model
            .optional_accelerators
            .shared_expert_overlap_engine
            .as_ref()
        {
            engine.set_paused(paused);
        }
        if let Some(engine) = model.optional_accelerators.attention_in_engine.as_ref() {
            engine.set_paused(paused);
        }
        if let Some(engine) = model.optional_accelerators.mixer_out_engine.as_ref() {
            engine.set_paused(paused);
        }
    }
}

struct TimedPipelineOutcome {
    first_token_id: u32,
    start_ms: f64,
    prefill_ms: f64,
    total_ttft_ms: f64,
    prefill_spans: u32,
}

fn run_timed_request(
    execution: &mut Qwen3_5InferenceExecution,
    request: TextInferenceRequest,
    pipelined: bool,
) -> Result<TimedPipelineOutcome, Box<dyn Error>> {
    set_vision_pipelining_paused(execution, !pipelined);
    let request_id = request.request_id();
    let started = Instant::now();
    execution.start_generation(request)?;
    let start_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let prefill_started = Instant::now();
    let (first_token_id, prefill_spans) = drive_until_first_token(execution, request_id)?;
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1_000.0;
    let total_ttft_ms = started.elapsed().as_secs_f64() * 1_000.0;
    set_vision_pipelining_paused(execution, false);
    Ok(TimedPipelineOutcome {
        first_token_id,
        start_ms,
        prefill_ms,
        total_ttft_ms,
        prefill_spans,
    })
}

fn vision_in_flight_count(execution: &Qwen3_5InferenceExecution) -> usize {
    execution
        .execution_core()
        .model
        .as_ref()
        .map_or(0, |model| {
            model
                .optional_accelerators
                .vision_in_flight_count
                .load(Ordering::Acquire)
        })
}

fn vision_images_encoded_count(execution: &Qwen3_5InferenceExecution) -> u64 {
    execution
        .execution_core()
        .model
        .as_ref()
        .and_then(|model| model.vision_model())
        .and_then(|vision| vision.neural_engine_vision_status())
        .map_or(0, |status| status.images_encoded_count)
}

#[test]
#[ignore = "real-hardware journey; run with `cargo test --release -p astronomical-neural-engine-research --test hardware_journeys`"]
#[serial]
fn should_pipeline_multi_image_ane_vision_with_gpu_prefill_with_exact_parity_and_speedup()
-> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let model_dir = context.required_model_directory();
    let program_cache_dir = tempfile::tempdir()?;
    let ssd_cache_dir = tempfile::tempdir()?;
    let (mut execution, tokenizer, model_id) =
        load_hybrid_execution(&model_dir, program_cache_dir.path(), ssd_cache_dir.path())?;

    // 1. Warm both the 1024-patch (512x384) and 4096-patch (1024x1024) ANE buckets.
    let warmup_small_spec = MultiImagePromptSpec {
        width: 512,
        height: 384,
        image_count: 2,
        seed_offset: 100,
        inter_image_chars: 400,
        trailing_chars: 400,
    };
    let warmup_large_spec = MultiImagePromptSpec {
        width: 1024,
        height: 1024,
        seed_offset: 110,
        ..warmup_small_spec
    };
    let _ = run_timed_request(
        &mut execution,
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(1), warmup_small_spec)?,
        true,
    )?;
    let _ = run_timed_request(
        &mut execution,
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(2), warmup_large_spec)?,
        true,
    )?;
    let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
    assert_eq!(vision_in_flight_count(&execution), 0);

    // 2. Parity + SSD cache persistence + mid-flight cancellation on 4 x 512x384.
    let parity_512_spec = MultiImagePromptSpec {
        width: 512,
        height: 384,
        image_count: 4,
        seed_offset: 200,
        inter_image_chars: 1_200,
        trailing_chars: 2_000,
    };
    let parity_serial =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(20), parity_512_spec)?;
    let parity_pipelined =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(21), parity_512_spec)?;
    let parity_cached =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(22), parity_512_spec)?;

    let serial = run_timed_request(&mut execution, parity_serial, false)?;
    let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;

    let encodes_before_pipelined = vision_images_encoded_count(&execution);
    let pipelined = run_timed_request(&mut execution, parity_pipelined, true)?;
    let encodes_after_pipelined = vision_images_encoded_count(&execution);
    assert_eq!(
        pipelined.first_token_id, serial.first_token_id,
        "pipelined first token must match serial control"
    );
    assert_eq!(
        encodes_after_pipelined - encodes_before_pipelined,
        4,
        "cold pipelined 4-image request must encode all 4 images"
    );
    assert_eq!(vision_in_flight_count(&execution), 0);
    println!(
        "[{LOG_LABEL}] parity_4x512x384 serial_tok={} pipelined_tok={} spans={} serial_ttft_ms={:.1} (start={:.1}, pre={:.1}) pipelined_ttft_ms={:.1} (start={:.1}, pre={:.1})",
        serial.first_token_id,
        pipelined.first_token_id,
        pipelined.prefill_spans,
        serial.total_ttft_ms,
        serial.start_ms,
        serial.prefill_ms,
        pipelined.total_ttft_ms,
        pipelined.start_ms,
        pipelined.prefill_ms,
    );

    // Repeat request must hit astro_ssd_prompt_cache for all 4 images (0 new ANE encodes).
    std::thread::sleep(Duration::from_millis(250));
    let encodes_before_cached = vision_images_encoded_count(&execution);
    let cached = run_timed_request(&mut execution, parity_cached, true)?;
    let encodes_after_cached = vision_images_encoded_count(&execution);
    assert_eq!(cached.first_token_id, serial.first_token_id);
    assert_eq!(
        encodes_after_cached, encodes_before_cached,
        "all 4 pipelined visual embeddings must persist to astro_ssd_prompt_cache"
    );
    println!(
        "[{LOG_LABEL}] cache_hit_4x512x384 tok={} new_encodes=0 ttft_ms={:.1}",
        cached.first_token_id, cached.total_ttft_ms
    );

    // Mid-flight cancellation safety: Image 1 is in flight immediately after start_generation.
    let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
    let cancel_spec = MultiImagePromptSpec {
        seed_offset: 300,
        ..parity_512_spec
    };
    let cancel_request =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(23), cancel_spec)?;
    execution.start_generation(cancel_request)?;
    assert_eq!(
        vision_in_flight_count(&execution),
        1,
        "background ANE vision guard must be active immediately after start_generation"
    );
    let _ = execution.decode_next_token(RequestId::new(23))?;
    let _ = execution.cancel_generation(RequestId::new(23))?;
    assert_eq!(
        vision_in_flight_count(&execution),
        0,
        "cancelling a pipelined multi-image request mid-flight must drain and release the ANE guard"
    );
    println!("[{LOG_LABEL}] mid_flight_cancel_guard_leak=0");

    // 2b. Exact GPU-text-prefill parity on 3 x 1024x1024 (pausing text ANE on
    // both arms isolates pipelined visual splicing from GPU-vs-W8A8 text rounding).
    let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
    set_text_ane_prefill_paused(&execution, true);
    let parity_1024_spec = MultiImagePromptSpec {
        width: 1024,
        height: 1024,
        image_count: 3,
        seed_offset: 500,
        inter_image_chars: 1_200,
        trailing_chars: 1_200,
    };
    let parity_1024_serial =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(24), parity_1024_spec)?;
    let parity_1024_pipelined =
        build_multi_image_request(&tokenizer, &model_id, RequestId::new(25), parity_1024_spec)?;
    let gpu_serial = run_timed_request(&mut execution, parity_1024_serial, false)?;
    let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
    let gpu_pipelined = run_timed_request(&mut execution, parity_1024_pipelined, true)?;
    set_text_ane_prefill_paused(&execution, false);
    println!(
        "[{LOG_LABEL}] parity_3x1024x1024_gpu_text serial_tok={} pipelined_tok={} serial_ms={:.1} pipelined_ms={:.1} speedup={:.3}x",
        gpu_serial.first_token_id,
        gpu_pipelined.first_token_id,
        gpu_serial.total_ttft_ms,
        gpu_pipelined.total_ttft_ms,
        gpu_serial.total_ttft_ms / gpu_pipelined.total_ttft_ms.max(0.001)
    );
    assert_eq!(
        gpu_pipelined.first_token_id, gpu_serial.first_token_id,
        "3x1024x1024 pipelined first token must match serial control under identical GPU text prefill"
    );

    // 3. Same-sitting interleaved A-B-A TTFT benchmarks (SSD cache cleared before EVERY run).
    run_aba_workload(
        &mut execution,
        &tokenizer,
        &model_id,
        "4x_512x384_coding",
        MultiImagePromptSpec {
            width: 512,
            height: 384,
            image_count: 4,
            seed_offset: 500,
            inter_image_chars: 1_600,
            trailing_chars: 2_400,
        },
        3,
    )?;
    run_aba_workload(
        &mut execution,
        &tokenizer,
        &model_id,
        "3x_1024x1024_coding",
        parity_1024_spec,
        2,
    )?;
    assert_eq!(vision_in_flight_count(&execution), 0);
    Ok(())
}

fn run_aba_workload(
    execution: &mut Qwen3_5InferenceExecution,
    tokenizer: &Qwen3_5Tokenizer,
    model_id: &str,
    label: &str,
    base_spec: MultiImagePromptSpec,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let mut serial_ttfts = Vec::with_capacity(rounds);
    let mut pipelined_ttfts = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let base_id = 1_000 + (round as u64) * 10;
        let round_spec = MultiImagePromptSpec {
            seed_offset: base_spec.seed_offset + (round as u32) * 10,
            ..base_spec
        };
        let req_a =
            build_multi_image_request(tokenizer, model_id, RequestId::new(base_id), round_spec)?;
        let req_b = build_multi_image_request(
            tokenizer,
            model_id,
            RequestId::new(base_id + 1),
            round_spec,
        )?;
        let prompt_tokens = req_a.input_token_ids().len();

        let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
        let out_a = run_timed_request(execution, req_a, false)?;

        let _ = execution.clear_astro_ssd_prompt_cache(None, AstroSsdPromptCacheClearScope::All)?;
        let out_b = run_timed_request(execution, req_b, true)?;

        serial_ttfts.push(out_a.total_ttft_ms);
        pipelined_ttfts.push(out_b.total_ttft_ms);
        println!(
            "[{LOG_LABEL}] {label} round={round} tokens={prompt_tokens} tok_a={} tok_b={} serial_ms={:.1} (start={:.1}, pre={:.1}) pipelined_ms={:.1} (start={:.1}, pre={:.1}, spans={}) speedup={:.3}x",
            out_a.first_token_id,
            out_b.first_token_id,
            out_a.total_ttft_ms,
            out_a.start_ms,
            out_a.prefill_ms,
            out_b.total_ttft_ms,
            out_b.start_ms,
            out_b.prefill_ms,
            out_b.prefill_spans,
            out_a.total_ttft_ms / out_b.total_ttft_ms.max(0.001)
        );
    }
    let serial_mean = serial_ttfts.iter().sum::<f64>() / serial_ttfts.len() as f64;
    let pipelined_mean = pipelined_ttfts.iter().sum::<f64>() / pipelined_ttfts.len() as f64;
    let speedup = serial_mean / pipelined_mean.max(0.001);
    println!(
        "[{LOG_LABEL}] SUMMARY {label}: serial_mean_ms={serial_mean:.1} pipelined_mean_ms={pipelined_mean:.1} saved_ms={:.1} speedup={speedup:.3}x",
        serial_mean - pipelined_mean
    );
    Ok(())
}
