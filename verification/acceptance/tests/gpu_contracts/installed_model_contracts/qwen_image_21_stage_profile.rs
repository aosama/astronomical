//! Stage-by-stage and single-block roofline profiler for Qwen-Image-2.1 at
//! production `1024x1024` geometry (`64x64 = 4,096` target latent tokens) via
//! `mlx-performance-profiler` (#3536).
//!
//! Run with:
//! `cargo measure qwen-image-21-stage-profile --configuration PATH`

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{
    MeasuredJob, MeasuredProcedure, ProcedureComparison, ReportLocation, compare_procedures,
    measure_job,
};
use model_serving::{
    QWEN_IMAGE_21_LATENT_CHANNEL_COUNT, QWEN_IMAGE_21_SYS_PROMPT,
    QWEN_IMAGE_21_TEXT_EMBEDDING_WIDTH, QwenImage21DenoisingSession,
    QwenImage21PreparedBlockProfile, QwenImage21Rendered, QwenImage21TextEncoder,
    QwenImage21Transformer, QwenImage21TransformerRequest, QwenImage21VaeDecoder,
    render_t2i_prompt_template, special_tokens,
};
use runtime_integration::MlxRuntime;
use tokenizers::Tokenizer;

use crate::common::qwen_image_21;

const LATENT_HEIGHT: usize = 64;
const LATENT_WIDTH: usize = 64;
const TARGET_TOKEN_COUNT: usize = LATENT_HEIGHT * LATENT_WIDTH;
const PIXEL_WIDTH: usize = 1_024;
const PIXEL_HEIGHT: usize = 1_024;
const DEFAULT_PRODUCTION_STEP_COUNT: usize = 40;
const REPORT_SUBDIRECTORY: &str = "qwen-image-21-stage-profile";
const SYNTHETIC_CODING_FIXTURE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");

struct SingleDitBlockJob<'profile> {
    job_name: &'static str,
    runtime: &'profile MlxRuntime,
    transformer: &'profile QwenImage21Transformer,
    prepared: &'profile QwenImage21PreparedBlockProfile,
    block_index: usize,
}

impl MeasuredJob for SingleDitBlockJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let output = self
            .transformer
            .build_single_block_graph(self.runtime, self.prepared, self.block_index)
            .map_err(|error| error.to_string())?;
        Ok(vec![output])
    }
}

struct ReuseTransformerStepProcedure<'step> {
    procedure_name: &'static str,
    blocks_per_submission: usize,
    runtime: &'step MlxRuntime,
    transformer: &'step QwenImage21Transformer,
    session: &'step mut QwenImage21DenoisingSession,
    latents: &'step MlxArray,
}

impl MeasuredProcedure for ReuseTransformerStepProcedure<'_> {
    fn name(&self) -> &str {
        self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.transformer
            .set_blocks_per_submission(self.blocks_per_submission);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let updated = self
            .session
            .advance_euler_step(self.runtime, self.transformer, self.latents, 0.5, 0.475)
            .map_err(|error| error.to_string())?;
        updated.evaluate().map_err(|error| error.to_string())
    }
}

#[ignore = "profiles Qwen-Image-2.1 stages and single-block roofline via mlx-performance-profiler"]
#[tokio::test]
#[serial_test::serial]
async fn should_profile_qwen_image_21_stages_and_block_roofline() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let runtime = qwen_image_21::shared_journey_runtime();
    let artifact_root = qwen_image_21::artifact_directory();
    let report_directory = profiler_report_directory();
    std::fs::create_dir_all(&report_directory).expect("profiler report directory should create");

    let prompt_excerpt = coding_fixture_prompt_excerpt();
    let (token_ids, drop_idx) = tokenize_fixture_prompt(&artifact_root, &prompt_excerpt);
    let sliced_hidden = profile_text_encoder(&runtime, &artifact_root, &token_ids, drop_idx);

    let (latents_1024, grid_latents_bf16) =
        profile_transformer_stages(&runtime, &artifact_root, &sliced_hidden, &report_directory);

    drop(latents_1024);
    drop(sliced_hidden);
    runtime
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
        .expect("GPU stream cleanup before VAE decode should succeed");

    profile_vae_and_png(&runtime, &artifact_root, &grid_latents_bf16);
}

fn coding_fixture_prompt_excerpt() -> String {
    SYNTHETIC_CODING_FIXTURE
        .lines()
        .filter(|line| !line.trim().is_empty())
        .take(6)
        .collect::<Vec<_>>()
        .join(" ")
}

fn tokenize_fixture_prompt(artifact_root: &Path, prompt_text: &str) -> (Vec<u32>, usize) {
    let tokenizer_started = Instant::now();
    let tokenizer = Tokenizer::from_file(artifact_root.join("processor").join("tokenizer.json"))
        .expect("artifact tokenizer should load");
    let tokenizer_load_ms = tokenizer_started.elapsed().as_secs_f64() * 1_000.0;

    let template = render_t2i_prompt_template(prompt_text);
    let token_ids = tokenizer
        .encode(template.as_str(), false)
        .expect("fixture prompt should tokenize")
        .get_ids()
        .to_vec();
    let system_prefix = format!(
        "{}system\n{}{}\n",
        special_tokens::IM_START,
        QWEN_IMAGE_21_SYS_PROMPT,
        special_tokens::IM_END,
    );
    let drop_idx = tokenizer
        .encode(system_prefix.as_str(), false)
        .expect("system prefix should tokenize")
        .get_ids()
        .len();
    println!(
        "[qwen-image-21-profile] tokenizer_load_ms={tokenizer_load_ms:.2} total_tokens={} prefix_tokens={}",
        token_ids.len(),
        token_ids.len().saturating_sub(drop_idx),
    );
    (token_ids, drop_idx)
}

fn profile_text_encoder(
    runtime: &MlxRuntime,
    artifact_root: &Path,
    token_ids: &[u32],
    drop_idx: usize,
) -> MlxArray {
    let load_started = Instant::now();
    let encoder = QwenImage21TextEncoder::load(
        runtime,
        File::open(artifact_root.join("text_encoder").join("model.safetensors"))
            .expect("text encoder safetensors should open"),
    )
    .expect("text encoder should load");
    let encoder_load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;

    let warmup_hidden = encoder
        .encode(runtime, token_ids)
        .expect("warmup text encode should succeed");
    warmup_hidden.evaluate().expect("warmup text encode eval");

    let encode_started = Instant::now();
    let hidden_states = encoder
        .encode(runtime, token_ids)
        .expect("timed text encode should succeed");
    let sliced_hidden = runtime
        .slice(
            &hidden_states,
            &[0, drop_idx as i32, 0],
            &[
                1,
                token_ids.len() as i32,
                QWEN_IMAGE_21_TEXT_EMBEDDING_WIDTH as i32,
            ],
            &[1, 1, 1],
        )
        .expect("text hidden slice should succeed");
    sliced_hidden
        .evaluate()
        .expect("sliced hidden should evaluate");
    let encode_ms = encode_started.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "[qwen-image-21-profile] text_encoder load_ms={encoder_load_ms:.2} encode_ms={encode_ms:.2} sliced_shape={:?}",
        sliced_hidden.shape()
    );
    sliced_hidden
}

fn profile_transformer_stages(
    runtime: &MlxRuntime,
    artifact_root: &Path,
    sliced_hidden: &MlxArray,
    report_directory: &Path,
) -> (MlxArray, MlxArray) {
    let (transformer, transformer_load_ms, latents) =
        load_transformer_and_latents(runtime, artifact_root);
    let prefix_len = sliced_hidden.shape()[1] as usize;
    let vlm_image_mask = vec![false; prefix_len];
    let img_shapes = [(LATENT_HEIGHT, LATENT_WIDTH)];
    profile_single_dit_block(
        runtime,
        &transformer,
        transformer_load_ms,
        &latents,
        sliced_hidden,
        &vlm_image_mask,
        &img_shapes,
        report_directory,
    );
    let (extract_ms, step_comparison) = measure_full_transformer_step(
        runtime,
        &transformer,
        &latents,
        sliced_hidden,
        &vlm_image_mask,
        &img_shapes,
        report_directory,
    );
    log_step_comparison(extract_ms, &step_comparison);
    let packed_grid = runtime
        .reshape(
            &latents,
            &[
                1,
                LATENT_HEIGHT as i32,
                LATENT_WIDTH as i32,
                QWEN_IMAGE_21_LATENT_CHANNEL_COUNT as i32,
            ],
        )
        .expect("reshape grid latents");
    packed_grid.evaluate().expect("grid latents bf16 evaluate");
    (latents, packed_grid)
}

fn load_transformer_and_latents(
    runtime: &MlxRuntime,
    artifact_root: &Path,
) -> (QwenImage21Transformer, f64, MlxArray) {
    let load_started = Instant::now();
    let transformer = QwenImage21Transformer::load(
        runtime,
        File::open(artifact_root.join("transformer").join("model.safetensors"))
            .expect("transformer safetensors should open"),
    )
    .expect("transformer should load");
    let transformer_load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;
    let noise_key = runtime.random_key(20260924).expect("noise key");
    let latents = runtime
        .random_normal(
            &[
                1,
                TARGET_TOKEN_COUNT as i32,
                QWEN_IMAGE_21_LATENT_CHANNEL_COUNT as i32,
            ],
            MlxDtype::BFloat16,
            0.0,
            1.0,
            &noise_key,
        )
        .expect("initial latents");
    latents.evaluate().expect("initial latents evaluate");
    (transformer, transformer_load_ms, latents)
}

#[allow(clippy::too_many_arguments)]
fn profile_single_dit_block(
    runtime: &MlxRuntime,
    transformer: &QwenImage21Transformer,
    transformer_load_ms: f64,
    latents: &MlxArray,
    sliced_hidden: &MlxArray,
    vlm_image_mask: &[bool],
    img_shapes: &[(usize, usize)],
    report_directory: &Path,
) {
    let request = QwenImage21TransformerRequest {
        packed_latents: latents,
        text_embeddings: sliced_hidden,
        vlm_image_mask,
        img_shapes,
        timesteps: &[0.5],
    };
    let prepared_block = transformer
        .prepare_single_block_profile_with_mode(runtime, &request, true)
        .expect("single-block Reuse profile inputs should prepare");
    let mut single_block_job = SingleDitBlockJob {
        job_name: "dit-single-block-1024-reuse",
        runtime,
        transformer,
        prepared: &prepared_block,
        block_index: 0,
    };
    let block_summary = measure_job(
        &mut single_block_job,
        ReportLocation {
            title: "Qwen-Image-2.1 Single DiT Block Reuse (1024x1024)",
            directory: report_directory,
            file_base: "dit_single_block_1024_reuse",
        },
    )
    .expect("single-block measure_job should succeed");
    println!(
        "[qwen-image-21-profile] transformer load_ms={transformer_load_ms:.2} block0_reuse_wall_ms={:.3} block0_reuse_gpu_ms={:.3} executed_nodes={}",
        block_summary.job_wall_median_microseconds / 1_000.0,
        block_summary.gpu_execution_microseconds / 1_000.0,
        block_summary.executed_node_count,
    );
}

fn log_step_comparison(extract_ms: f64, step_comparison: &ProcedureComparison) {
    let step_2_ms = step_comparison.duration.baseline_median_microseconds / 1_000.0;
    let step_32_ms = step_comparison.duration.candidate_median_microseconds / 1_000.0;
    let best_reuse_ms = step_2_ms.min(step_32_ms);
    let projected_40_s =
        (extract_ms + best_reuse_ms * (DEFAULT_PRODUCTION_STEP_COUNT - 1) as f64) / 1_000.0;
    println!(
        "[qwen-image-21-profile] step0_extract_ms={extract_ms:.2} reuse_submit2_ms={step_2_ms:.2} reuse_submit32_ms={step_32_ms:.2} verdict={:?} gpu_busy_2_ms={:.2} gpu_idle_2_ms={:.2} gpu_busy_32_ms={:.2} gpu_idle_32_ms={:.2} cmd_bufs_2={:.1} cmd_bufs_32={:.1} projected_40steps_s={projected_40_s:.2}",
        step_comparison.duration.verdict,
        step_comparison.gpu_busy.baseline_median_microseconds / 1_000.0,
        step_comparison.gpu_idle.baseline_median_microseconds / 1_000.0,
        step_comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        step_comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        step_comparison.baseline.median_command_buffer_count,
        step_comparison.candidate.median_command_buffer_count,
    );
}

fn measure_full_transformer_step(
    runtime: &MlxRuntime,
    transformer: &QwenImage21Transformer,
    latents: &MlxArray,
    sliced_hidden: &MlxArray,
    vlm_image_mask: &[bool],
    img_shapes: &[(usize, usize)],
    report_directory: &Path,
) -> (f64, ProcedureComparison) {
    let mut session_8 = transformer
        .start_denoising_session(
            runtime,
            sliced_hidden,
            vlm_image_mask,
            img_shapes,
            MlxDtype::BFloat16,
        )
        .expect("session_8 init");
    let _ = session_8
        .advance_euler_step(runtime, transformer, latents, 0.5, 0.475)
        .expect("session_8 step0 extract");

    let extract_started = Instant::now();
    let mut session_32 = transformer
        .start_denoising_session(
            runtime,
            sliced_hidden,
            vlm_image_mask,
            img_shapes,
            MlxDtype::BFloat16,
        )
        .expect("session_32 init");
    let _ = session_32
        .advance_euler_step(runtime, transformer, latents, 0.5, 0.475)
        .expect("session_32 step0 extract");
    let extract_ms = extract_started.elapsed().as_secs_f64() * 1_000.0;

    let mut step_2 = ReuseTransformerStepProcedure {
        procedure_name: "dit-reuse-submit2",
        blocks_per_submission: 2,
        runtime,
        transformer,
        session: &mut session_8,
        latents,
    };
    let mut step_32 = ReuseTransformerStepProcedure {
        procedure_name: "dit-reuse-submit32",
        blocks_per_submission: 32,
        runtime,
        transformer,
        session: &mut session_32,
        latents,
    };
    let comparison = compare_procedures(
        &mut step_2,
        &mut step_32,
        ReportLocation {
            title: "Qwen-Image-2.1 Reuse Step Submit-2 vs Submit-32",
            directory: report_directory,
            file_base: "dit_reuse_submit2_vs_submit32",
        },
    )
    .expect("Reuse transformer step procedure comparison should succeed");
    transformer.set_blocks_per_submission(32);
    (extract_ms, comparison)
}

fn profile_vae_and_png(runtime: &MlxRuntime, artifact_root: &Path, grid_latents_bf16: &MlxArray) {
    let load_started = Instant::now();
    let decoder = QwenImage21VaeDecoder::load(
        runtime,
        File::open(artifact_root.join("vae").join("model.safetensors"))
            .expect("VAE safetensors should open"),
    )
    .expect("VAE decoder should load");
    let vae_load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;

    let warmup_rgb = decoder
        .decode_image_latents_to_rgb8(runtime, grid_latents_bf16)
        .expect("warmup VAE RGB8 decode should succeed");
    assert_eq!(warmup_rgb.len(), PIXEL_WIDTH * PIXEL_HEIGHT * 3);
    drop(warmup_rgb);

    runtime.reset_peak_memory().expect("reset peak memory");
    let vae_started = Instant::now();
    let rgb_bytes = decoder
        .decode_image_latents_to_rgb8(runtime, grid_latents_bf16)
        .expect("timed VAE RGB8 decode should succeed");
    let vae_decode_rgb8_ms = vae_started.elapsed().as_secs_f64() * 1_000.0;
    let vae_snapshot = runtime.memory_snapshot().expect("VAE memory snapshot");

    let rendered = QwenImage21Rendered {
        width: PIXEL_WIDTH,
        height: PIXEL_HEIGHT,
        rgb_bytes,
    };
    let png_started = Instant::now();
    let png_bytes = rendered.to_png_bytes().expect("PNG encode should succeed");
    let png_encode_ms = png_started.elapsed().as_secs_f64() * 1_000.0;

    let bytes_per_gib = 1_073_741_824.0_f64;
    println!(
        "[qwen-image-21-profile] vae load_ms={vae_load_ms:.2} decode_to_rgb8_ms={vae_decode_rgb8_ms:.2} peak_gb={:.3} active_gb={:.3}",
        vae_snapshot.peak_memory_bytes() as f64 / bytes_per_gib,
        vae_snapshot.active_memory_bytes() as f64 / bytes_per_gib,
    );
    println!(
        "[qwen-image-21-profile] postproc png_encode_ms={png_encode_ms:.2} png_kb={:.1}",
        png_bytes.len() as f64 / 1_024.0,
    );
}

fn profiler_report_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(REPORT_SUBDIRECTORY)
}
