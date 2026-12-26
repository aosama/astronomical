//! Per-phase MLX peak memory measurement for FLUX.2 Klein at 1024x1024 (#1915).
//!
//! Run with:
//! `cargo measure flux2-klein-phase-memory --configuration PATH`

use std::path::Path;
use std::time::Instant;

use mlx_bridge::MlxArray;
use model_primitives::performance_attribution::PerformanceAttribution;
use model_serving::text_conditioning::{
    Flux2KleinTextConditioner, Flux2KleinTextConditioning, Flux2KleinTokenizer,
};
use model_serving::transformer::Flux2KleinForwardAdvance;
use model_serving::{
    Flux2KleinArtifactProvenance, Flux2KleinArtifactValidator, Flux2KleinFlowScheduler,
    Flux2KleinImageDimensions, Flux2KleinMemoryAdmission, Flux2KleinMemoryGeometry,
    Flux2KleinPackedLatentLayout, Flux2KleinPngEncoder, Flux2KleinResidencyMode,
    Flux2KleinTransformer, Flux2KleinTransformerGeometry, Flux2KleinTransformerInputs,
    Flux2KleinVaeDecodeMode, Flux2KleinVaeDecoder, ValidatedFlux2KleinArtifact,
    flux2_klein_euler_update_for_tests, flux2_klein_initial_latents_for_tests,
    flux2_klein_memory_geometry, flux2_klein_position_ids_for_tests,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const MEASUREMENT_CEILING_BYTES: usize = 24 * 1024 * 1024 * 1024;
const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const IMAGE_EDGE_PIXELS: u32 = 1_024;
const WARMUP_EDGE_PIXELS: u32 = 64;
const MEASUREMENT_SEED: u64 = 7_309;
const SYNTHETIC_CODING_FIXTURE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");

#[ignore = "measures FLUX.2 Klein per-phase MLX peak memory at 1024x1024; run via `cargo measure flux2-klein-phase-memory --configuration PATH`"]
#[tokio::test]
#[serial_test::serial]
async fn should_measure_flux2_klein_phase_memory_peaks_at_1024x1024() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_directory =
        test_harness::test_run::TestRunContext::current().required_model_directory();
    let provenance = detect_provenance(&model_directory);
    let runtime = initialize_runtime();
    let prompt_excerpt = coding_fixture_prompt_excerpt();

    let artifact = validate_artifact(&model_directory, &provenance);
    let geometry = flux2_klein_memory_geometry(&artifact).expect("production memory geometry");
    let floor_bytes = Flux2KleinMemoryAdmission::minimum_mlx_memory_ceiling_bytes(&geometry)
        .expect("minimum ceiling should compute");
    let plan_at_24gb = Flux2KleinMemoryAdmission::plan(MEASUREMENT_CEILING_BYTES as u64, &geometry)
        .expect("plan at 24 GB should succeed");
    let plan_at_floor = Flux2KleinMemoryAdmission::plan(floor_bytes, &geometry)
        .expect("plan at minimum ceiling should succeed");
    print_artifact_and_planner_report(&provenance, &geometry);
    drop(artifact);

    run_minimal_warmup(&runtime, &model_directory, &provenance);

    let (text_complete_peak, _) = measure_text_conditioning(
        &runtime,
        &model_directory,
        &provenance,
        &prompt_excerpt,
        Flux2KleinResidencyMode::Complete,
        "text_conditioning_complete",
    );
    assert_within_budget(
        "text_conditioning_complete",
        text_complete_peak,
        plan_at_24gb.conditioning_peak_bytes(),
    );
    let (text_streamed_peak, conditioning) = measure_text_conditioning(
        &runtime,
        &model_directory,
        &provenance,
        &prompt_excerpt,
        Flux2KleinResidencyMode::Streamed,
        "text_conditioning_streamed",
    );
    assert_within_budget(
        "text_conditioning_streamed",
        text_streamed_peak,
        plan_at_floor.conditioning_peak_bytes(),
    );

    let dimensions =
        Flux2KleinImageDimensions::validate(IMAGE_EDGE_PIXELS, IMAGE_EDGE_PIXELS, 32 * 1024 * 1024)
            .expect("1024x1024 dimensions should validate");
    let layout = Flux2KleinPackedLatentLayout::for_image_dimensions(1, &dimensions)
        .expect("1024x1024 latent layout should build");
    let (runtime, denoised_latents) = measure_denoising_modes(
        runtime,
        &model_directory,
        &provenance,
        &dimensions,
        layout,
        &conditioning,
        &plan_at_24gb,
        &plan_at_floor,
    );
    drop(conditioning);
    clear_cache(&runtime);

    let (vae_decode_peak, decoded_rgb) = measure_vae_decode(
        &runtime,
        &model_directory,
        &provenance,
        &denoised_latents,
        layout,
    );
    assert_within_budget(
        "vae_decode_1024x1024",
        vae_decode_peak,
        plan_at_24gb.decoding_peak_bytes(),
    );
    drop(denoised_latents);
    clear_cache(&runtime);

    measure_png_encoding(&runtime, &decoded_rgb);
}

#[allow(clippy::too_many_arguments)]
fn measure_denoising_modes(
    runtime: MlxRuntime,
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
    dimensions: &Flux2KleinImageDimensions,
    layout: Flux2KleinPackedLatentLayout,
    conditioning: &Flux2KleinTextConditioning,
    plan_at_24gb: &model_serving::Flux2KleinResidencyPlan,
    plan_at_floor: &model_serving::Flux2KleinResidencyPlan,
) -> (MlxRuntime, MlxArray) {
    let all_blocks: Vec<usize> = (0..25).collect();
    let modes = [
        (
            "denoising_complete_25_blocks",
            all_blocks.as_slice(),
            plan_at_24gb.denoising_peak_bytes(),
        ),
        (
            "denoising_streamed_0_blocks",
            &[][..],
            plan_at_floor.denoising_peak_bytes(),
        ),
    ];
    let mut current_runtime = runtime;
    let mut last_latents = None;
    for (label, retained_blocks, planned_peak_bytes) in modes {
        let (next_runtime, measured_peak_bytes, latents) = measure_denoising(
            current_runtime,
            model_directory,
            provenance,
            dimensions,
            layout,
            conditioning,
            retained_blocks,
            label,
        );
        assert_within_budget(label, measured_peak_bytes, planned_peak_bytes);
        current_runtime = next_runtime;
        last_latents = Some(latents);
    }
    (current_runtime, last_latents.expect("denoised latents"))
}

fn detect_provenance(model_directory: &Path) -> Flux2KleinArtifactProvenance {
    if model_directory.join("model_index.json").exists() {
        Flux2KleinArtifactProvenance::official()
    } else {
        Flux2KleinArtifactProvenance::mlx_4bit()
    }
}

fn initialize_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(MEASUREMENT_CEILING_BYTES, MLX_BUFFER_CACHE_LIMIT_BYTES)
            .expect("FLUX.2 Klein measurement limits should be valid"),
    )
    .expect("MLX runtime should initialize")
}

fn validate_artifact(
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
) -> ValidatedFlux2KleinArtifact {
    Flux2KleinArtifactValidator::new()
        .validate(model_directory, provenance.clone())
        .expect("FLUX.2 Klein artifact should validate")
}

fn clear_cache(runtime: &MlxRuntime) {
    runtime
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
        .expect("GPU stream sync and mlx_buffer_cache clear should succeed");
}

fn coding_fixture_prompt_excerpt() -> String {
    let mut prompt = String::new();
    for line in SYNTHETIC_CODING_FIXTURE.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            if !prompt.is_empty() {
                prompt.push(' ');
            }
            prompt.push_str(trimmed);
            if prompt.len() >= 240 {
                break;
            }
        }
    }
    prompt
}

fn gib(byte_count: u64) -> f64 {
    byte_count as f64 / BYTES_PER_GIGABYTE
}

fn assert_within_budget(phase: &str, measured_peak_bytes: u64, planned_peak_bytes: u64) {
    assert!(
        measured_peak_bytes <= planned_peak_bytes,
        "{phase} peak {measured_peak_bytes} B ({:.3} GB) exceeded planned budget {planned_peak_bytes} B ({:.3} GB)",
        gib(measured_peak_bytes),
        gib(planned_peak_bytes),
    );
}

fn print_phase_snapshot(label: &str, runtime: &MlxRuntime, elapsed_ms: f64) -> u64 {
    let snapshot = runtime.memory_snapshot().expect("memory snapshot");
    let peak_bytes = snapshot.peak_memory_bytes() as u64;
    let active_bytes = snapshot.active_memory_bytes() as u64;
    let buffer_cache_bytes = snapshot.mlx_buffer_cache_bytes() as u64;
    println!(
        "[flux2-klein-phase-memory] phase={label} elapsed_ms={elapsed_ms:.1} peak_bytes={peak_bytes} peak_gb={:.3} active_bytes={active_bytes} active_gb={:.3} mlx_buffer_cache_bytes={buffer_cache_bytes} mlx_buffer_cache_gb={:.3}",
        gib(peak_bytes),
        gib(active_bytes),
        gib(buffer_cache_bytes),
    );
    peak_bytes
}

fn print_artifact_and_planner_report(
    provenance: &Flux2KleinArtifactProvenance,
    geometry: &Flux2KleinMemoryGeometry,
) {
    let floor_bytes = Flux2KleinMemoryAdmission::minimum_mlx_memory_ceiling_bytes(geometry)
        .expect("minimum ceiling should compute");
    let plan_at_24gb = Flux2KleinMemoryAdmission::plan(MEASUREMENT_CEILING_BYTES as u64, geometry)
        .expect("plan at 24 GB should succeed");
    let plan_at_floor = Flux2KleinMemoryAdmission::plan(floor_bytes, geometry)
        .expect("plan at minimum ceiling should succeed");
    println!(
        "[flux2-klein-phase-memory] model={} text_payload_bytes={} ({:.3} GB) transformer_payload_bytes={} ({:.3} GB) vae_payload_bytes={} ({:.3} GB) largest_page_bytes={} ({:.3} GB)",
        provenance.serving_model_id(),
        geometry.text_encoder_payload_bytes,
        gib(geometry.text_encoder_payload_bytes),
        geometry.transformer_payload_bytes,
        gib(geometry.transformer_payload_bytes),
        geometry.vae_payload_bytes,
        gib(geometry.vae_payload_bytes),
        geometry.largest_component_load_page_bytes,
        gib(geometry.largest_component_load_page_bytes),
    );
    println!(
        "[flux2-klein-phase-memory] planned_workspaces denoising_workspace_bytes={} ({:.3} GB) vae_workspace_bytes={} ({:.3} GB) conditioning_bytes={} ({:.3} GB) latent_state_bytes={} ({:.3} GB) host_rgb_bytes={} ({:.3} GB)",
        geometry.denoising_workspace_bytes,
        gib(geometry.denoising_workspace_bytes),
        geometry.vae_workspace_bytes,
        gib(geometry.vae_workspace_bytes),
        geometry.conditioning_bytes,
        gib(geometry.conditioning_bytes),
        geometry.latent_state_bytes,
        gib(geometry.latent_state_bytes),
        geometry.host_rgb_bytes,
        gib(geometry.host_rgb_bytes),
    );
    println!(
        "[flux2-klein-phase-memory] plan_at_24gb min_ceiling_bytes={} ({:.3} GB) conditioning_peak_bytes={} ({:.3} GB) denoising_peak_bytes={} ({:.3} GB) decoding_peak_bytes={} ({:.3} GB) encoding_peak_bytes={} ({:.3} GB)",
        floor_bytes,
        gib(floor_bytes),
        plan_at_24gb.conditioning_peak_bytes(),
        gib(plan_at_24gb.conditioning_peak_bytes()),
        plan_at_24gb.denoising_peak_bytes(),
        gib(plan_at_24gb.denoising_peak_bytes()),
        plan_at_24gb.decoding_peak_bytes(),
        gib(plan_at_24gb.decoding_peak_bytes()),
        plan_at_24gb.encoding_peak_bytes(),
        gib(plan_at_24gb.encoding_peak_bytes()),
    );
    println!(
        "[flux2-klein-phase-memory] plan_at_floor retained_blocks={} conditioning_peak_bytes={} ({:.3} GB) denoising_peak_bytes={} ({:.3} GB) decoding_peak_bytes={} ({:.3} GB)",
        plan_at_floor.retained_transformer_block_count(),
        plan_at_floor.conditioning_peak_bytes(),
        gib(plan_at_floor.conditioning_peak_bytes()),
        plan_at_floor.denoising_peak_bytes(),
        gib(plan_at_floor.denoising_peak_bytes()),
        plan_at_floor.decoding_peak_bytes(),
        gib(plan_at_floor.decoding_peak_bytes()),
    );
}

fn run_minimal_warmup(
    runtime: &MlxRuntime,
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
) {
    let retained = validate_artifact(model_directory, provenance)
        .into_retained_files()
        .expect("retained files");
    let (_, _, vae_weight_files) = retained.into_weight_files();
    let dimensions = Flux2KleinImageDimensions::validate(
        WARMUP_EDGE_PIXELS,
        WARMUP_EDGE_PIXELS,
        32 * 1024 * 1024,
    )
    .expect("warmup dimensions");
    let layout =
        Flux2KleinPackedLatentLayout::for_image_dimensions(1, &dimensions).expect("warmup layout");
    let latents = flux2_klein_initial_latents_for_tests(runtime, MEASUREMENT_SEED, &dimensions)
        .expect("warmup latents");
    let decoder = Flux2KleinVaeDecoder::load(runtime, vae_weight_files).expect("warmup VAE load");
    let warmup_rgb = decoder
        .decode_packed_latents(runtime, &latents, layout, Flux2KleinVaeDecodeMode::Complete)
        .expect("warmup VAE decode");
    warmup_rgb.evaluate().expect("warmup eval");
    drop(warmup_rgb);
    drop(decoder);
    drop(latents);
    clear_cache(runtime);
}

fn measure_text_conditioning(
    runtime: &MlxRuntime,
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
    prompt_excerpt: &str,
    mode: Flux2KleinResidencyMode,
    label: &str,
) -> (u64, Flux2KleinTextConditioning) {
    clear_cache(runtime);
    runtime.reset_peak_memory().expect("reset peak memory");
    let started = Instant::now();
    let retained = validate_artifact(model_directory, provenance)
        .into_retained_files()
        .expect("retained files");
    let tokenizer = Flux2KleinTokenizer::from_retained_sidecars(retained.tokenizer_sidecars())
        .expect("tokenizer load");
    let (text_weight_files, _, _) = retained.into_weight_files();
    let mut attribution = PerformanceAttribution::disabled();
    let conditioner = Flux2KleinTextConditioner::load(
        runtime,
        tokenizer,
        text_weight_files,
        mode,
        &mut attribution,
    )
    .expect("text conditioner load");
    let conditioning = conditioner
        .condition(runtime, &[prompt_excerpt.to_owned()], &mut attribution)
        .expect("text conditioning");
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let peak_bytes = print_phase_snapshot(label, runtime, elapsed_ms);
    (peak_bytes, conditioning)
}

#[allow(clippy::too_many_arguments)]
fn measure_denoising(
    runtime: MlxRuntime,
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
    dimensions: &Flux2KleinImageDimensions,
    layout: Flux2KleinPackedLatentLayout,
    conditioning: &Flux2KleinTextConditioning,
    retained_blocks: &[usize],
    label: &str,
) -> (MlxRuntime, u64, MlxArray) {
    clear_cache(&runtime);
    let mut latents = flux2_klein_initial_latents_for_tests(&runtime, MEASUREMENT_SEED, dimensions)
        .expect("1024x1024 latents");
    let (image_position_ids, text_position_ids) =
        flux2_klein_position_ids_for_tests(&runtime, layout).expect("position ids");
    runtime
        .evaluate_arrays(&[&image_position_ids, &text_position_ids])
        .expect("evaluate position ids");
    let schedule =
        Flux2KleinFlowScheduler::schedule(dimensions.width_pixels(), dimensions.height_pixels())
            .expect("flow schedule");
    let artifact = validate_artifact(model_directory, provenance);
    let transformer_geometry =
        Flux2KleinTransformerGeometry::from_config(artifact.transformer_config())
            .expect("transformer geometry");
    let (_, transformer_weight_files, _) = artifact
        .into_retained_files()
        .expect("retained files")
        .into_weight_files();

    runtime.reset_peak_memory().expect("reset peak memory");
    let started = Instant::now();
    let mut attribution = PerformanceAttribution::disabled();
    let transformer = Flux2KleinTransformer::load_with_geometry_and_performance_attribution(
        runtime,
        transformer_weight_files,
        transformer_geometry,
        retained_blocks,
        &mut attribution,
    )
    .expect("transformer load");
    let resident_bytes = transformer.weights().resident_payload_bytes();
    latents = run_denoising_schedule(
        &transformer,
        &schedule,
        latents,
        conditioning,
        &image_position_ids,
        &text_position_ids,
        &mut attribution,
    );
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let snapshot = transformer.runtime().memory_snapshot().expect("snapshot");
    let peak_bytes = snapshot.peak_memory_bytes() as u64;
    let active_bytes = snapshot.active_memory_bytes() as u64;
    let cache_bytes = snapshot.mlx_buffer_cache_bytes() as u64;
    let delta_over_weights = peak_bytes.saturating_sub(resident_bytes);
    println!(
        "[flux2-klein-phase-memory] phase={label} elapsed_ms={elapsed_ms:.1} resident_bytes={resident_bytes} ({:.3} GB) peak_bytes={peak_bytes} peak_gb={:.3} peak_minus_resident_bytes={delta_over_weights} ({:.3} GB) active_bytes={active_bytes} active_gb={:.3} mlx_buffer_cache_bytes={cache_bytes} mlx_buffer_cache_gb={:.3}",
        gib(resident_bytes),
        gib(peak_bytes),
        gib(delta_over_weights),
        gib(active_bytes),
        gib(cache_bytes),
    );
    let runtime = transformer.into_runtime();
    drop(image_position_ids);
    drop(text_position_ids);
    clear_cache(&runtime);
    (runtime, peak_bytes, latents)
}

fn run_denoising_schedule(
    transformer: &Flux2KleinTransformer,
    schedule: &model_serving::Flux2KleinFlowSchedule,
    mut latents: MlxArray,
    conditioning: &Flux2KleinTextConditioning,
    image_position_ids: &MlxArray,
    text_position_ids: &MlxArray,
    attribution: &mut PerformanceAttribution,
) -> MlxArray {
    for flow_step in schedule.steps() {
        let timestep = transformer
            .runtime()
            .array_from_f32(&[flow_step.sigma() as f32], &[1])
            .expect("timestep array");
        let mut forward_state = transformer
            .start_forward(Flux2KleinTransformerInputs::new(
                &latents,
                conditioning.hidden_states(),
                &timestep,
                image_position_ids,
                text_position_ids,
            ))
            .expect("start forward");
        let output = loop {
            let mut ignore_event = |_| {};
            match transformer
                .advance_one_block_group_with_performance_attribution(
                    forward_state,
                    1,
                    &mut ignore_event,
                    attribution,
                )
                .expect("advance block group")
            {
                Flux2KleinForwardAdvance::BlockGroupCompleted(next) => forward_state = next,
                Flux2KleinForwardAdvance::ForwardCompleted(output) => break output,
            }
        };
        latents = flux2_klein_euler_update_for_tests(
            transformer.runtime(),
            &latents,
            output.sample(),
            flow_step.delta_sigma() as f32,
        )
        .expect("euler update");
    }
    latents
}

fn measure_vae_decode(
    runtime: &MlxRuntime,
    model_directory: &Path,
    provenance: &Flux2KleinArtifactProvenance,
    latents: &MlxArray,
    layout: Flux2KleinPackedLatentLayout,
) -> (u64, MlxArray) {
    let (_, _, vae_weight_files) = validate_artifact(model_directory, provenance)
        .into_retained_files()
        .expect("retained files")
        .into_weight_files();
    clear_cache(runtime);
    runtime.reset_peak_memory().expect("reset peak memory");
    let started = Instant::now();
    let decoder = Flux2KleinVaeDecoder::load(runtime, vae_weight_files).expect("VAE load");
    let after_load_snapshot = runtime.memory_snapshot().expect("after load snapshot");
    let decoded_rgb = decoder
        .decode_packed_latents(runtime, latents, layout, Flux2KleinVaeDecodeMode::Complete)
        .expect("1024x1024 VAE decode");
    decoded_rgb.evaluate().expect("evaluate decoded rgb");
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let snapshot = runtime.memory_snapshot().expect("VAE decode snapshot");
    let loaded_active = after_load_snapshot.active_memory_bytes() as u64;
    let peak_bytes = snapshot.peak_memory_bytes() as u64;
    let delta_over_loaded = peak_bytes.saturating_sub(loaded_active);
    let pixels = u64::from(IMAGE_EDGE_PIXELS).pow(2);
    let bytes_per_pixel = delta_over_loaded as f64 / pixels as f64;
    println!(
        "[flux2-klein-phase-memory] phase=vae_decode_1024x1024 elapsed_ms={elapsed_ms:.1} after_load_active_bytes={loaded_active} ({:.3} GB) peak_bytes={peak_bytes} peak_gb={:.3} peak_minus_after_load_bytes={delta_over_loaded} ({:.3} GB) delta_bytes_per_pixel={bytes_per_pixel:.1} active_bytes={} active_gb={:.3} mlx_buffer_cache_bytes={} mlx_buffer_cache_gb={:.3}",
        gib(loaded_active),
        gib(peak_bytes),
        gib(delta_over_loaded),
        snapshot.active_memory_bytes(),
        gib(snapshot.active_memory_bytes() as u64),
        snapshot.mlx_buffer_cache_bytes(),
        gib(snapshot.mlx_buffer_cache_bytes() as u64),
    );
    drop(decoder);
    (peak_bytes, decoded_rgb)
}

fn measure_png_encoding(runtime: &MlxRuntime, decoded_rgb: &MlxArray) {
    clear_cache(runtime);
    runtime.reset_peak_memory().expect("reset peak memory");
    let started = Instant::now();
    let mut attribution = PerformanceAttribution::disabled();
    let png_bytes = Flux2KleinPngEncoder::encode_decoded_mlx_rgb_with_performance_attribution(
        runtime,
        decoded_rgb,
        IMAGE_EDGE_PIXELS,
        IMAGE_EDGE_PIXELS,
        &mut attribution,
    )
    .expect("PNG encoding should succeed");
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    print_phase_snapshot("png_encoding_1024x1024", runtime, elapsed_ms);
    println!(
        "[flux2-klein-phase-memory] png_output_bytes={} ({:.1} KiB)",
        png_bytes.len(),
        png_bytes.len() as f64 / 1_024.0
    );
}
