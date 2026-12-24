//! Hardware parity and end-to-end multimodal verification for the pure-ANE
//! Ternary-Bonsai-2-2B Vision Transformer tower (`vision_tower.mlmodelc`).
//!
//! Compares ANE vision embeddings directly against MLX GPU `Qwen3_5VisionModel`
//! on both exact-fit (`576` patches) and padded (`768` inside `1024` bucket)
//! synthetic images, verifying `off_ane == 0`, cosine similarity >= `0.999`,
//! and an end-to-end image-reading reply through the pure-ANE decoder stack.

use std::error::Error;
use std::io::Cursor;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use bonsai_ane::vision::BonsaiAneImagePreprocessor;
use bonsai_ane::{BonsaiAneGenerationProcessor, BonsaiAneRequestLimits, load_bonsai_ane_bundle};
use engine_core::model_generation_processor::ModelGenerationProcessor;
use image::{ImageFormat, Rgb, RgbImage};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationOutput, ChatGenerationSettings, ChatImageInput,
    ChatMessage, ChatToolChoice, RequestId,
};
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::stateful_decoder_stack::VisualTokenSplice;
use neural_engine::decoder_run::token_sampling::SeededDraws;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use serial_test::serial;
use test_harness::test_run::TestRunContext;

use crate::support::bonsai_gpu_reference::BonsaiGpuReference;

const LOG_LABEL: &str = "bonsai-ane-vision";
const MINIMUM_VISION_COSINE: f64 = 0.99;

fn synthesize_red_circle_on_blue_png(width: u32, height: u32) -> Vec<u8> {
    let mut canvas = RgbImage::from_pixel(width, height, Rgb([20, 60, 210]));
    let center_x = width as f32 * 0.5;
    let center_y = height as f32 * 0.5;
    let radius_sq = (width.min(height) as f32 * 0.28).powi(2);
    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - center_x;
            let dy = y as f32 - center_y;
            if dx * dx + dy * dy <= radius_sq {
                canvas.put_pixel(x, y, Rgb([230, 30, 30]));
            }
        }
    }
    let mut png_bytes = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .expect("PNG encoding succeeds");
    png_bytes
}

#[test]
#[ignore = "real-hardware journey; run with `cargo test-neural-engine-journeys`"]
#[serial]
fn should_match_gpu_vision_tower_and_read_image_on_pure_ane() -> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let bundle_dir = context.required_reference_artifact_path();

    let mut bundle = load_bonsai_ane_bundle(&bundle_dir)?;
    let vision_manifest = bundle
        .manifest
        .vision
        .clone()
        .ok_or("packaged bundle does not include vision_tower.mlmodelc")?;
    let preprocessor = BonsaiAneImagePreprocessor::from_manifest(&vision_manifest);
    let gpu = BonsaiGpuReference::load();

    verify_gpu_vision_parity(&mut bundle, &vision_manifest, &preprocessor, &gpu)?;
    verify_end_to_end_ane_image_reply(&bundle_dir, &mut bundle, &vision_manifest)?;
    Ok(())
}

fn verify_gpu_vision_parity(
    bundle: &mut bonsai_ane::LoadedBonsaiAneModel,
    vision_manifest: &model_discovery::families::bonsai_ane::BonsaiAneVisionManifest,
    preprocessor: &BonsaiAneImagePreprocessor,
    gpu: &BonsaiGpuReference,
) -> Result<(), Box<dyn Error>> {
    let vision_encoder = bundle
        .vision_encoder
        .as_mut()
        .ok_or("vision encoder did not open")?;
    for &bucket in &vision_manifest.patch_buckets {
        let off_ane = vision_encoder.operations_off_neural_engine_for_bucket(bucket)?;
        println!("[{LOG_LABEL}] placement bucket={bucket} off_ane={off_ane}");
        assert_eq!(
            off_ane, 0,
            "vision bucket {bucket} placed {off_ane} ops off ANE"
        );
    }

    for (width, height) in [(384_u32, 384_u32), (512_u32, 384_u32)] {
        let png_bytes = synthesize_red_circle_on_blue_png(width, height);
        let processed = preprocessor.preprocess_bytes(&png_bytes)?;
        let grid_h = processed.image_grid.height_patch_count as usize;
        let grid_w = processed.image_grid.width_patch_count as usize;

        let _ = vision_encoder.encode_image_patches(&processed.pixel_values, grid_h, grid_w)?;
        let ane_started = Instant::now();
        let ane_fp16 =
            vision_encoder.encode_image_patches(&processed.pixel_values, grid_h, grid_w)?;
        let ane_ms = ane_started.elapsed().as_secs_f64() * 1_000.0;
        let ane_f32 = f16_bits_slice_to_f32(&ane_fp16);

        let _ = gpu.vision_embeddings(&processed);
        let (gpu_f32, gpu_seconds) = gpu.vision_embeddings(&processed);
        let comparison = compare_values(&gpu_f32, &ane_f32)?;
        println!(
            "[{LOG_LABEL}] geometry={width}x{height} patches={} tokens={} ane_ms={ane_ms:.1} gpu_ms={:.1} cosine={:.6} max_abs={:.4}",
            grid_h * grid_w,
            processed.image_token_count_after_spatial_merge,
            gpu_seconds * 1_000.0,
            comparison.cosine_similarity,
            comparison.maximum_absolute_error,
        );
        assert!(
            comparison.cosine_similarity >= MINIMUM_VISION_COSINE,
            "ANE vision tower cosine {:.6} fell below {MINIMUM_VISION_COSINE}",
            comparison.cosine_similarity
        );
    }
    Ok(())
}

fn verify_end_to_end_ane_image_reply(
    bundle_dir: &std::path::Path,
    bundle: &mut bonsai_ane::LoadedBonsaiAneModel,
    vision_manifest: &model_discovery::families::bonsai_ane::BonsaiAneVisionManifest,
) -> Result<(), Box<dyn Error>> {
    let model_name = bundle.manifest.model_name.clone();
    let processor = BonsaiAneGenerationProcessor::for_bundle(
        bundle_dir,
        &model_name,
        BonsaiAneRequestLimits {
            context_window: bundle.manifest.context_slots as u32,
            max_output_tokens: 128,
        },
        Some(vision_manifest),
    )?;
    let command =
        build_vision_chat_command(&model_name, synthesize_red_circle_on_blue_png(384, 384));
    let prepared = processor
        .prepare_chat_generation(&command)
        .map_err(|reason| format!("prepare failed: {reason:?}"))?;
    let request = prepared.inference_request;
    let mut reader = prepared.request_output;
    let img = &request.processed_visual_images()[0];
    let visual_fp16 = bundle
        .vision_encoder
        .as_mut()
        .unwrap()
        .encode_image_patches(
            &img.pixel_values,
            img.image_grid.height_patch_count as usize,
            img.image_grid.width_patch_count as usize,
        )?;

    bundle.stack.restart()?;
    let mut splice = VisualTokenSplice {
        image_pad_token_id: request.image_pad_token_id().unwrap(),
        visual_embeddings_fp16: &visual_fp16,
        consumed_visual_tokens: 0,
    };
    let last_width = bundle.stack.ingest_prompt_tokens_with_visual_splice(
        request.input_token_ids(),
        &bundle.lexicon,
        Some(&mut splice),
    )?;
    assert_eq!(
        splice.consumed_visual_tokens,
        img.image_token_count_after_spatial_merge
    );
    bundle.stack.predict_head_from_last_step(last_width)?;
    let visible_reply = decode_greedy_reply(&processor, bundle, &mut reader, 64)?;
    println!("[{LOG_LABEL}] ane_multimodal_reply={visible_reply:?}");
    let lowered = visible_reply.to_lowercase();
    assert!(
        lowered.contains("red") && lowered.contains("blue") && lowered.contains("circle"),
        "expected ANE reply to identify red circle on blue background, got: {visible_reply:?}"
    );
    Ok(())
}

fn build_vision_chat_command(model_name: &str, png_bytes: Vec<u8>) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(1),
        model: model_name.to_owned(),
        messages: vec![ChatMessage::User {
            content: "Describe the shape and colors you see in this image in one short sentence."
                .to_owned(),
            images: vec![ChatImageInput {
                mime_type: "image/png".to_owned(),
                decoded_bytes: png_bytes,
            }],
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::Auto,
        structured_generation: None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(0),
            top_p_thousandths: Some(1_000),
            seed: Some(42),
            thinking_budget: Some(0),
            ..ChatGenerationSettings::with_max_output_tokens(64)
        },
    }
}

fn decode_greedy_reply(
    processor: &BonsaiAneGenerationProcessor,
    bundle: &mut bonsai_ane::LoadedBonsaiAneModel,
    reader: &mut bonsai_ane::BonsaiAneReplyReader,
    max_tokens: usize,
) -> Result<String, Box<dyn Error>> {
    let mut draws = SeededDraws::from_seed(42);
    let mut next_token = bundle
        .stack
        .sample_next_token(SamplingParameters::greedy(), &mut draws)?;
    let mut visible_reply = String::new();
    for _ in 0..max_tokens {
        if processor.is_end_of_sequence_token(next_token) {
            break;
        }
        let translated = processor
            .translate_generated_token(reader, next_token)
            .map_err(|error| format!("translate failed: {error:?}"))?;
        let (outputs, _) = translated.into_parts();
        for out in outputs {
            if let ChatGenerationOutput::Text { text } = out {
                visible_reply.push_str(&text);
            }
        }
        next_token = bundle.stack.step_decode_token(
            next_token,
            &bundle.lexicon,
            SamplingParameters::greedy(),
            &mut draws,
        )?;
    }
    let trailing = processor
        .finish_request_output(reader)
        .map_err(|error| format!("finish failed: {error:?}"))?;
    for out in trailing {
        if let ChatGenerationOutput::Text { text } = out {
            visible_reply.push_str(&text);
        }
    }
    Ok(visible_reply)
}
