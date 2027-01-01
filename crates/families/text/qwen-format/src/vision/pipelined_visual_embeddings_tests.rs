use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use engine_core::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheCounters, PersistentVisualEmbeddingModelContract,
};
use engine_core::inference_engine::{LoadProgressKind, LoadProgressReporter};
use ipc_protocol::{PromptPreparationStage, RequestId};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;
use text_generation::execution_error::TextExecutionError;

use super::{
    MAX_PIPELINED_VISION_LOOKAHEAD, MIN_LEADING_TEXT_TOKENS_FOR_ASYNC_FIRST_IMAGE,
    PipelinedVisualPlacement, PreparedSessionVisualEmbeddings, VisualEmbeddingResolutionInputs,
    prepare_pipelined_or_resolved_visual_embeddings,
};
use crate::PerformanceAttribution;
use crate::vision::{
    ImageGrid, PendingSingleImageEncode, ProcessedImage, Qwen3_5VisionEncoder,
    VisualEmbeddingEngineContext, plan_qwen3_5_visual_embedding_suffix,
};

const IMAGE_PAD_TOKEN_ID: u32 = 248_056;
const HIDDEN_SIZE: usize = 4;

#[derive(Debug)]
struct StubAsyncVisionEncoder {
    in_flight_count: Arc<AtomicUsize>,
    sync_encode_count: Arc<AtomicUsize>,
    async_submit_count: Arc<AtomicUsize>,
    ready_flags: std::sync::Mutex<Vec<Arc<AtomicBool>>>,
    observed_cancel_tokens: std::sync::Mutex<Vec<Arc<AtomicBool>>>,
    fail_on_async_finish: bool,
}

struct StubPendingEncode {
    fill_value: f32,
    row_count: usize,
    in_flight_count: Arc<AtomicUsize>,
    is_ready: Arc<AtomicBool>,
    fail_on_finish: bool,
}

impl Drop for StubPendingEncode {
    fn drop(&mut self) {
        self.in_flight_count.fetch_sub(1, Ordering::AcqRel);
    }
}

impl PendingSingleImageEncode for StubPendingEncode {
    fn is_ready(&self) -> bool {
        self.is_ready.load(Ordering::Acquire)
    }

    fn finish(
        self: Box<Self>,
        runtime: &MlxRuntime,
        _progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        if self.fail_on_finish {
            return Err(TextExecutionError::TextModelForward {
                description: "simulated background vision encode failure".to_owned(),
            });
        }
        let values = vec![self.fill_value; self.row_count * HIDDEN_SIZE];
        let array_f32 =
            runtime.array_from_f32(&values, &[self.row_count as i32, HIDDEN_SIZE as i32])?;
        Ok(runtime.astype(&array_f32, MlxDtype::BFloat16)?)
    }
}

impl Qwen3_5VisionEncoder for StubAsyncVisionEncoder {
    fn encode_single_image(
        &self,
        runtime: &MlxRuntime,
        _compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_image: &ProcessedImage,
        _progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        self.sync_encode_count.fetch_add(1, Ordering::AcqRel);
        let fill_value = f32::from(processed_image.encoded_image_sha256[0]);
        let row_count = processed_image.image_token_count_after_spatial_merge;
        let values = vec![fill_value; row_count * HIDDEN_SIZE];
        let array_f32 = runtime.array_from_f32(&values, &[row_count as i32, HIDDEN_SIZE as i32])?;
        Ok(runtime.astype(&array_f32, MlxDtype::BFloat16)?)
    }

    fn supports_async_background_encode(&self) -> bool {
        true
    }

    fn submit_single_image_background(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        self.submit_single_image_background_cancellable(processed_image, progress_reporter, None)
    }

    fn submit_single_image_background_cancellable(
        &self,
        processed_image: &ProcessedImage,
        _progress_reporter: Option<&LoadProgressReporter>,
        cancel_token: Option<Arc<AtomicBool>>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        self.async_submit_count.fetch_add(1, Ordering::AcqRel);
        self.in_flight_count.fetch_add(1, Ordering::AcqRel);
        let ready_flag = Arc::new(AtomicBool::new(false));
        self.ready_flags
            .lock()
            .expect("ready_flags lock")
            .push(Arc::clone(&ready_flag));
        if let Some(token) = cancel_token {
            self.observed_cancel_tokens
                .lock()
                .expect("cancel_tokens lock")
                .push(token);
        }
        Ok(Box::new(StubPendingEncode {
            fill_value: f32::from(processed_image.encoded_image_sha256[0]),
            row_count: processed_image.image_token_count_after_spatial_merge,
            in_flight_count: Arc::clone(&self.in_flight_count),
            is_ready: ready_flag,
            fail_on_finish: self.fail_on_async_finish,
        }))
    }

    fn resident_payload_bytes(&self) -> u64 {
        0
    }

    fn tower_payload_bytes(&self) -> u64 {
        0
    }

    fn release_used_weights(&mut self, _runtime: &MlxRuntime) -> Result<bool, TextExecutionError> {
        Ok(false)
    }
}

struct TestVisionHarness {
    runtime: MlxRuntime,
    compiled_graphs: MlxCompiledElementwiseGraphs,
    contract: PersistentVisualEmbeddingModelContract,
    encoder: StubAsyncVisionEncoder,
}

impl TestVisionHarness {
    fn new(fail_on_async_finish: bool) -> Self {
        Self {
            runtime: test_runtime(),
            compiled_graphs: MlxCompiledElementwiseGraphs::new().expect("compiled graphs"),
            contract: PersistentVisualEmbeddingModelContract::new(
                "test-model".to_owned(),
                "rev1".to_owned(),
                HIDDEN_SIZE,
                1_024,
            ),
            encoder: StubAsyncVisionEncoder {
                in_flight_count: Arc::new(AtomicUsize::new(0)),
                sync_encode_count: Arc::new(AtomicUsize::new(0)),
                async_submit_count: Arc::new(AtomicUsize::new(0)),
                ready_flags: std::sync::Mutex::new(Vec::new()),
                observed_cancel_tokens: std::sync::Mutex::new(Vec::new()),
                fail_on_async_finish,
            },
        }
    }

    fn context(&self) -> VisualEmbeddingEngineContext<'_> {
        VisualEmbeddingEngineContext {
            runtime: &self.runtime,
            vision_model: Some(&self.encoder),
            compiled_elementwise_graphs: &self.compiled_graphs,
            visual_embedding_model_contract: &self.contract,
            astro_ssd_prompt_cache: None,
        }
    }

    fn prepare(
        &self,
        request_id: u64,
        images: &[ProcessedImage],
        prompt_token_ids: &[u32],
        row_counts: &[usize],
        reporter: &LoadProgressReporter,
    ) -> PreparedSessionVisualEmbeddings {
        let suffix_plan = plan_qwen3_5_visual_embedding_suffix(
            prompt_token_ids,
            0,
            row_counts,
            IMAGE_PAD_TOKEN_ID,
        )
        .expect("suffix plan");
        let mut counters = AstroSsdPromptCacheCounters::default();
        let mut attribution = PerformanceAttribution::disabled();
        prepare_pipelined_or_resolved_visual_embeddings(
            self.context(),
            &mut counters,
            VisualEmbeddingResolutionInputs {
                request_id: RequestId::new(request_id),
                processed_visual_images: images,
                visual_embedding_suffix_plan: &suffix_plan,
                placement: Some(PipelinedVisualPlacement {
                    prompt_token_ids,
                    prefill_cursor: 0,
                    image_pad_token_id: IMAGE_PAD_TOKEN_ID,
                }),
            },
            &mut attribution,
            reporter,
        )
        .expect("prepare visual embeddings")
    }
}

fn synthetic_image(tag: u8, merged_rows: usize) -> ProcessedImage {
    let mut sha = [0_u8; 32];
    sha[0] = tag;
    ProcessedImage {
        encoded_image_sha256: sha,
        pixel_values: vec![0.0_f32; merged_rows * 4],
        pixel_values_row_count: merged_rows * 4,
        pixel_values_column_count: 1,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 2,
            width_patch_count: (merged_rows * 2) as u32,
        },
        resized_height_pixels: 32,
        resized_width_pixels: 32,
        image_token_count_after_spatial_merge: merged_rows,
    }
}

fn read_bf16_as_f32(runtime: &MlxRuntime, array: &MlxArray) -> Vec<f32> {
    runtime
        .astype(array, MlxDtype::Float32)
        .expect("cast to f32")
        .to_vec_f32()
        .expect("read f32")
}

#[test]
#[file_serial]
fn should_pipeline_three_images_in_order_and_release_in_flight_guard_on_completion_and_drop() {
    let harness = TestVisionHarness::new(false);
    let images = vec![
        synthetic_image(1, 2),
        synthetic_image(2, 3),
        synthetic_image(3, 1),
    ];
    let prompt_token_ids = [
        10,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        20,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        30,
        IMAGE_PAD_TOKEN_ID,
        40,
    ];
    let (reporter, mut receiver) = LoadProgressReporter::channel();
    let prepared = harness.prepare(1, &images, &prompt_token_ids, &[2, 3, 1], &reporter);

    let span0 = prepared
        .initial_visual_embeddings
        .expect("span 0 embeddings");
    assert_eq!(span0.shape(), &[2, HIDDEN_SIZE as i32]);
    assert_eq!(
        read_bf16_as_f32(&harness.runtime, &span0),
        vec![1.0; 2 * HIDDEN_SIZE]
    );
    assert_eq!(harness.encoder.sync_encode_count.load(Ordering::Acquire), 1);
    // Lookahead queue (#3792) submits both remaining missing images upfront so
    // the ANE vision worker never idles between spans.
    assert_eq!(
        harness.encoder.async_submit_count.load(Ordering::Acquire),
        2
    );
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 2);

    let mut pipeline = prepared.pipelined_visual_prefill.expect("pipeline active");
    assert_eq!(pipeline.ready_token_frontier(), 4);
    let mut attribution = PerformanceAttribution::disabled();

    let (span1, has_more_1) = pipeline
        .advance_to_next_frontier(&harness.context(), &mut attribution)
        .expect("advance to frontier 1");
    assert!(has_more_1);
    assert_eq!(pipeline.ready_token_frontier(), 8);
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 1);
    assert_eq!(
        harness.encoder.async_submit_count.load(Ordering::Acquire),
        2
    );
    let span1 = span1.expect("span 1 embeddings");
    assert_eq!(span1.shape(), &[3, HIDDEN_SIZE as i32]);
    assert_eq!(
        read_bf16_as_f32(&harness.runtime, &span1),
        vec![2.0; 3 * HIDDEN_SIZE]
    );

    let (span2, has_more_2) = pipeline
        .advance_to_next_frontier(&harness.context(), &mut attribution)
        .expect("advance to final frontier");
    assert!(!has_more_2);
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 0);
    let span2 = span2.expect("span 2 embeddings");
    assert_eq!(span2.shape(), &[1, HIDDEN_SIZE as i32]);
    assert_eq!(
        read_bf16_as_f32(&harness.runtime, &span2),
        vec![3.0; HIDDEN_SIZE]
    );

    let mut progress_ticks = Vec::new();
    while let Ok(update) = receiver.try_recv() {
        if update.kind
            == (LoadProgressKind::PromptPreparation {
                stage: PromptPreparationStage::EncodingImages,
            })
        {
            progress_ticks.push((update.completed_units, update.total_units));
        }
    }
    assert_eq!(progress_ticks, vec![(0, 3), (1, 3), (2, 3), (3, 3)]);
}

#[test]
#[file_serial]
fn should_keep_single_image_on_direct_path_and_clean_up_guard_on_early_drop_or_error() {
    let harness = TestVisionHarness::new(true);
    let reporter = LoadProgressReporter::default();

    // Boundary: 1 uncached image stays on the direct non-pipelined path.
    let single_images = vec![synthetic_image(7, 2)];
    let single_prompt = [10, IMAGE_PAD_TOKEN_ID, IMAGE_PAD_TOKEN_ID, 20];
    let single_prepared = harness.prepare(2, &single_images, &single_prompt, &[2], &reporter);
    assert!(single_prepared.pipelined_visual_prefill.is_none());
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 0);

    // Negative: cancelling (dropping) mid-flight or failing on finish always
    // releases `in_flight_count` cleanly back to 0.
    let two_images = vec![synthetic_image(1, 1), synthetic_image(2, 1)];
    let two_prompt = [IMAGE_PAD_TOKEN_ID, 99, IMAGE_PAD_TOKEN_ID];
    let cancelled = harness.prepare(3, &two_images, &two_prompt, &[1, 1], &reporter);
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 1);
    drop(cancelled);
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 0);

    let mut failing = harness
        .prepare(4, &two_images, &two_prompt, &[1, 1], &reporter)
        .pipelined_visual_prefill
        .expect("pipeline present");
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 1);
    let mut attribution = PerformanceAttribution::disabled();
    assert!(
        failing
            .advance_to_next_frontier(&harness.context(), &mut attribution)
            .is_err()
    );
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 0);
}

#[test]
#[file_serial]
fn should_coalesce_consecutive_ready_lookahead_images_and_refill_window() {
    let harness = TestVisionHarness::new(false);
    let reporter = LoadProgressReporter::default();

    // 11 uncached images (Image 0 upfront + 10 remaining -> caps lookahead at 8).
    let mut images = Vec::new();
    let mut row_counts = Vec::new();
    let mut prompt = Vec::new();
    for idx in 1..=11_u8 {
        images.push(synthetic_image(idx, 1));
        row_counts.push(1);
        prompt.push(100 + u32::from(idx));
        prompt.push(IMAGE_PAD_TOKEN_ID);
    }

    let prepared = harness.prepare(10, &images, &prompt, &row_counts, &reporter);
    assert_eq!(harness.encoder.sync_encode_count.load(Ordering::Acquire), 1);
    assert_eq!(
        harness.encoder.async_submit_count.load(Ordering::Acquire),
        MAX_PIPELINED_VISION_LOOKAHEAD
    );
    let mut pipeline = prepared.pipelined_visual_prefill.expect("pipeline active");
    assert_eq!(
        pipeline.queued_encode_count(),
        MAX_PIPELINED_VISION_LOOKAHEAD
    );

    // Mark the first 4 queued images (Images 2, 3, 4, 5) as already completed
    // in the background while GPU was prefilling Span 0.
    {
        let flags = harness.encoder.ready_flags.lock().expect("flags");
        for flag in flags.iter().take(4) {
            flag.store(true, Ordering::Release);
        }
    }

    let mut attribution = PerformanceAttribution::disabled();
    let (coalesced_span, has_more) = pipeline
        .advance_to_next_frontier(&harness.context(), &mut attribution)
        .expect("coalesce 4 ready images");
    assert!(has_more);
    let coalesced = coalesced_span.expect("coalesced embeddings");
    assert_eq!(coalesced.shape(), &[4, HIDDEN_SIZE as i32]);
    // All 10 async images have now been submitted (8 initial + 2 refilled).
    assert_eq!(
        harness.encoder.async_submit_count.load(Ordering::Acquire),
        10
    );
    assert_eq!(pipeline.queued_encode_count(), 6);
    // Frontier jumped straight to Image 6's `<|image_pad|>` offset (`5 * 2 + 1 = 11`).
    assert_eq!(pipeline.ready_token_frontier(), 11);

    drop(pipeline);
    assert_eq!(harness.encoder.in_flight_count.load(Ordering::Acquire), 0);
    // Dropping early sets cooperative `cancel_token` BEFORE draining queued handles.
    let cancel_tokens = harness
        .encoder
        .observed_cancel_tokens
        .lock()
        .expect("tokens");
    assert!(cancel_tokens.iter().all(|t| t.load(Ordering::Acquire)));
}

#[test]
#[file_serial]
fn should_pipeline_first_image_asynchronously_when_preceded_by_long_leading_text_span() {
    let harness = TestVisionHarness::new(false);
    let reporter = LoadProgressReporter::default();
    let images = vec![synthetic_image(9, 2)];
    let mut prompt = vec![42_u32; MIN_LEADING_TEXT_TOKENS_FOR_ASYNC_FIRST_IMAGE];
    prompt.push(IMAGE_PAD_TOKEN_ID);
    prompt.push(IMAGE_PAD_TOKEN_ID);
    prompt.push(99);

    let prepared = harness.prepare(20, &images, &prompt, &[2], &reporter);
    // Zero upfront blocking encode: Span 0 (`0..512`) is pure text!
    assert_eq!(harness.encoder.sync_encode_count.load(Ordering::Acquire), 0);
    assert_eq!(
        harness.encoder.async_submit_count.load(Ordering::Acquire),
        1
    );
    assert!(prepared.initial_visual_embeddings.is_none());
    let mut pipeline = prepared.pipelined_visual_prefill.expect("pipeline active");
    assert_eq!(
        pipeline.ready_token_frontier(),
        MIN_LEADING_TEXT_TOKENS_FOR_ASYNC_FIRST_IMAGE
    );

    let mut attribution = PerformanceAttribution::disabled();
    let (span_1, has_more) = pipeline
        .advance_to_next_frontier(&harness.context(), &mut attribution)
        .expect("harvest async first image");
    assert!(!has_more);
    let span_1 = span_1.expect("first image embeddings");
    assert_eq!(span_1.shape(), &[2, HIDDEN_SIZE as i32]);
    assert_eq!(
        read_bf16_as_f32(&harness.runtime, &span_1),
        vec![9.0; 2 * HIDDEN_SIZE]
    );
}
