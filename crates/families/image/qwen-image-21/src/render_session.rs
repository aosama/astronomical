//! One render in progress, driven one bounded boundary at a time.
//!
//! The session is the single render path: `QwenImage21Pipeline::render` loops it synchronously
//! for one-shot callers (the example, the acceptance journeys), while the serving engine pulls
//! `advance` once per boundary so a worker stays responsive between denoising steps. Both
//! therefore execute exactly the same arithmetic in the same order — a journey passing is a
//! proof for both.
//!
//! Boundaries follow the reference's component offload order (`text_encoder->transformer->vae`):
//! conditioning drops the encoder, the decode boundary drops the transformer, and the VAE decode
//! then owns the working set with only the VAE's weights resident. Dropping mid-sequence is what
//! keeps a full-resolution decode inside the wired-memory ceiling.

use std::rc::Rc;
use std::sync::Arc;

use runtime_integration::MlxRuntime;

use crate::pipeline::{PrecomputedQwenImage21Tokenizer, QwenImage21Pipeline, TEXT_EMBEDDING_WIDTH};
use crate::render_contract::{
    QwenImage21RenderAdvance, QwenImage21RenderRequest, QwenImage21Rendered,
};
use crate::{
    FlowMatchSchedule, FlowMatchSchedulerParams, QWEN_IMAGE_21_LATENT_CHANNEL_COUNT,
    QwenImage21DenoisingSession, QwenImage21EngineError, QwenImage21TextEncoder,
    QwenImage21Transformer, QwenImage21VaeDecoder, build_prompt_conditioning, build_schedule,
    default_shift, latent_spatial_dimensions, normalize_empty_prompt, render_t2i_prompt_template,
    resolve_generation_dimensions,
};
use mlx_bridge::{MlxArray, MlxDtype};

/// Where a session is in the reference's render sequence.
enum RenderPhase {
    /// Tokenize, encode, and slice the prompt; then release the encoder.
    Conditioning,
    /// Resolve geometry, build the schedule, draw the seeded noise.
    Noise,
    /// One flow-matching Euler step per `advance` call.
    Denoising,
    /// Unpack the latents, release the transformer, and decode directly to RGB8 bytes on the GPU.
    Decoding,
    /// Package the GPU-decoded RGB8 bytes into `QwenImage21Rendered`.
    Converting,
    /// The render produced its image; the session is spent.
    Completed,
}

/// A render that owns every pipeline component reference it still needs.
///
/// Constructed from a `QwenImage21Pipeline`; the session drops its `Rc` handle to each
/// component as its phase ends, freeing weights immediately under sequential offload while
/// allowing a higher-headroom owner to retain a `resident_pipeline` clone across requests.
pub(crate) struct QwenImage21RenderSession {
    request: OwnedRenderRequest,
    tokenizer: Arc<PrecomputedQwenImage21Tokenizer>,
    encoder: Option<Rc<QwenImage21TextEncoder>>,
    transformer: Option<Rc<QwenImage21Transformer>>,
    decoder: Rc<QwenImage21VaeDecoder>,
    phase: RenderPhase,
    step_index: usize,
    sliced_hidden: Option<MlxArray>,
    vlm_image_mask: Vec<bool>,
    img_shapes: [(usize, usize); 1],
    latent_height: usize,
    latent_width: usize,
    rendered_width: usize,
    rendered_height: usize,
    schedule: Option<FlowMatchSchedule>,
    denoising_session: Option<QwenImage21DenoisingSession>,
    latents: Option<MlxArray>,
    rgb_bytes: Option<Vec<u8>>,
}

/// The request fields the session owns after `QwenImage21RenderRequest` is checked in.
struct OwnedRenderRequest {
    prompt: String,
    width: usize,
    height: usize,
    num_inference_steps: usize,
    seed: u64,
}

impl QwenImage21Pipeline {
    /// Consumes the pipeline into a session that renders `request` one boundary per `advance`.
    ///
    /// `render` is the synchronous loop over this; the serving engine is the stepping consumer.
    /// The pipeline is consumed because the render releases components in the reference's
    /// offload order as it advances, so a pipeline cannot serve a second render anyway.
    pub(crate) fn into_render_session(
        self,
        request: &QwenImage21RenderRequest,
    ) -> Result<QwenImage21RenderSession, QwenImage21EngineError> {
        if request.num_inference_steps == 0 {
            return Err(QwenImage21EngineError::InvalidInput {
                description: "a render needs at least one denoising step".to_owned(),
            });
        }
        let QwenImage21Pipeline {
            tokenizer,
            encoder,
            transformer,
            decoder,
        } = self;
        Ok(QwenImage21RenderSession {
            request: OwnedRenderRequest {
                prompt: request.prompt.clone(),
                width: request.width,
                height: request.height,
                num_inference_steps: request.num_inference_steps,
                seed: request.seed,
            },
            tokenizer,
            encoder: Some(encoder),
            transformer: Some(transformer),
            decoder,
            phase: RenderPhase::Conditioning,
            step_index: 0,
            sliced_hidden: None,
            vlm_image_mask: Vec::new(),
            img_shapes: [(0, 0); 1],
            latent_height: 0,
            latent_width: 0,
            rendered_width: 0,
            rendered_height: 0,
            schedule: None,
            denoising_session: None,
            latents: None,
            rgb_bytes: None,
        })
    }
}

impl QwenImage21RenderSession {
    /// Executes exactly one boundary of the reference's render sequence.
    pub(crate) fn advance(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<QwenImage21RenderAdvance, QwenImage21EngineError> {
        match self.phase {
            RenderPhase::Conditioning => {
                let sliced_hidden = self.condition_prompt(runtime)?;
                self.sliced_hidden = Some(sliced_hidden);
                self.phase = RenderPhase::Noise;
                Ok(QwenImage21RenderAdvance::ConditioningCompleted)
            }
            RenderPhase::Noise => {
                self.prepare_noise(runtime)?;
                self.phase = RenderPhase::Denoising;
                Ok(QwenImage21RenderAdvance::NoisePrepared)
            }
            RenderPhase::Denoising => {
                let completed_steps = self.denoise_one_step(runtime)?;
                if self.step_index == self.request.num_inference_steps {
                    self.phase = RenderPhase::Decoding;
                }
                Ok(QwenImage21RenderAdvance::DenoisingStep {
                    completed_steps,
                    total_steps: self.request.num_inference_steps,
                })
            }
            RenderPhase::Decoding => {
                self.decode_latents(runtime)?;
                self.phase = RenderPhase::Converting;
                Ok(QwenImage21RenderAdvance::DecodingCompleted)
            }
            RenderPhase::Converting => {
                let rendered = self.convert_pixels();
                self.phase = RenderPhase::Completed;
                Ok(QwenImage21RenderAdvance::Rendered(rendered))
            }
            RenderPhase::Completed => Err(QwenImage21EngineError::Execution {
                description: "the render session already produced its image".to_owned(),
            }),
        }
    }

    /// Tokenize the full template, encode it, slice off the system block, release the encoder.
    fn condition_prompt(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let encoder = self
            .encoder
            .take()
            .ok_or_else(|| released_component_error("the text encoder"))?;
        // 1. Condition: tokenize the full chat template (system block included), encode it,
        //    then slice off the system block the transformer was never trained to read.
        let template = render_t2i_prompt_template(normalize_empty_prompt(&self.request.prompt));
        let token_ids = self
            .tokenizer
            .tokenizer
            .encode(template.as_str(), false)
            .map_err(|source| QwenImage21EngineError::Execution {
                description: format!("the prompt failed to tokenize: {source}"),
            })?
            .get_ids()
            .to_vec();
        let drop_idx = self.tokenizer.system_block_token_count;
        let attention_mask = vec![1_u32; token_ids.len()];
        let conditioning = build_prompt_conditioning(
            std::slice::from_ref(&token_ids),
            &[attention_mask],
            drop_idx,
            self.tokenizer.image_pad_token_id,
        )
        .map_err(|source| QwenImage21EngineError::Execution {
            description: format!("the prompt failed to condition: {source}"),
        })?;
        self.vlm_image_mask = conditioning
            .image_pad_mask
            .first()
            .map(|mask| mask.iter().map(|&is_image| is_image != 0).collect())
            .unwrap_or_default();
        let hidden_states = encoder.encode(runtime, &token_ids)?;
        drop(encoder);
        let sliced_hidden = runtime.slice(
            &hidden_states,
            &[0, drop_idx as i32, 0],
            &[1, token_ids.len() as i32, TEXT_EMBEDDING_WIDTH],
            &[1, 1, 1],
        )?;
        sliced_hidden.evaluate()?;
        Ok(sliced_hidden)
    }

    /// Resolve the geometry, build the schedule, and draw the deterministic initial noise.
    fn prepare_noise(&mut self, runtime: &MlxRuntime) -> Result<(), QwenImage21EngineError> {
        let (pixel_height, pixel_width) = resolve_generation_dimensions(
            Some(self.request.height),
            Some(self.request.width),
            1024,
        );
        let (latent_height, latent_width) = latent_spatial_dimensions(pixel_height, pixel_width);
        let target_tokens = latent_height * latent_width;
        self.latent_height = latent_height;
        self.latent_width = latent_width;
        self.rendered_width = pixel_width;
        self.rendered_height = pixel_height;
        self.img_shapes = [(latent_height, latent_width)];
        let mu = default_shift(target_tokens as f64);
        let schedule = build_schedule(
            self.request.num_inference_steps,
            mu,
            &FlowMatchSchedulerParams::reviewed_artifact(),
        );
        // Deterministic initial noise, packed as `(1, tokens, 64)` latents.
        let noise_key = runtime.random_key(self.request.seed)?;
        let latents = runtime.random_normal(
            &[
                1,
                target_tokens as i32,
                QWEN_IMAGE_21_LATENT_CHANNEL_COUNT as i32,
            ],
            MlxDtype::BFloat16,
            0.0,
            1.0,
            &noise_key,
        )?;
        let sliced_hidden = self
            .sliced_hidden
            .take()
            .ok_or_else(|| missing_session_state("the sliced prompt hidden states"))?;
        let transformer = self
            .transformer
            .as_ref()
            .ok_or_else(|| released_component_error("the transformer"))?;
        let denoising_session = transformer.start_denoising_session_for_schedule(
            runtime,
            &sliced_hidden,
            &self.vlm_image_mask,
            &self.img_shapes,
            MlxDtype::BFloat16,
            self.request.num_inference_steps,
        )?;
        self.schedule = Some(schedule);
        self.denoising_session = Some(denoising_session);
        self.latents = Some(latents);
        Ok(())
    }

    /// One flow-matching Euler step: predict, then `latents += (sigma_next - sigma) · prediction`.
    fn denoise_one_step(&mut self, runtime: &MlxRuntime) -> Result<usize, QwenImage21EngineError> {
        let schedule = self
            .schedule
            .as_ref()
            .ok_or_else(|| missing_session_state("the flow-matching schedule"))?;
        let latents = self
            .latents
            .take()
            .ok_or_else(|| missing_session_state("the packed latents"))?;
        let denoising_session = self
            .denoising_session
            .as_mut()
            .ok_or_else(|| missing_session_state("the denoising session"))?;
        let transformer = self
            .transformer
            .as_ref()
            .ok_or_else(|| released_component_error("the transformer"))?;
        let step_index = self.step_index;
        let sigma = schedule.transformer_sigmas()[step_index];
        let sigma_next = schedule.sigmas[step_index + 1];
        let updated_latents = denoising_session.advance_euler_step(
            runtime,
            transformer,
            &latents,
            sigma,
            sigma_next,
        )?;
        self.latents = Some(updated_latents);
        self.step_index += 1;
        if self.step_index == self.request.num_inference_steps {
            // Release prefix KV arrays before VAE decode claims full-resolution memory.
            self.denoising_session = None;
        }
        Ok(self.step_index)
    }

    /// Unpack the latents, release the transformer, and decode directly to GPU-converted RGB8 bytes.
    fn decode_latents(&mut self, runtime: &MlxRuntime) -> Result<(), QwenImage21EngineError> {
        let latents = self
            .latents
            .take()
            .ok_or_else(|| missing_session_state("the packed latents"))?;
        let packed_grid_latents = runtime.reshape(
            &latents,
            &[
                1,
                self.latent_height as i32,
                self.latent_width as i32,
                QWEN_IMAGE_21_LATENT_CHANNEL_COUNT as i32,
            ],
        )?;
        // The reference releases the transformer after the denoise loop; the VAE decode then
        // owns the working set with only the VAE's weights resident.
        drop(self.transformer.take());
        let rgb_bytes = self
            .decoder
            .decode_image_latents_to_rgb8(runtime, &packed_grid_latents)
            .map_err(|source| match source {
                crate::QwenImage21VaeError::Mlx(inner) => QwenImage21EngineError::Mlx(inner),
                other => QwenImage21EngineError::Execution {
                    description: format!("the VAE decode failed: {other}"),
                },
            })?;
        self.rgb_bytes = Some(rgb_bytes);
        Ok(())
    }

    /// Packages the GPU-converted RGB8 bytes into the completed render payload.
    fn convert_pixels(&mut self) -> QwenImage21Rendered {
        QwenImage21Rendered {
            width: self.rendered_width,
            height: self.rendered_height,
            rgb_bytes: self.rgb_bytes.take().unwrap_or_default(),
        }
    }
}

fn released_component_error(component: &str) -> QwenImage21EngineError {
    QwenImage21EngineError::Execution {
        description: format!("{component} was released by an earlier phase of this render"),
    }
}

fn missing_session_state(state: &str) -> QwenImage21EngineError {
    QwenImage21EngineError::Execution {
        description: format!("the render session is missing {state}"),
    }
}
