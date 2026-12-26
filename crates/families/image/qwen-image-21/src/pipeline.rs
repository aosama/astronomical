//! The Qwen-Image-2.1 text-to-image render pipeline.
//!
//! Port of the reference `QwenImage21Pipeline.__call__` for the default configuration:
//! text-only prompt, no classifier-free guidance, no `astro_image_prefix_key_value_cache`, no tiling. Every component is
//! the family's proven MLX port: the artifact tokenizer, the Qwen3-VL text encoder, the
//! block-causal denoising transformer, the flow-matching schedule, and the VAE decoder.
//!
//! The render itself lives in `render_session`: a `QwenImage21Pipeline` is consumed into a
//! `QwenImage21RenderSession` that executes the reference's sequence one boundary at a time —
//! conditioning, noise, one Euler step per step, then decode — releasing each component in the
//! reference's offload order (`text_encoder->transformer->vae`) as its phase ends. That release
//! is what keeps a 1024×1024 decode inside the wired-memory ceiling, and it is also why one
//! pipeline serves exactly one render: `render` consumes the pipeline, so a second render
//! reloads rather than silently running without weights.

use std::fs::File;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use runtime_integration::MlxRuntime;
use tokenizers::Tokenizer;

use crate::engine_error::QwenImage21EngineError;
use crate::render_contract::{
    QwenImage21RenderAdvance, QwenImage21RenderRequest, QwenImage21Rendered,
};
use crate::{
    QWEN_IMAGE_21_SYS_PROMPT, QwenImage21TextEncoder, QwenImage21Transformer,
    QwenImage21VaeDecoder, special_tokens,
};

/// The Qwen3-VL text encoder's hidden width, which is also the denoising transformer's
/// `context_in_dim`: the sliced encoder output is handed to the transformer unchanged, so the
/// pipeline needs the width to describe the slice.
pub(crate) const TEXT_EMBEDDING_WIDTH: i32 = crate::QWEN_IMAGE_21_TEXT_EMBEDDING_WIDTH as i32;

/// Parsed Qwen3-VL tokenizer plus fixed template invariants precomputed once at load (#3536).
pub(crate) struct PrecomputedQwenImage21Tokenizer {
    pub(crate) tokenizer: Tokenizer,
    pub(crate) system_block_token_count: usize,
    pub(crate) image_pad_token_id: u32,
}

impl PrecomputedQwenImage21Tokenizer {
    pub(crate) fn load(artifact_root: &Path) -> Result<Self, QwenImage21EngineError> {
        let tokenizer_path = artifact_root.join("processor").join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|source| {
            QwenImage21EngineError::Execution {
                description: format!(
                    "the artifact tokenizer at {} failed to load: {source}",
                    tokenizer_path.display()
                ),
            }
        })?;
        let system_prefix = format!(
            "{im_start}system\n{sys}{im_end}\n",
            im_start = special_tokens::IM_START,
            sys = QWEN_IMAGE_21_SYS_PROMPT,
            im_end = special_tokens::IM_END,
        );
        let system_block_token_count = tokenizer
            .encode(system_prefix.as_str(), false)
            .map(|encoding| encoding.get_ids().len())
            .unwrap_or(0);
        let image_pad_token_id = tokenizer
            .token_to_id(special_tokens::IMAGE_PAD)
            .ok_or_else(|| QwenImage21EngineError::Execution {
                description: "the artifact tokenizer is missing the image-pad token".to_owned(),
            })?;
        Ok(Self {
            tokenizer,
            system_block_token_count,
            image_pad_token_id,
        })
    }
}

/// The loaded text-to-image pipeline: precomputed tokenizer, text encoder, transformer, and VAE.
///
/// Components are `Arc`-wrapped so one-shot callers (`QwenImage21Pipeline::load(...).render(...)`)
/// still drop the encoder after conditioning and the transformer before VAE decode (`refcount -> 0`),
/// while the resident serving engine can clone the pipeline across consecutive requests without
/// re-parsing `tokenizer.json` (`92 ms`) or remapping/converting `9.8 GB` of safetensors (#3536).
#[derive(Clone)]
pub struct QwenImage21Pipeline {
    pub(crate) tokenizer: Arc<PrecomputedQwenImage21Tokenizer>,
    pub(crate) encoder: Rc<QwenImage21TextEncoder>,
    pub(crate) transformer: Rc<QwenImage21Transformer>,
    pub(crate) decoder: Rc<QwenImage21VaeDecoder>,
}

impl QwenImage21Pipeline {
    /// Loads every component from an installed artifact root (the `snapshots/<sha>` directory).
    pub fn load(
        runtime: &MlxRuntime,
        artifact_root: &Path,
    ) -> Result<Self, QwenImage21EngineError> {
        let tokenizer = Arc::new(PrecomputedQwenImage21Tokenizer::load(artifact_root)?);
        Self::load_with_tokenizer(runtime, artifact_root, tokenizer)
    }

    pub(crate) fn load_with_tokenizer(
        runtime: &MlxRuntime,
        artifact_root: &Path,
        tokenizer: Arc<PrecomputedQwenImage21Tokenizer>,
    ) -> Result<Self, QwenImage21EngineError> {
        let _ = crate::verify_qwen_image_21_custom_kernels(runtime)?;
        let encoder = QwenImage21TextEncoder::load(
            runtime,
            File::open(artifact_root.join("text_encoder").join("model.safetensors")).map_err(
                |source| QwenImage21EngineError::Execution {
                    description: format!("the text-encoder weights failed to open: {source}"),
                },
            )?,
        )?;
        let transformer = QwenImage21Transformer::load(
            runtime,
            File::open(artifact_root.join("transformer").join("model.safetensors")).map_err(
                |source| QwenImage21EngineError::Execution {
                    description: format!("the transformer weights failed to open: {source}"),
                },
            )?,
        )?;
        let decoder = QwenImage21VaeDecoder::load(
            runtime,
            File::open(artifact_root.join("vae").join("model.safetensors")).map_err(|source| {
                QwenImage21EngineError::Execution {
                    description: format!("the VAE weights failed to open: {source}"),
                }
            })?,
        )
        .map_err(|source| QwenImage21EngineError::Execution {
            description: format!("the VAE decoder failed to load: {source}"),
        })?;
        Ok(Self {
            tokenizer,
            encoder: Rc::new(encoder),
            transformer: Rc::new(transformer),
            decoder: Rc::new(decoder),
        })
    }

    /// Configures First-Block Residual Caching on the pipeline's denoising transformer.
    pub fn set_first_block_cache_config(&mut self, config: crate::FirstBlockResidualCacheConfig) {
        self.transformer.set_first_block_cache_config(config);
    }

    #[must_use]
    pub fn first_block_cache_telemetry_handle(
        &self,
    ) -> Arc<std::sync::Mutex<crate::FirstBlockCacheTelemetry>> {
        self.transformer.first_block_cache_telemetry_handle()
    }

    /// Renders one image; `step_observer` receives `(step_index, total_steps)` once per
    /// denoising step so callers can report live progress.
    pub fn render(
        self,
        runtime: &MlxRuntime,
        request: &QwenImage21RenderRequest,
        step_observer: &mut dyn FnMut(usize, usize),
    ) -> Result<QwenImage21Rendered, QwenImage21EngineError> {
        let mut session = self.into_render_session(request)?;
        loop {
            match session.advance(runtime)? {
                QwenImage21RenderAdvance::Rendered(rendered) => return Ok(rendered),
                QwenImage21RenderAdvance::DenoisingStep {
                    completed_steps,
                    total_steps,
                } => step_observer(completed_steps - 1, total_steps),
                _ => {}
            }
        }
    }
}
