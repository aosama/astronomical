#[cfg(test)]
pub mod tests;

use ipc_protocol::ChatGenerationCommand;
use sha2::{Digest, Sha256};

use crate::{PerformanceAttribution, PerformanceOperation, TextInferenceRequest};

use super::{Qwen3_5ImageProcessor, Qwen3_5PromptRenderer, ValidatedQwen3_5Artifact};

use super::context_token_validation;
use super::qwen4_prompt::{Qwen4PromptEncoder, Qwen4PromptSegment};
use super::sampler_config;
use super::sampler_config::Qwen3_5SamplerConfig;
use super::token_decoder::Qwen3_5TokenDecoder;
use super::token_ids;
use super::token_ids::Qwen3_5TokenIds;
use super::tokenizer_backend::TokenizerBackend;
use super::tokenizer_error::Qwen3_5TokenizerError;

const THINKING_BUDGET_TRANSITION_TEXT: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

/// Chat prompt dialect selected for a loaded Qwen checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PromptDialect {
    Qwen3_5,
    Qwen4,
}

/// The validated pinned tokenizer used by Qwen3.5 and Qwen4 prompt and output processing.
#[derive(Clone, Debug)]
pub struct Qwen3_5Tokenizer {
    tokenizer: TokenizerBackend,
    prompt_dialect: PromptDialect,
    tokenizer_vocabulary_size: u32,
    model_vocabulary_size: u32,
    maximum_position_count: u32,
    advertised_context_window: u32,
    model_sampler_config: Qwen3_5SamplerConfig,
    token_ids: Qwen3_5TokenIds,
    model_id: String,
    image_processor: Option<Qwen3_5ImageProcessor>,
    forced_thinking_transition_token_ids: Vec<u32>,
    natural_reasoning_end_token_ids: Vec<u32>,
}

impl Qwen3_5Tokenizer {
    /// Digests the canonical token-to-identifier mapping while ignoring JSON
    /// formatting and tokenizer metadata unused by draft-model execution.
    pub fn token_identifier_mapping_digest(
        tokenizer_bytes: &[u8],
    ) -> Result<[u8; 32], Qwen3_5TokenizerError> {
        let tokenizer = TokenizerBackend::from_huggingface_bytes(tokenizer_bytes)
            .map_err(|source| Qwen3_5TokenizerError::LoadTokenizer { source })?;
        let mut token_identifier_entries =
            tokenizer.vocabulary_map().into_iter().collect::<Vec<_>>();
        token_identifier_entries.sort_unstable_by(
            |(left_token_content, left_token_identifier),
             (right_token_content, right_token_identifier)| {
                left_token_content
                    .cmp(right_token_content)
                    .then_with(|| left_token_identifier.cmp(right_token_identifier))
            },
        );
        let mut token_identifier_mapping_hasher = Sha256::new();
        for (token_content, token_identifier) in token_identifier_entries {
            token_identifier_mapping_hasher.update((token_content.len() as u128).to_le_bytes());
            token_identifier_mapping_hasher.update(token_content.as_bytes());
            token_identifier_mapping_hasher.update(token_identifier.to_le_bytes());
        }
        Ok(token_identifier_mapping_hasher.finalize().into())
    }

    /// Loads tokenizer JSON bytes retained by artifact validation.
    pub fn from_json_bytes(
        tokenizer_bytes: &[u8],
        model_id: &str,
        model_vocabulary_size: u32,
        maximum_position_count: u32,
        image_processor: Qwen3_5ImageProcessor,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        Self::from_json_bytes_with_optional_image_processor(
            tokenizer_bytes,
            model_id,
            model_vocabulary_size,
            maximum_position_count,
            maximum_position_count,
            Some(image_processor),
        )
    }

    pub fn from_json_bytes_with_optional_image_processor(
        tokenizer_bytes: &[u8],
        model_id: &str,
        model_vocabulary_size: u32,
        maximum_position_count: u32,
        advertised_context_window: u32,
        image_processor: Option<Qwen3_5ImageProcessor>,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        let tokenizer_backend = TokenizerBackend::from_huggingface_bytes(tokenizer_bytes)
            .map_err(|source| Qwen3_5TokenizerError::LoadTokenizer { source })?;
        Self::from_backend_with_optional_image_processor(
            tokenizer_backend,
            model_id,
            model_vocabulary_size,
            maximum_position_count,
            advertised_context_window,
            image_processor,
        )
    }

    /// Loads Qwen4's native `tiktoken.model` + `tokenizer_config.json` bytes
    /// retained by artifact validation.
    pub fn from_tiktoken_bytes_with_optional_image_processor(
        tiktoken_model_bytes: &[u8],
        tokenizer_config_bytes: &[u8],
        model_id: &str,
        model_vocabulary_size: u32,
        maximum_position_count: u32,
        advertised_context_window: u32,
        image_processor: Option<Qwen3_5ImageProcessor>,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        let tokenizer_backend = TokenizerBackend::from_tiktoken_bytes(
            tiktoken_model_bytes,
            tokenizer_config_bytes,
            model_vocabulary_size,
        )
        .map_err(|source| Qwen3_5TokenizerError::LoadTokenizer { source })?;
        Self::from_backend_with_optional_image_processor(
            tokenizer_backend,
            model_id,
            model_vocabulary_size,
            maximum_position_count,
            advertised_context_window,
            image_processor,
        )
    }

    fn from_backend_with_optional_image_processor(
        tokenizer: TokenizerBackend,
        model_id: &str,
        model_vocabulary_size: u32,
        maximum_position_count: u32,
        advertised_context_window: u32,
        image_processor: Option<Qwen3_5ImageProcessor>,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        let token_ids = token_ids::discover_token_ids_from_backend(&tokenizer)
            .map_err(|source| Qwen3_5TokenizerError::DiscoverTokenIds { source })?;
        let tokenizer_vocabulary_size = u32::try_from(tokenizer.vocab_size()).map_err(|_| {
            Qwen3_5TokenizerError::TokenizerVocabularyTooLarge {
                actual_vocabulary_size: tokenizer.vocab_size(),
            }
        })?;
        for (token_content, expected_token_id) in token_ids.validation_pairs() {
            super::token_ids::validate_token_identity(
                &tokenizer,
                token_content,
                expected_token_id,
            )?;
        }
        let mut forced_thinking_transition_token_ids = tokenizer
            .encode(THINKING_BUDGET_TRANSITION_TEXT, false)
            .map_err(|source| Qwen3_5TokenizerError::EncodeThinkingBudgetTransition { source })?;
        forced_thinking_transition_token_ids.push(token_ids.think_end_token_id);
        let natural_reasoning_end_token_ids = vec![
            token_ids.think_end_token_id,
            token_ids.tool_call_start_token_id,
        ];
        Ok(Self {
            tokenizer,
            prompt_dialect: PromptDialect::Qwen3_5,
            tokenizer_vocabulary_size,
            model_vocabulary_size,
            maximum_position_count,
            advertised_context_window,
            model_sampler_config: sampler_config::discover_sampler_config(None),
            token_ids,
            model_id: model_id.to_owned(),
            image_processor,
            forced_thinking_transition_token_ids,
            natural_reasoning_end_token_ids,
        })
    }

    /// Loads only tokenizer bytes retained by the complete validated artifact.
    pub fn from_validated_artifact(
        validated_artifact: &ValidatedQwen3_5Artifact,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        Self::from_validated_artifact_with_maximum_context_tokens(
            validated_artifact,
            validated_artifact.config().maximum_position_count(),
        )
    }

    /// `maximum_context_tokens` is the operator-configured, advertised context
    /// window; the hard rejection boundary always stays at the artifact's
    /// native maximum position count so configured softness never exceeds the
    /// model's real capability.
    pub fn from_validated_artifact_with_maximum_context_tokens(
        validated_artifact: &ValidatedQwen3_5Artifact,
        maximum_context_tokens: u32,
    ) -> Result<Self, Qwen3_5TokenizerError> {
        let image_processor = validated_artifact
            .vision_config()
            .map(Qwen3_5ImageProcessor::from_vision_config);
        let mut tokenizer = if let Some(tokenizer_bytes) = validated_artifact.tokenizer_bytes() {
            Self::from_json_bytes_with_optional_image_processor(
                tokenizer_bytes,
                validated_artifact.model_id(),
                validated_artifact.config().vocabulary_size(),
                validated_artifact.config().maximum_position_count(),
                maximum_context_tokens,
                image_processor,
            )?
        } else if let Some((tiktoken_model_bytes, tokenizer_config_bytes)) =
            validated_artifact.tiktoken_tokenizer_bytes()
        {
            Self::from_tiktoken_bytes_with_optional_image_processor(
                tiktoken_model_bytes,
                tokenizer_config_bytes,
                validated_artifact.model_id(),
                validated_artifact.config().vocabulary_size(),
                validated_artifact.config().maximum_position_count(),
                maximum_context_tokens,
                image_processor,
            )?
        } else {
            return Err(Qwen3_5TokenizerError::MissingValidatedTokenizer);
        };
        let is_qwen4_moe = validated_artifact
            .config()
            .qwen4_exp_architecture()
            .is_some_and(|architecture| {
                architecture.variant == crate::configuration::Qwen4ArchitectureVariant::Qwen4Moe
            });
        tokenizer.model_sampler_config =
            sampler_config::discover_sampler_config(validated_artifact.generation_config_bytes());
        if is_qwen4_moe {
            tokenizer.prompt_dialect = PromptDialect::Qwen4;
        }
        Ok(tokenizer)
    }

    /// Whether the loaded checkpoint uses Qwen4's native prompt protocol with
    /// trained formal reasoning-effort levels (`off`, `low`, `high`, `xhigh`).
    #[must_use]
    pub const fn supports_native_reasoning_efforts(&self) -> bool {
        matches!(self.prompt_dialect, PromptDialect::Qwen4)
    }

    #[must_use]
    pub const fn model_sampler_config(&self) -> &Qwen3_5SamplerConfig {
        &self.model_sampler_config
    }

    #[must_use]
    pub const fn tokenizer_vocabulary_size(&self) -> u32 {
        self.tokenizer_vocabulary_size
    }

    #[must_use]
    pub const fn model_vocabulary_size(&self) -> u32 {
        self.model_vocabulary_size
    }

    #[must_use]
    pub const fn end_of_text_token_id(&self) -> u32 {
        self.token_ids.end_of_text_token_id
    }

    #[must_use]
    pub const fn im_start_token_id(&self) -> u32 {
        self.token_ids.im_start_token_id
    }

    #[must_use]
    pub const fn im_end_token_id(&self) -> u32 {
        self.token_ids.im_end_token_id
    }

    pub fn vocabulary_pieces(&self) -> Vec<String> {
        let mut vocabulary_pieces = vec![String::new(); self.model_vocabulary_size as usize];
        for (token_content, token_id) in self.tokenizer.vocabulary_map() {
            if let Some(vocabulary_piece) = vocabulary_pieces.get_mut(token_id as usize) {
                *vocabulary_piece = token_content;
            }
        }
        vocabulary_pieces
    }

    fn encoded_choice_token_sequences(
        &self,
        structured_generation: &ipc_protocol::StructuredGenerationConstraint,
    ) -> Vec<Vec<u32>> {
        let ipc_protocol::StructuredGenerationConstraint::Choice { choices } =
            structured_generation
        else {
            return Vec::new();
        };
        let mut encoded_choice_sequences = Vec::new();
        for choice in choices {
            for choice_text in [choice.clone(), format!(" {choice}")] {
                let Ok(token_ids) = self.tokenizer.encode(&choice_text, false) else {
                    continue;
                };
                if token_ids.is_empty() {
                    continue;
                }
                if !encoded_choice_sequences
                    .iter()
                    .any(|existing_token_ids| existing_token_ids == &token_ids)
                {
                    encoded_choice_sequences.push(token_ids);
                }
            }
        }
        encoded_choice_sequences
    }

    #[must_use]
    pub const fn think_start_token_id(&self) -> u32 {
        self.token_ids.think_start_token_id
    }

    #[must_use]
    pub const fn think_end_token_id(&self) -> u32 {
        self.token_ids.think_end_token_id
    }

    /// Returns the complete model-owned sequence used to leave bounded reasoning.
    #[must_use]
    pub fn forced_thinking_transition_token_ids(&self) -> &[u32] {
        &self.forced_thinking_transition_token_ids
    }

    /// Returns explicit and implicit token boundaries that end reasoning.
    #[must_use]
    pub fn natural_reasoning_end_token_ids(&self) -> &[u32] {
        &self.natural_reasoning_end_token_ids
    }

    #[must_use]
    pub const fn image_pad_token_id(&self) -> u32 {
        self.token_ids.image_pad_token_id
    }

    #[must_use]
    pub const fn tool_call_start_token_id(&self) -> u32 {
        self.token_ids.tool_call_start_token_id
    }

    #[must_use]
    pub const fn tool_call_end_token_id(&self) -> u32 {
        self.token_ids.tool_call_end_token_id
    }

    #[must_use]
    pub const fn tool_response_start_token_id(&self) -> u32 {
        self.token_ids.tool_response_start_token_id
    }

    #[must_use]
    pub const fn tool_response_end_token_id(&self) -> u32 {
        self.token_ids.tool_response_end_token_id
    }

    /// Encodes one fixed-template prompt under the initial coding-context bounds.
    pub fn encode_prompt(&self, rendered_prompt: &str) -> Result<Vec<u32>, Qwen3_5TokenizerError> {
        self.tokenizer
            .encode(rendered_prompt, true)
            .map_err(|source| Qwen3_5TokenizerError::EncodePrompt { source })
    }

    /// Encodes one prompt segment with explicit special-token gating.
    pub fn encode_segment(
        &self,
        segment_text: &str,
        allow_special: bool,
    ) -> Result<Vec<u32>, Qwen3_5TokenizerError> {
        self.tokenizer
            .encode(segment_text, allow_special)
            .map_err(|source| Qwen3_5TokenizerError::EncodePrompt { source })
    }

    /// Encodes server-generated feedback that is injected into the active model context.
    pub fn encode_model_visible_correction(
        &self,
        correction_text: &str,
        enable_thinking: bool,
    ) -> Result<Vec<u32>, Qwen3_5TokenizerError> {
        match self.prompt_dialect {
            PromptDialect::Qwen3_5 => {
                let rendered_correction = Qwen3_5PromptRenderer::render_model_visible_correction(
                    correction_text,
                    enable_thinking,
                );
                self.encode_prompt(&rendered_correction)
            }
            PromptDialect::Qwen4 => {
                let correction_segments =
                    Qwen4PromptEncoder::encode_model_visible_correction_segments(
                        correction_text,
                        enable_thinking,
                    );
                self.encode_qwen4_segments(&correction_segments)
            }
        }
    }

    fn encode_qwen4_segments(
        &self,
        segments: &[Qwen4PromptSegment],
    ) -> Result<Vec<u32>, Qwen3_5TokenizerError> {
        self.encode_qwen4_segments_with_breakpoints(segments, &[])
            .map(|(token_ids, _offsets)| token_ids)
    }

    fn encode_qwen4_segments_with_breakpoints(
        &self,
        segments: &[Qwen4PromptSegment],
        segment_end_breakpoints: &[usize],
    ) -> Result<(Vec<u32>, Vec<usize>), Qwen3_5TokenizerError> {
        let mut token_ids = Vec::new();
        let mut pinned_token_offsets = Vec::new();
        for (segment_index, segment) in segments.iter().enumerate() {
            let segment_token_ids = self.encode_segment(&segment.text, segment.allow_special)?;
            token_ids.extend(segment_token_ids);
            if segment_end_breakpoints.contains(&(segment_index + 1)) {
                pinned_token_offsets.push(token_ids.len());
            }
        }
        Ok((token_ids, pinned_token_offsets))
    }

    /// Creates one bounded request-local monotonic UTF-8 decoder.
    #[must_use]
    pub fn incremental_decoder(&self) -> Qwen3_5TokenDecoder {
        Qwen3_5TokenDecoder::new(
            self.tokenizer.clone(),
            self.model_vocabulary_size,
            self.token_ids,
        )
    }

    /// Validates, renders, and tokenizes one structured chat request for native prefill.
    ///
    /// User messages carrying decoded images are preprocessed through the Qwen3VL image
    /// processor so that the correct number of `<|video_pad|>` tokens appear in the
    /// rendered prompt.
    pub fn prepare_chat(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        enable_thinking: bool,
    ) -> Result<TextInferenceRequest, Qwen3_5TokenizerError> {
        let mut disabled_performance_attribution = PerformanceAttribution::disabled();
        self.prepare_chat_with_performance_attribution(
            chat_generation_command,
            enable_thinking,
            &mut disabled_performance_attribution,
        )
    }

    pub fn prepare_chat_with_performance_attribution(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        enable_thinking: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<TextInferenceRequest, Qwen3_5TokenizerError> {
        performance_attribution
            .measure_operation(
                PerformanceOperation::ChatCommandValidation,
                |_performance_attribution| chat_generation_command.validate(),
            )
            .map_err(Qwen3_5TokenizerError::InvalidChatCommand)?;
        reject_mismatched_model_id(&chat_generation_command.model, &self.model_id)?;
        let effective_thinking_allowance = validate_thinking_budget_against_output_reservation(
            chat_generation_command,
            enable_thinking,
            self.supports_native_reasoning_efforts(),
            self.forced_thinking_transition_token_ids.len(),
        )?;
        let tokenized_chat_prompt = self.tokenize_chat_prompt(
            chat_generation_command,
            enable_thinking,
            performance_attribution,
        )?;
        let mut inference_request = self.build_inference_request(
            chat_generation_command,
            enable_thinking,
            effective_thinking_allowance,
            tokenized_chat_prompt.input_token_ids,
            tokenized_chat_prompt.pinned_prefix_token_offsets,
        );
        if let Some(structured_generation) = &chat_generation_command.structured_generation {
            inference_request = self.attach_structured_generation_constraint(
                inference_request,
                structured_generation,
            )?;
        }
        if !tokenized_chat_prompt
            .prepared_chat_images
            .processed_visual_images
            .is_empty()
        {
            inference_request = inference_request.with_processed_visual_images(
                tokenized_chat_prompt
                    .prepared_chat_images
                    .processed_visual_images,
            );
        }
        Ok(inference_request)
    }

    /// Preprocesses chat images, renders the prompt, tokenizes it, and
    /// validates the rendered context against the model's position and
    /// context-window bounds.
    fn tokenize_chat_prompt(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        enable_thinking: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<TokenizedChatPrompt, Qwen3_5TokenizerError> {
        let prepared_chat_images = performance_attribution.measure_operation(
            PerformanceOperation::ImagePreprocessing,
            |_performance_attribution| match self.prompt_dialect {
                PromptDialect::Qwen3_5 => super::chat_images::prepare_chat_images(
                    &chat_generation_command.messages,
                    self.image_processor.as_ref(),
                ),
                PromptDialect::Qwen4 => {
                    // Prepare images in Qwen4's reordered tool-result order so
                    // vision-tower inputs stay aligned with `<|image_pad|>` spans.
                    let ordered_messages =
                        super::qwen4_prompt::reorder_tool_results_with_source_indices(
                            &chat_generation_command.messages,
                        );
                    super::chat_images::prepare_chat_images(
                        ordered_messages.into_iter().map(|(_, message)| message),
                        self.image_processor.as_ref(),
                    )
                }
            },
        )?;
        let (input_token_ids, pinned_prefix_token_offsets) = self.render_and_tokenize_chat_prompt(
            chat_generation_command,
            enable_thinking,
            &prepared_chat_images.image_token_counts_per_message,
            performance_attribution,
        )?;
        context_token_validation::validate_context_token_count(
            input_token_ids.len(),
            usize::from(chat_generation_command.settings.max_output_tokens),
            self.maximum_position_count as usize,
            self.advertised_context_window as usize,
        )?;
        let pinned_prefix_token_offsets = normalize_pinned_prefix_token_offsets(
            pinned_prefix_token_offsets,
            input_token_ids.len(),
        );
        Ok(TokenizedChatPrompt {
            prepared_chat_images,
            input_token_ids,
            pinned_prefix_token_offsets,
        })
    }

    fn render_and_tokenize_chat_prompt(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        enable_thinking: bool,
        image_token_counts_per_message: &[Vec<usize>],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Vec<u32>, Vec<usize>), Qwen3_5TokenizerError> {
        let breakpoints = &chat_generation_command.settings.pinned_prefix_breakpoints;
        match self.prompt_dialect {
            PromptDialect::Qwen3_5 => {
                let (rendered_prompt, byte_breakpoints) = performance_attribution
                    .measure_operation(
                        PerformanceOperation::PromptRendering,
                        |_performance_attribution| {
                            Qwen3_5PromptRenderer::render_with_control_span_and_breakpoints(
                                &chat_generation_command.messages,
                                &chat_generation_command.tools,
                                enable_thinking,
                                image_token_counts_per_message,
                                breakpoints,
                            )
                        },
                    )
                    .map_err(Qwen3_5TokenizerError::RenderPrompt)?;
                performance_attribution.measure_operation(
                    PerformanceOperation::PromptTokenization,
                    |_performance_attribution| {
                        let input_token_ids = self
                            .tokenizer
                            .encode(rendered_prompt.as_str(), true)
                            .map_err(|source| Qwen3_5TokenizerError::EncodePrompt { source })?;
                        let mut pinned_offsets = Vec::with_capacity(byte_breakpoints.len());
                        for byte_offset in byte_breakpoints {
                            let prefix_tokens = self
                                .tokenizer
                                .encode(&rendered_prompt.as_str()[..byte_offset], true)
                                .map_err(|source| Qwen3_5TokenizerError::EncodePrompt { source })?;
                            pinned_offsets.push(prefix_tokens.len());
                        }
                        Ok((input_token_ids, pinned_offsets))
                    },
                )
            }
            PromptDialect::Qwen4 => {
                let encoded_prompt = performance_attribution
                    .measure_operation(
                        PerformanceOperation::PromptRendering,
                        |_performance_attribution| {
                            Qwen4PromptEncoder::encode_segments_with_breakpoints(
                                &chat_generation_command.messages,
                                &chat_generation_command.tools,
                                enable_thinking,
                                chat_generation_command.settings.reasoning_effort,
                                chat_generation_command.settings.preserve_thinking,
                                image_token_counts_per_message,
                                breakpoints,
                            )
                        },
                    )
                    .map_err(Qwen3_5TokenizerError::RenderPrompt)?;
                performance_attribution.measure_operation(
                    PerformanceOperation::PromptTokenization,
                    |_performance_attribution| {
                        self.encode_qwen4_segments_with_breakpoints(
                            &encoded_prompt.segments,
                            &encoded_prompt.segment_end_breakpoints,
                        )
                    },
                )
            }
        }
    }

    /// Assembles the sampling and thinking configuration of one inference
    /// request from the chat command's settings and the model's defaults.
    fn build_inference_request(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        enable_thinking: bool,
        effective_thinking_allowance: Option<u16>,
        input_token_ids: Vec<u32>,
        pinned_prefix_token_offsets: Vec<usize>,
    ) -> TextInferenceRequest {
        build_text_inference_request(
            chat_generation_command,
            &self.model_sampler_config,
            self.image_pad_token_id(),
            enable_thinking,
            effective_thinking_allowance,
            self.forced_thinking_transition_token_ids.clone(),
            self.natural_reasoning_end_token_ids.clone(),
            input_token_ids,
            pinned_prefix_token_offsets,
        )
    }

    /// Compiles and attaches the structured-generation token constraint when
    /// the chat command requests one.
    fn attach_structured_generation_constraint(
        &self,
        inference_request: TextInferenceRequest,
        structured_generation: &ipc_protocol::StructuredGenerationConstraint,
    ) -> Result<TextInferenceRequest, Qwen3_5TokenizerError> {
        let structured_token_constraint =
            crate::structured_generation::StructuredTokenConstraint::compile(
                structured_generation,
                self.vocabulary_pieces(),
                vec![self.end_of_text_token_id(), self.im_end_token_id()],
                self.encoded_choice_token_sequences(structured_generation),
            )
            .map_err(|compile_reason| {
                Qwen3_5TokenizerError::StructuredConstraintCompile {
                    reason: compile_reason,
                }
            })?;
        Ok(inference_request.with_structured_generation(structured_token_constraint))
    }
}

use super::tokenizer_request_validation::{
    build_text_inference_request, normalize_pinned_prefix_token_offsets,
    reject_mismatched_model_id, validate_thinking_budget_against_output_reservation,
};

/// The tokenized form of one rendered chat prompt plus its preprocessed images.
struct TokenizedChatPrompt {
    prepared_chat_images: super::chat_images::PreparedChatImages,
    input_token_ids: Vec<u32>,
    pinned_prefix_token_offsets: Vec<usize>,
}
