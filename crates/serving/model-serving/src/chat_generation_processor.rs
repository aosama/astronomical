//! The processor of whichever chat family the worker loaded.
//!
//! Each chat family prepares requests and reads replies in its own format.
//! The worker holds one processor type, so the families' processors and
//! the reply state each keeps sit behind one enum apiece.

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput, WorkerEvent,
};

#[cfg(feature = "family-qwen4-hybrid")]
use crate::Qwen3_5GenerationProcessor;
use crate::TextInferenceRequest;
use crate::model_generation_processor::{
    ModelGeneratedTokenTranslation, ModelGenerationOutputError, ModelGenerationProcessor,
    PreparedModelGeneration,
};

#[cfg(feature = "family-qwen4-hybrid")]
type Qwen4HybridRequestOutput =
    <Qwen3_5GenerationProcessor as ModelGenerationProcessor>::RequestOutput;
#[cfg(feature = "family-inkling2")]
type Inkling2RequestOutput =
    <::inkling2::Inkling2GenerationProcessor as ModelGenerationProcessor>::RequestOutput;
#[cfg(feature = "family-bonsai-ane")]
type BonsaiAneRequestOutput =
    <::bonsai_ane::BonsaiAneGenerationProcessor as ModelGenerationProcessor>::RequestOutput;
#[cfg(feature = "family-qwen35-dense")]
type Qwen35DenseRequestOutput =
    <::qwen35_dense::Qwen3_5GenerationProcessor as ModelGenerationProcessor>::RequestOutput;
#[cfg(feature = "family-qwen35-moe")]
type Qwen35MoeRequestOutput =
    <::qwen35_moe::Qwen3_5GenerationProcessor as ModelGenerationProcessor>::RequestOutput;
#[cfg(feature = "family-prism-ternary")]
type PrismTernaryRequestOutput =
    <::prism_ternary::Qwen3_5GenerationProcessor as ModelGenerationProcessor>::RequestOutput;

/// A request ready for the engine, or why it was refused.
type PreparedChatGeneration = Result<
    PreparedModelGeneration<TextInferenceRequest, ChatRequestOutput>,
    ChatGenerationFailureReason,
>;

/// What one reply token adds to the reply, or why the reply cannot go on.
type TranslatedChatToken = Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError>;

pub enum ChatGenerationProcessor {
    #[cfg(feature = "family-qwen4-hybrid")]
    Qwen4Hybrid(Box<Qwen3_5GenerationProcessor>),
    #[cfg(feature = "family-qwen35-dense")]
    Qwen35Dense(Box<::qwen35_dense::Qwen3_5GenerationProcessor>),
    #[cfg(feature = "family-qwen35-moe")]
    Qwen35Moe(Box<::qwen35_moe::Qwen3_5GenerationProcessor>),
    #[cfg(feature = "family-prism-ternary")]
    PrismTernary(Box<::prism_ternary::Qwen3_5GenerationProcessor>),
    #[cfg(feature = "family-inkling2")]
    Inkling2(Box<::inkling2::Inkling2GenerationProcessor>),
    #[cfg(feature = "family-bonsai-ane")]
    BonsaiAne(Box<::bonsai_ane::BonsaiAneGenerationProcessor>),
}

/// One request's reply state, in the format of the family that prepared it.
pub enum ChatRequestOutput {
    /// Boxed: far larger than the other family's state.
    #[cfg(feature = "family-qwen4-hybrid")]
    Qwen4Hybrid(Box<Qwen4HybridRequestOutput>),
    #[cfg(feature = "family-qwen35-dense")]
    Qwen35Dense(Box<Qwen35DenseRequestOutput>),
    #[cfg(feature = "family-qwen35-moe")]
    Qwen35Moe(Box<Qwen35MoeRequestOutput>),
    #[cfg(feature = "family-prism-ternary")]
    PrismTernary(Box<PrismTernaryRequestOutput>),
    #[cfg(feature = "family-inkling2")]
    Inkling2(Inkling2RequestOutput),
    #[cfg(feature = "family-bonsai-ane")]
    BonsaiAne(BonsaiAneRequestOutput),
}

impl ModelGenerationProcessor for ChatGenerationProcessor {
    type InferenceRequest = TextInferenceRequest;
    type RequestOutput = ChatRequestOutput;

    fn ready_event(&self) -> WorkerEvent {
        match self {
            #[cfg(feature = "family-qwen4-hybrid")]
            Self::Qwen4Hybrid(processor) => processor.ready_event(),
            #[cfg(feature = "family-qwen35-dense")]
            Self::Qwen35Dense(processor) => processor.ready_event(),
            #[cfg(feature = "family-qwen35-moe")]
            Self::Qwen35Moe(processor) => processor.ready_event(),
            #[cfg(feature = "family-prism-ternary")]
            Self::PrismTernary(processor) => processor.ready_event(),
            #[cfg(feature = "family-inkling2")]
            Self::Inkling2(processor) => processor.ready_event(),
            #[cfg(feature = "family-bonsai-ane")]
            Self::BonsaiAne(processor) => processor.ready_event(),
        }
    }

    fn prepare_chat_generation(&self, command: &ChatGenerationCommand) -> PreparedChatGeneration {
        match self {
            #[cfg(feature = "family-qwen4-hybrid")]
            Self::Qwen4Hybrid(processor) => {
                wrap_prepared_generation(processor.prepare_chat_generation(command), |output| {
                    ChatRequestOutput::Qwen4Hybrid(Box::new(output))
                })
            }
            #[cfg(feature = "family-qwen35-dense")]
            Self::Qwen35Dense(processor) => {
                wrap_prepared_generation(processor.prepare_chat_generation(command), |output| {
                    ChatRequestOutput::Qwen35Dense(Box::new(output))
                })
            }
            #[cfg(feature = "family-qwen35-moe")]
            Self::Qwen35Moe(processor) => {
                wrap_prepared_generation(processor.prepare_chat_generation(command), |output| {
                    ChatRequestOutput::Qwen35Moe(Box::new(output))
                })
            }
            #[cfg(feature = "family-prism-ternary")]
            Self::PrismTernary(processor) => {
                wrap_prepared_generation(processor.prepare_chat_generation(command), |output| {
                    ChatRequestOutput::PrismTernary(Box::new(output))
                })
            }
            #[cfg(feature = "family-inkling2")]
            Self::Inkling2(processor) => wrap_prepared_generation(
                processor.prepare_chat_generation(command),
                ChatRequestOutput::Inkling2,
            ),
            #[cfg(feature = "family-bonsai-ane")]
            Self::BonsaiAne(processor) => wrap_prepared_generation(
                processor.prepare_chat_generation(command),
                ChatRequestOutput::BonsaiAne,
            ),
        }
    }

    fn is_end_of_sequence_token(&self, generated_token_id: u32) -> bool {
        match self {
            #[cfg(feature = "family-qwen4-hybrid")]
            Self::Qwen4Hybrid(processor) => processor.is_end_of_sequence_token(generated_token_id),
            #[cfg(feature = "family-qwen35-dense")]
            Self::Qwen35Dense(processor) => processor.is_end_of_sequence_token(generated_token_id),
            #[cfg(feature = "family-qwen35-moe")]
            Self::Qwen35Moe(processor) => processor.is_end_of_sequence_token(generated_token_id),
            #[cfg(feature = "family-prism-ternary")]
            Self::PrismTernary(processor) => processor.is_end_of_sequence_token(generated_token_id),
            #[cfg(feature = "family-inkling2")]
            Self::Inkling2(processor) => processor.is_end_of_sequence_token(generated_token_id),
            #[cfg(feature = "family-bonsai-ane")]
            Self::BonsaiAne(processor) => processor.is_end_of_sequence_token(generated_token_id),
        }
    }

    fn translate_generated_token(
        &self,
        request_output: &mut ChatRequestOutput,
        generated_token_id: u32,
    ) -> TranslatedChatToken {
        // When built with a single `family-*` feature via `--no-default-features`,
        // only one enum variant exists and the cross-family guard is unreachable.
        #[allow(unreachable_patterns)]
        match (self, request_output) {
            #[cfg(feature = "family-qwen4-hybrid")]
            (Self::Qwen4Hybrid(processor), ChatRequestOutput::Qwen4Hybrid(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            #[cfg(feature = "family-qwen35-dense")]
            (Self::Qwen35Dense(processor), ChatRequestOutput::Qwen35Dense(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            #[cfg(feature = "family-qwen35-moe")]
            (Self::Qwen35Moe(processor), ChatRequestOutput::Qwen35Moe(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            #[cfg(feature = "family-prism-ternary")]
            (Self::PrismTernary(processor), ChatRequestOutput::PrismTernary(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            #[cfg(feature = "family-inkling2")]
            (Self::Inkling2(processor), ChatRequestOutput::Inkling2(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            #[cfg(feature = "family-bonsai-ane")]
            (Self::BonsaiAne(processor), ChatRequestOutput::BonsaiAne(request_output)) => {
                processor.translate_generated_token(request_output, generated_token_id)
            }
            _ => Err(reply_state_of_another_family()),
        }
    }

    fn finish_request_output(
        &self,
        request_output: &mut ChatRequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        #[allow(unreachable_patterns)]
        match (self, request_output) {
            #[cfg(feature = "family-qwen4-hybrid")]
            (Self::Qwen4Hybrid(processor), ChatRequestOutput::Qwen4Hybrid(request_output)) => {
                processor.finish_request_output(request_output)
            }
            #[cfg(feature = "family-qwen35-dense")]
            (Self::Qwen35Dense(processor), ChatRequestOutput::Qwen35Dense(request_output)) => {
                processor.finish_request_output(request_output)
            }
            #[cfg(feature = "family-qwen35-moe")]
            (Self::Qwen35Moe(processor), ChatRequestOutput::Qwen35Moe(request_output)) => {
                processor.finish_request_output(request_output)
            }
            #[cfg(feature = "family-prism-ternary")]
            (Self::PrismTernary(processor), ChatRequestOutput::PrismTernary(request_output)) => {
                processor.finish_request_output(request_output)
            }
            #[cfg(feature = "family-inkling2")]
            (Self::Inkling2(processor), ChatRequestOutput::Inkling2(request_output)) => {
                processor.finish_request_output(request_output)
            }
            #[cfg(feature = "family-bonsai-ane")]
            (Self::BonsaiAne(processor), ChatRequestOutput::BonsaiAne(request_output)) => {
                processor.finish_request_output(request_output)
            }
            _ => Err(reply_state_of_another_family()),
        }
    }
}

fn wrap_prepared_generation<R>(
    generation: Result<
        PreparedModelGeneration<TextInferenceRequest, R>,
        ChatGenerationFailureReason,
    >,
    wrap_output: impl FnOnce(R) -> ChatRequestOutput,
) -> PreparedChatGeneration {
    generation.map(|prepared| {
        PreparedModelGeneration::new(
            prepared.inference_request,
            wrap_output(prepared.request_output),
        )
    })
}

/// A worker serves one family at a time, so a reply state never meets
/// another family's processor unless the worker itself is broken.
#[allow(dead_code)]
fn reply_state_of_another_family() -> ModelGenerationOutputError {
    ModelGenerationOutputError::Fatal {
        reason: "a reply was read by another model family's processor".to_owned(),
    }
}
