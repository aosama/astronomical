//! The tokens that give an Inkling 2 conversation its structure.

pub(crate) const USER_MESSAGE: &str = "<|message_user|>";
pub(crate) const MODEL_MESSAGE: &str = "<|message_model|>";
pub(crate) const SYSTEM_MESSAGE: &str = "<|message_system|>";
pub(crate) const TEXT_CONTENT: &str = "<|content_text|>";
pub(crate) const THINKING_CONTENT: &str = "<|content_thinking|>";
pub(crate) const END_OF_MESSAGE: &str = "<|end_message|>";
/// Closes an assistant turn in the prompt, and ends a reply.
pub(crate) const END_OF_SAMPLING: &str = "<|content_model_end_sampling|>";
/// The tokenizer's padding token. A reply never contains it; if the model
/// samples it, the reply is over.
pub(crate) const END_OF_TEXT: &str = "<|endoftext|>";

/// The ids the reply translator and the engine compare tokens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InklingControlTokenIds {
    pub model_message: u32,
    pub text_content: u32,
    pub thinking_content: u32,
    pub end_of_message: u32,
    pub end_of_sampling: u32,
    pub end_of_text: u32,
}
