//! One pack's chat format: its template, its tokenizer and the control
//! tokens a reply is read by.

use std::collections::HashSet;
use std::path::Path;

use chat_template::ChatTemplate;
use serde_json::Value;
use tokenizers::Tokenizer;

/// The control tokens a reply is read by, as the family's tokenizers name
/// them. A prompt's control tokens are the template's business.
const MODEL_MESSAGE: &str = "<|message_model|>";
const TEXT_CONTENT: &str = "<|content_text|>";
const THINKING_CONTENT: &str = "<|content_thinking|>";
/// Opens a tool call's JSON document, after the function's name.
const INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const END_OF_MESSAGE: &str = "<|end_message|>";
/// Ends a reply.
const END_OF_SAMPLING: &str = "<|content_model_end_sampling|>";
/// The tokenizer's padding token. A reply never contains it; if the model
/// samples it, the reply is over.
const END_OF_TEXT: &str = "<|endoftext|>";
/// What the published template writes for every picture part of a
/// message, which the processor then repeats once per region of the
/// picture. The pack's config does not name it; the reference names it by
/// this text, and the tokenizer gives its id.
pub(crate) const IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";

#[derive(Debug, thiserror::Error)]
pub enum Inkling2ChatFormatError {
    #[error("the pack's tokenizer could not be read: {0}")]
    UnreadableTokenizer(String),
    #[error("the pack has no chat template that parses")]
    MissingTemplate,
    #[error("the pack's tokenizer has no {0} token")]
    MissingControlToken(&'static str),
    #[error("the pack has a vision tower but its tokenizer has no {IMAGE_PLACEHOLDER} token")]
    MissingImageToken,
    #[error(
        "the pack names image token {stated} but its tokenizer has {IMAGE_PLACEHOLDER} at {found}"
    )]
    ImageTokenMismatch { stated: u32, found: u32 },
    #[error("the pack's chat template refused the conversation: {0}")]
    TemplateRefusal(String),
    #[error("the prompt could not be tokenized: {0}")]
    Encoding(String),
    #[error("generated tokens could not be decoded: {0}")]
    Decoding(String),
}

/// The ids a reply's structure is read by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ControlTokenIds {
    pub(crate) model_message: u32,
    pub(crate) text_content: u32,
    pub(crate) thinking_content: u32,
    pub(crate) invoke_tool_json: u32,
    pub(crate) end_of_message: u32,
    pub(crate) end_of_sampling: u32,
    pub(crate) end_of_text: u32,
}

pub(crate) struct Inkling2ChatFormat {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    control_token_ids: ControlTokenIds,
    /// Every token the tokenizer marks special. None of them is reply text.
    special_token_ids: HashSet<u32>,
    /// The image placeholder's id, when the tokenizer has it.
    image_placeholder_token_id: Option<u32>,
}

impl Inkling2ChatFormat {
    /// Reads the tokenizer and the chat template from a pack's folder.
    pub(crate) fn read(model_directory: &Path) -> Result<Self, Inkling2ChatFormatError> {
        let tokenizer_json = std::fs::read(model_directory.join("tokenizer.json"))
            .map_err(|failure| Inkling2ChatFormatError::UnreadableTokenizer(failure.to_string()))?;
        let template = ChatTemplate::from_model_directory(model_directory)
            .ok_or(Inkling2ChatFormatError::MissingTemplate)?;
        Self::from_parts(&tokenizer_json, template)
    }

    pub(crate) fn from_parts(
        tokenizer_json: &[u8],
        template: ChatTemplate,
    ) -> Result<Self, Inkling2ChatFormatError> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_json)
            .map_err(|failure| Inkling2ChatFormatError::UnreadableTokenizer(failure.to_string()))?;
        let control_token_ids = ControlTokenIds::read(&tokenizer)?;
        let mut special_token_ids = HashSet::new();
        for (token_id, added_token) in tokenizer.get_added_tokens_decoder() {
            if added_token.special {
                special_token_ids.insert(token_id);
            }
        }
        Ok(Self {
            image_placeholder_token_id: tokenizer.token_to_id(IMAGE_PLACEHOLDER),
            tokenizer,
            template,
            control_token_ids,
            special_token_ids,
        })
    }

    pub(crate) fn control_token_ids(&self) -> ControlTokenIds {
        self.control_token_ids
    }

    /// The id image tokens have in a prompt. A pack that states one must
    /// agree with its tokenizer, which is what the template's text becomes.
    pub(crate) fn image_token_id(
        &self,
        stated_image_token_id: Option<u32>,
    ) -> Result<u32, Inkling2ChatFormatError> {
        let found = self
            .image_placeholder_token_id
            .ok_or(Inkling2ChatFormatError::MissingImageToken)?;
        match stated_image_token_id {
            Some(stated) if stated != found => {
                Err(Inkling2ChatFormatError::ImageTokenMismatch { stated, found })
            }
            _ => Ok(found),
        }
    }

    pub(crate) fn is_special_token(&self, token_id: u32) -> bool {
        self.special_token_ids.contains(&token_id)
    }

    /// Renders the conversation through the pack's template.
    pub(crate) fn rendered_prompt(
        &self,
        template_messages: &[Value],
        template_variables: Vec<(String, minijinja::Value)>,
    ) -> Result<String, Inkling2ChatFormatError> {
        self.template
            .render_with_variables(template_messages, template_variables)
            .map_err(Inkling2ChatFormatError::TemplateRefusal)
    }

    /// Tokenizes a rendered prompt. Control tokens in it become their ids;
    /// the tokenizer adds nothing of its own.
    pub(crate) fn prompt_token_ids(
        &self,
        rendered_prompt: &str,
    ) -> Result<Vec<u32>, Inkling2ChatFormatError> {
        let encoding = self
            .tokenizer
            .encode(rendered_prompt, false)
            .map_err(|failure| Inkling2ChatFormatError::Encoding(failure.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub(crate) fn decode(&self, token_ids: &[u32]) -> Result<String, Inkling2ChatFormatError> {
        self.tokenizer
            .decode(token_ids, false)
            .map_err(|failure| Inkling2ChatFormatError::Decoding(failure.to_string()))
    }
}

impl ControlTokenIds {
    /// Finds every control token the reply reader and the processor need,
    /// by name, in the pack's own tokenizer.
    fn read(tokenizer: &Tokenizer) -> Result<Self, Inkling2ChatFormatError> {
        Ok(Self {
            model_message: control_token_id(tokenizer, MODEL_MESSAGE)?,
            text_content: control_token_id(tokenizer, TEXT_CONTENT)?,
            thinking_content: control_token_id(tokenizer, THINKING_CONTENT)?,
            invoke_tool_json: control_token_id(tokenizer, INVOKE_TOOL_JSON)?,
            end_of_message: control_token_id(tokenizer, END_OF_MESSAGE)?,
            end_of_sampling: control_token_id(tokenizer, END_OF_SAMPLING)?,
            end_of_text: control_token_id(tokenizer, END_OF_TEXT)?,
        })
    }
}

fn control_token_id(
    tokenizer: &Tokenizer,
    control_token: &'static str,
) -> Result<u32, Inkling2ChatFormatError> {
    tokenizer
        .token_to_id(control_token)
        .ok_or(Inkling2ChatFormatError::MissingControlToken(control_token))
}
