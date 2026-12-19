//! What a catalog entry says its model can do: the document form read from
//! the catalog file, the validated form the rest of the daemon uses, and the
//! rule that turns one into the other.

use serde::Deserialize;

use crate::download_catalog::DownloadCatalogError;

/// Human-facing capability badges surfaced from the catalog so users can compare models.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DownloadCatalogCapabilities {
    pub supports_reasoning: bool,
    pub supports_vision: bool,
    pub supports_tool_calls: bool,
    pub context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub supports_image_generation: bool,
    pub supports_embeddings: bool,
    pub supports_decisions: bool,
    pub supports_speech: bool,
    pub supports_transcription: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DownloadCatalogCapabilitiesDocument {
    #[serde(default)]
    pub(crate) supports_reasoning: bool,
    #[serde(default)]
    pub(crate) supports_vision: bool,
    #[serde(default)]
    pub(crate) supports_tool_calls: bool,
    pub(crate) context_window: Option<u32>,
    pub(crate) max_output_tokens: Option<u32>,
    #[serde(default)]
    pub(crate) supports_image_generation: bool,
    #[serde(default)]
    pub(crate) supports_embeddings: bool,
    #[serde(default)]
    pub(crate) supports_decisions: bool,
    #[serde(default)]
    pub(crate) supports_speech: bool,
    #[serde(default)]
    pub(crate) supports_transcription: bool,
}

impl DownloadCatalogCapabilitiesDocument {
    /// Whether the document names at least one thing the model can do.
    fn declares_any_capability(&self) -> bool {
        [
            self.supports_reasoning,
            self.supports_vision,
            self.supports_tool_calls,
            self.context_window.is_some(),
            self.max_output_tokens.is_some(),
            self.supports_image_generation,
            self.supports_embeddings,
            self.supports_decisions,
            self.supports_speech,
            self.supports_transcription,
        ]
        .into_iter()
        .any(|is_declared| is_declared)
    }
}

/// An absent capabilities document means no badges; a present one must declare
/// at least one badge, otherwise the catalog would advertise an empty model.
pub(crate) fn parse_entry_capabilities(
    capabilities_document: Option<&DownloadCatalogCapabilitiesDocument>,
    entry_index: usize,
) -> Result<DownloadCatalogCapabilities, DownloadCatalogError> {
    let Some(capabilities_document) = capabilities_document else {
        return Ok(DownloadCatalogCapabilities::default());
    };
    if capabilities_document.declares_any_capability() {
        Ok(DownloadCatalogCapabilities {
            supports_reasoning: capabilities_document.supports_reasoning,
            supports_vision: capabilities_document.supports_vision,
            supports_tool_calls: capabilities_document.supports_tool_calls,
            context_window: capabilities_document.context_window,
            max_output_tokens: capabilities_document.max_output_tokens,
            supports_image_generation: capabilities_document.supports_image_generation,
            supports_embeddings: capabilities_document.supports_embeddings,
            supports_decisions: capabilities_document.supports_decisions,
            supports_speech: capabilities_document.supports_speech,
            supports_transcription: capabilities_document.supports_transcription,
        })
    } else {
        Err(DownloadCatalogError::InvalidCapabilities { entry_index })
    }
}

#[cfg(test)]
mod tests {
    use crate::{DownloadCatalog, DownloadCatalogRole};

    #[test]
    fn should_ship_whisper_base_and_large_v3_turbo_as_transcription_models() {
        let download_catalog =
            DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
        let transcription_entries: Vec<_> = download_catalog
            .entries()
            .iter()
            .filter(|catalog_entry| catalog_entry.capabilities().supports_transcription)
            .collect();
        assert_eq!(transcription_entries.len(), 2);
        for transcription_entry in &transcription_entries {
            assert_eq!(transcription_entry.role(), DownloadCatalogRole::Speech);
            assert!(!transcription_entry.capabilities().supports_speech);
            assert!(!transcription_entry.experimental());
            let path_selection = transcription_entry.download_path_selection();
            assert!(path_selection.includes("config.json"));
            assert!(path_selection.includes("model.safetensors"));
            assert!(path_selection.includes("tokenizer.json"));
            assert!(!path_selection.includes("pytorch_model.bin"));
        }
        assert!(
            transcription_entries
                .iter()
                .any(|entry| entry.huggingface_id() == "openai/whisper-base")
        );
        assert!(
            transcription_entries
                .iter()
                .any(|entry| entry.huggingface_id() == "openai/whisper-large-v3-turbo")
        );
    }
}
