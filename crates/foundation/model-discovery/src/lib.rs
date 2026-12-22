//! Model discovery (issue #2473, Step 5): how Astronomical recognizes a
//! model folder, which family it belongs to, and what it can serve, from the
//! folder alone. It was a module of `config`; it is a crate of its own so the
//! model families' own recognizers can move next to their families and still
//! sit below `config`, which reads discovery when it loads settings. `config`
//! re-exports this crate's public surface, so existing paths keep resolving.
//!
//! The crate reads files and parses documents only: it never links MLX, so
//! the daemon can discover models without the engines.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

const MAXIMUM_PUBLIC_DISCOVERY_DIAGNOSTICS: usize = 32;

// The helpers below are public because every family's discovery crate,
// in its own folder, builds its recognizers from them.
pub mod artifact_discovery;
pub mod bounded_artifact_file;
pub mod classified_artifacts;
mod effective_models;
mod image_pipeline_folder;
pub mod marked_decision_folder;
pub mod model_card_front_matter;
mod model_discovery_huggingface_hub_cache;
mod model_family_classification;
mod model_family_description;
pub mod model_family_registry;
mod model_folder_placement;
mod model_identity;
#[cfg(test)]
#[path = "model_identity_tests.rs"]
mod model_identity_tests;
pub mod speech_voices;

pub use artifact_discovery::{
    discover_marked_decision_model, discover_speech_model, discover_transcription_model,
    provenance_or_config_revision, try_discover_model, try_discover_model_with_id,
};
pub use classified_artifacts::{
    ClassifiedModelArtifact, discover_classified_model_artifacts, requestable_model_id,
};
pub use effective_models::{
    EffectiveModelDiscovery, EffectiveModelDiscoveryError, discover_effective_models,
};
pub use image_pipeline_folder::{
    DiffusionPipelineConfigurationFailure, DiffusionPipelineGeometryChecks,
    FlowMatchSchedulerProfile, ImageDirectoryEvidence, IndexedSafetensorsMeasurementError,
    classifies_pipeline_index_with, discover_verified_image_model, discovered_image_model,
    is_reviewed_flow_match_scheduler, is_safe_safetensors_path,
    measure_indexed_safetensors_component_bytes, nonempty_file_size, pipeline_provenance,
    require_bounded_nonempty_sidecars, require_reviewed_json_document,
    resolve_diffusion_pipeline_configuration_failure,
    resolve_indexed_safetensors_measurement_error, safetensors_payload_size,
    verified_pipeline_directory_evidence, verify_diffusion_pipeline_geometries,
    verify_diffusion_pipeline_geometries_mapped,
};
pub use model_family_classification::{
    ModelFamilyClassificationError, classify_model_directory, classify_pipeline_index_bytes,
};
pub use model_family_description::{
    BundledModelDiscoverer, DirectoryRecognizer, ModelDiscoverer, ModelTypeRecognizer,
    PipelineIndexRecognizer,
};
pub use model_family_description::{ModelFamily, ModelFamilyDescription, ModelKind};
pub use model_family_registry::ModelFamilyRegistry;
pub use model_folder_placement::is_discoverable_model_folder;
pub use model_identity::{
    configured_model_id_for, decode_huggingface_hub_cache_directory_name, leaf_model_id,
    near_model_matches, resolve_model_id,
};

/// Capability contract for one discovered executable model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelCapabilities {
    Chat(ChatModelCapabilities),
    ImageGeneration(ImageGenerationCapabilities),
    Embeddings(EmbeddingModelCapabilities),
    Decisions(DecisionModelCapabilities),
    Speech(SpeechModelCapabilities),
    Transcription(TranscriptionModelCapabilities),
}

/// What a speech-recognition (transcription) model offers before it is loaded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptionModelCapabilities {
    pub model_family: ModelFamily,
    /// Whether the model supports multiple spoken languages (`lang_to_id` in
    /// `generation_config.json` or multilingual Whisper token layout).
    pub is_multilingual: bool,
}

/// What a speech model offers before it is loaded: discovery reads it from
/// the folder, and the engine that loads the folder reads the same answer,
/// so the voices a caller is told about are the ones it can ask for.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeechModelCapabilities {
    pub model_family: ModelFamily,
    pub sample_rate_hertz: u32,
    /// Sorted, except that a family's shipped default may come first.
    pub voice_names: Vec<String>,
    /// The voice a request without one is spoken in; one of `voice_names`.
    pub default_voice_name: String,
    /// Whether a request may ask for a pace other than 1.0.
    pub supports_speed: bool,
}

/// What a decision model can be asked: typed questions about a state,
/// answered with a probability per allowed answer and no generated text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecisionModelCapabilities {
    /// The longest sequence one question may occupy: its instructions, its
    /// options and as much of the state as still fits.
    pub maximum_tokens_per_question: u32,
}

/// Canonical reasoning-effort level supported natively by a chat model family
/// (for example, Qwen4 MoE's `off`, `low`, `high`, and `xhigh` levels).
#[derive(Clone, Copy, Debug, serde::Deserialize, Eq, Hash, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    /// Canonical lowercase wire label advertised on `/v1/models` and sent in
    /// `reasoning_effort`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

/// Token-streaming capabilities advertised by a chat model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChatModelCapabilities {
    pub context_window: u32,
    pub max_input_tokens: u32,
    pub max_output_tokens: u32,
    pub supports_vision: bool,
    pub supports_reasoning: bool,
    pub supports_tool_calls: bool,
    /// Ordered native reasoning-effort levels trained into the model family.
    /// Empty for models without trained effort levels (such as binary thinking
    /// on/off checkpoints).
    pub reasoning_efforts: Vec<ReasoningEffort>,
    /// Native reasoning-effort level applied when a request omits one; present
    /// if and only if `reasoning_efforts` is non-empty.
    pub default_reasoning_effort: Option<ReasoningEffort>,
}

/// Image operations advertised without inventing autoregressive token limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageGenerationCapabilities {
    pub supports_text_to_image: bool,
    pub supports_image_editing: bool,
    pub supports_multiple_reference_images: bool,
    /// The family's canonical denoising-step count, applied to every served request.
    ///
    /// The REST surface deliberately carries no caller override: a mistuned step count
    /// quarter-denoises the render (ghosted subjects, streaked texture) while every
    /// structural check still passes, so the schedule is a discovery fact of the family
    /// rather than a knob. The engine-side step envelope lives in the family's serving
    /// profile (`model-serving`); this value must stay within that envelope.
    pub default_steps: u16,
    /// Smallest renderable image side, mirroring the family's serving-profile minimum.
    ///
    /// Like `default_steps`, this mirrors the serving profile (`model-serving`) because
    /// the daemon cannot reach that crate; the endpoint validates against it before
    /// queue admission so out-of-envelope requests never trigger a model swap.
    pub minimum_dimension_pixels: u32,
    /// Largest reviewed image side, mirroring the family's serving-profile maximum.
    pub maximum_dimension_pixels: u32,
    /// Required pixel alignment for every image side, mirroring the serving profile's
    /// latent-grid multiple.
    pub dimension_multiple_pixels: u32,
}

impl ImageGenerationCapabilities {
    /// Text-to-image capability envelope for families that do not edit or accept reference images.
    #[must_use]
    pub const fn text_to_image(
        default_steps: u16,
        minimum_dimension_pixels: u32,
        maximum_dimension_pixels: u32,
        dimension_multiple_pixels: u32,
    ) -> Self {
        Self {
            supports_text_to_image: true,
            supports_image_editing: false,
            supports_multiple_reference_images: false,
            default_steps,
            minimum_dimension_pixels,
            maximum_dimension_pixels,
            dimension_multiple_pixels,
        }
    }

    /// Names the capability-envelope constraint an image request violates, if any.
    ///
    /// Returns the violated parameter and a message naming the constraint and the serving
    /// identity, so callers can reject out-of-envelope requests before queue admission.
    #[must_use]
    pub fn image_dimension_violation(
        &self,
        model_id: &str,
        width_pixels: u32,
        height_pixels: u32,
    ) -> Option<(&'static str, String)> {
        for (parameter_name, actual_pixels) in [("width", width_pixels), ("height", height_pixels)]
        {
            let violation_message = if actual_pixels < self.minimum_dimension_pixels {
                format!(
                    "{parameter_name} must be at least {} pixels for {model_id}, received {actual_pixels}",
                    self.minimum_dimension_pixels
                )
            } else if actual_pixels > self.maximum_dimension_pixels {
                format!(
                    "{parameter_name} must be at most {} pixels for {model_id}, received {actual_pixels}",
                    self.maximum_dimension_pixels
                )
            } else if self.dimension_multiple_pixels > 0
                && !actual_pixels.is_multiple_of(self.dimension_multiple_pixels)
            {
                format!(
                    "{parameter_name} must be a multiple of {} pixels for {model_id}, received {actual_pixels}",
                    self.dimension_multiple_pixels
                )
            } else {
                continue;
            };
            return Some((parameter_name, violation_message));
        }
        None
    }
}

/// Embedding inference advertised without inventing autoregressive token limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingModelCapabilities {
    /// Native vector width produced by the loaded artifact.
    pub vector_width: u32,
    /// Maximum accepted prompt tokens per embedding input.
    pub max_input_tokens: u32,
}

/// SPDX model-license identities accepted by executable discovery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelLicense {
    Apache20,
    QwenResearch,
}

impl ModelLicense {
    /// Returns the canonical SPDX model-license identity exposed to API adapters.
    #[must_use]
    pub const fn spdx_identifier(self) -> &'static str {
        match self {
            Self::Apache20 => "Apache-2.0",
            // The artifact's README records this as its `license_name`; the spelling is the
            // identifier, not a display label, and the model-serving validator pins the same.
            Self::QwenResearch => "qwen-research",
        }
    }
}

/// One executable model discovered by recursive directory scanning.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredModel {
    /// The model identity from the leaf directory name (e.g. "fake-mixture-of-experts").
    /// For Hugging Face hub cache entries, this is derived from the decoded `org/repo` path
    /// with the org prefix stripped (e.g. "Ornith-1.0-35B-6bit" from "mlx-community/Ornith-1.0-35B-6bit").
    pub model_id: String,
    /// Upstream provider identity retained as provenance, never as the local routing key.
    pub provider_model_id: Option<String>,
    /// The architecture family recognized from config.json or model_index.json.
    pub model_family: ModelFamily,
    /// Family-owned artifact revision used by public identity and serving state.
    pub revision: String,
    /// Absolute path to the validated family artifact directory.
    pub model_directory: PathBuf,
    /// Domain-specific operations callers may request from this model.
    pub capabilities: ModelCapabilities,
    /// Validated SPDX license metadata when the family contract declares one.
    pub license: Option<ModelLicense>,
    /// Unique weight payload bytes measured from the discovered files: safetensors
    /// shards, plus Expert Atlas layer files for an Atlas model.
    pub model_size_bytes: u64,
}

/// Failure while scanning configured directories for executable models.
#[derive(Debug, Error)]
pub enum DiscoveredModelError {
    #[error("failed to read directory {directory_path:?}: {source}")]
    ReadDirectory {
        directory_path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "duplicate discovered model ID {model_id:?} resolves to multiple directories: {model_directories:?}"
    )]
    DuplicateModelId {
        model_id: String,
        model_directories: Vec<PathBuf>,
    },
}

/// One configured scan directory with its resolved path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDiscoveryDirectoryScan {
    /// The absolute path to scan.
    pub path: PathBuf,
    /// Models discovered under this directory.
    pub discovered_models: Vec<DiscoveredModel>,
}

/// Path-safe discovery warning published on status without exposing filesystem paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelDiscoveryDiagnosticCode {
    /// The same public identity exists under more than one authored root.
    AmbiguousModelIdentity,
    /// An authored `model_directories` entry cannot be read, usually because the user deleted it.
    UnavailableModelDirectory,
}

impl ModelDiscoveryDiagnosticCode {
    #[must_use]
    pub const fn as_static_str(self) -> &'static str {
        match self {
            Self::AmbiguousModelIdentity => "ambiguous_model_identity",
            Self::UnavailableModelDirectory => "unavailable_model_directory",
        }
    }
}

/// Path-safe explanation for one discovery warning that must not include local paths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDiscoveryDiagnostic {
    pub code: ModelDiscoveryDiagnosticCode,
    pub model_id: String,
    /// One-based positions in the authored `model_directories` array.
    pub configured_root_numbers: Vec<usize>,
}

impl ModelDiscoveryDiagnostic {
    #[must_use]
    pub fn ambiguous_model_identity(
        model_id: impl Into<String>,
        configured_root_numbers: Vec<usize>,
    ) -> Self {
        Self {
            code: ModelDiscoveryDiagnosticCode::AmbiguousModelIdentity,
            model_id: model_id.into(),
            configured_root_numbers,
        }
    }

    #[must_use]
    pub fn unavailable_model_directory(configured_root_number: usize) -> Self {
        Self {
            code: ModelDiscoveryDiagnosticCode::UnavailableModelDirectory,
            model_id: String::new(),
            configured_root_numbers: vec![configured_root_number],
        }
    }
}

/// Outcome of scanning one configured root. Missing folders are skipped so the rest of the catalog stays available.
enum ScannedModelRoot {
    Available(Vec<DiscoveredModel>),
    Unavailable,
}

/// Executable models and bounded ambiguity diagnostics from authored roots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDiscoveryReport {
    pub directory_scans: Vec<ModelDiscoveryDirectoryScan>,
    pub diagnostics: Vec<ModelDiscoveryDiagnostic>,
}

/// Recursively scans configured directories for executable model families.
///
/// For each directory, walks subdirectories one level deep looking for
/// `config.json` or `model_index.json`. Family-specific shallow completeness rules decide whether a
/// classified artifact can be returned as executable.
///
/// Scan errors for individual directories are logged and skipped — the
/// function returns all successfully discovered models.
pub fn discover_models(
    model_family_registry: &ModelFamilyRegistry,
    model_directories: &[PathBuf],
) -> Result<Vec<ModelDiscoveryDirectoryScan>, DiscoveredModelError> {
    let mut directory_scans = Vec::with_capacity(model_directories.len());
    for directory_path in model_directories {
        let discovered_models =
            match scan_directory_for_executable_models(model_family_registry, directory_path)? {
                ScannedModelRoot::Available(discovered_models) => discovered_models,
                ScannedModelRoot::Unavailable => Vec::new(),
            };
        directory_scans.push(ModelDiscoveryDirectoryScan {
            path: directory_path.clone(),
            discovered_models,
        });
    }
    reject_duplicate_model_ids(&directory_scans)?;
    Ok(directory_scans)
}

/// Preserves available models while excluding identities found beneath multiple authored roots.
pub fn discover_models_excluding_ambiguous_identities(
    model_family_registry: &ModelFamilyRegistry,
    model_directories: &[PathBuf],
) -> Result<ModelDiscoveryReport, DiscoveredModelError> {
    let mut directory_scans = Vec::with_capacity(model_directories.len());
    let mut scanned_directories = std::collections::BTreeSet::new();
    let mut diagnostics = Vec::new();
    for (root_index, directory_path) in model_directories.iter().enumerate() {
        let discovered_models = if scanned_directories.insert(directory_path.clone()) {
            match scan_directory_for_executable_models(model_family_registry, directory_path)? {
                ScannedModelRoot::Available(discovered_models) => discovered_models,
                ScannedModelRoot::Unavailable => {
                    if diagnostics.len() < MAXIMUM_PUBLIC_DISCOVERY_DIAGNOSTICS {
                        diagnostics.push(ModelDiscoveryDiagnostic::unavailable_model_directory(
                            root_index + 1,
                        ));
                    }
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        directory_scans.push(ModelDiscoveryDirectoryScan {
            path: directory_path.clone(),
            discovered_models,
        });
    }

    let mut model_id_to_root_numbers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (root_index, directory_scan) in directory_scans.iter().enumerate() {
        for discovered_model in &directory_scan.discovered_models {
            model_id_to_root_numbers
                .entry(discovered_model.model_id.clone())
                .or_default()
                .push(root_index + 1);
        }
    }
    let mut ambiguous_model_ids = std::collections::BTreeSet::new();
    for (model_id, mut configured_root_numbers) in model_id_to_root_numbers {
        if configured_root_numbers.len() < 2 {
            continue;
        }
        configured_root_numbers.sort_unstable();
        configured_root_numbers.dedup();
        ambiguous_model_ids.insert(model_id.clone());
        if diagnostics.len() < MAXIMUM_PUBLIC_DISCOVERY_DIAGNOSTICS {
            diagnostics.push(ModelDiscoveryDiagnostic::ambiguous_model_identity(
                model_id,
                configured_root_numbers,
            ));
        }
    }
    for directory_scan in &mut directory_scans {
        directory_scan
            .discovered_models
            .retain(|model| !ambiguous_model_ids.contains(&model.model_id));
    }

    Ok(ModelDiscoveryReport {
        directory_scans,
        diagnostics,
    })
}

/// Scans a single root directory recursively for executable models.
///
/// Walks up to 3 levels deep (supporting paths like
/// `hub/models--org--model/snapshots/abc123/` and `models/Org-Model-OptiQ-4bit/`).
/// Each family root is classified before family-owned executable validation.
fn scan_directory_for_executable_models(
    model_family_registry: &ModelFamilyRegistry,
    root_directory: &Path,
) -> Result<ScannedModelRoot, DiscoveredModelError> {
    let mut discovered_models = Vec::new();
    match scan_directory_recursive(
        model_family_registry,
        root_directory,
        0,
        &mut discovered_models,
    ) {
        Ok(()) => Ok(ScannedModelRoot::Available(discovered_models)),
        Err(DiscoveredModelError::ReadDirectory { .. }) => Ok(ScannedModelRoot::Unavailable),
        Err(error) => Err(error),
    }
}

/// How many folders below a scanned models folder discovery looks for a
/// model. `model_folder_placement` answers from the same number.
pub(crate) const MAXIMUM_MODEL_SCAN_DEPTH: usize = 4;

fn scan_directory_recursive(
    model_family_registry: &ModelFamilyRegistry,
    current_directory: &Path,
    depth: usize,
    discovered_models: &mut Vec<DiscoveredModel>,
) -> Result<(), DiscoveredModelError> {
    if depth > MAXIMUM_MODEL_SCAN_DEPTH {
        return Ok(());
    }

    // If this directory is a Hugging Face hub cache entry (models--org--repo/),
    // resolve it to the active snapshot and discover from there.
    if current_directory
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("models--"))
        && let Some(huggingface_hub_cache_entry) =
            model_discovery_huggingface_hub_cache::resolve_huggingface_hub_cache_entry(
                current_directory,
            )
    {
        if let Some(discovered_model) = try_discover_model_with_id(
            model_family_registry,
            &huggingface_hub_cache_entry.snapshot_directory,
            &huggingface_hub_cache_entry.model_id,
        ) {
            discovered_models.extend(artifact_discovery::discover_bundled_checkpoints(
                model_family_registry,
                &discovered_model,
            ));
            discovered_models.push(discovered_model);
        }
        return Ok(());
    }

    let is_pipeline_root =
        model_family_classification::is_pipeline_root(model_family_registry, current_directory);
    if model_family_classification::has_model_root_marker(model_family_registry, current_directory)
        && let Some(discovered_model) = try_discover_model(model_family_registry, current_directory)
    {
        discovered_models.extend(artifact_discovery::discover_bundled_checkpoints(
            model_family_registry,
            &discovered_model,
        ));
        discovered_models.push(discovered_model);
        // Don't recurse into a model directory. A family that bundles more
        // checkpoints in subfolders has just reported them itself.
        return Ok(());
    }
    // A Diffusers pipeline root is terminal even when unsupported or incomplete;
    // nested component configs are not independently requestable artifacts.
    if is_pipeline_root {
        return Ok(());
    }

    // Recurse into subdirectories.
    let directory_entries = match fs::read_dir(current_directory) {
        Ok(entries) => entries,
        Err(source) => {
            // Silently skip directories we can't read (permissions, etc.).
            if depth == 0 {
                return Err(DiscoveredModelError::ReadDirectory {
                    directory_path: current_directory.to_path_buf(),
                    source,
                });
            }
            return Ok(());
        }
    };

    for directory_entry in directory_entries {
        let directory_entry = match directory_entry {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        let entry_path = directory_entry.path();
        if entry_path.is_dir() {
            // Skip hidden directories (e.g. `.huggingface_hub_cache`, `.git`).
            if entry_path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with('.'))
            {
                continue;
            }
            let _ = scan_directory_recursive(
                model_family_registry,
                &entry_path,
                depth + 1,
                discovered_models,
            );
        }
    }

    Ok(())
}

/// Attempts to discover an executable model from a classified family root.
///
/// Uses the leaf directory name as `model_id`. For Hugging Face hub cache entries
/// where the snapshot hash is not a meaningful model ID, use
/// `try_discover_model_with_id` instead.
///
/// Returns `None` for classified families that are not executable yet.
fn reject_duplicate_model_ids(
    directory_scans: &[ModelDiscoveryDirectoryScan],
) -> Result<(), DiscoveredModelError> {
    let mut model_id_to_directories: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for discovered_model in directory_scans
        .iter()
        .flat_map(|directory_scan| &directory_scan.discovered_models)
    {
        model_id_to_directories
            .entry(discovered_model.model_id.clone())
            .or_default()
            .push(discovered_model.model_directory.clone());
    }
    for (model_id, mut model_directories) in model_id_to_directories {
        if model_directories.len() < 2 {
            continue;
        }
        model_directories.sort();
        return Err(DiscoveredModelError::DuplicateModelId {
            model_id,
            model_directories,
        });
    }
    Ok(())
}

/// Derives a 12-character hex revision string from the SHA-256 hash of config.json bytes.
pub fn derive_revision_from_config_bytes(config_bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut sha256_hasher = Sha256::new();
    sha256_hasher.update(config_bytes);
    let config_hash = sha256_hasher.finalize();
    format!(
        "{:012x}",
        u64::from_be_bytes(config_hash[..8].try_into().unwrap_or([0u8; 8]))
    )
}
