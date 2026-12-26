//! Manifest describing a pre-compiled pure Apple Neural Engine Ternary-Bonsai
//! model bundle (`astronomical-ane-model.json`).
//!
//! All file references inside the manifest are single-segment relative names
//! within the bundle folder so a packaged model is portable across machines
//! and contains no local workstation paths.

use std::fs;
use std::path::Path;

use super::core_ai_manifest::{BonsaiAneCoreAiManifest, validate_core_ai_manifest};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const BONSAI_ANE_MANIFEST_FILE_NAME: &str = "astronomical-ane-model.json";
pub const BONSAI_ANE_FORMAT_VERSION: u32 = 1;
pub const BONSAI_ANE_ARCHITECTURE: &str = "bonsai_ane";
/// Default context tier pre-specialized at startup and in background prewarm
/// (`16,384` slots, issues #3515, #3538).
///
/// Starting multi-tier bundles at `16,384` slots (`1` frozen `8,192`-slot
/// archive bank + `1` active `8,192`-slot bank, with unpopulated archive banks
/// masked out at `-10,000` in fp16) serves every conversation from `1` to
/// `16,384` tokens with a single compiled program set—eliminating the `8K -> 16K`
/// mid-conversation recompilation stall while keeping 2B bundles (`3.17 GB`)
/// inside macOS `aned`'s `~3.5–4.0 GB` per-application `.hwx` cache ceiling.
pub const BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER: usize = 16_384;

/// Canonical MIL function name for a chunk's base-tier token width.
#[must_use]
pub fn function_name_for_width(token_count: usize) -> String {
    if token_count == 1 {
        "reply_1".to_owned()
    } else {
        format!("prompt_{token_count}")
    }
}

/// Canonical MIL function name for a chunk's `(token_count, tier_slots)` pair.
///
/// The base tier (`tier_slots == bank_slots`) keeps the unadorned legacy names
/// (`reply_1`, `prompt_128`, ...) so existing 8K bundles stay compatible; each
/// multi-bank long-context tier appends `_ctx<tier_slots>`.
#[must_use]
pub fn function_name_for_width_and_tier(
    token_count: usize,
    tier_slots: usize,
    bank_slots: usize,
) -> String {
    let base_name = function_name_for_width(token_count);
    if tier_slots == bank_slots {
        base_name
    } else {
        format!("{base_name}_ctx{tier_slots}")
    }
}

/// Canonical MIL function name for a chunk's speculative `verify_<W>` function
/// at `(verify_width, tier_slots)`.
#[must_use]
pub fn verify_function_name_for_width_and_tier(
    verify_width: usize,
    tier_slots: usize,
    bank_slots: usize,
) -> String {
    let base_name = format!("verify_{verify_width}");
    if tier_slots == bank_slots {
        base_name
    } else {
        format!("{base_name}_ctx{tier_slots}")
    }
}

/// Decoder layer kind recorded inside each chunk entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BonsaiAneLayerKind {
    Deltanet,
    Attention,
}

/// One pre-compiled multifunction `.mlmodelc` chunk inside the bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BonsaiAneChunkEntry {
    pub file_name: String,
    pub layer_kinds: Vec<BonsaiAneLayerKind>,
}

/// Attention span kind of one layer inside a bundled pure-ANE DFlash2 drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BonsaiAneDrafterAttentionKind {
    SlidingWindow,
    Full,
}

/// Optional pre-compiled pure-ANE DFlash2 speculative drafter metadata inside
/// `astronomical-ane-model.json` (issue #3506).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BonsaiAneDrafterManifest {
    pub drafter_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector_codebooks_file: Option<String>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub attention_heads: usize,
    pub key_value_heads: usize,
    pub head_dimension: usize,
    pub sliding_window: usize,
    pub kv_slot_count: usize,
    pub ingest_context_width: usize,
    pub layer_attention: Vec<BonsaiAneDrafterAttentionKind>,
    pub block_is_causal: bool,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector_rank: Option<usize>,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    pub rms_norm_epsilon: f32,
    pub rope_theta: f32,
}

/// Optional pre-compiled pure-ANE Vision Transformer metadata inside the bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BonsaiAneVisionManifest {
    pub vision_tower_file: String,
    pub pos_embed_file: String,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub hidden_channels: usize,
    pub head_count: usize,
    pub intermediate_channels: usize,
    pub depth: usize,
    pub output_channels: usize,
    pub layer_norm_epsilon: f32,
    pub position_embedding_grid_side: usize,
    pub patch_buckets: Vec<usize>,
    pub image_pad_token_id: u32,
}

impl BonsaiAneVisionManifest {
    /// Flattened channel count of one spatiotemporal image patch (`C * T * P * P`).
    #[must_use]
    pub const fn patch_input_channels(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Self-describing metadata for a pre-compiled pure-ANE Ternary-Bonsai bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BonsaiAneManifest {
    pub format_version: u32,
    pub architecture: String,
    pub model_name: String,
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub vocabulary_size: usize,
    pub lexicon_slice_count: usize,
    pub context_slots: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_slots: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_tiers: Vec<usize>,
    pub rms_norm_epsilon: f32,
    pub rotation_block_size: usize,
    pub rotary_pair_count: usize,
    pub rotary_base: f32,
    pub deltanet_head_count: usize,
    /// Projected DeltaNet query/key heads before grouped repeat-interleave
    /// expansion to `deltanet_head_count` value heads. Defaults to
    /// `deltanet_head_count` for legacy 1:1 (2B) manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltanet_key_head_count: Option<usize>,
    pub deltanet_key_dimension: usize,
    pub deltanet_value_dimension: usize,
    pub deltanet_conv_kernel_width: usize,
    pub deltanet_recurrence_chunk_tokens: usize,
    pub attention_query_heads: usize,
    pub attention_key_value_heads: usize,
    pub attention_head_dimension: usize,
    pub attention_rotary_dimension: usize,
    pub function_widths: Vec<usize>,
    pub publish_recurrence_output_for_multi_token: bool,
    pub output_head_file: String,
    pub embed_tokens_file: String,
    /// True when `output_head` shares weights with `embed_tokens` (2B, 4B).
    /// False for untied checkpoints (9B) that ship a distinct `lm_head`.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub tied_output_head: bool,
    /// Optional packed 2-bit ternary `lm_head` table (`lm_head.bin`) for untied
    /// models so optional hybrid Metal LM head acceleration never aliases
    /// `embed_tokens.bin`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lm_head_file: Option<String>,
    pub chunks: Vec<BonsaiAneChunkEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<BonsaiAneVisionManifest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<BonsaiAneDrafterManifest>,
    /// Optional macOS 27+ Apple `CoreAI` ahead-of-time (`.aimodelc`) and
    /// portable (`.aimodel`) companions alongside the macOS 14–27 `.mlmodelc`
    /// artifacts (issue #3544).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_ai: Option<BonsaiAneCoreAiManifest>,
}

const fn default_true() -> bool {
    true
}

const fn is_true(flag: &bool) -> bool {
    *flag
}

/// Why a bundle manifest could not be read or accepted.
#[derive(Debug, Error)]
pub enum BonsaiAneManifestError {
    #[error("failed to read or write bundle manifest: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON in bundle manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported bundle manifest format version {version}")]
    UnsupportedVersion { version: u32 },
    #[error("unsupported bundle architecture {architecture}")]
    UnsupportedArchitecture { architecture: String },
    #[error("invalid bundle manifest field: {reason}")]
    InvalidField { reason: &'static str },
    #[error("unsafe relative path {file_name:?} in bundle manifest")]
    UnsafeFileName { file_name: String },
}

impl BonsaiAneManifest {
    /// Reads and validates `astronomical-ane-model.json` from `bundle_directory`.
    pub fn read_from_directory(bundle_directory: &Path) -> Result<Self, BonsaiAneManifestError> {
        let manifest_path = bundle_directory.join(BONSAI_ANE_MANIFEST_FILE_NAME);
        let manifest_bytes = fs::read(manifest_path)?;
        let manifest: Self = serde_json::from_slice(&manifest_bytes)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates and writes `astronomical-ane-model.json` into `bundle_directory`.
    pub fn write_to_directory(
        &self,
        bundle_directory: &Path,
    ) -> Result<(), BonsaiAneManifestError> {
        self.validate()?;
        let manifest_path = bundle_directory.join(BONSAI_ANE_MANIFEST_FILE_NAME);
        let formatted_json = serde_json::to_string_pretty(self)?;
        fs::write(manifest_path, formatted_json)?;
        Ok(())
    }

    /// Total decoder layers across all pre-compiled chunks.
    #[must_use]
    pub fn total_layer_count(&self) -> usize {
        let mut count = 0;
        for chunk in &self.chunks {
            count += chunk.layer_kinds.len();
        }
        count
    }

    /// Effective projected DeltaNet query/key head count. Defaults to
    /// `deltanet_head_count` for legacy 1:1 manifests.
    #[must_use]
    pub fn effective_deltanet_key_head_count(&self) -> usize {
        self.deltanet_key_head_count
            .unwrap_or(self.deltanet_head_count)
    }

    /// Slot count of a single active or frozen archive KV bank. Defaults to
    /// `context_slots` for legacy single-tier bundles.
    #[must_use]
    pub fn effective_bank_slots(&self) -> usize {
        self.bank_slots.unwrap_or(self.context_slots)
    }

    /// Ascending context tier capacities compiled into each chunk. Defaults to
    /// `[context_slots]` for legacy single-tier bundles.
    #[must_use]
    pub fn effective_context_tiers(&self) -> Vec<usize> {
        if self.context_tiers.is_empty() {
            vec![self.context_slots]
        } else {
            self.context_tiers.clone()
        }
    }

    /// Default startup and pre-specialization context tier for this bundle
    /// (`16,384` slots when declared on `8,192`-bank bundles, falling back to
    /// `effective_bank_slots()` on single-tier bundles, issue #3538).
    #[must_use]
    pub fn default_startup_tier_slots(&self) -> usize {
        let target_ceiling = self
            .effective_bank_slots()
            .saturating_mul(2)
            .min(BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER);
        self.effective_context_tiers()
            .into_iter()
            .rfind(|&tier_slots| tier_slots <= target_ceiling)
            .unwrap_or_else(|| self.effective_bank_slots())
    }

    /// Number of frozen archive KV banks read by `tier_slots`.
    #[must_use]
    pub fn archive_banks_for_tier(&self, tier_slots: usize) -> usize {
        let bank_slots = self.effective_bank_slots();
        if bank_slots == 0 {
            return 0;
        }
        (tier_slots / bank_slots).saturating_sub(1)
    }

    /// Local layer bitmask of tapped target layers inside `chunk_index` when
    /// a DFlash2 drafter is bundled (`0` when no drafter is configured).
    #[must_use]
    pub fn chunk_draft_tap_layer_mask(&self, chunk_index: usize) -> u32 {
        let Some(drafter) = &self.drafter else {
            return 0;
        };
        let mut first_layer = 0_usize;
        for chunk in self.chunks.iter().take(chunk_index) {
            first_layer += chunk.layer_kinds.len();
        }
        let Some(chunk) = self.chunks.get(chunk_index) else {
            return 0;
        };
        let last_layer = first_layer + chunk.layer_kinds.len();
        let mut mask = 0_u32;
        for &target_layer_id in &drafter.target_layer_ids {
            if target_layer_id >= first_layer && target_layer_id < last_layer {
                let local_index = target_layer_id - first_layer;
                if local_index < 32 {
                    mask |= 1_u32 << local_index;
                }
            }
        }
        mask
    }

    /// Checks every numeric invariant and rejects any path traversal or nested
    /// directory reference inside manifest file names.
    pub fn validate(&self) -> Result<(), BonsaiAneManifestError> {
        if self.format_version != BONSAI_ANE_FORMAT_VERSION {
            return Err(BonsaiAneManifestError::UnsupportedVersion {
                version: self.format_version,
            });
        }
        if self.architecture != BONSAI_ANE_ARCHITECTURE {
            return Err(BonsaiAneManifestError::UnsupportedArchitecture {
                architecture: self.architecture.clone(),
            });
        }
        self.validate_dimensions()?;
        self.validate_files()?;
        Ok(())
    }

    fn validate_dimensions(&self) -> Result<(), BonsaiAneManifestError> {
        let positive_dimensions = [
            self.hidden_channels,
            self.intermediate_channels,
            self.vocabulary_size,
            self.lexicon_slice_count,
            self.context_slots,
            self.rotary_pair_count,
            self.deltanet_head_count,
            self.deltanet_key_dimension,
            self.deltanet_value_dimension,
            self.deltanet_recurrence_chunk_tokens,
            self.attention_query_heads,
            self.attention_key_value_heads,
            self.attention_head_dimension,
            self.attention_rotary_dimension,
        ];
        let dimensions_valid = !positive_dimensions.contains(&0)
            && self.rotation_block_size.is_power_of_two()
            && self.deltanet_conv_kernel_width > 1;
        if !dimensions_valid {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "model dimensions must be strictly positive",
            });
        }
        let deltanet_key_heads = self.effective_deltanet_key_head_count();
        if deltanet_key_heads == 0 || !self.deltanet_head_count.is_multiple_of(deltanet_key_heads) {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "deltanet_head_count must be a positive multiple of deltanet_key_head_count",
            });
        }
        if !self
            .vocabulary_size
            .is_multiple_of(self.lexicon_slice_count)
        {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "vocabulary_size must divide evenly by lexicon_slice_count",
            });
        }
        if !self.function_widths.contains(&1) {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "function_widths must include single-token width 1",
            });
        }
        if self.chunks.is_empty() {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "chunks must contain at least one pre-compiled chunk",
            });
        }
        self.validate_context_tiers()?;
        Ok(())
    }

    fn validate_context_tiers(&self) -> Result<(), BonsaiAneManifestError> {
        let bank_slots = self.effective_bank_slots();
        if bank_slots == 0 || bank_slots > 16_384 {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "bank_slots must be in 1..=16384 for ANE tensor axis limits",
            });
        }
        let tiers = self.effective_context_tiers();
        if tiers[0] != bank_slots {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "first context tier must equal bank_slots",
            });
        }
        let mut previous_tier = 0_usize;
        for &tier_slots in &tiers {
            if tier_slots <= previous_tier || !tier_slots.is_multiple_of(bank_slots) {
                return Err(BonsaiAneManifestError::InvalidField {
                    reason: "context_tiers must be strictly ascending multiples of bank_slots",
                });
            }
            previous_tier = tier_slots;
        }
        if previous_tier != self.context_slots {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "largest context tier must equal context_slots",
            });
        }
        Ok(())
    }

    fn validate_files(&self) -> Result<(), BonsaiAneManifestError> {
        validate_single_segment_name(&self.output_head_file)?;
        validate_single_segment_name(&self.embed_tokens_file)?;
        if let Some(lm_head_file) = &self.lm_head_file {
            validate_single_segment_name(lm_head_file)?;
        }
        for chunk in &self.chunks {
            validate_single_segment_name(&chunk.file_name)?;
            if chunk.layer_kinds.is_empty() {
                return Err(BonsaiAneManifestError::InvalidField {
                    reason: "every chunk must list at least one layer",
                });
            }
        }
        if let Some(vision) = &self.vision {
            validate_vision_manifest(vision, self.hidden_channels)?;
        }
        if let Some(drafter) = &self.drafter {
            validate_drafter_manifest(drafter, self.hidden_channels, self.total_layer_count())?;
        }
        if let Some(core_ai) = &self.core_ai {
            validate_core_ai_manifest(core_ai, self.chunks.len())?;
        }
        Ok(())
    }
}

fn validate_drafter_manifest(
    drafter: &BonsaiAneDrafterManifest,
    decoder_hidden_channels: usize,
    total_target_layers: usize,
) -> Result<(), BonsaiAneManifestError> {
    validate_single_segment_name(&drafter.drafter_file)?;
    if let Some(codebooks_file) = &drafter.selector_codebooks_file {
        validate_single_segment_name(codebooks_file)?;
    }
    let positive_fields = [
        drafter.hidden_channels,
        drafter.intermediate_channels,
        drafter.attention_heads,
        drafter.key_value_heads,
        drafter.head_dimension,
        drafter.sliding_window,
        drafter.kv_slot_count,
        drafter.ingest_context_width,
        drafter.conv_kernel_size,
        drafter.conv_group_size,
        drafter.selector_top_k,
    ];
    let invalid_shape = positive_fields.contains(&0)
        || drafter.block_size < 2
        || drafter.hidden_channels != decoder_hidden_channels
        || !drafter
            .attention_heads
            .is_multiple_of(drafter.key_value_heads)
        || !drafter.head_dimension.is_multiple_of(2)
        || !drafter
            .hidden_channels
            .is_multiple_of(drafter.conv_group_size)
        || drafter.layer_attention.is_empty()
        || drafter.target_layer_ids.is_empty()
        || drafter.kv_slot_count < drafter.sliding_window.max(drafter.block_size)
        || drafter
            .target_layer_ids
            .iter()
            .any(|&layer_id| layer_id >= total_target_layers);
    if invalid_shape {
        return Err(BonsaiAneManifestError::InvalidField {
            reason: "drafter manifest dimensions or target_layer_ids are invalid",
        });
    }
    Ok(())
}

fn validate_vision_manifest(
    vision: &BonsaiAneVisionManifest,
    decoder_hidden_channels: usize,
) -> Result<(), BonsaiAneManifestError> {
    validate_single_segment_name(&vision.vision_tower_file)?;
    validate_single_segment_name(&vision.pos_embed_file)?;
    let positive_fields = [
        vision.patch_size,
        vision.temporal_patch_size,
        vision.spatial_merge_size,
        vision.in_channels,
        vision.hidden_channels,
        vision.head_count,
        vision.intermediate_channels,
        vision.depth,
        vision.output_channels,
        vision.position_embedding_grid_side,
    ];
    if positive_fields.contains(&0)
        || !vision.hidden_channels.is_multiple_of(vision.head_count)
        || vision.output_channels != decoder_hidden_channels
    {
        return Err(BonsaiAneManifestError::InvalidField {
            reason: "vision manifest dimensions are invalid or do not match decoder hidden_channels",
        });
    }
    let merge_area = vision.spatial_merge_size * vision.spatial_merge_size;
    if vision.patch_buckets.is_empty()
        || vision
            .patch_buckets
            .iter()
            .any(|&bucket| bucket == 0 || !bucket.is_multiple_of(merge_area))
    {
        return Err(BonsaiAneManifestError::InvalidField {
            reason: "vision patch_buckets must be non-empty multiples of spatial_merge_size^2",
        });
    }
    Ok(())
}

pub(super) fn validate_single_segment_name(file_name: &str) -> Result<(), BonsaiAneManifestError> {
    let is_safe = !file_name.is_empty()
        && file_name != "."
        && file_name != ".."
        && !file_name.contains('/')
        && !file_name.contains('\\')
        && !file_name.contains('\0');
    if !is_safe {
        return Err(BonsaiAneManifestError::UnsafeFileName {
            file_name: file_name.to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "manifest_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) use tests::sample_manifest as sample_manifest_for_tests;
