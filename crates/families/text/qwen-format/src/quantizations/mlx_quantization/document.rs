use std::collections::BTreeMap;

use serde::Deserialize;

use crate::configuration::Qwen3_5FeedForwardArchitecture;
use crate::configuration::config_validation::{Qwen3_5ConfigError, validate_exact_value};

const EXPECTED_QUANTIZATION_MODE: &str = "affine";

/// Returns whether MLX supports the affine quantization bit width.
pub const fn is_mlx_affine_quantization_bit_width_supported(bit_width: u32) -> bool {
    matches!(bit_width, 2 | 3 | 4 | 5 | 6 | 8)
}

/// Returns whether MLX supports the affine quantization group size.
pub const fn is_mlx_affine_quantization_group_size_supported(group_size: u32) -> bool {
    matches!(group_size, 32 | 64 | 128)
}

/// Per-module quantization profile carrying both bit width and group size.
///
/// Each quantized module in a Qwen3.5 model can have its own bit width
/// and group size. Mixed-precision MLX artifacts use sparse overrides:
/// modules not listed in the config use the default `(bits, group_size)`.
///
/// A profile with `bits = 0` indicates an unquantized module stored as
/// bfloat16 (no scales/biases tensors on disk), used for native
/// floating-point modules inside an otherwise affine-quantized model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModuleQuantizationProfile {
    pub bits: u32,
    pub group_size: u32,
}

impl ModuleQuantizationProfile {
    /// Returns true when the module is stored as plain bfloat16 (no quantization).
    ///
    /// Unquantized modules have `bits = 0` and no `.scales`/`.biases` tensors
    /// on disk. The weight is loaded directly as a bfloat16 tensor.
    #[must_use]
    pub const fn is_unquantized(&self) -> bool {
        self.bits == 0
    }

    /// Creates an affine profile, including `bits = 0` unquantized modules.
    #[must_use]
    pub const fn affine(bits: u32, group_size: u32) -> Self {
        Self { bits, group_size }
    }

    /// Creates an unquantized profile (bits=0, group_size=0) indicating bfloat16 storage.
    #[must_use]
    pub const fn unquantized() -> Self {
        Self::affine(0, 0)
    }
}

/// One per-module quantization override entry inside an MLX `quantization` map.
///
/// Two wire shapes coexist in MLX checkpoints:
/// - `{"bits": 8, "group_size": 64}` (with optional redundant `"mode": "affine"`
///   emitted by oQ artifacts) for an affine override.
/// - `false` / `true` boolean loader flags (`false` = unquantized native float,
///   `true` = use document defaults).
///
/// Unknown modes fail closed instead of falling through to affine parsing.
#[derive(Clone, Debug, Eq, PartialEq)]
enum MlxWeightOverrideEntry {
    Affine { bits: u32, group_size: u32 },
    LoaderFlag(bool),
}

impl<'de> Deserialize<'de> for MlxWeightOverrideEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire_value = serde_json::Value::deserialize(deserializer)?;
        parse_mlx_weight_override_value(&wire_value).map_err(serde::de::Error::custom)
    }
}

fn parse_mlx_weight_override_value(
    wire_value: &serde_json::Value,
) -> Result<MlxWeightOverrideEntry, String> {
    if let Some(loader_flag) = wire_value.as_bool() {
        return Ok(MlxWeightOverrideEntry::LoaderFlag(loader_flag));
    }
    let Some(wire_object) = wire_value.as_object() else {
        return Err("a quantization override entry must be an object or a boolean flag".to_owned());
    };
    validate_override_mode(wire_object)?;
    let bits = required_u32_field(wire_object, "bits", "bit width")?;
    let group_size = required_u32_field(wire_object, "group_size", "group size")?;
    Ok(MlxWeightOverrideEntry::Affine { bits, group_size })
}

fn validate_override_mode(
    wire_object: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    let Some(mode_value) = wire_object.get("mode") else {
        return Ok(());
    };
    match mode_value.as_str() {
        Some(EXPECTED_QUANTIZATION_MODE) => Ok(()),
        Some(unknown_mode) => Err(format!(
            "unknown quantization mode `{unknown_mode}`; only `{EXPECTED_QUANTIZATION_MODE}` is supported"
        )),
        None => Err("quantization override `mode` must be a string".to_owned()),
    }
}

fn required_u32_field(
    wire_object: &serde_json::Map<String, serde_json::Value>,
    field_name: &str,
    field_label: &str,
) -> Result<u32, String> {
    let raw_value = wire_object
        .get(field_name)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("an affine quantization entry requires {field_name}"))?;
    u32::try_from(raw_value)
        .map_err(|_| format!("an affine quantization entry requires a small {field_label}"))
}

/// Text config fields needed by the quantization validator.
pub trait QuantizationConfigSource {
    fn layer_count(&self) -> u32;
    fn decoder_layer_is_full_attention(&self, decoder_layer_index: usize) -> bool;
}

/// The two identical quantization documents embedded in the Qwen3.5 config.
///
/// The producer-neutral MLX `quantization` block. Every quantizer that emits
/// an MLX artifact (stock mlx-lm, OptiQ, oQ) writes this same document, so the
/// loader's decisions depend only on this storage format, never on the producer.
///
/// Supports both the uniform layout (explicit overrides for every module) and
/// the sparse layout (overrides only where a module differs from the default
/// `bits` and `group_size`).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct MlxQuantizationDocument {
    group_size: u32,
    bits: u32,
    mode: String,
    #[serde(flatten)]
    module_overrides: BTreeMap<String, MlxWeightOverrideEntry>,
}

impl MlxQuantizationDocument {
    /// Returns the default quantization group size declared by the artifact.
    ///
    /// This is the group size used for modules not listed in the overrides.
    /// Individual overrides may specify a different group size.
    pub const fn default_group_size(&self) -> u32 {
        self.group_size
    }

    /// Returns the default quantization bit width declared by the artifact.
    ///
    /// This is the bit width used for modules not listed in the overrides.
    /// Individual overrides may specify a different bit width.
    pub const fn default_bits(&self) -> u32 {
        self.bits
    }

    /// Validates the quantization config and returns a fully resolved map of
    /// module name to quantization profile (bits + group_size).
    ///
    /// For modules not listed in overrides, the default `(bits, group_size)`
    /// is used. Supports explicit all-module overrides with bits=4
    /// and sparse overrides with default bits=6.
    pub fn validate(
        &self,
        config_source: &impl QuantizationConfigSource,
        feed_forward_architecture: Qwen3_5FeedForwardArchitecture,
    ) -> Result<BTreeMap<String, ModuleQuantizationProfile>, Qwen3_5ConfigError> {
        validate_exact_value("quantization.mode", &self.mode, EXPECTED_QUANTIZATION_MODE)?;

        if !is_mlx_affine_quantization_bit_width_supported(self.bits) {
            return Err(Qwen3_5ConfigError::InvalidConfigValueDynamic {
                description: format!(
                    "quantization.bits must be supported by MLX affine quantization, got {}",
                    self.bits
                ),
            });
        }

        if !is_mlx_affine_quantization_group_size_supported(self.group_size) {
            return Err(Qwen3_5ConfigError::InvalidConfigValueDynamic {
                description: format!(
                    "quantization.group_size must be supported by MLX affine quantization, got {}",
                    self.group_size
                ),
            });
        }

        // Validate and canonicalize each override. Some MLX producers (such as
        // Unsloth) key text overrides as `model.*` / `lm_head` even when shard
        // tensors live under `language_model.*`; canonicalizing here lets every
        // downstream lookup use the single `language_model.*` namespace.
        let canonical_overrides = self.validated_canonical_overrides()?;

        // Build the fully resolved module profile map.
        // Uniform layout (bits=4): all modules are explicit overrides.
        // Sparse layout (bits=6): overrides specify modules that differ from default.
        let default_profile = ModuleQuantizationProfile::affine(self.bits, self.group_size);
        let mut all_module_names =
            expected_quantized_module_names(config_source, feed_forward_architecture);
        // The override map may also carry explicitly quantized vision modules.
        // Their geometry belongs to the vision configuration, but their codec
        // descriptors still need to survive text-config parsing for the vision
        // tensor contract and weight loader.
        all_module_names.extend(canonical_overrides.keys().cloned());
        all_module_names.sort_unstable();
        all_module_names.dedup();
        let mut quantized_module_profiles = BTreeMap::new();
        for module_name in all_module_names {
            let module_profile = match canonical_overrides.get(&module_name) {
                Some(MlxWeightOverrideEntry::Affine { bits, group_size }) => {
                    ModuleQuantizationProfile::affine(*bits, *group_size)
                }
                // A `false` flag marks native floating-point storage — the
                // same bits=0 convention the shard-index resolver produces.
                Some(MlxWeightOverrideEntry::LoaderFlag(false)) => {
                    ModuleQuantizationProfile::unquantized()
                }
                // A `true` flag defers to the document defaults, exactly
                // like an unlisted module.
                Some(MlxWeightOverrideEntry::LoaderFlag(true)) | None => default_profile,
            };
            quantized_module_profiles.insert(module_name, module_profile);
        }

        Ok(quantized_module_profiles)
    }

    fn validated_canonical_overrides(
        &self,
    ) -> Result<BTreeMap<String, &MlxWeightOverrideEntry>, Qwen3_5ConfigError> {
        let mut canonical_overrides = BTreeMap::new();
        for (module_name, weight_override) in &self.module_overrides {
            validate_weight_override(module_name, weight_override)?;
            let canonical_name = canonical_override_module_name(module_name);
            if let Some(existing_override) =
                canonical_overrides.insert(canonical_name.clone(), weight_override)
                && existing_override != weight_override
            {
                return Err(Qwen3_5ConfigError::InvalidConfigValueDynamic {
                    description: format!(
                        "conflicting quantization module overrides for `{canonical_name}`"
                    ),
                });
            }
        }
        Ok(canonical_overrides)
    }
}

fn validate_weight_override(
    module_name: &str,
    weight_override: &MlxWeightOverrideEntry,
) -> Result<(), Qwen3_5ConfigError> {
    let MlxWeightOverrideEntry::Affine { bits, group_size } = weight_override else {
        return Ok(());
    };
    if !is_mlx_affine_quantization_bit_width_supported(*bits) {
        return Err(Qwen3_5ConfigError::UnsupportedQuantizationOverrideBits {
            module_name: module_name.to_owned(),
            actual_value: *bits,
        });
    }
    if !is_mlx_affine_quantization_group_size_supported(*group_size) {
        return Err(Qwen3_5ConfigError::InvalidConfigValueDynamic {
            description: format!(
                "quantization module override '{module_name}' group_size is not supported by MLX affine quantization: {}",
                group_size
            ),
        });
    }
    Ok(())
}

/// Canonicalizes non-canonical MLX/Hugging Face quantization override keys to
/// the executable `language_model.*` / `vision_tower.*` layout, matching
/// `UNIFIED_TO_CANONICAL_PREFIXES` in `shard_index.rs` (longest prefix first).
fn canonical_override_module_name(module_name: &str) -> String {
    const PREFIX_REWRITES: [(&str, &str); 4] = [
        ("model.language_model.", "language_model.model."),
        ("model.visual.", "vision_tower."),
        ("model.vision_tower.", "vision_tower."),
        ("model.layers.", "language_model.model.layers."),
    ];
    for (legacy_prefix, canonical_prefix) in PREFIX_REWRITES {
        if let Some(remainder) = module_name.strip_prefix(legacy_prefix) {
            return format!("{canonical_prefix}{remainder}");
        }
    }
    const BARE_TEXT_MODULES: [&str; 4] = [
        "lm_head",
        "model.embed_tokens",
        "model.norm",
        "model.hyper_connection_mixer",
    ];
    for bare_module in BARE_TEXT_MODULES {
        if module_name == bare_module
            || module_name
                .strip_prefix(bare_module)
                .is_some_and(|remainder| remainder.starts_with('.'))
        {
            return format!("language_model.{module_name}");
        }
    }
    module_name.to_owned()
}

fn expected_quantized_module_names(
    config_source: &impl QuantizationConfigSource,
    feed_forward_architecture: Qwen3_5FeedForwardArchitecture,
) -> Vec<String> {
    let layer_count = config_source.layer_count() as usize;
    let mut quantized_module_names = Vec::new();
    for decoder_layer_index in 0..layer_count {
        let layer_prefix = format!("language_model.model.layers.{decoder_layer_index}");
        if config_source.decoder_layer_is_full_attention(decoder_layer_index) {
            for projection_name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                quantized_module_names.push(format!("{layer_prefix}.self_attn.{projection_name}"));
            }
        } else {
            for projection_name in [
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
            ] {
                quantized_module_names
                    .push(format!("{layer_prefix}.linear_attn.{projection_name}"));
            }
        }
        let mlp_module_suffixes: &[&str] = match feed_forward_architecture {
            Qwen3_5FeedForwardArchitecture::Dense => {
                &["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
            }
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts => &[
                "mlp.gate",
                "mlp.switch_mlp.gate_proj",
                "mlp.switch_mlp.up_proj",
                "mlp.switch_mlp.down_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
                "mlp.shared_expert_gate",
            ],
        };
        for module_suffix in mlp_module_suffixes {
            quantized_module_names.push(format!("{layer_prefix}.{module_suffix}"));
        }
    }
    quantized_module_names.push("language_model.model.embed_tokens".to_owned());
    quantized_module_names.push("language_model.lm_head".to_owned());
    quantized_module_names
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod document_tests;
