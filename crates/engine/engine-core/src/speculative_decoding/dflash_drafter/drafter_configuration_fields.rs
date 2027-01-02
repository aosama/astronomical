//! Reading single fields of a drafter's `config.json`: each reader names the
//! field it could not read, so a refused checkpoint says exactly why.

use serde_json::Value;

use super::drafter_configuration::{
    DFlashDrafterConfigurationError, DrafterGeneration, DrafterLayerAttention,
    MultiLaneTapIndexing, SelectorSoftcapMode,
};

/// Which schema a drafter `config.json` uses: z-lab's flat document with
/// `dflash_config`, or vLLM Speculators' `speculators_config` with transformer
/// dimensions nested under `transformer_layer_config`.
pub(super) enum ConfigLayout<'doc> {
    ZLab {
        document: &'doc Value,
        dflash: &'doc Value,
    },
    Speculators {
        document: &'doc Value,
        transformer: &'doc Value,
    },
}

impl<'doc> ConfigLayout<'doc> {
    pub(super) fn model_container(&self) -> &'doc Value {
        match self {
            Self::ZLab { document, .. } => document,
            Self::Speculators { transformer, .. } => transformer,
        }
    }

    pub(super) fn drafting_container(&self) -> &'doc Value {
        match self {
            Self::ZLab { dflash, .. } => dflash,
            Self::Speculators { document, .. } => document,
        }
    }

    pub(super) fn tap_layer_field(&self) -> &'static str {
        match self {
            Self::ZLab { .. } => "target_layer_ids",
            Self::Speculators { .. } => "aux_hidden_state_layer_ids",
        }
    }

    pub(super) fn multi_lane_tap_indexing(&self) -> MultiLaneTapIndexing {
        match self {
            Self::ZLab { .. } => MultiLaneTapIndexing::PostLayer,
            Self::Speculators { .. } => MultiLaneTapIndexing::PreLayer,
        }
    }
}

pub(super) fn resolve_config_layout(
    document: &Value,
    generation: DrafterGeneration,
) -> Result<ConfigLayout<'_>, DFlashDrafterConfigurationError> {
    if let Some(dflash) = document.get("dflash_config") {
        return Ok(ConfigLayout::ZLab { document, dflash });
    }
    if document.get("speculators_config").is_none() {
        return Err(DFlashDrafterConfigurationError::Field {
            field: "dflash_config",
        });
    }
    validate_speculators_algorithm(document, generation)?;
    let transformer = document
        .get("transformer_layer_config")
        .filter(|value| value.is_object())
        .ok_or(DFlashDrafterConfigurationError::Field {
            field: "transformer_layer_config",
        })?;
    Ok(ConfigLayout::Speculators {
        document,
        transformer,
    })
}

fn validate_speculators_algorithm(
    document: &Value,
    generation: DrafterGeneration,
) -> Result<(), DFlashDrafterConfigurationError> {
    let algorithm =
        speculators_algorithm(document).ok_or(DFlashDrafterConfigurationError::Field {
            field: "speculators_config.algorithm",
        })?;
    let expected_algorithm = match generation {
        DrafterGeneration::DFlash => SPECULATORS_DFLASH_ALGORITHM,
        DrafterGeneration::DFlash2 => SPECULATORS_DFLASH2_ALGORITHM,
    };
    if !matches!(
        algorithm,
        SPECULATORS_DFLASH_ALGORITHM | SPECULATORS_DFLASH2_ALGORITHM
    ) {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "speculators_config.algorithm",
        });
    }
    if algorithm != expected_algorithm {
        return Err(DFlashDrafterConfigurationError::Inconsistent {
            description: format!(
                "speculators_config.algorithm `{algorithm}` conflicts with `{expected_algorithm}` architecture"
            ),
        });
    }
    Ok(())
}

const DFLASH_ARCHITECTURE: &str = "DFlashDraftModel";
const DFLASH2_ARCHITECTURE: &str = "DFlash2DraftModel";
const SEMIAR_DFLASH2_ARCHITECTURE: &str = "SemiARBlockCausalDFlash2";
pub(super) const SPECULATORS_DFLASH_ALGORITHM: &str = "dflash";
pub(super) const SPECULATORS_DFLASH2_ALGORITHM: &str = "dflash2";

pub(super) fn is_semi_ar_block_causal(document: &Value) -> bool {
    if document.get("architecture").and_then(Value::as_str) == Some(SEMIAR_DFLASH2_ARCHITECTURE) {
        return true;
    }
    document
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|architectures| {
            architectures
                .iter()
                .any(|entry| entry.as_str() == Some(SEMIAR_DFLASH2_ARCHITECTURE))
        })
}

pub(super) fn bypass_slot0_selector(document: &Value) -> bool {
    document
        .get("temet_v8_config")
        .and_then(|section| section.get("bypass_slot0_selector"))
        .or_else(|| document.get("bypass_slot0_selector"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

pub(super) fn semi_ar_block_count(document: &Value, is_semi_ar: bool) -> usize {
    if !is_semi_ar {
        return 1;
    }
    let declared = document
        .get("dflash_config")
        .and_then(|section| section.get("train_num_blocks"))
        .or_else(|| document.get("train_num_blocks"))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(3);
    declared.clamp(1, 3)
}

/// True when `document` declares a DFlash or DFlash2 configuration in either
/// z-lab's `dflash_config` layout or vLLM Speculators' `speculators_config`
/// layout.
pub(super) fn is_dflash_configuration_document(document: &Value) -> bool {
    document.get("dflash_config").is_some()
        || speculators_algorithm(document).is_some_and(|algorithm| {
            matches!(
                algorithm,
                SPECULATORS_DFLASH_ALGORITHM | SPECULATORS_DFLASH2_ALGORITHM
            )
        })
}

pub(super) fn speculators_algorithm(document: &Value) -> Option<&str> {
    document
        .get("speculators_config")
        .and_then(|speculators| speculators.get("algorithm"))
        .and_then(Value::as_str)
}

/// The generation `architectures` declares. DFlash2 wins when both appear,
/// as in the reference loader, which checks for DFlash2 alone.
pub(super) fn read_generation(
    document: &Value,
) -> Result<DrafterGeneration, DFlashDrafterConfigurationError> {
    if is_semi_ar_block_causal(document) {
        return Ok(DrafterGeneration::DFlash2);
    }
    let mut declares_dflash = false;
    let architectures = document.get("architectures").and_then(Value::as_array);
    for architecture in architectures.into_iter().flatten() {
        match architecture.as_str() {
            Some(DFLASH2_ARCHITECTURE) => return Ok(DrafterGeneration::DFlash2),
            Some(DFLASH_ARCHITECTURE) => declares_dflash = true,
            _ => {}
        }
    }
    if declares_dflash {
        Ok(DrafterGeneration::DFlash)
    } else {
        Err(DFlashDrafterConfigurationError::Architecture)
    }
}

/// The reference model supports these, but the published drafters leave them
/// at their identity values; a checkpoint that changes one must not be served
/// with the wrong arithmetic.
pub(super) fn refuse_unimplemented_fields(
    model_container: &Value,
    drafting_container: &Value,
) -> Result<(), DFlashDrafterConfigurationError> {
    if is_set_beyond_identity(Some(drafting_container), "input_embedding_scale", 1.0) {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "input_embedding_scale",
        });
    }
    if is_set_beyond_identity(Some(drafting_container), "output_multiplier", 1.0) {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "output_multiplier",
        });
    }
    refuse_unimplemented_rope(model_container)
}

/// Optional positive logit softcap (`cap * tanh(x / cap)`). Absent, null, or
/// exact `0.0` disables softcapping; negative or non-finite values fail closed.
pub(super) fn final_logit_softcapping(
    model_container: &Value,
    drafting_container: &Value,
) -> Result<Option<f32>, DFlashDrafterConfigurationError> {
    let raw_value = drafting_container
        .get("final_logit_softcapping")
        .filter(|value| !value.is_null())
        .or_else(|| {
            model_container
                .get("final_logit_softcapping")
                .filter(|value| !value.is_null())
        });
    let Some(raw_value) = raw_value else {
        return Ok(None);
    };
    let parsed = raw_value
        .as_f64()
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or(DFlashDrafterConfigurationError::Field {
            field: "final_logit_softcapping",
        })?;
    if parsed == 0.0 {
        return Ok(None);
    }
    Ok(Some(parsed as f32))
}

/// Selector softcap placement (`before_correction` default, or `after_correction`).
pub(super) fn selector_softcap_mode(
    drafting_container: &Value,
) -> Result<SelectorSoftcapMode, DFlashDrafterConfigurationError> {
    match drafting_container.get("selector_softcap_mode") {
        None | Some(Value::Null) => Ok(SelectorSoftcapMode::BeforeCorrection),
        Some(value) => match value.as_str() {
            Some("before_correction") => Ok(SelectorSoftcapMode::BeforeCorrection),
            Some("after_correction") => Ok(SelectorSoftcapMode::AfterCorrection),
            _ => Err(DFlashDrafterConfigurationError::Unsupported {
                field: "selector_softcap_mode",
            }),
        },
    }
}

fn refuse_unimplemented_rope(
    model_container: &Value,
) -> Result<(), DFlashDrafterConfigurationError> {
    let rope = model_container
        .get("rope_parameters")
        .or_else(|| model_container.get("rope_scaling"));
    let rope_type = rope
        .and_then(|rope| rope.get("rope_type"))
        .and_then(Value::as_str);
    if rope_type.is_some_and(|rope_type| rope_type != "default") {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "rope_parameters.rope_type",
        });
    }
    if is_set_beyond_identity(rope, "partial_rotary_factor", 1.0) {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "rope_parameters.partial_rotary_factor",
        });
    }
    Ok(())
}

/// True when `field` is present with a value other than its identity; an
/// absent field or JSON null means the identity.
fn is_set_beyond_identity(container: Option<&Value>, field: &str, identity: f64) -> bool {
    match container
        .and_then(|object| object.get(field))
        .and_then(Value::as_f64)
    {
        Some(value) => value != identity,
        None => false,
    }
}

pub(super) fn rope_theta(document: &Value) -> Result<f32, DFlashDrafterConfigurationError> {
    document
        .get("rope_parameters")
        .and_then(|rope| rope.get("rope_theta"))
        .or_else(|| document.get("rope_theta"))
        .and_then(Value::as_f64)
        .map(|theta| theta as f32)
        .ok_or(DFlashDrafterConfigurationError::Field {
            field: "rope_parameters.rope_theta",
        })
}

pub(super) fn layer_attention(
    document: &Value,
    layer_count: i32,
    is_semi_ar: bool,
) -> Result<Vec<DrafterLayerAttention>, DFlashDrafterConfigurationError> {
    let field = DFlashDrafterConfigurationError::Field {
        field: "layer_types",
    };
    let Some(layer_types) = document.get("layer_types").and_then(Value::as_array) else {
        if is_semi_ar && layer_count > 0 && document.get("sliding_window").is_some() {
            return Ok(vec![
                DrafterLayerAttention::SlidingWindow;
                layer_count as usize
            ]);
        }
        return Err(field);
    };
    let mut attention_kinds = Vec::with_capacity(layer_types.len());
    for layer_type in layer_types {
        attention_kinds.push(match layer_type.as_str() {
            Some("sliding_attention") => DrafterLayerAttention::SlidingWindow,
            Some("full_attention") => DrafterLayerAttention::Full,
            _ => return Err(field),
        });
    }
    Ok(attention_kinds)
}

pub(super) fn integer(
    container: &Value,
    field: &'static str,
) -> Result<i32, DFlashDrafterConfigurationError> {
    container
        .get(field)
        .and_then(Value::as_i64)
        .and_then(|value| i32::try_from(value).ok())
        .filter(|value| *value >= 0)
        .ok_or(DFlashDrafterConfigurationError::Field { field })
}

/// Non-negative integer when present and non-null; `None` when absent or
/// JSON null (as in SpecForge's `num_target_layers: null` exports). Malformed
/// non-null values still fail closed.
pub(super) fn optional_integer(
    container: &Value,
    field: &'static str,
) -> Result<Option<i32>, DFlashDrafterConfigurationError> {
    match container.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .and_then(|parsed| i32::try_from(parsed).ok())
            .filter(|parsed| *parsed >= 0)
            .map(Some)
            .ok_or(DFlashDrafterConfigurationError::Field { field }),
    }
}

pub(super) fn number(
    container: &Value,
    field: &'static str,
) -> Result<f64, DFlashDrafterConfigurationError> {
    container
        .get(field)
        .and_then(Value::as_f64)
        .ok_or(DFlashDrafterConfigurationError::Field { field })
}

pub(super) fn integer_list(
    container: &Value,
    field: &'static str,
) -> Result<Vec<i32>, DFlashDrafterConfigurationError> {
    let malformed = DFlashDrafterConfigurationError::Field { field };
    let values = container
        .get(field)
        .and_then(Value::as_array)
        .ok_or(malformed.clone())?;
    let mut integers = Vec::with_capacity(values.len());
    for value in values {
        integers.push(
            value
                .as_i64()
                .and_then(|integer| i32::try_from(integer).ok())
                .ok_or(malformed.clone())?,
        );
    }
    Ok(integers)
}
