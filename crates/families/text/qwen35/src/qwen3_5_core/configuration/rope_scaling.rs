//! Typed target-only `linear` and `YaRN` RoPE scaling configuration for
//! Qwen 3.5 / Qwen 4 models (issue #3176).
//!
//! Target attention (and Qwen4 sparse indexer Q/K) applies these custom
//! frequency denominators and YaRN attention logit scaling, while the DFlash2
//! drafter keeps its own sliding-window RoPE unscaled (target verification
//! guarantees exactness).

use model_primitives::attention::{
    RopeFrequencyError, compute_linear_rope_frequency_denominators, compute_yarn_mscale,
    compute_yarn_rope_frequency_denominators,
};
use serde::Deserialize;

use super::config_validation::{Qwen3_5ConfigError, deserialize_optional_f32_bits};

/// Standard YaRN beta_fast default (32.0 rotations, Peng et al. 2023).
pub const DEFAULT_YARN_BETA_FAST: f32 = 32.0;
/// Standard YaRN beta_slow default (1.0 rotation, Peng et al. 2023).
pub const DEFAULT_YARN_BETA_SLOW: f32 = 1.0;

/// Raw JSON `rope_scaling` (or inline fields on `rope_parameters`) parsed from
/// a Hugging Face `config.json`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
pub(super) struct RawRopeScalingFields {
    #[serde(rename = "type", alias = "rope_type", default)]
    pub(super) rope_type: Option<String>,
    #[serde(
        rename = "factor",
        default,
        deserialize_with = "deserialize_optional_f32_bits"
    )]
    pub(super) factor: Option<u32>,
    #[serde(default)]
    pub(super) original_max_position_embeddings: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_optional_f32_bits")]
    pub(super) beta_fast: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_optional_f32_bits")]
    pub(super) beta_slow: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_optional_f32_bits")]
    pub(super) mscale: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_optional_f32_bits")]
    pub(super) mscale_all_dim: Option<u32>,
}

/// Validated target-model RoPE scaling contract.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Qwen3_5RopeScaling {
    /// Standard unscaled RoPE (`rope_type == "default"`).
    #[default]
    Default,
    /// Linear Position Interpolation (`denominators = factor * theta^(2i/d)`).
    Linear { factor_bits: u32 },
    /// YaRN blended frequency denominators plus attention logit scaling `t^2`.
    Yarn {
        factor_bits: u32,
        original_max_position_embeddings: u32,
        beta_fast_bits: u32,
        beta_slow_bits: u32,
        mscale_bits: Option<u32>,
        mscale_all_dim_bits: Option<u32>,
    },
}

/// Precomputed target frequency denominators and attention logit scale
/// multiplier (`1.0` for `linear`, `mscale^2` for `yarn`).
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedTargetRopeScaling {
    pub frequency_denominators: Vec<f32>,
    pub attention_logit_scale_multiplier: f32,
}

impl Qwen3_5RopeScaling {
    /// Parses and validates `rope_type` and scaling fields from `rope_scaling`
    /// or `rope_parameters`.
    pub(super) fn from_raw(
        rope_type: &str,
        raw: &RawRopeScalingFields,
        fallback_original_max_pos: u32,
    ) -> Result<Self, Qwen3_5ConfigError> {
        let factor_bits = raw.factor;
        match rope_type {
            "default" => Ok(Self::Default),
            "linear" => {
                let factor =
                    validate_positive_factor("text_config.rope_scaling.factor", factor_bits)?;
                Ok(Self::Linear {
                    factor_bits: factor.to_bits(),
                })
            }
            "yarn" => {
                let factor =
                    validate_positive_factor("text_config.rope_scaling.factor", factor_bits)?;
                let orig_max = raw
                    .original_max_position_embeddings
                    .unwrap_or(fallback_original_max_pos);
                let beta_fast = raw
                    .beta_fast
                    .map(f32::from_bits)
                    .unwrap_or(DEFAULT_YARN_BETA_FAST);
                let beta_slow = raw
                    .beta_slow
                    .map(f32::from_bits)
                    .unwrap_or(DEFAULT_YARN_BETA_SLOW);
                if orig_max == 0
                    || !beta_fast.is_finite()
                    || !beta_slow.is_finite()
                    || beta_slow <= 0.0
                    || beta_fast < beta_slow
                {
                    return Err(Qwen3_5ConfigError::UnexpectedStringValue {
                        field_name: "text_config.rope_scaling",
                        expected_value: "valid positive YaRN original_max_position_embeddings and beta_fast >= beta_slow > 0",
                        actual_value: format!(
                            "orig={orig_max}, beta_fast={beta_fast}, beta_slow={beta_slow}"
                        ),
                    });
                }
                model_primitives::attention::compute_yarn_mscale(
                    f64::from(factor),
                    raw.mscale.map(|bits| f64::from(f32::from_bits(bits))),
                    raw.mscale_all_dim.map(|bits| f64::from(f32::from_bits(bits))),
                )
                .map_err(|_| Qwen3_5ConfigError::UnexpectedStringValue {
                    field_name: "text_config.rope_scaling.mscale",
                    expected_value: "finite YaRN mscale values producing positive attention temperature",
                    actual_value: format!(
                        "mscale={:?}, mscale_all_dim={:?}",
                        raw.mscale.map(f32::from_bits),
                        raw.mscale_all_dim.map(f32::from_bits)
                    ),
                })?;
                Ok(Self::Yarn {
                    factor_bits: factor.to_bits(),
                    original_max_position_embeddings: orig_max,
                    beta_fast_bits: beta_fast.to_bits(),
                    beta_slow_bits: beta_slow.to_bits(),
                    mscale_bits: raw.mscale,
                    mscale_all_dim_bits: raw.mscale_all_dim,
                })
            }
            other => Err(Qwen3_5ConfigError::UnexpectedStringValue {
                field_name: "text_config.rope_parameters.type",
                expected_value: "default, linear, or yarn",
                actual_value: other.to_owned(),
            }),
        }
    }

    /// Canonical string hashed into `astro_ssd_prompt_cache` contracts so
    /// blocks captured under unscaled RoPE are never mixed with scaled RoPE.
    #[must_use]
    pub fn contract_signature(self) -> String {
        match self {
            Self::Default => String::new(),
            Self::Linear { factor_bits } => format!("linear:{factor_bits:08x}"),
            Self::Yarn {
                factor_bits,
                original_max_position_embeddings,
                beta_fast_bits,
                beta_slow_bits,
                mscale_bits,
                mscale_all_dim_bits,
            } => format!(
                "yarn:{factor_bits:08x}:{original_max_position_embeddings}:{beta_fast_bits:08x}:{beta_slow_bits:08x}:{}:{}",
                mscale_bits.map_or_else(|| "none".to_owned(), |b| format!("{b:08x}")),
                mscale_all_dim_bits.map_or_else(|| "none".to_owned(), |b| format!("{b:08x}")),
            ),
        }
    }

    /// Computes MLX `fast.rope` frequency denominators and attention logit
    /// scale multiplier (`None` when [`Self::Default`]).
    pub fn resolve_frequencies_and_attention_scale(
        self,
        theta: f64,
        rotary_dimension: u32,
    ) -> Result<Option<ResolvedTargetRopeScaling>, RopeFrequencyError> {
        match self {
            Self::Default => Ok(None),
            Self::Linear { factor_bits } => {
                let factor = f64::from(f32::from_bits(factor_bits));
                let frequency_denominators =
                    compute_linear_rope_frequency_denominators(theta, rotary_dimension, factor)?;
                Ok(Some(ResolvedTargetRopeScaling {
                    frequency_denominators,
                    attention_logit_scale_multiplier: 1.0,
                }))
            }
            Self::Yarn {
                factor_bits,
                original_max_position_embeddings,
                beta_fast_bits,
                beta_slow_bits,
                mscale_bits,
                mscale_all_dim_bits,
            } => {
                let factor = f64::from(f32::from_bits(factor_bits));
                let beta_fast = f64::from(f32::from_bits(beta_fast_bits));
                let beta_slow = f64::from(f32::from_bits(beta_slow_bits));
                let mscale = mscale_bits.map(|b| f64::from(f32::from_bits(b)));
                let mscale_all_dim = mscale_all_dim_bits.map(|b| f64::from(f32::from_bits(b)));
                let yarn = compute_yarn_rope_frequency_denominators(
                    theta,
                    rotary_dimension,
                    original_max_position_embeddings,
                    factor,
                    beta_fast,
                    beta_slow,
                )?;
                let temperature = compute_yarn_mscale(factor, mscale, mscale_all_dim)?;
                Ok(Some(ResolvedTargetRopeScaling {
                    frequency_denominators: yarn.frequency_denominators().to_vec(),
                    attention_logit_scale_multiplier: temperature * temperature,
                }))
            }
        }
    }
}

fn validate_positive_factor(
    field_name: &'static str,
    factor_bits: Option<u32>,
) -> Result<f32, Qwen3_5ConfigError> {
    let Some(bits) = factor_bits else {
        return Err(Qwen3_5ConfigError::UnexpectedStringValue {
            field_name,
            expected_value: "positive finite factor",
            actual_value: "missing".to_owned(),
        });
    };
    let factor = f32::from_bits(bits);
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Qwen3_5ConfigError::UnexpectedStringValue {
            field_name,
            expected_value: "positive finite factor",
            actual_value: factor.to_string(),
        });
    }
    Ok(factor)
}

#[cfg(test)]
#[path = "rope_scaling_tests.rs"]
mod rope_scaling_tests;
