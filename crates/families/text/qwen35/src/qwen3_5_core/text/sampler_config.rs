#[cfg(test)]
mod tests;

use serde::Deserialize;

/// Sampler tuning parameters specific to a Qwen3.5 model instance.
///
/// These parameters control the top-k sampling strategy used during text
/// generation. Different model instances may require different top-k values
/// for optimal output quality.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen3_5SamplerConfig {
    /// The model's default sampling temperature expressed in thousandths.
    pub temperature_thousandths: u16,
    /// The model's default nucleus-sampling probability expressed in thousandths.
    pub top_p_thousandths: u16,
    /// The model's default repetition penalty expressed in thousandths.
    /// 1,000 (1.0) is the neutral identity that dampens nothing.
    pub repetition_penalty_thousandths: u16,
    /// The model top-k value for sampling. Must match the value used
    /// during model training and evaluation.
    pub model_top_k: i32,
}

/// Recommended default sampling temperature (`0.7`) for Qwen4-MoE checkpoints.
///
/// Upstream Qwen4 exports serialize Hugging Face Transformers' stock constructor
/// default (`"temperature": 1.0`) in `generation_config.json`, which degrades both
/// coding/tool-call determinism and speculative acceptance (DFlash2 and MTP) when
/// callers omit `temperature`. Checkpoints that explicitly author a non-1.0 value
/// (such as `0.0` or `0.6`) keep their authored temperature, and explicit request
/// or `config.json` settings still override this default.
pub const QWEN4_DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 700;

/// Discovers the sampler configuration from a model's `generation_config.json` bytes.
///
/// If a model has no valid generation configuration, product defaults are used.
pub fn discover_sampler_config(generation_config_bytes: Option<&[u8]>) -> Qwen3_5SamplerConfig {
    let model_generation_configuration = generation_config_bytes
        .and_then(|bytes| serde_json::from_slice::<GenerationConfig>(bytes).ok())
        .unwrap_or_default();
    Qwen3_5SamplerConfig {
        // Temperature zero is a valid model-provided highest-logit policy. Keep it distinct from an
        // absent or malformed field, which alone falls back to Astronomical's product default.
        temperature_thousandths: decimal_thousandths(
            model_generation_configuration.temperature,
            1_000,
            0,
            u16::MAX,
        ),
        top_p_thousandths: decimal_thousandths(model_generation_configuration.top_p, 950, 1, 1_000),
        // The neutral fallback keeps every artifact without an authored penalty
        // sampling exactly as before; the config layer may still override it.
        repetition_penalty_thousandths: repetition_penalty_thousandths(
            model_generation_configuration.repetition_penalty,
        ),
        model_top_k: model_generation_configuration
            .top_k
            .filter(|configured_top_k| *configured_top_k > 0)
            .unwrap_or(20),
    }
}

/// Discovers the sampler configuration for a Qwen4-MoE checkpoint, replacing an
/// absent or stock `1.0` artifact temperature with [`QWEN4_DEFAULT_TEMPERATURE_THOUSANDTHS`]
/// (`0.7`) while preserving any explicitly tuned non-1.0 artifact temperature.
pub fn discover_qwen4_sampler_config(
    generation_config_bytes: Option<&[u8]>,
) -> Qwen3_5SamplerConfig {
    let mut sampler_config = discover_sampler_config(generation_config_bytes);
    if sampler_config.temperature_thousandths == 1_000 {
        sampler_config.temperature_thousandths = QWEN4_DEFAULT_TEMPERATURE_THOUSANDTHS;
    }
    sampler_config
}

/// Resolves an artifact-authored repetition penalty into thousandths.
///
/// Valid penalties span [1.0, 2.0]: below 1.0 rewards repetition, and values
/// beyond 2.0 are pathological. Anything absent, malformed, or out of range
/// falls back to the neutral identity so one bad artifact field cannot change
/// the sampling distribution.
fn repetition_penalty_thousandths(configured_repetition_penalty: Option<f64>) -> u16 {
    configured_repetition_penalty
        .filter(|repetition_penalty| {
            repetition_penalty.is_finite() && (1.0..=2.0).contains(repetition_penalty)
        })
        .and_then(|repetition_penalty| {
            let scaled_thousandths = (repetition_penalty * 1_000.0).round();
            u16::try_from(scaled_thousandths as i64).ok()
        })
        .unwrap_or(1_000)
}

fn decimal_thousandths(
    configured_probability_or_temperature: Option<f64>,
    fallback_thousandths: u16,
    minimum_thousandths: u16,
    maximum_thousandths: u16,
) -> u16 {
    configured_probability_or_temperature
        .filter(|probability_or_temperature| {
            probability_or_temperature.is_finite() && *probability_or_temperature >= 0.0
        })
        .and_then(|probability_or_temperature| {
            let scaled_thousandths = (probability_or_temperature * 1_000.0).round();
            (scaled_thousandths >= f64::from(minimum_thousandths)
                && scaled_thousandths <= f64::from(maximum_thousandths))
            .then_some(scaled_thousandths as u16)
        })
        .unwrap_or(fallback_thousandths)
}

#[derive(Default, Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
}
