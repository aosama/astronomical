//! Shared translation from validated REST reasoning-effort labels into worker
//! IPC `ReasoningEffort` values, consumed by both the OpenAI-compatible and
//! Anthropic Messages translators.

use ipc_protocol::ReasoningEffort;
use rest_contract::ThinkingEffort;

#[must_use]
pub(crate) const fn translate_reasoning_effort(thinking_effort: ThinkingEffort) -> ReasoningEffort {
    match thinking_effort {
        ThinkingEffort::Off => ReasoningEffort::Off,
        ThinkingEffort::Low => ReasoningEffort::Low,
        ThinkingEffort::High => ReasoningEffort::High,
        ThinkingEffort::Xhigh => ReasoningEffort::Xhigh,
    }
}

/// Converts an optional floating-point sampling control into exact thousandths
/// for the integer IPC representation, returning the offending value on
/// precision loss or overflow.
pub(crate) fn translate_sampling_thousandths(
    sampling_parameter: Option<f32>,
) -> Result<Option<u16>, f32> {
    let Some(sampling_parameter) = sampling_parameter else {
        return Ok(None);
    };
    let scaled_sampling_parameter = sampling_parameter * 1_000.0;
    let rounded_sampling_parameter = scaled_sampling_parameter.round();
    if (scaled_sampling_parameter - rounded_sampling_parameter).abs() > 0.000_1 {
        return Err(sampling_parameter);
    }
    u16::try_from(rounded_sampling_parameter as u32)
        .map(Some)
        .map_err(|_| sampling_parameter)
}
