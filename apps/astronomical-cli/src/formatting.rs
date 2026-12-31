//! Display formatting shared by the CLI verbs.

use ipc_protocol::{
    DraftModelGeneration, DraftModelLocation, DraftModelStatus, NeuralEnginePrefillStatus,
    RequestDraftingStatistics,
};

/// The gigabyte every Astronomical screen and message uses: 2³⁰ bytes, the
/// one Apple means when it describes a Mac's memory. A figure printed here
/// must match the same figure in the menu bar and Observatory, so no message
/// divides by 10⁹.
pub(crate) const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

/// Two decimals with trailing zeros and the trailing dot trimmed, so
/// `1610612736` renders as `1.5` and `2147483648` as `2`.
pub(crate) fn format_gigabytes(size_bytes: u64) -> String {
    let gigabytes = size_bytes as f64 / BYTES_PER_GIGABYTE;
    format!("{gigabytes:.2}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

/// The line `respond` keeps redrawing while it waits for a load, and `status` shows.
pub(crate) const MODEL_LOAD_LINE: &str = "Loading the model";

/// Whether the loaded model drafts, in words a newcomer can read: the drafter
/// guesses words ahead and the model checks a whole guess in one step.
pub(crate) fn render_draft_model(draft_model: &DraftModelStatus) -> String {
    match draft_model {
        DraftModelStatus::None => "none".to_owned(),
        DraftModelStatus::Drafting {
            generation,
            location,
            tree_node_budget,
        } => {
            let generation_name = match generation {
                DraftModelGeneration::Dflash => "DFlash",
                DraftModelGeneration::Dflash2 => "DFlash2",
            };
            let location_words = match location {
                DraftModelLocation::Bundled => "the model's own drafter",
                DraftModelLocation::Library => "a drafter from the model library",
            };
            format!(
                "drafting with {generation_name}, {location_words}; up to {tree_node_budget} guessed words checked per step"
            )
        }
        DraftModelStatus::Unavailable { reason } => format!("not in use: {reason}"),
    }
}

/// What drafting did for the last reply, as a share of the guesses kept,
/// or why drafting was skipped or paused.
pub(crate) fn render_reply_drafting(reply_drafting: &RequestDraftingStatistics) -> String {
    if reply_drafting.round_count == 0
        && let Some(skip_reason) = reply_drafting.skip_reason
    {
        return format!(
            "last reply did not draft: {}",
            skip_reason.human_description()
        );
    }
    let kept_percent = if reply_drafting.drafted_token_count == 0 {
        0
    } else {
        u64::from(reply_drafting.accepted_token_count) * 100
            / u64::from(reply_drafting.drafted_token_count)
    };
    let summary = format!(
        "last reply kept {} of {} guessed words ({kept_percent}%) over {} steps",
        reply_drafting.accepted_token_count,
        reply_drafting.drafted_token_count,
        reply_drafting.round_count
    );
    match reply_drafting.skip_reason {
        Some(skip_reason) => format!("{summary} (paused: {})", skip_reason.human_description()),
        None => summary,
    }
}

/// What the Neural Engine is doing for the loaded model. Nothing for `Off`, so a
/// user who never enabled the setting keeps the usual status lines.
pub(crate) fn render_neural_engine_prefill(
    neural_engine_prefill: &NeuralEnginePrefillStatus,
) -> Option<String> {
    match neural_engine_prefill {
        NeuralEnginePrefillStatus::Off => None,
        NeuralEnginePrefillStatus::Preparing {
            completed_program_count,
            total_program_count,
            estimated_remaining_ms,
            is_waiting_to_measure,
            ..
        } => Some(render_preparing_prefill(
            *completed_program_count,
            *total_program_count,
            *estimated_remaining_ms,
            *is_waiting_to_measure,
        )),
        NeuralEnginePrefillStatus::Active {
            layer_program_count,
            measured_speed_percent,
            ..
        } => Some(render_active_prefill(
            *layer_program_count,
            *measured_speed_percent,
        )),
        NeuralEnginePrefillStatus::ThermalOffload {
            layer_count,
            tile_token_count,
            prefill_flops_share_percent,
            weight_payload_bytes,
            offloaded_tokens_count,
            total_ane_predict_ms,
            ..
        } => Some(render_hybrid_ane_prefill(
            "thermal offload",
            *layer_count,
            *tile_token_count,
            *prefill_flops_share_percent,
            *weight_payload_bytes,
            *offloaded_tokens_count,
            *total_ane_predict_ms,
        )),
        NeuralEnginePrefillStatus::ConcurrentOverlap {
            layer_count,
            tile_token_count,
            prefill_flops_share_percent,
            weight_payload_bytes,
            offloaded_tokens_count,
            total_ane_predict_ms,
            ..
        } => Some(render_hybrid_ane_prefill(
            "concurrent overlap",
            *layer_count,
            *tile_token_count,
            *prefill_flops_share_percent,
            *weight_payload_bytes,
            *offloaded_tokens_count,
            *total_ane_predict_ms,
        )),
        NeuralEnginePrefillStatus::Unavailable { reason } => {
            Some(format!("unavailable, prefill stays on the GPU: {reason}"))
        }
    }
}

fn render_preparing_prefill(
    completed_program_count: u32,
    total_program_count: u32,
    estimated_remaining_ms: Option<u64>,
    is_waiting_to_measure: bool,
) -> String {
    let count_line = if is_waiting_to_measure {
        format!(
            "{total_program_count} programs built, measuring their memory at the next pause in requests; prefill on the GPU until then"
        )
    } else {
        format!(
            "preparing, {completed_program_count}/{total_program_count} programs; prefill on the GPU until ready"
        )
    };
    match estimated_remaining_ms {
        Some(estimated_remaining_ms) if estimated_remaining_ms > 0 => format!(
            "{count_line} (about {} left)",
            render_remaining_time(estimated_remaining_ms)
        ),
        _ => count_line,
    }
}

fn render_active_prefill(layer_program_count: u32, measured_speed_percent: Option<u32>) -> String {
    match measured_speed_percent {
        Some(measured_speed_percent) => format!(
            "engaged, {layer_program_count} layer programs, measured {:.2}x the GPU alone",
            f64::from(measured_speed_percent) / 100.0
        ),
        None => format!(
            "engaged, {layer_program_count} layer programs; comparing with the GPU alone during long prompts"
        ),
    }
}

fn render_hybrid_ane_prefill(
    mode_label: &str,
    layer_count: u32,
    tile_token_count: u32,
    prefill_flops_share_percent: u32,
    weight_payload_bytes: u64,
    offloaded_tokens_count: u64,
    total_ane_predict_ms: u64,
) -> String {
    let size_gb = format_gigabytes(weight_payload_bytes);
    let prefix = format!(
        "{mode_label}, {layer_count} layers ({prefill_flops_share_percent}% prompt math, {size_gb} GB at {tile_token_count}-token tiles)"
    );
    if offloaded_tokens_count > 0 {
        format!(
            "{prefix}; {offloaded_tokens_count} tokens on Neural Engine ({total_ane_predict_ms} ms)"
        )
    } else {
        format!("{prefix}; ready for prompts of {tile_token_count}+ tokens")
    }
}

/// Rounded up, so the last moments of a preparation never claim "0 s left".
fn render_remaining_time(remaining_ms: u64) -> String {
    let remaining_seconds = remaining_ms.div_ceil(1000);
    if remaining_seconds < 60 {
        return format!("{remaining_seconds} s");
    }
    format!(
        "{} min {} s",
        remaining_seconds / 60,
        remaining_seconds % 60
    )
}

#[cfg(test)]
#[path = "formatting_tests.rs"]
mod tests;

/// "2nd", "3rd", "11th": a place in the download line as people say it.
pub(crate) fn ordinal_place(place: usize) -> String {
    let suffix = match (place % 10, place % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{place}{suffix}")
}
