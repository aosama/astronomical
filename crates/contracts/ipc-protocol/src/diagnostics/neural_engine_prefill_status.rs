//! What the loaded model's Neural Engine prefill is actually doing.

use serde::{Deserialize, Serialize};

/// Reported from what happened to the loaded model's programs, so a user who enabled
/// the setting can see whether it took effect and, if not, why serving stayed on the
/// GPU. What a request learns about the programs, a failure or that they run slower than
/// the GPU alone, changes this once that request has ended.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum NeuralEnginePrefillStatus {
    Off,
    /// The model is already serving on the GPU while its programs are prepared
    /// beside it. Counts every program of the set, so a reader sees one figure
    /// rise to its total instead of a count that restarts per program family.
    Preparing {
        completed_program_count: u32,
        total_program_count: u32,
        elapsed_ms: u64,
        /// Absent until one program has finished, because there is no rate to
        /// extrapolate from before that. A hint for a person, never a deadline.
        estimated_remaining_ms: Option<u64>,
        /// Every program is built and the set is waiting for a pause in requests, so its
        /// memory can be read with the GPU idle.
        #[serde(default)]
        is_waiting_to_measure: bool,
    },
    Active {
        layer_program_count: u32,
        neural_engine_tokens_per_chunk: u32,
        chunk_token_count: u32,
        measured_memory_bytes: u64,
        /// How fast prefill ran beside the GPU alone on this model's own prompts, where
        /// 118 means 1.18 times. Absent until enough long prompts have been compared.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        measured_speed_percent: Option<u32>,
    },
    /// Hybrid Qwen text-prefill Thermal Offload Mode (#3661): offloads dense
    /// projections such as `Mixer OUT` (`4,096 -> 2,048`) to the Apple Neural
    /// Engine across full tiles while the GPU rests idle, keeping GPU weights
    /// intact for decode, DFlash2 verify, and short tails.
    ThermalOffload {
        /// Identifier of the active ANE slice (e.g. `"mixer_out"`).
        slice_name: String,
        /// Total decoder layers offloaded by this package (e.g. `40`).
        layer_count: u32,
        /// Number of layer functions currently loaded in memory.
        loaded_layer_count: u32,
        /// Fixed spatial tile width executed on ANE (e.g. `512`).
        tile_token_count: u32,
        /// Weight encoding baked into the package (`"pre_scaled_w8a8"`, `"dyn_w8"`, `"fp16"`).
        weight_encoding: String,
        /// Approximate percentage of text-prefill FLOPs offloaded to ANE (e.g. `12` for 11.7%).
        prefill_flops_share_percent: u32,
        /// Weight blob size in bytes (`1 GB = 2^30`).
        weight_payload_bytes: u64,
        /// Cumulative prompt tokens whose `Mixer OUT` tiles ran on ANE since load.
        offloaded_tokens_count: u64,
        /// Cumulative ANE compute time in milliseconds (GPU cooling/rest windows) since load.
        total_ane_predict_ms: u64,
    },
    /// Hybrid Qwen dual-engine Concurrent Overlap Mode (#3662): executes
    /// pre-baked FP16 `Shared Expert` (40L) and `PreScaledW8A8` GDN `in_proj_z`
    /// (30L) concurrently on ANE behind GPU routed MoE and DeltaNet recurrence
    /// (`<= 70` ANE slots < 90) for a net prefill speedup with zero decode overhead.
    ConcurrentOverlap {
        /// Active slice summary (`"shared_expert+in_proj_z"` or `"shared_expert"`).
        slice_name: String,
        /// Total ANE layer functions bound across active slices (`70` or `40`).
        layer_count: u32,
        /// Number of layer functions currently loaded in memory.
        loaded_layer_count: u32,
        /// Fixed spatial tile width executed on ANE (e.g. `512`).
        tile_token_count: u32,
        /// Weight encoding summary (`"fp16+pre_scaled_w8a8"` or `"fp16"`).
        weight_encoding: String,
        /// Approximate percentage of text-prefill FLOPs executed concurrently on ANE.
        prefill_flops_share_percent: u32,
        /// Combined active ANE weight payload size in bytes (`1 GB = 2^30`).
        weight_payload_bytes: u64,
        /// Cumulative prompt tokens executed concurrently on ANE since load.
        offloaded_tokens_count: u64,
        /// Cumulative ANE compute time in milliseconds since load.
        total_ane_predict_ms: u64,
    },
    /// Enabled but not running. `reason` is bounded and carries no local path.
    Unavailable {
        reason: String,
    },
}

#[cfg(test)]
#[path = "neural_engine_prefill_status_tests.rs"]
mod tests;
