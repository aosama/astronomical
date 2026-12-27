//! Which engine a Qwen3.5 text model starts on (issue #2585).
//!
//! Every text model starts on the unified streaming engine. Startup first
//! derives a pre-load placement seed through the memory governor's own
//! accounts (zero working buffers before probing) to pick the initial probe
//! chunk size, and then reconciles the final startup placement and prompt
//! chunk from the live memory governor once layer working buffers have been
//! probed and optional accelerators loaded (issue #2679).

use memory_policy::ledger::ModelMemoryShape;

use crate::{
    EnginePlacement, Qwen3_5MemoryGeometryError, model_memory_geometry_from_validated_artifact,
};

use super::qwen3_5_model_startup_error::Qwen3_5ModelStartupError;

/// How the text engine, which serves every text model, starts for a model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EngineStart {
    /// The memory governor found room for the whole model, so prompts are
    /// read in the in-memory chunk size.
    pub(crate) holds_whole_model: bool,
    /// The model routes each token through a few of many experts, which is
    /// what makes a wider in-memory prompt chunk pay on an M5 or newer.
    pub(crate) has_routed_experts: bool,
}

/// Architecture flags carried into engine loading so post-probe placement
/// reconciliation applies the exact same chunk rules as pre-load selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ModelChunkArchitecture {
    pub(crate) keeps_the_streaming_chunk_size: bool,
    pub(crate) has_routed_experts: bool,
}

/// Every text model is served by the engine, which keeps in memory what fits
/// and streams the rest (issue #2585). Pre-load selection produces an initial
/// placement seed from the memory governor's own ledger accounts (without the
/// retired gate/up-fusion reserve, issue #2679); post-load reconciliation
/// replaces it with the live probed governor placement before readiness.
pub(super) fn select_qwen3_5_engine_from_artifact(
    validated_artifact: &crate::ValidatedQwen3_5Artifact,
    model_directory_path: &std::path::Path,
    active_memory_limit_bytes: usize,
) -> Result<(EngineStart, EnginePlacement, ModelChunkArchitecture), Qwen3_5ModelStartupError> {
    let geometry_placement = select_qwen3_5_engine_from_artifact_geometry(
        validated_artifact,
        model_directory_path,
        active_memory_limit_bytes,
    )?;
    let model_config = validated_artifact.config();
    // Only Flash-Next (105 GB) keeps the streaming chunk size unconditionally;
    // smaller Qwen4-MoE models that fit resident in RAM use the in-memory chunk size.
    let keeps_the_streaming_chunk_size =
        model_config
            .qwen4_exp_architecture()
            .is_some_and(|architecture| {
                architecture.variant
                    == crate::qwen3_5_core::configuration::Qwen4ArchitectureVariant::FlashNext
            });
    let has_routed_experts = model_config.feed_forward_architecture()
        == crate::Qwen3_5FeedForwardArchitecture::MixtureOfExperts;
    let (engine_start, engine_placement) = engine_start_choice(
        geometry_placement,
        keeps_the_streaming_chunk_size,
        has_routed_experts,
    );
    Ok((
        engine_start,
        engine_placement,
        ModelChunkArchitecture {
            keeps_the_streaming_chunk_size,
            has_routed_experts,
        },
    ))
}

/// How the engine starts for a model placed by the memory governor.
///
/// A model the limit holds whole reads prompts in the in-memory chunk size.
/// Qwen3.8-Flash-Next keeps the streaming chunk size even when its experts
/// would fit, as it always has (issue #2533).
pub(crate) fn engine_start_choice(
    geometry_placement: EnginePlacement,
    keeps_the_streaming_chunk_size: bool,
    has_routed_experts: bool,
) -> (EngineStart, EnginePlacement) {
    (
        EngineStart {
            holds_whole_model: geometry_placement.holds_whole_model()
                && !keeps_the_streaming_chunk_size,
            has_routed_experts,
        },
        geometry_placement,
    )
}

fn select_qwen3_5_engine_from_artifact_geometry(
    validated_artifact: &crate::ValidatedQwen3_5Artifact,
    model_directory_path: &std::path::Path,
    active_memory_limit_bytes: usize,
) -> Result<EnginePlacement, Qwen3_5ModelStartupError> {
    let model_geometry = match model_memory_geometry_from_validated_artifact(
        validated_artifact,
        model_directory_path,
    ) {
        Ok(geometry) => geometry,
        Err(Qwen3_5MemoryGeometryError::NotSparseMixtureOfExperts) => {
            return super::qwen3_5_dense_engine_placement::place_dense_artifact(
                validated_artifact,
                model_directory_path,
                active_memory_limit_bytes,
            );
        }
        Err(source) => {
            return Err(Qwen3_5ModelStartupError::ArtifactRamGeometry {
                model_directory: model_directory_path.to_path_buf(),
                source,
            });
        }
    };
    let active_memory_ceiling_bytes = u64::try_from(active_memory_limit_bytes).unwrap_or(u64::MAX);
    let model_shape = ModelMemoryShape {
        core_weight_bytes: model_geometry.model_core_payload_bytes,
        streamable_weight_bytes: model_geometry.complete_expert_payload_bytes,
        reading_prompt_stream_slot_bytes: model_geometry
            .largest_complete_expert_layer_bytes
            .saturating_mul(2),
        writing_reply_stream_slot_bytes: model_geometry.largest_routed_expert_page_bytes,
    };
    let engine_placement =
        EnginePlacement::from_unprobed_governor_limit(active_memory_ceiling_bytes, model_shape);
    tracing::info!(
        model_core_payload_bytes = model_geometry.model_core_payload_bytes,
        complete_expert_payload_bytes = model_geometry.complete_expert_payload_bytes,
        largest_complete_expert_layer_bytes = model_geometry.largest_complete_expert_layer_bytes,
        active_memory_limit_bytes,
        engine_placement = engine_placement.log_label(),
        "Qwen3.5 pre-load startup placement seed (governor accounts)"
    );
    Ok(engine_placement)
}

#[cfg(test)]
#[path = "qwen3_5_engine_selection_tests.rs"]
mod qwen3_5_engine_selection_tests;
