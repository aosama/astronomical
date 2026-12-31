//! A dense Qwen3.5 backbone loaded to be read, not sampled from: what Kev and
//! Clef share.
//!
//! A folder written by a whole-model training also holds
//! `decision_adapters.safetensors`: add-ons for the backbone's dense
//! projections, checked against the loaded layers and put in force for
//! every forward pass. A folder without the file serves the shipped
//! backbone exactly.

use std::path::Path;
use std::rc::Rc;

use decision_contract::DecisionFailure;
use mlx_bridge::MlxArray;
use model_primitives::gated_delta::differentiable_gated_delta::DifferentiableGatedDelta;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use text_generation::RequestDecoderStateStack;

use crate::decision_models::decision_adapters::{
    check_adapter_targets, read_decision_adapters, unusable_adapters, upload_decision_adapters,
};
use crate::dense_backbone::{DenseLayerAdditions, DenseQwenModel};

/// The `astro_decoder_state_cache` KV growth step used for decision readouts.
const FULL_ATTENTION_KV_GROWTH_TOKENS: u32 = 256;
/// Context is prefilled in runs of this many tokens, bounding the forward's
/// workspace however long the context is.
pub const PREFILL_CHUNK_TOKENS: usize = 2_048;

/// One loaded backbone.
pub struct QwenDecisionBackbone {
    pub model: DenseQwenModel,
    /// Whether the folder's add-ons are in force.
    pub has_add_ons: bool,
}

/// A loaded decision model that reads a Qwen3.5 backbone (Kev, Clef), as
/// work that must outlive one call, such as a layer MLX recomputes during
/// the backward pass, reaches it.
pub trait HoldsDecisionBackbone {
    fn decision_backbone(&self) -> &QwenDecisionBackbone;
    fn decision_backbone_mut(&mut self) -> &mut QwenDecisionBackbone;
}

/// Implements [`HoldsDecisionBackbone`] for a family state struct whose
/// backbone lives in `$field`.
#[macro_export]
macro_rules! impl_holds_decision_backbone {
    ($state:ty, $field:ident) => {
        impl $crate::qwen_backbone::HoldsDecisionBackbone for $state {
            fn decision_backbone(&self) -> &$crate::qwen_backbone::QwenDecisionBackbone {
                &self.$field
            }

            fn decision_backbone_mut(
                &mut self,
            ) -> &mut $crate::qwen_backbone::QwenDecisionBackbone {
                &mut self.$field
            }
        }
    };
}

impl QwenDecisionBackbone {
    /// Loads the Qwen3.5 backbone and verifies its hidden width matches the
    /// family head's expected dimension before returning.
    pub fn load_with_expected_hidden_size(
        model_directory: &Path,
        memory_limits: MlxMemoryLimits,
        expected_hidden_size: usize,
        width_mismatch_description: &str,
    ) -> Result<Self, DecisionFailure> {
        let backbone = Self::load(model_directory, memory_limits)?;
        if backbone.model.hidden_size() as usize != expected_hidden_size {
            return Err(DecisionFailure::fatal_execution(width_mismatch_description));
        }
        Ok(backbone)
    }

    pub fn load(
        model_directory: &Path,
        memory_limits: MlxMemoryLimits,
    ) -> Result<Self, DecisionFailure> {
        let runtime = MlxRuntime::initialize(memory_limits).map_err(|runtime_error| {
            backbone_failure("runtime start", &runtime_error.to_string())
        })?;
        let model = DenseQwenModel::load(runtime, model_directory)?;
        let has_add_ons = put_folder_add_ons_in_force(&model, model_directory)?;
        Ok(Self { model, has_add_ons })
    }

    pub fn fresh_state(&self) -> Result<RequestDecoderStateStack, DecisionFailure> {
        self.model
            .empty_request_decoder_state_matching_loaded_weights(
                FULL_ATTENTION_KV_GROWTH_TOKENS as i32,
            )
            .map_err(|state_error| backbone_failure("state allocation", &state_error.to_string()))
    }

    /// Prefills `token_ids` from `starting_position`, in standard runs.
    pub fn prefill(
        &self,
        token_ids: &[u32],
        starting_position: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), DecisionFailure> {
        let mut run_start = 0;
        for token_run in token_ids.chunks(PREFILL_CHUNK_TOKENS) {
            self.model
                .prefill_chunk(
                    token_run,
                    starting_position + run_start as u32,
                    request_decoder_state,
                )
                .map_err(|forward_error| backbone_failure("prefill", &forward_error.to_string()))?;
            run_start += token_run.len();
        }
        Ok(())
    }

    /// The final hidden states of `token_ids` continuing the state.
    pub fn read_hidden_states(
        &self,
        token_ids: &[u32],
        starting_position: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, DecisionFailure> {
        self.model
            .final_normalized_hidden_states(token_ids, starting_position, request_decoder_state)
            .map_err(|forward_error| backbone_failure("readout", &forward_error.to_string()))
    }

    /// The Gated DeltaNet recurrence a whole-model training differentiates,
    /// running forward on the route this backbone serves with: the fused
    /// kernel when the worker's capability probe kept it, the one-token
    /// operations when it demoted it.
    pub fn trainable_recurrence(&self) -> Result<DifferentiableGatedDelta, DecisionFailure> {
        let serving_uses_fused_kernel = self.model.gated_delta_kernel.is_some();
        DifferentiableGatedDelta::new(serving_uses_fused_kernel).map_err(|mlx_error| {
            DecisionFailure::fatal_execution(&format!(
                "the trainable recurrence could not be built: {mlx_error}"
            ))
        })
    }
}

/// The runtime memory limit a training sizes its passes by.
pub fn backbone_memory_limit_bytes(
    backbone: &QwenDecisionBackbone,
) -> Result<usize, DecisionFailure> {
    backbone
        .model
        .runtime()
        .configured_memory_limit_bytes()
        .map_err(|limit_error| {
            DecisionFailure::fatal_execution(&format!(
                "the training's memory limit could not be read: {limit_error}"
            ))
        })
}

/// Reads, checks and uploads the folder's add-ons, if it has any, and puts
/// them in force. Returns whether there were any.
fn put_folder_add_ons_in_force(
    model: &DenseQwenModel,
    model_directory: &Path,
) -> Result<bool, DecisionFailure> {
    let decision_adapters = read_decision_adapters(model_directory)?;
    if decision_adapters.is_empty() {
        return Ok(false);
    }
    let adapter_targets = model
        .adapter_targets()
        .map_err(|target_error| unusable_adapters(&target_error.to_string()))?;
    check_adapter_targets(&decision_adapters, &adapter_targets)?;
    let adapters = upload_decision_adapters(model.runtime(), &decision_adapters)
        .map_err(|upload_error| backbone_failure("add-on upload", &upload_error.to_string()))?;
    model.set_layer_additions(Some(Rc::new(DenseLayerAdditions {
        adapters,
        differentiable_recurrence: None,
    })));
    Ok(true)
}

fn backbone_failure(operation: &str, reason: &str) -> DecisionFailure {
    DecisionFailure::fatal_execution(&format!("decision backbone {operation} failed: {reason}"))
}
