//! Memory-budget planning, residency vs. SSD-streaming placement, and
//! live ceiling-floor validation for `qwen35-moe`.
//!
//! Computes exact byte budgets from an artifact's non-expert core payload,
//! per-layer expert payload plans, and 1-layer-bounded prompt working buffers
//! (`prefill_layer_submission_interval = 1`) so checkpoints whose complete
//! expert tables exceed `active_memory_limit_bytes` (such as `Ornith-122B`
//! `41.35 GB` or `Ornith-35B-8bit` `38.79 GB` at `24 GiB` / `32 GiB`) size
//! `astro_expert_cache` within budget and report
//! [`EnginePlacement::CompleteResidencyDoesNotFit`] instead of forcing
//! complete residency.

use engine_core::expert_paging::QuantizedExpertLayerPlan;
use memory_policy::placement::EnginePlacement;
use qwen_format::configuration::Qwen3_5Config;
use thiserror::Error;

/// Upper cap (`1 GiB`) on the 1-layer prompt activation working-buffer reserve
/// because `qwen35-moe` evaluates `hidden_states` after every decoder layer
/// during prompt prefill (`prefill_layer_submission_interval = 1`).
const MAXIMUM_SINGLE_LAYER_ACTIVATION_RESERVE_BYTES: u64 = 1 << 30;

/// Bytes per `bfloat16` activation element in working-buffer estimates.
const BFLOAT16_ELEMENT_BYTES: u64 = 2;

/// Failures when `active_memory_limit_bytes` cannot hold even core weights,
/// one prompt-layer activation workspace, and one streamed MoE layer slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum MoeMemoryBudgetError {
    #[error(
        "qwen35-moe requires at least {minimum_required_bytes} bytes of MLX active memory (core={core_weight_bytes} B, largest_expert_layer={largest_layer_expert_bytes} B, working_reserve={activation_working_reserve_bytes} B), but active_memory_limit_bytes is {requested_limit_bytes} bytes"
    )]
    BelowStreamingFloor {
        requested_limit_bytes: u64,
        minimum_required_bytes: u64,
        core_weight_bytes: u64,
        largest_layer_expert_bytes: u64,
        activation_working_reserve_bytes: u64,
    },
}

impl MoeMemoryBudgetError {
    #[must_use]
    pub const fn minimum_required_bytes(&self) -> u64 {
        match self {
            Self::BelowStreamingFloor {
                minimum_required_bytes,
                ..
            } => *minimum_required_bytes,
        }
    }
}

/// Resolved residency plan for a specific `active_memory_limit_bytes` ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedMoeResidencyPlan {
    pub engine_placement: EnginePlacement,
    pub kept_expert_budget_bytes: u64,
    pub holds_every_layer: bool,
}

/// Immutable byte-accounting geometry for one `qwen35-moe` checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoeMemoryBudget {
    pub core_weight_bytes: u64,
    pub complete_expert_payload_bytes: u64,
    pub largest_complete_layer_expert_bytes: u64,
    pub activation_working_reserve_bytes: u64,
}

impl MoeMemoryBudget {
    /// Derives the memory budget from total validated artifact bytes, per-layer
    /// expert storage plans, model config, and prompt chunk token count.
    pub fn from_artifact_and_layer_plans(
        total_artifact_payload_bytes: u64,
        layer_plans: &[QuantizedExpertLayerPlan],
        config: &Qwen3_5Config,
        prompt_chunk_tokens: usize,
    ) -> Result<Self, String> {
        let mut complete_expert_payload_bytes = 0_u64;
        let mut largest_complete_layer_expert_bytes = 0_u64;
        for layer_plan in layer_plans {
            let layer_bytes = layer_plan
                .complete_expert_payload_byte_count()
                .map_err(|manifest_err| manifest_err.to_string())?;
            complete_expert_payload_bytes = complete_expert_payload_bytes
                .checked_add(layer_bytes)
                .ok_or_else(|| "MoE expert payload byte sum overflowed u64".to_owned())?;
            if layer_bytes > largest_complete_layer_expert_bytes {
                largest_complete_layer_expert_bytes = layer_bytes;
            }
        }
        let core_weight_bytes =
            total_artifact_payload_bytes.saturating_sub(complete_expert_payload_bytes);
        Ok(Self::from_model_geometry(
            core_weight_bytes,
            complete_expert_payload_bytes,
            largest_complete_layer_expert_bytes,
            prompt_chunk_tokens,
            config.hidden_size() as usize,
            config.experts_per_token() as usize,
            config.expert_intermediate_size() as usize,
        ))
    }

    /// Pure constructor taking explicit component sizes and tensor dimensions.
    #[must_use]
    pub const fn from_model_geometry(
        core_weight_bytes: u64,
        complete_expert_payload_bytes: u64,
        largest_complete_layer_expert_bytes: u64,
        prompt_chunk_tokens: usize,
        hidden_size: usize,
        experts_per_token: usize,
        moe_intermediate_size: usize,
    ) -> Self {
        let activation_working_reserve_bytes = estimate_single_layer_activation_reserve_bytes(
            prompt_chunk_tokens,
            hidden_size,
            experts_per_token,
            moe_intermediate_size,
        );
        Self {
            core_weight_bytes,
            complete_expert_payload_bytes,
            largest_complete_layer_expert_bytes,
            activation_working_reserve_bytes,
        }
    }

    /// Total bytes required to hold every layer's complete expert table in
    /// `astro_expert_cache` alongside core weights and 1-layer working buffers.
    #[must_use]
    pub const fn complete_residency_required_bytes(&self) -> u64 {
        self.core_weight_bytes
            .saturating_add(self.activation_working_reserve_bytes)
            .saturating_add(self.complete_expert_payload_bytes)
    }

    /// Smallest active MLX ceiling under which the model can stream sparse
    /// experts (`0` kept bytes in `astro_expert_cache` plus `1` transient
    /// complete-layer streaming slot).
    #[must_use]
    pub const fn streaming_floor_bytes(&self) -> u64 {
        self.core_weight_bytes
            .saturating_add(self.activation_working_reserve_bytes)
            .saturating_add(self.largest_complete_layer_expert_bytes)
    }

    /// Resolves residency vs. SSD streaming and the `astro_expert_cache`
    /// capacity for `active_memory_limit_bytes` (`0` = unbounded test limit).
    pub const fn resolve_for_limit(
        &self,
        active_memory_limit_bytes: u64,
    ) -> Result<ResolvedMoeResidencyPlan, MoeMemoryBudgetError> {
        let complete_required = self.complete_residency_required_bytes();
        if active_memory_limit_bytes == 0 || active_memory_limit_bytes >= complete_required {
            return Ok(ResolvedMoeResidencyPlan {
                engine_placement: EnginePlacement::CompleteResidencyFits,
                kept_expert_budget_bytes: self.complete_expert_payload_bytes,
                holds_every_layer: true,
            });
        }
        let floor_bytes = self.streaming_floor_bytes();
        if active_memory_limit_bytes < floor_bytes {
            return Err(MoeMemoryBudgetError::BelowStreamingFloor {
                requested_limit_bytes: active_memory_limit_bytes,
                minimum_required_bytes: floor_bytes,
                core_weight_bytes: self.core_weight_bytes,
                largest_layer_expert_bytes: self.largest_complete_layer_expert_bytes,
                activation_working_reserve_bytes: self.activation_working_reserve_bytes,
            });
        }
        let shortfall_bytes = complete_required.saturating_sub(active_memory_limit_bytes);
        let shortfall_bytes = if shortfall_bytes == 0 {
            1
        } else {
            shortfall_bytes
        };
        Ok(ResolvedMoeResidencyPlan {
            engine_placement: EnginePlacement::CompleteResidencyDoesNotFit { shortfall_bytes },
            kept_expert_budget_bytes: active_memory_limit_bytes.saturating_sub(floor_bytes),
            holds_every_layer: false,
        })
    }
}

/// Estimates 1-layer prompt `mlx_working_buffers` (`QKV` + residual + routed
/// SwiGLU intermediates) for `prompt_chunk_tokens`.
#[must_use]
const fn estimate_single_layer_activation_reserve_bytes(
    prompt_chunk_tokens: usize,
    hidden_size: usize,
    experts_per_token: usize,
    moe_intermediate_size: usize,
) -> u64 {
    let chunk_tokens = if prompt_chunk_tokens == 0 {
        1
    } else {
        prompt_chunk_tokens as u64
    };
    let hidden_elements = (hidden_size as u64).saturating_mul(8);
    let routed_elements = (experts_per_token as u64)
        .saturating_mul(moe_intermediate_size as u64)
        .saturating_mul(4);
    let elements_per_token = hidden_elements.saturating_add(routed_elements);
    let raw_bytes = chunk_tokens
        .saturating_mul(elements_per_token)
        .saturating_mul(BFLOAT16_ELEMENT_BYTES);
    let minimum_bytes = (hidden_size as u64)
        .saturating_mul(4)
        .saturating_mul(BFLOAT16_ELEMENT_BYTES);
    let floored_bytes = if raw_bytes < minimum_bytes {
        minimum_bytes
    } else {
        raw_bytes
    };
    if floored_bytes > MAXIMUM_SINGLE_LAYER_ACTIVATION_RESERVE_BYTES {
        MAXIMUM_SINGLE_LAYER_ACTIVATION_RESERVE_BYTES
    } else {
        floored_bytes
    }
}

#[cfg(test)]
#[path = "memory_budget_tests.rs"]
mod memory_budget_tests;
