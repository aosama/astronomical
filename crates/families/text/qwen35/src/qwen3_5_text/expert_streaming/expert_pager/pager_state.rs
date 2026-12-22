use std::cell::{Cell, RefCell};
use std::fs::File;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::Arc;

use engine_core::expert_paging::{
    ExpertManifestError, QuantizedExpertLayerPlan, SafetensorsHeaderError,
};
use runtime_integration::{MlxRuntimeError, PositionalFileReadMetrics};
use thiserror::Error;

use crate::memory::ExpertStreamingSessionCounters;
use crate::{MlxAllocationAdmission, MlxAllocationAdmissionError};

/// Typed failures during expert streaming and resident-source handling.
#[derive(Debug, Error)]
pub enum ExpertPagingError {
    #[error("expert manifest construction failed: {0}")]
    Manifest(#[from] ExpertManifestError),
    #[error("safetensors header parsing failed: {0}")]
    SafetensorsHeader(#[from] SafetensorsHeaderError),
    #[error("memory budget exceeded: {0}")]
    MemoryBudget(#[from] MlxAllocationAdmissionError),
    #[error("native MLX runtime error during expert loading: {0}")]
    NativeRuntime(#[from] MlxRuntimeError),
    #[error("invalid expert streaming plan: {description}")]
    InvalidPagingPlan { description: String },
    #[error("Rust expert streaming failed: {description}")]
    Runtime { description: String },
    #[error("layer index {layer_index} is out of range (decoder layer count: {layer_count})")]
    LayerIndexOutOfRange {
        layer_index: usize,
        layer_count: usize,
    },
    #[error("expert paging is not enabled for this model")]
    PagingNotEnabled,
    #[error("failed to open resident expert source {source_file:?}: {source}")]
    ResidentSourceOpen {
        source_file: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl From<ExpertPagingError> for text_generation::execution_error::TextExecutionError {
    fn from(expert_paging_error: ExpertPagingError) -> Self {
        match expert_paging_error {
            ExpertPagingError::MemoryBudget(memory_admission_error) => {
                Self::MemoryAdmissionRejected(memory_admission_error)
            }
            ExpertPagingError::NativeRuntime(mlx_runtime_error) => Self::Runtime(mlx_runtime_error),
            remaining_expert_paging_error => Self::ExpertSourceFailure {
                description: remaining_expert_paging_error.to_string(),
            },
        }
    }
}

/// Immutable layer geometry plus bounded-read and resident-promotion sources.
#[derive(Debug)]
pub struct Qwen3_5ExpertPager {
    pub(in super::super) layer_plans: Vec<QuantizedExpertLayerPlan>,
    pub(in super::super) memory_budget: MlxAllocationAdmission,
    pub(in super::super) resident_expert_source_files: Vec<(PathBuf, File)>,
    pub(in super::super) decode_tokens_multiply_packed_pages: Cell<bool>,
    pub(in super::super) reply_page_refusal_armed_for_tests: Cell<bool>,
    pub(in super::super) session_counters: RefCell<ExpertStreamingSessionCounters>,
    pub(in super::super) session_read_metrics: RefCell<Arc<PositionalFileReadMetrics>>,
    pub(in super::super) session_process_io_baseline: RefCell<
        Option<crate::performance_attribution::macos_process_io::MacosProcessIoSamplingOutcome>,
    >,
}

impl Qwen3_5ExpertPager {
    pub fn layer_plans(&self) -> &[QuantizedExpertLayerPlan] {
        &self.layer_plans
    }

    pub fn complete_expert_payload_byte_count(&self) -> Result<u64, ExpertPagingError> {
        let mut model_payload_bytes = 0_u64;
        for layer_plan in &self.layer_plans {
            model_payload_bytes = model_payload_bytes
                .checked_add(layer_plan.complete_expert_payload_byte_count()?)
                .ok_or_else(|| ExpertPagingError::InvalidPagingPlan {
                    description: "complete model expert payload byte count overflowed".to_owned(),
                })?;
        }
        Ok(model_payload_bytes)
    }

    pub fn remove_resident_expert_source_files_for_tests(&mut self) {
        self.resident_expert_source_files.clear();
    }

    pub fn refuse_next_reply_page_once_for_tests(&self) {
        self.reply_page_refusal_armed_for_tests.set(true);
    }

    pub fn layer_plan(
        &self,
        layer_index: usize,
    ) -> Result<&QuantizedExpertLayerPlan, ExpertPagingError> {
        self.layer_plans
            .get(layer_index)
            .ok_or(ExpertPagingError::LayerIndexOutOfRange {
                layer_index,
                layer_count: self.layer_plans.len(),
            })
    }

    pub fn update_configured_mlx_memory_ceiling_bytes(
        &mut self,
        configured_mlx_memory_ceiling_bytes: u64,
    ) {
        self.memory_budget
            .update_active_memory_ceiling_bytes(configured_mlx_memory_ceiling_bytes);
    }

    pub fn configured_mlx_memory_ceiling_bytes(&self) -> u64 {
        self.memory_budget.active_memory_ceiling_bytes()
    }

    pub fn maximum_complete_expert_source_payload_bytes(&self) -> Result<u64, ExpertPagingError> {
        let mut largest_source_layer_bytes = 0_u64;
        for layer_plan in &self.layer_plans {
            largest_source_layer_bytes =
                largest_source_layer_bytes.max(layer_plan.complete_expert_payload_byte_count()?);
        }
        Ok(largest_source_layer_bytes)
    }

    pub fn set_decode_tokens_multiply_packed_pages(&self, multiplies_packed_pages: bool) {
        self.decode_tokens_multiply_packed_pages
            .set(multiplies_packed_pages);
    }

    pub fn decode_tokens_multiply_packed_pages(&self) -> bool {
        self.decode_tokens_multiply_packed_pages.get()
    }

    pub fn maximum_routed_expert_page_bytes(
        &self,
        experts_per_token: usize,
        materializes_decoded_weights: bool,
    ) -> Result<u64, ExpertPagingError> {
        let mut largest_page_peak_bytes = 0_u64;
        for layer_plan in &self.layer_plans {
            largest_page_peak_bytes = layer_routed_page_peak_bytes(
                largest_page_peak_bytes,
                layer_plan,
                experts_per_token,
                materializes_decoded_weights,
            )?;
        }
        Ok(largest_page_peak_bytes)
    }
}

fn layer_routed_page_peak_bytes(
    largest_page_peak_bytes: u64,
    layer_plan: &QuantizedExpertLayerPlan,
    experts_per_token: usize,
    materializes_decoded_weights: bool,
) -> Result<u64, ExpertPagingError> {
    let routed_expert_count = experts_per_token.min(layer_plan.expert_capacity);
    let per_expert_source_bytes = layer_plan.expert_payload_byte_count()?;
    let routed_source_page_bytes = crate::memory::source_expert_page_payload_bytes(
        per_expert_source_bytes,
        routed_expert_count,
    )
    .ok_or_else(|| ExpertPagingError::InvalidPagingPlan {
        description: "routed expert source-page byte count overflowed".to_owned(),
    })?;
    if !materializes_decoded_weights {
        return Ok(largest_page_peak_bytes.max(routed_source_page_bytes));
    }
    let decoded_codebook_weight_shapes =
        crate::qwen3_5_core::artifacts::quantized_expert_layer_plan::jangtq2_decoded_weight_page_shapes(
            layer_plan,
            routed_expert_count,
        )?;
    let routed_page_peak_bytes = crate::memory::expert_page_peak_allocation_bytes(
        routed_source_page_bytes,
        &decoded_codebook_weight_shapes,
        size_of::<u16>(),
    )
    .ok_or_else(|| ExpertPagingError::InvalidPagingPlan {
        description: "routed expert page peak allocation byte count overflowed".to_owned(),
    })?;
    Ok(largest_page_peak_bytes.max(routed_page_peak_bytes))
}
