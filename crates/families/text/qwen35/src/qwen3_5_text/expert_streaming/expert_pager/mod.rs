//! Rust-owned Qwen expert streaming and resident-promotion source metadata.

mod complete_page_multiplication;
mod expert_page_streaming;
mod session_stats;

#[cfg(all(test, feature = "direct-mlx"))]
mod complete_page_multiplication_tests;
#[cfg(test)]
mod expert_page_admission_label_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod expert_subset_tests;

pub use complete_page_multiplication::codebook_page_multiplies_without_transient_decode;
pub use expert_page_streaming::Qwen3_5ExpertStreamingRequestShape;

use std::cell::{Cell, RefCell};
use std::fs::File;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::Arc;

use runtime_integration::{MlxRuntimeError, PositionalFileReadMetrics};
use thiserror::Error;

use crate::memory::ExpertStreamingSessionCounters;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::{MlxAllocationAdmission, MlxAllocationAdmissionError};
use engine_core::expert_paging::{
    ExpertManifestError, ExpertWeightPage, QuantizedExpertLayerPlan, SafetensorsHeaderError,
};
use mlx_bridge::MlxArray;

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

/// Translates streaming-side paging failures into the family execution error.
///
/// The paging error type stays owned by this module; the family error lives in
/// the shared kernel and carries only crate-level memory-admission evidence,
/// so the kernel never depends on streaming types (issue #1132). Memory-budget
/// rejections surface as the kernel's admission variant; native runtime
/// failures surface as the kernel's runtime variant.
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
    pub(super) layer_plans: Vec<QuantizedExpertLayerPlan>,
    pub(super) memory_budget: MlxAllocationAdmission,
    pub(super) resident_expert_source_files: Vec<(PathBuf, File)>,
    /// True once the model owns the fused jangtq2 gathered projection kernel:
    /// single-token pages then multiply straight from their packed codes, so
    /// their admission and reservation price only the packed source bytes.
    /// Multi-token pages still decode a transient bfloat16 copy and keep the
    /// full decode peak. The model sets this after the capability verdict.
    pub(super) decode_tokens_multiply_packed_pages: Cell<bool>,
    /// Set by a test to have the next page a reply streams refused for room
    /// once, the way admission refuses it, so the reply's redo is exercised
    /// on any Mac instead of only when memory happens to run short.
    pub(super) reply_page_refusal_armed_for_tests: Cell<bool>,
    /// Always-on observatory counters for this engine load. Distinct from
    /// the opt-in diagnostics attribution: plain saturating increments, no
    /// clocks, so the expert page never depends on diagnostics being enabled.
    pub(super) session_counters: RefCell<ExpertStreamingSessionCounters>,
    /// Always-on lock-free positional-read aggregate attached to every
    /// expert-source reader of this engine load, even when diagnostics
    /// attribution (which owns a private per-request aggregate) is disabled.
    pub(super) session_read_metrics: RefCell<Arc<PositionalFileReadMetrics>>,
    /// Process-attributed physical disk I/O sampled once before the first
    /// expert read of this engine load, so the session physical-read figure
    /// measures the expert-streaming era only. `Err` keeps a failed sample as
    /// explicit "unknown" evidence instead of a fake zero. A `RefCell` because
    /// the sampling error type is not `Copy`, and `Cell` requires `Copy`.
    pub(super) session_process_io_baseline: RefCell<
        Option<crate::performance_attribution::macos_process_io::MacosProcessIoSamplingOutcome>,
    >,
}

use std::cell::OnceCell;
use std::rc::Rc;

use crate::qwen3_5_core::model_math::fused_moe_decode::FusedMoeSingleExpertViews;

/// Exact compact or complete expert arrays loaded by Rust for one layer use.
#[derive(Debug)]
pub struct Qwen3_5PagedExpertWeights {
    pub gate_projection: Qwen3_5AffineWeights,
    pub up_projection: Qwen3_5AffineWeights,
    pub down_projection: Qwen3_5AffineWeights,
    pub gate_activation_rotation: jangtq2_qwen35::configuration::Jangtq2CodebookRotation,
    pub up_activation_rotation: jangtq2_qwen35::configuration::Jangtq2CodebookRotation,
    pub down_activation_rotation: jangtq2_qwen35::configuration::Jangtq2CodebookRotation,
    /// Lazily populated evaluated 1-expert offset-0 views over the stacked
    /// affine buffers, shared across retained handles of the same page and
    /// reset whenever the page's underlying arrays are replaced.
    pub single_expert_views: Rc<OnceCell<Option<FusedMoeSingleExpertViews>>>,
}

impl ExpertWeightPage for Qwen3_5PagedExpertWeights {
    fn resident_payload_byte_count(&self) -> u64 {
        affine_payload_byte_count(&self.gate_projection)
            .saturating_add(affine_payload_byte_count(&self.up_projection))
            .saturating_add(affine_payload_byte_count(&self.down_projection))
    }
}

impl Qwen3_5PagedExpertWeights {
    /// Builds the page holding only the experts at `page_slots` of this page,
    /// in the given order, so a multi-token forward over a seated complete
    /// layer decodes and multiplies the chunk's routed union instead of every
    /// expert. Slots are validated against the page's expert axis up front;
    /// the gathers themselves stay lazy.
    pub fn select_experts(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        page_slots: &[usize],
    ) -> Result<Self, ExpertPagingError> {
        let page_expert_count = self.gate_projection.expert_count();
        if page_slots.is_empty() {
            return Err(ExpertPagingError::InvalidPagingPlan {
                description: "an expert subset must name at least one page slot".to_owned(),
            });
        }
        let slot_indices = page_slots
            .iter()
            .map(|&page_slot| {
                if page_slot >= page_expert_count {
                    return Err(ExpertPagingError::InvalidPagingPlan {
                        description: format!(
                            "page slot {page_slot} is outside a page of {page_expert_count} experts"
                        ),
                    });
                }
                u32::try_from(page_slot).map_err(|_| ExpertPagingError::InvalidPagingPlan {
                    description: "page slot exceeds the MLX index range".to_owned(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let slot_count = i32::try_from(slot_indices.len()).map_err(|_| {
            ExpertPagingError::InvalidPagingPlan {
                description: "expert subset exceeds the MLX shape range".to_owned(),
            }
        })?;
        let slot_index_array =
            MlxArray::from_u32(&slot_indices, &[slot_count]).map_err(|error| {
                ExpertPagingError::Runtime {
                    description: error.to_string(),
                }
            })?;
        let select = |projection: &Qwen3_5AffineWeights| {
            projection
                .select_experts(runtime, &slot_index_array)
                .map_err(|error| ExpertPagingError::Runtime {
                    description: error.to_string(),
                })
        };
        Ok(Self {
            gate_projection: select(&self.gate_projection)?,
            up_projection: select(&self.up_projection)?,
            down_projection: select(&self.down_projection)?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
            single_expert_views: Rc::new(OnceCell::new()),
        })
    }

    /// Stacks `appended` after this page on the expert axis.
    ///
    /// Rotations have to match because the forward applies one rotation to the
    /// whole page. A retained half and a streamed half from the same layer do.
    pub fn concatenate_expert_pages(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        appended: &Self,
    ) -> Result<Self, ExpertPagingError> {
        if self.gate_activation_rotation != appended.gate_activation_rotation
            || self.up_activation_rotation != appended.up_activation_rotation
            || self.down_activation_rotation != appended.down_activation_rotation
        {
            return Err(ExpertPagingError::InvalidPagingPlan {
                description: "concatenated expert pages must share activation rotations".to_owned(),
            });
        }
        Ok(Self {
            gate_projection: self
                .gate_projection
                .concatenate_experts(runtime, &appended.gate_projection)?,
            up_projection: self
                .up_projection
                .concatenate_experts(runtime, &appended.up_projection)?,
            down_projection: self
                .down_projection
                .concatenate_experts(runtime, &appended.down_projection)?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
            single_expert_views: Rc::new(OnceCell::new()),
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.gate_projection.append_array_references(arrays);
        self.up_projection.append_array_references(arrays);
        self.down_projection.append_array_references(arrays);
    }
}

fn affine_payload_byte_count(affine_weights: &Qwen3_5AffineWeights) -> u64 {
    let mut arrays = Vec::new();
    affine_weights.append_array_references(&mut arrays);
    arrays.into_iter().fold(0u64, |payload_bytes, array| {
        payload_bytes.saturating_add(u64::try_from(array.byte_count()).unwrap_or(u64::MAX))
    })
}

impl Qwen3_5ExpertPager {
    pub fn layer_plans(&self) -> &[QuantizedExpertLayerPlan] {
        &self.layer_plans
    }

    pub fn complete_expert_payload_byte_count(&self) -> Result<u64, ExpertPagingError> {
        self.layer_plans
            .iter()
            .try_fold(0_u64, |model_payload_bytes, layer_plan| {
                model_payload_bytes
                    .checked_add(layer_plan.complete_expert_payload_byte_count()?)
                    .ok_or_else(|| ExpertPagingError::InvalidPagingPlan {
                        description: "complete model expert payload byte count overflowed"
                            .to_owned(),
                    })
            })
    }

    pub fn remove_resident_expert_source_files_for_tests(&mut self) {
        self.resident_expert_source_files.clear();
    }

    /// Has the next page a reply streams refused for room once.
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

    /// Largest complete-layer packed source payload across the model's layers.
    ///
    /// Sizes the RAM owner's complete-layer streaming slot from on-disk source
    /// geometry only. Decoded bfloat16 output is reserved separately through
    /// the expert-page reservation, so the two roles cannot inflate each
    /// other's budgets.
    pub fn maximum_complete_expert_source_payload_bytes(&self) -> Result<u64, ExpertPagingError> {
        self.layer_plans
            .iter()
            .try_fold(0_u64, |largest_source_layer_bytes, layer_plan| {
                Ok(
                    largest_source_layer_bytes
                        .max(layer_plan.complete_expert_payload_byte_count()?),
                )
            })
    }

    /// Records whether decode tokens multiply packed codebook pages directly.
    pub fn set_decode_tokens_multiply_packed_pages(&self, multiplies_packed_pages: bool) {
        self.decode_tokens_multiply_packed_pages
            .set(multiplies_packed_pages);
    }

    /// Returns whether a page streamed for one decode token is used packed,
    /// with no decoded output to admit.
    pub fn decode_tokens_multiply_packed_pages(&self) -> bool {
        self.decode_tokens_multiply_packed_pages.get()
    }

    /// Returns the largest peak allocation for one routed page of
    /// `experts_per_token` experts. `materializes_decoded_weights` adds the
    /// codebook decode output; a page the fused decode-token
    /// kernel multiplies in packed form costs only its source bytes.
    pub fn maximum_routed_expert_page_bytes(
        &self,
        experts_per_token: usize,
        materializes_decoded_weights: bool,
    ) -> Result<u64, ExpertPagingError> {
        self.layer_plans
            .iter()
            .try_fold(0_u64, |largest_page_peak_bytes, layer_plan| {
                layer_routed_page_peak_bytes(
                    largest_page_peak_bytes,
                    layer_plan,
                    experts_per_token,
                    materializes_decoded_weights,
                )
            })
    }
}

/// The larger of the running peak and one layer plan's routed-page peak.
///
/// A page the fused decode-token kernel multiplies in packed form costs only
/// its source bytes (`materializes_decoded_weights` false); the codebook
/// decode output is added only when the weights are materialized.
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
        layer_plan.jangtq2_decoded_weight_page_shapes(routed_expert_count)?;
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

#[cfg(all(test, feature = "direct-mlx"))]
mod execution_error_conversion_tests;
