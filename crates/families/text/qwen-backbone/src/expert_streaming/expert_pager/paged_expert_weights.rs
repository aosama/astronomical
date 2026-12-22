use std::cell::OnceCell;
use std::rc::Rc;

use engine_core::expert_paging::ExpertWeightPage;
use mlx_bridge::MlxArray;

use super::ExpertPagingError;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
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
    /// expert.
    pub fn select_experts(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        page_slots: &[usize],
    ) -> Result<Self, ExpertPagingError> {
        let slot_index_array =
            build_slot_index_array(page_slots, self.gate_projection.expert_count())?;
        Ok(Self {
            gate_projection: select_affine_projection(
                runtime,
                &self.gate_projection,
                &slot_index_array,
            )?,
            up_projection: select_affine_projection(
                runtime,
                &self.up_projection,
                &slot_index_array,
            )?,
            down_projection: select_affine_projection(
                runtime,
                &self.down_projection,
                &slot_index_array,
            )?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
            single_expert_views: Rc::new(OnceCell::new()),
        })
    }

    /// Stacks `appended` after this page on the expert axis.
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

fn build_slot_index_array(
    page_slots: &[usize],
    page_expert_count: usize,
) -> Result<MlxArray, ExpertPagingError> {
    if page_slots.is_empty() {
        return Err(ExpertPagingError::InvalidPagingPlan {
            description: "an expert subset must name at least one page slot".to_owned(),
        });
    }
    let mut slot_indices = Vec::with_capacity(page_slots.len());
    for &page_slot in page_slots {
        if page_slot >= page_expert_count {
            return Err(ExpertPagingError::InvalidPagingPlan {
                description: format!(
                    "page slot {page_slot} is outside a page of {page_expert_count} experts"
                ),
            });
        }
        let encoded_slot =
            u32::try_from(page_slot).map_err(|_| ExpertPagingError::InvalidPagingPlan {
                description: "page slot exceeds the MLX index range".to_owned(),
            })?;
        slot_indices.push(encoded_slot);
    }
    let slot_count =
        i32::try_from(slot_indices.len()).map_err(|_| ExpertPagingError::InvalidPagingPlan {
            description: "expert subset exceeds the MLX shape range".to_owned(),
        })?;
    MlxArray::from_u32(&slot_indices, &[slot_count]).map_err(|mlx_error| {
        ExpertPagingError::Runtime {
            description: mlx_error.to_string(),
        }
    })
}

fn select_affine_projection(
    runtime: &runtime_integration::MlxRuntime,
    projection: &Qwen3_5AffineWeights,
    slot_index_array: &MlxArray,
) -> Result<Qwen3_5AffineWeights, ExpertPagingError> {
    projection
        .select_experts(runtime, slot_index_array)
        .map_err(|mlx_error| ExpertPagingError::Runtime {
            description: mlx_error.to_string(),
        })
}

fn affine_payload_byte_count(affine_weights: &Qwen3_5AffineWeights) -> u64 {
    let mut arrays = Vec::new();
    affine_weights.append_array_references(&mut arrays);
    let mut total_payload_bytes = 0_u64;
    for array in arrays {
        let array_bytes = u64::try_from(array.byte_count()).unwrap_or(u64::MAX);
        total_payload_bytes = total_payload_bytes.saturating_add(array_bytes);
    }
    total_payload_bytes
}
