//! Qwen's page of affine expert projections as an `astro_expert_cache`
//! table holds it: how the page is rebuilt over other arrays, and one
//! expert's row written into a slot of each projection's arrays, refusing
//! a row of another encoding or bit width.

use engine_core::expert_paging::PreparedExpertPageViews;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::fused_moe_decode::{
    PendingSingleExpertViews, prepare_single_expert_view_slices,
};
use crate::qwen3_5_text::expert_streaming::ExpertSlotStorageFiller;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;

struct QwenPreparedSingleExpertViews {
    page: Qwen3_5PagedExpertWeights,
    pending_views: PendingSingleExpertViews,
}

impl PreparedExpertPageViews for QwenPreparedSingleExpertViews {
    fn append_view_arrays<'views>(&'views self, arrays: &mut Vec<&'views MlxArray>) {
        self.pending_views.append_view_arrays(arrays);
    }

    fn commit_evaluated_views(self: Box<Self>) -> Result<(), MlxRuntimeError> {
        let evaluated_views = self.pending_views.into_evaluated_views(
            &self.page.gate_projection,
            &self.page.up_projection,
            &self.page.down_projection,
        )?;
        let _ = self.page.single_expert_views.set(evaluated_views);
        Ok(())
    }
}

engine_core::impl_triple_expert_slot_page!(
    page = Qwen3_5PagedExpertWeights,
    prepared = QwenPreparedSingleExpertViews,
    prepare_views = |this, runtime| {
        match prepare_single_expert_view_slices(
            runtime,
            &this.gate_projection,
            &this.up_projection,
            &this.down_projection,
        )? {
            Some(pending_views) => Ok(Some(Box::new(QwenPreparedSingleExpertViews {
                page: this.retained_page()?,
                pending_views,
            }))),
            None => {
                let _ = this.single_expert_views.set(None);
                Ok(None)
            }
        }
    },
    rebuild_proj = projection_over,
    retain_proj = Qwen3_5AffineWeights::retained_reference,
    write_slot = write_expert_into_slot,
    can_fill = |this| ExpertSlotStorageFiller::can_fill(this),
    gather = |this, runtime, slots| {
        this.select_experts(runtime, slots).map_err(|paging_error| {
            MlxRuntimeError::RuntimeOperation {
                operation: "gather a table's expert slots",
                description: paging_error.to_string(),
            }
        })
    },
    wrong_count = wrong_array_count
);

fn wrong_array_count() -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "rebuild a page of expert projections",
        description: "the arrays given are not the ones the page holds".to_owned(),
    }
}

/// `projection` over the next arrays of `arrays`, in the order
/// `append_array_references` lists them, keeping its encoding's settings.
fn projection_over(
    projection: &Qwen3_5AffineWeights,
    arrays: &mut impl Iterator<Item = MlxArray>,
) -> Result<Qwen3_5AffineWeights, MlxRuntimeError> {
    let mut take = || arrays.next().ok_or_else(wrong_array_count);
    Ok(match projection {
        Qwen3_5AffineWeights::Unquantized { .. } => {
            Qwen3_5AffineWeights::Unquantized { weight: take()? }
        }
        Qwen3_5AffineWeights::Quantized {
            quantization_bits,
            quantization_group_size,
            ..
        } => Qwen3_5AffineWeights::Quantized {
            packed_weight: take()?,
            quantization_scales: take()?,
            quantization_biases: take()?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        },
    })
}

/// Writes one expert row from `streamed_weights` into `slot` of the table's
/// preallocated weights. Each projection's expert axis is 0, so the slice spans
/// `[slot, 0.., 0..]` to `[slot+1, end, end]`. `slice_update` donates the
/// destination buffer when it is row-contiguous and uniquely held, so only the
/// one expert row is written — no whole-tensor copy.
pub fn write_expert_into_slot(
    runtime: &MlxRuntime,
    table_weights: &mut Qwen3_5PagedExpertWeights,
    streamed_weights: &Qwen3_5PagedExpertWeights,
    expert_row: usize,
    slot: usize,
) -> Result<(), MlxRuntimeError> {
    let slot_i32 = i32::try_from(slot).map_err(|_| MlxRuntimeError::RuntimeOperation {
        operation: "write expert into slot",
        description: "slot index exceeds the MLX shape range".to_owned(),
    })?;
    let row_i32 = i32::try_from(expert_row).map_err(|_| MlxRuntimeError::RuntimeOperation {
        operation: "write expert into slot",
        description: "expert row index exceeds the MLX shape range".to_owned(),
    })?;
    table_weights.single_expert_views = std::rc::Rc::new(std::cell::OnceCell::new());
    table_weights.gate_projection = write_projection_into_slot(
        runtime,
        &table_weights.gate_projection,
        &streamed_weights.gate_projection,
        row_i32,
        slot_i32,
    )?;
    table_weights.up_projection = write_projection_into_slot(
        runtime,
        &table_weights.up_projection,
        &streamed_weights.up_projection,
        row_i32,
        slot_i32,
    )?;
    table_weights.down_projection = write_projection_into_slot(
        runtime,
        &table_weights.down_projection,
        &streamed_weights.down_projection,
        row_i32,
        slot_i32,
    )?;
    Ok(())
}

fn write_projection_into_slot(
    runtime: &MlxRuntime,
    destination: &Qwen3_5AffineWeights,
    source: &Qwen3_5AffineWeights,
    source_row: i32,
    slot: i32,
) -> Result<Qwen3_5AffineWeights, MlxRuntimeError> {
    engine_core::write_affine_slot_projection!(
        Qwen3_5AffineWeights,
        runtime,
        destination,
        source,
        source_row,
        slot
    )
}
