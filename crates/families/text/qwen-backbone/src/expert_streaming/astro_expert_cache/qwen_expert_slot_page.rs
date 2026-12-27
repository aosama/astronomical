//! Qwen's page of affine expert projections as an `astro_expert_cache`
//! table holds it: how the page is rebuilt over other arrays, and one
//! expert's row written into a slot of each projection's arrays, refusing
//! a row of another encoding or bit width.

use engine_core::expert_paging::{ExpertSlotPage, PreparedExpertPageViews, write_row_into_slot};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::expert_streaming::ExpertSlotStorageFiller;
use crate::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::fused_moe_decode::{
    PendingSingleExpertViews, prepare_single_expert_view_slices,
};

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

/// Qwen's page of affine expert projections, as the `astro_expert_cache`
/// table holds it. Each operation is the one the table performed on this
/// type directly before the table spoke to pages through the trait.
impl ExpertSlotPage for Qwen3_5PagedExpertWeights {
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>) {
        self.append_array_references(arrays);
    }

    fn prepare_derived_views(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<Option<Box<dyn PreparedExpertPageViews>>, MlxRuntimeError> {
        if self.single_expert_views.get().is_some() {
            return Ok(None);
        }
        match prepare_single_expert_view_slices(
            runtime,
            &self.gate_projection,
            &self.up_projection,
            &self.down_projection,
        )? {
            Some(pending_views) => Ok(Some(Box::new(QwenPreparedSingleExpertViews {
                page: self.retained_page()?,
                pending_views,
            }))),
            None => {
                let _ = self.single_expert_views.set(None);
                Ok(None)
            }
        }
    }

    fn with_page_arrays(&self, arrays: Vec<MlxArray>) -> Result<Self, MlxRuntimeError> {
        let mut arrays = arrays.into_iter();
        let page = Qwen3_5PagedExpertWeights {
            gate_projection: projection_over(&self.gate_projection, &mut arrays)?,
            up_projection: projection_over(&self.up_projection, &mut arrays)?,
            down_projection: projection_over(&self.down_projection, &mut arrays)?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
            single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
        };
        match arrays.next() {
            None => Ok(page),
            Some(_) => Err(wrong_array_count()),
        }
    }

    fn retained_page(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Qwen3_5PagedExpertWeights {
            gate_projection: self.gate_projection.retained_reference()?,
            up_projection: self.up_projection.retained_reference()?,
            down_projection: self.down_projection.retained_reference()?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
            single_expert_views: std::rc::Rc::clone(&self.single_expert_views),
        })
    }

    fn write_expert_into_slot(
        &mut self,
        runtime: &MlxRuntime,
        source: &Self,
        source_expert_row: usize,
        slot: usize,
    ) -> Result<(), MlxRuntimeError> {
        write_expert_into_slot(runtime, self, source, source_expert_row, slot)
    }

    fn can_be_filled_from_storage(&self) -> bool {
        ExpertSlotStorageFiller::can_fill(self)
    }

    fn gather_slots(&self, runtime: &MlxRuntime, slots: &[usize]) -> Result<Self, MlxRuntimeError> {
        self.select_experts(runtime, slots).map_err(|paging_error| {
            MlxRuntimeError::RuntimeOperation {
                operation: "gather a table's expert slots",
                description: paging_error.to_string(),
            }
        })
    }
}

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
    let mut next_array = || arrays.next().ok_or_else(wrong_array_count);
    Ok(match projection {
        Qwen3_5AffineWeights::Unquantized { .. } => Qwen3_5AffineWeights::Unquantized {
            weight: next_array()?,
        },
        Qwen3_5AffineWeights::Quantized {
            quantization_bits,
            quantization_group_size,
            ..
        } => Qwen3_5AffineWeights::Quantized {
            packed_weight: next_array()?,
            quantization_scales: next_array()?,
            quantization_biases: next_array()?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        },
        Qwen3_5AffineWeights::Jangtq2Codebook {
            codebook_bit_width, ..
        } => Qwen3_5AffineWeights::Jangtq2Codebook {
            packed_code_words: next_array()?,
            row_scales: next_array()?,
            codebook_bit_width: *codebook_bit_width,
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
    match (destination, source) {
        (
            Qwen3_5AffineWeights::Unquantized {
                weight: dest_weight,
            },
            Qwen3_5AffineWeights::Unquantized {
                weight: source_weight,
            },
        ) => {
            let updated =
                write_row_into_slot(runtime, dest_weight, source_weight, source_row, slot)?;
            Ok(Qwen3_5AffineWeights::Unquantized { weight: updated })
        }
        (
            Qwen3_5AffineWeights::Quantized {
                packed_weight: dest_packed,
                quantization_scales: dest_scales,
                quantization_biases: dest_biases,
                quantization_bits,
                quantization_group_size,
            },
            Qwen3_5AffineWeights::Quantized {
                packed_weight: source_packed,
                quantization_scales: source_scales,
                quantization_biases: source_biases,
                ..
            },
        ) => {
            let packed =
                write_row_into_slot(runtime, dest_packed, source_packed, source_row, slot)?;
            let scales =
                write_row_into_slot(runtime, dest_scales, source_scales, source_row, slot)?;
            let biases =
                write_row_into_slot(runtime, dest_biases, source_biases, source_row, slot)?;
            Ok(Qwen3_5AffineWeights::Quantized {
                packed_weight: packed,
                quantization_scales: scales,
                quantization_biases: biases,
                quantization_bits: *quantization_bits,
                quantization_group_size: *quantization_group_size,
            })
        }
        (
            Qwen3_5AffineWeights::Jangtq2Codebook {
                packed_code_words: dest_packed_code_words,
                row_scales: dest_row_scales,
                codebook_bit_width,
            },
            Qwen3_5AffineWeights::Jangtq2Codebook {
                packed_code_words: source_packed_code_words,
                row_scales: source_row_scales,
                codebook_bit_width: source_codebook_bit_width,
            },
        ) if codebook_bit_width == source_codebook_bit_width => {
            let packed_code_words = write_row_into_slot(
                runtime,
                dest_packed_code_words,
                source_packed_code_words,
                source_row,
                slot,
            )?;
            let row_scales = write_row_into_slot(
                runtime,
                dest_row_scales,
                source_row_scales,
                source_row,
                slot,
            )?;
            Ok(Qwen3_5AffineWeights::Jangtq2Codebook {
                packed_code_words,
                row_scales,
                codebook_bit_width: *codebook_bit_width,
            })
        }
        _ => Err(MlxRuntimeError::RuntimeOperation {
            operation: "write expert into slot",
            description: "streamed and slot table projections have mismatched quantization"
                .to_owned(),
        }),
    }
}
