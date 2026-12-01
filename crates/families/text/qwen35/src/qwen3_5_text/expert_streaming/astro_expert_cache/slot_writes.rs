//! Writes one streamed expert row into a retained slot table.
//!
//! `slice_update` donates the destination buffer when the row is uniquely held,
//! so only that expert row is copied instead of the whole packed page.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_text::expert_streaming::ExpertSlotStorageFiller;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use engine_core::expert_paging::ExpertSlotPage;
use mlx_bridge::MlxArray;

/// Convenience trait for cloning expert weights without importing the runtime.
pub(super) trait RetainedReferenceOk {
    fn retained_reference_ok(&self) -> Self;
}

impl<Page: ExpertSlotPage> RetainedReferenceOk for Page {
    fn retained_reference_ok(&self) -> Self {
        self.retained_page().unwrap()
    }
}

/// Qwen's page of affine expert projections, as the `astro_expert_cache`
/// table holds it. Each operation is the one the table performed on this
/// type directly before the table spoke to pages through the trait.
impl ExpertSlotPage for Qwen3_5PagedExpertWeights {
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>) {
        self.append_array_references(arrays);
    }

    fn retained_page(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Qwen3_5PagedExpertWeights {
            gate_projection: self.gate_projection.retained_reference()?,
            up_projection: self.up_projection.retained_reference()?,
            down_projection: self.down_projection.retained_reference()?,
            gate_activation_rotation: self.gate_activation_rotation,
            up_activation_rotation: self.up_activation_rotation,
            down_activation_rotation: self.down_activation_rotation,
        })
    }

    fn zeroed_table_like(
        &self,
        runtime: &MlxRuntime,
        slot_count: usize,
    ) -> Result<Self, MlxRuntimeError> {
        create_warm_table_weights(runtime, self, slot_count)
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

/// Builds a zero-padded warm-table owner with `warm_slot_count` expert rows.
///
/// Growth and fresh padded tables share this constructor: the destination is
/// zero-filled at the requested capacity and callers copy real expert rows
/// into their slots afterward. Every projection component (packed weight,
/// scales, biases) needs its own padded twin; quantization metadata is copied
/// verbatim from the source because the slots must stay bit-compatible with
/// future streamed rows.
pub(super) fn create_warm_table_weights(
    runtime: &MlxRuntime,
    streamed_weights: &Qwen3_5PagedExpertWeights,
    warm_slot_count: usize,
) -> Result<Qwen3_5PagedExpertWeights, MlxRuntimeError> {
    let slot_count_i32 =
        i32::try_from(warm_slot_count).map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: "create warm table weights",
            description: "warm slot count exceeds the MLX shape range".to_owned(),
        })?;
    Ok(Qwen3_5PagedExpertWeights {
        gate_projection: pad_projection_to_warm_capacity(
            runtime,
            &streamed_weights.gate_projection,
            slot_count_i32,
        )?,
        up_projection: pad_projection_to_warm_capacity(
            runtime,
            &streamed_weights.up_projection,
            slot_count_i32,
        )?,
        down_projection: pad_projection_to_warm_capacity(
            runtime,
            &streamed_weights.down_projection,
            slot_count_i32,
        )?,
        gate_activation_rotation: streamed_weights.gate_activation_rotation,
        up_activation_rotation: streamed_weights.up_activation_rotation,
        down_activation_rotation: streamed_weights.down_activation_rotation,
    })
}

fn pad_projection_to_warm_capacity(
    runtime: &MlxRuntime,
    streamed: &Qwen3_5AffineWeights,
    slot_count_i32: i32,
) -> Result<Qwen3_5AffineWeights, MlxRuntimeError> {
    match streamed {
        Qwen3_5AffineWeights::NativeBfloat16 { weight } => {
            Ok(Qwen3_5AffineWeights::NativeBfloat16 {
                weight: pad_array_to_warm_capacity(runtime, weight, slot_count_i32)?,
            })
        }
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } => Ok(Qwen3_5AffineWeights::Quantized {
            packed_weight: pad_array_to_warm_capacity(runtime, packed_weight, slot_count_i32)?,
            quantization_scales: pad_array_to_warm_capacity(
                runtime,
                quantization_scales,
                slot_count_i32,
            )?,
            quantization_biases: pad_array_to_warm_capacity(
                runtime,
                quantization_biases,
                slot_count_i32,
            )?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        }),
        Qwen3_5AffineWeights::Jangtq2Codebook {
            packed_code_words,
            row_scales,
            codebook_bit_width,
        } => Ok(Qwen3_5AffineWeights::Jangtq2Codebook {
            packed_code_words: pad_array_to_warm_capacity(
                runtime,
                packed_code_words,
                slot_count_i32,
            )?,
            row_scales: pad_array_to_warm_capacity(runtime, row_scales, slot_count_i32)?,
            codebook_bit_width: *codebook_bit_width,
        }),
    }
}

/// Replaces the leading (expert-axis) dimension of one projection array with
/// `slot_count_i32` zero-filled rows, keeping every other axis and the dtype.
fn pad_array_to_warm_capacity(
    runtime: &MlxRuntime,
    streamed_array: &MlxArray,
    slot_count_i32: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut warm_shape = streamed_array.shape();
    let Some(expert_axis) = warm_shape.first_mut() else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "create warm table weights",
            description: "expert weight arrays must have at least one dimension".to_owned(),
        });
    };
    *expert_axis = slot_count_i32;
    Ok(runtime.zeros(&warm_shape, streamed_array.dtype())?)
}

/// Evaluates then detaches every array of one warm-table owner.
///
/// Row-writes leave the table arrays with lazy graphs whose inputs pin each
/// source buffer — the streamed page of a fill, the retired tensor of a
/// growth — for the table's lifetime. Evaluating first materializes the
/// writes; detaching then strips the provenance so those sources free. The
/// buffer stays valid for later reads and writes.
pub(super) fn materialize_and_detach_table_weights<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    weights: &Page,
) -> Result<(), MlxRuntimeError> {
    let mut array_references = Vec::new();
    weights.append_page_arrays(&mut array_references);
    runtime.evaluate_arrays(&array_references)?;
    for array in array_references {
        mlx_c_fork::detach_array(array).map_err(|error| MlxRuntimeError::RuntimeOperation {
            operation: "detach a warm table from its lazy graph",
            description: error.to_string(),
        })?;
    }
    Ok(())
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
            Qwen3_5AffineWeights::NativeBfloat16 {
                weight: dest_weight,
            },
            Qwen3_5AffineWeights::NativeBfloat16 {
                weight: source_weight,
            },
        ) => {
            let updated =
                write_row_into_slot(runtime, dest_weight, source_weight, source_row, slot)?;
            Ok(Qwen3_5AffineWeights::NativeBfloat16 { weight: updated })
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

/// Slices one expert row from `source` (axis 0, index `source_row`) and writes
/// it into `slot` of `destination` (axis 0). Uses `slice_update` which donates
/// the destination buffer when row-contiguous and uniquely held, so the write
/// copies only the one expert row instead of the whole tensor.
fn write_row_into_slot(
    runtime: &MlxRuntime,
    destination: &MlxArray,
    source: &MlxArray,
    source_row: i32,
    slot: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let destination_shape = destination.shape();
    if destination_shape.len() < 2 {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "write expert row into slot",
            description: "expert weight arrays must have at least two dimensions".to_owned(),
        });
    }
    // Slice the source expert row: [source_row, 0.., 0..] .. [source_row+1, end, end]
    let mut source_starts = vec![0_i32; destination_shape.len()];
    let mut source_stops = destination_shape.clone();
    let source_strides = vec![1_i32; destination_shape.len()];
    source_starts[0] = source_row;
    source_stops[0] = source_row + 1;
    let expert_row = runtime.slice(source, &source_starts, &source_stops, &source_strides)?;
    // Write that row into `slot` of the destination.
    let mut slot_starts = vec![0_i32; destination_shape.len()];
    let mut slot_stops = destination_shape.clone();
    let slot_strides = vec![1_i32; destination_shape.len()];
    slot_starts[0] = slot;
    slot_stops[0] = slot + 1;
    let updated = runtime.slice_update(
        destination,
        &expert_row,
        &slot_starts,
        &slot_stops,
        &slot_strides,
    )?;
    Ok(updated)
}
