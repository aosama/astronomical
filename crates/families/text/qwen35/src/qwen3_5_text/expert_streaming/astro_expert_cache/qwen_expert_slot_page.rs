//! Qwen's page of affine expert projections as an `astro_expert_cache`
//! table holds it: a zeroed table shaped like a streamed page, and one
//! expert's row written into a slot of each projection's arrays.

use astro_expert_cache::{pad_array_to_warm_capacity, write_row_into_slot};
use engine_core::expert_paging::ExpertSlotPage;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_text::expert_streaming::ExpertSlotStorageFiller;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;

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
