//! Re-encodes one contraction part of fp16 weights as 8-bit codes into lookup
//! tables that each span several output rows.
//!
//! The Neural Engine only runs lookup tables at its full rate when one table
//! spans several rows; one table per row is about 14 times slower (issue #161).
//! A 2-bit ternary checkpoint cannot keep its own per-block tables for that
//! reason, but it holds so few distinct values that 16 rows of a 1,024-channel
//! part fit one 256-entry table with nothing rounded: three values per block,
//! with many blocks sharing them. Where a table would overflow, the two closest
//! values merge, so the error lands where it is smallest.

use crate::documents::model_interface::ModelDocumentError;
use crate::weights::factored_lookup_tables::{
    FactoredProjectionScales, factor_and_normalize_fp16_weights,
};
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

/// Entries in an 8-bit table.
pub const LOOKUP_TABLE_ENTRY_COUNT: usize = 256;
const FP16_BIT_PATTERN_COUNT: usize = 1 << 16;
const FP16_SIGN_BIT: u16 = 0x8000;

/// Bit width of lookup-table indices supported by Core ML's
/// `constexpr_lut_to_dense` on the Neural Engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupTableBits {
    Bits2,
    Bits3,
    Bits4,
    Bits6,
    Bits8,
}

impl LookupTableBits {
    #[must_use]
    pub const fn entry_count(self) -> usize {
        1_usize << self.bit_width()
    }

    #[must_use]
    pub const fn bit_width(self) -> usize {
        match self {
            Self::Bits2 => 2,
            Self::Bits3 => 3,
            Self::Bits4 => 4,
            Self::Bits6 => 6,
            Self::Bits8 => 8,
        }
    }
}

/// Row-major `[output_channels][input_channels]` codes, with one padded table
/// per `rows_per_table` rows and optional rank-1 factored channel scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedLookupTables {
    pub output_channels: usize,
    pub input_channels: usize,
    pub rows_per_table: usize,
    pub code_bits: LookupTableBits,
    pub codes: Vec<u8>,
    pub fp16_tables: Vec<u16>,
    pub factored_scales: Option<FactoredProjectionScales>,
    /// Weights whose value moved because their table overflowed.
    pub merged_weight_count: usize,
}

/// A run of neighbouring values, in the sortable order, sharing one entry.
#[derive(Clone, Copy)]
struct ValueGroup {
    first_sortable: u16,
    last_sortable: u16,
    occurrence_count: u64,
    weighted_sum: f64,
    is_pinned_zero: bool,
}

impl ValueGroup {
    fn weighted_mean(self) -> f64 {
        if self.is_pinned_zero || self.occurrence_count == 0 {
            0.0
        } else {
            self.weighted_sum / self.occurrence_count as f64
        }
    }
}

/// Reused across tables so a part with thousands of tables allocates once.
struct TableScratch {
    is_present: Vec<bool>,
    occurrence_counts: Vec<u32>,
    sortable_to_code: Vec<u8>,
    distinct_sortable: Vec<u16>,
}

impl SharedLookupTables {
    pub fn from_fp16_weights(
        fp16_weights: &[u16],
        output_channels: usize,
        input_channels: usize,
        rows_per_table: usize,
    ) -> Result<Self, ModelDocumentError> {
        Self::from_fp16_weights_with_bits(
            fp16_weights,
            output_channels,
            input_channels,
            rows_per_table,
            LookupTableBits::Bits8,
        )
    }

    pub fn from_fp16_weights_with_bits(
        fp16_weights: &[u16],
        output_channels: usize,
        input_channels: usize,
        rows_per_table: usize,
        code_bits: LookupTableBits,
    ) -> Result<Self, ModelDocumentError> {
        validate_shape(
            fp16_weights.len(),
            output_channels,
            input_channels,
            rows_per_table,
        )?;
        let entry_count = code_bits.entry_count();
        let mut encoded = Self {
            output_channels,
            input_channels,
            rows_per_table,
            code_bits,
            codes: vec![0; fp16_weights.len()],
            fp16_tables: Vec::with_capacity(output_channels / rows_per_table * entry_count),
            factored_scales: None,
            merged_weight_count: 0,
        };
        let mut scratch = TableScratch {
            is_present: vec![false; FP16_BIT_PATTERN_COUNT],
            occurrence_counts: vec![0; FP16_BIT_PATTERN_COUNT],
            sortable_to_code: vec![0; FP16_BIT_PATTERN_COUNT],
            distinct_sortable: Vec::with_capacity(LOOKUP_TABLE_ENTRY_COUNT * 4),
        };
        let table_weight_count = rows_per_table * input_channels;
        for (table_index, table_weights) in
            fp16_weights.chunks_exact(table_weight_count).enumerate()
        {
            let table_codes =
                &mut encoded.codes[table_index * table_weight_count..][..table_weight_count];
            encoded.merged_weight_count += encode_one_table(
                table_weights,
                table_codes,
                &mut encoded.fp16_tables,
                entry_count,
                &mut scratch,
            );
        }
        Ok(encoded)
    }

    /// Factors per-row and per-input-block magnitudes out of `fp16_weights`
    /// before lookup-table quantization so sub-byte palettes (`Bits2` / `Bits3`)
    /// preserve block-scale variation on the Apple Neural Engine (issue #3543).
    pub fn from_fp16_weights_with_factored_scales(
        fp16_weights: &[u16],
        output_channels: usize,
        input_channels: usize,
        rows_per_table: usize,
        block_input_columns: usize,
        code_bits: LookupTableBits,
    ) -> Result<Self, ModelDocumentError> {
        validate_shape(
            fp16_weights.len(),
            output_channels,
            input_channels,
            rows_per_table,
        )?;
        let (normalized_fp16, scales) = factor_and_normalize_fp16_weights(
            fp16_weights,
            output_channels,
            input_channels,
            block_input_columns,
        )?;
        let mut encoded = Self::from_fp16_weights_with_bits(
            &normalized_fp16,
            output_channels,
            input_channels,
            rows_per_table,
            code_bits,
        )?;
        encoded.factored_scales = Some(scales);
        Ok(encoded)
    }

    /// The fp16 weights the tables (and any factored row/input scales)
    /// reconstruct, row-major.
    #[must_use]
    pub fn reconstructed_fp16(&self) -> Vec<u16> {
        let entry_count = self.code_bits.entry_count();
        let table_weight_count = self.rows_per_table * self.input_channels;
        let mut reconstructed = Vec::with_capacity(self.codes.len());
        for (weight_index, code) in self.codes.iter().enumerate() {
            let table_index = weight_index / table_weight_count;
            let raw_entry = self.fp16_tables[table_index * entry_count + usize::from(*code)];
            let scaled_entry = match &self.factored_scales {
                None => raw_entry,
                Some(scales) => {
                    let row_index = weight_index / self.input_channels;
                    let col_index = weight_index % self.input_channels;
                    let row_scale = f16_bits_to_f32(scales.row_scales_fp16[row_index]);
                    let col_scale = f16_bits_to_f32(scales.input_scales_fp16[col_index]);
                    f32_to_f16_bits(f16_bits_to_f32(raw_entry) * row_scale * col_scale)
                }
            };
            reconstructed.push(scaled_entry);
        }
        reconstructed
    }
}

fn validate_shape(
    weight_count: usize,
    output_channels: usize,
    input_channels: usize,
    rows_per_table: usize,
) -> Result<(), ModelDocumentError> {
    if rows_per_table == 0 || !output_channels.is_multiple_of(rows_per_table) {
        return Err(ModelDocumentError::UnevenLookupTableRows {
            output_channels,
            rows_per_table,
        });
    }
    let expected_count = output_channels * input_channels;
    if weight_count != expected_count || expected_count == 0 {
        return Err(ModelDocumentError::WeightCountMismatch {
            expected: expected_count,
            actual: weight_count,
        });
    }
    Ok(())
}

/// Returns how many weights moved because this table overflowed.
fn encode_one_table(
    table_weights: &[u16],
    table_codes: &mut [u8],
    fp16_tables: &mut Vec<u16>,
    entry_count: usize,
    scratch: &mut TableScratch,
) -> usize {
    collect_distinct_values(table_weights, scratch);
    let groups = groups_within_table_capacity(
        &scratch.distinct_sortable,
        &scratch.occurrence_counts,
        entry_count,
    );
    let mut merged_weight_count = 0;
    let first_entry = fp16_tables.len();
    for (code, group) in groups.iter().enumerate() {
        fp16_tables.push(group_entry_fp16(*group));
        let is_merged_group = group.first_sortable != group.last_sortable;
        for sortable_value in group.first_sortable..=group.last_sortable {
            let pattern_index = usize::from(sortable_value);
            scratch.sortable_to_code[pattern_index] = code as u8;
            if is_merged_group {
                merged_weight_count += scratch.occurrence_counts[pattern_index] as usize;
            }
        }
    }
    // Core ML requires every table to hold exactly 2^bits entries; the padding
    // is never indexed because no code reaches it.
    fp16_tables.resize(first_entry + entry_count, 0);
    for (weight_code, fp16_weight) in table_codes.iter_mut().zip(table_weights) {
        *weight_code = scratch.sortable_to_code[usize::from(sortable_fp16(*fp16_weight))];
    }
    clear_scratch(scratch);
    merged_weight_count
}

fn collect_distinct_values(table_weights: &[u16], scratch: &mut TableScratch) {
    for fp16_weight in table_weights {
        let sortable_value = sortable_fp16(*fp16_weight);
        let pattern_index = usize::from(sortable_value);
        if !scratch.is_present[pattern_index] {
            scratch.is_present[pattern_index] = true;
            scratch.distinct_sortable.push(sortable_value);
        }
        scratch.occurrence_counts[pattern_index] += 1;
    }
    scratch.distinct_sortable.sort_unstable();
}

fn clear_scratch(scratch: &mut TableScratch) {
    for sortable_value in &scratch.distinct_sortable {
        scratch.is_present[usize::from(*sortable_value)] = false;
        scratch.occurrence_counts[usize::from(*sortable_value)] = 0;
    }
    scratch.distinct_sortable.clear();
}

/// Merges neighbouring clusters with the smallest Ward squared-error increase
/// until the table fits `entry_count`. Exact zero weights stay pinned as their
/// own cluster so ternary sparsity is never biased by nearby non-zero scales.
fn groups_within_table_capacity(
    distinct_sortable: &[u16],
    occurrence_counts: &[u32],
    entry_count: usize,
) -> Vec<ValueGroup> {
    let mut groups = Vec::with_capacity(distinct_sortable.len());
    for sortable_value in distinct_sortable {
        let count = u64::from(occurrence_counts[usize::from(*sortable_value)]);
        let numeric_value = f64::from(value_of_sortable(*sortable_value));
        groups.push(ValueGroup {
            first_sortable: *sortable_value,
            last_sortable: *sortable_value,
            occurrence_count: count,
            weighted_sum: numeric_value * count as f64,
            is_pinned_zero: numeric_value == 0.0,
        });
    }
    while groups.len() > entry_count {
        let merge_index = lowest_error_merge_index(&groups);
        let right = groups[merge_index + 1];
        groups[merge_index].last_sortable = right.last_sortable;
        groups[merge_index].occurrence_count += right.occurrence_count;
        groups[merge_index].weighted_sum += right.weighted_sum;
        groups[merge_index].is_pinned_zero = false;
        groups.remove(merge_index + 1);
    }
    groups
}

fn lowest_error_merge_index(groups: &[ValueGroup]) -> usize {
    let mut best_index = 0;
    let mut best_cost = f64::INFINITY;
    for (group_index, neighbours) in groups.windows(2).enumerate() {
        if neighbours[0].is_pinned_zero || neighbours[1].is_pinned_zero {
            continue;
        }
        let left_count = neighbours[0].occurrence_count as f64;
        let right_count = neighbours[1].occurrence_count as f64;
        let mean_gap = neighbours[1].weighted_mean() - neighbours[0].weighted_mean();
        let ward_cost =
            (left_count * right_count / (left_count + right_count)) * mean_gap * mean_gap;
        if ward_cost < best_cost {
            best_cost = ward_cost;
            best_index = group_index;
        }
    }
    best_index
}

fn group_entry_fp16(group: ValueGroup) -> u16 {
    if group.first_sortable == group.last_sortable {
        return unsortable_fp16(group.first_sortable);
    }
    f32_to_f16_bits(group.weighted_mean() as f32)
}

fn value_of_sortable(sortable_value: u16) -> f32 {
    f16_bits_to_f32(unsortable_fp16(sortable_value))
}

/// Maps an fp16 bit pattern to an integer that orders like its value, so the
/// values sort without a comparison callback and neighbours stay adjacent.
fn sortable_fp16(fp16_bits: u16) -> u16 {
    if fp16_bits & FP16_SIGN_BIT == 0 {
        fp16_bits | FP16_SIGN_BIT
    } else {
        !fp16_bits
    }
}

fn unsortable_fp16(sortable_value: u16) -> u16 {
    if sortable_value & FP16_SIGN_BIT != 0 {
        sortable_value & !FP16_SIGN_BIT
    } else {
        !sortable_value
    }
}

#[cfg(test)]
#[path = "shared_lookup_tables_tests.rs"]
mod tests;
