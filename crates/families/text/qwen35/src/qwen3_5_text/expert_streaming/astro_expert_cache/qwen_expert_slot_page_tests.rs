//! Direct-MLX contracts for warm-table slot writes of packed jangtq2 codebook
//! pages: the table keeps the packed codes and row scales (never a decoded
//! copy), a row write moves exactly one expert's codes and scales, and the
//! writer refuses representation and bit-width mismatches.

use super::qwen_expert_slot_page::write_expert_into_slot;
use super::*;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_text::expert_streaming::expert_slot_storage_fill_tests::test_runtime;
use engine_core::expert_paging::{ExpertSlotPage, ExpertWeightPage};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

const OUTPUT_ROWS: usize = 2;
/// One 32-code group at 2 bits: two uint32 words per row.
const WORDS_PER_ROW: usize = 2;
const TWO_BIT_WIDTH: u32 = 2;
const THREE_BIT_WIDTH: u32 = 3;

/// A native page of `expert_count` experts, four values a projection.
fn native_page(runtime: &MlxRuntime, expert_count: usize) -> Qwen3_5PagedExpertWeights {
    let native_projection = |fill: f32| Qwen3_5AffineWeights::Unquantized {
        weight: runtime
            .array_from_f32(
                &vec![fill; expert_count * 4],
                &[
                    i32::try_from(expert_count).expect("the expert count fits i32"),
                    4,
                ],
            )
            .expect("the test projection should be valid"),
    };
    let no_rotation = jangtq2_qwen35::configuration::Jangtq2CodebookRotation::NoRotation;
    Qwen3_5PagedExpertWeights {
        gate_projection: native_projection(1.0),
        up_projection: native_projection(2.0),
        down_projection: native_projection(3.0),
        gate_activation_rotation: no_rotation,
        up_activation_rotation: no_rotation,
        down_activation_rotation: no_rotation,
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    }
}

/// A packed page whose words encode their own expert and row so a row read
/// back from a slot identifies exactly where it came from.
fn packed_codebook_page(
    runtime: &MlxRuntime,
    expert_count: usize,
    codebook_bit_width: u32,
) -> Qwen3_5PagedExpertWeights {
    Qwen3_5PagedExpertWeights {
        gate_projection: tagged_codebook_projection(runtime, expert_count, codebook_bit_width, 1),
        up_projection: tagged_codebook_projection(runtime, expert_count, codebook_bit_width, 2),
        down_projection: tagged_codebook_projection(runtime, expert_count, codebook_bit_width, 3),
        gate_activation_rotation:
            jangtq2_qwen35::configuration::Jangtq2CodebookRotation::Hadamard32,
        up_activation_rotation: jangtq2_qwen35::configuration::Jangtq2CodebookRotation::Hadamard32,
        down_activation_rotation:
            jangtq2_qwen35::configuration::Jangtq2CodebookRotation::Hadamard32,
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    }
}

fn packed_words_and_scales(
    runtime: &MlxRuntime,
    projection: &Qwen3_5AffineWeights,
) -> (Vec<u32>, Vec<f32>, u32) {
    match projection {
        Qwen3_5AffineWeights::Jangtq2Codebook {
            packed_code_words,
            row_scales,
            codebook_bit_width,
        } => (
            packed_code_words
                .to_vec_u32()
                .expect("the packed words should read back"),
            runtime
                .array_to_vec_f32(
                    &runtime
                        .astype(row_scales, MlxDtype::Float32)
                        .expect("the row scales should widen"),
                )
                .expect("the row scales should read back"),
            *codebook_bit_width,
        ),
        other => panic!("the table must stay a packed codebook page, got {other:?}"),
    }
}

#[test]
#[file_serial]
fn should_pad_a_packed_codebook_page_to_warm_capacity_without_decoding_it() {
    let runtime = test_runtime();
    let streamed = packed_codebook_page(&runtime, 2, TWO_BIT_WIDTH);
    let table = streamed
        .zeroed_table_like(&runtime, 5)
        .expect("the warm table should be created");
    let (packed_words, row_scales, codebook_bit_width) =
        packed_words_and_scales(&runtime, &table.gate_projection);
    assert_eq!(codebook_bit_width, TWO_BIT_WIDTH);
    assert_eq!(packed_words.len(), 5 * OUTPUT_ROWS * WORDS_PER_ROW);
    assert!(packed_words.iter().all(|word| *word == 0));
    assert_eq!(row_scales.len(), 5 * OUTPUT_ROWS);
    assert!(row_scales.iter().all(|scale| *scale == 0.0));
    // Packed storage is the whole point: five slots of a 2×2-word page are
    // 5 × 2 × 2 × 4 bytes of codes plus 5 × 2 × 2 bytes of float16 scales.
    let packed_bytes_per_slot = (OUTPUT_ROWS * WORDS_PER_ROW * 4 + OUTPUT_ROWS * 2) as u64;
    assert_eq!(
        engine_core::expert_paging::ExpertWeightPage::resident_payload_byte_count(&table),
        5 * 3 * packed_bytes_per_slot
    );
}

#[test]
#[file_serial]
fn should_write_one_expert_row_of_codes_and_scales_into_a_slot() {
    let runtime = test_runtime();
    let streamed = packed_codebook_page(&runtime, 3, TWO_BIT_WIDTH);
    let mut table = streamed
        .zeroed_table_like(&runtime, 4)
        .expect("the warm table should be created");
    write_expert_into_slot(&runtime, &mut table, &streamed, 2, 1)
        .expect("the row write should succeed");
    let (table_words, table_scales, _) = packed_words_and_scales(&runtime, &table.down_projection);
    let (source_words, source_scales, _) =
        packed_words_and_scales(&runtime, &streamed.down_projection);
    let row_word_count = OUTPUT_ROWS * WORDS_PER_ROW;
    assert_eq!(
        &table_words[row_word_count..2 * row_word_count],
        &source_words[2 * row_word_count..3 * row_word_count],
        "slot 1 must hold expert 2's packed words"
    );
    assert_eq!(
        &table_scales[OUTPUT_ROWS..2 * OUTPUT_ROWS],
        &source_scales[2 * OUTPUT_ROWS..3 * OUTPUT_ROWS],
        "slot 1 must hold expert 2's row scales"
    );
    assert!(
        table_words[..row_word_count].iter().all(|word| *word == 0)
            && table_words[2 * row_word_count..]
                .iter()
                .all(|word| *word == 0),
        "no other slot may change"
    );
}

#[test]
#[file_serial]
fn should_reject_writing_a_packed_codebook_row_into_a_native_table() {
    let runtime = test_runtime();
    let native = native_page(&runtime, 2);
    let mut native_table = native
        .zeroed_table_like(&runtime, 2)
        .expect("the native warm table should be created");
    let packed = packed_codebook_page(&runtime, 2, TWO_BIT_WIDTH);
    let error = write_expert_into_slot(&runtime, &mut native_table, &packed, 0, 0)
        .expect_err("a packed row cannot land in a bfloat16 table");
    assert!(error.to_string().contains("mismatched quantization"));
}

#[test]
#[file_serial]
fn should_reject_packed_codebook_rows_of_a_different_bit_width() {
    let runtime = test_runtime();
    let two_bit = packed_codebook_page(&runtime, 2, TWO_BIT_WIDTH);
    let mut two_bit_table = two_bit
        .zeroed_table_like(&runtime, 2)
        .expect("the two-bit warm table should be created");
    let three_bit = packed_codebook_page(&runtime, 2, THREE_BIT_WIDTH);
    let error = write_expert_into_slot(&runtime, &mut two_bit_table, &three_bit, 0, 0)
        .expect_err("rows of another bit width would decode with the wrong level table");
    assert!(error.to_string().contains("mismatched quantization"));
}

/// One packed codebook projection whose words encode their own expert and
/// row, tagged so the gate, up, and down pages of a test page carry
/// distinct, predictable values.
fn tagged_codebook_projection(
    runtime: &MlxRuntime,
    expert_count: usize,
    codebook_bit_width: u32,
    projection_tag: u32,
) -> Qwen3_5AffineWeights {
    let packed_words: Vec<u32> = (0..expert_count * OUTPUT_ROWS * WORDS_PER_ROW)
        .map(|word_index| projection_tag * 1_000_000 + word_index as u32)
        .collect();
    let packed_code_words = MlxArray::from_u32(
        &packed_words,
        &[
            expert_count as i32,
            OUTPUT_ROWS as i32,
            WORDS_PER_ROW as i32,
        ],
    )
    .expect("the packed test page should upload");
    let row_scales_host: Vec<f32> = (0..expert_count * OUTPUT_ROWS)
        .map(|row_index| (projection_tag as f32) + (row_index as f32) / 8.0)
        .collect();
    let row_scales = runtime
        .astype(
            &runtime
                .array_from_f32(&row_scales_host, &[expert_count as i32, OUTPUT_ROWS as i32])
                .expect("the row scales should upload"),
            MlxDtype::Float16,
        )
        .expect("the row scales should convert to float16");
    Qwen3_5AffineWeights::Jangtq2Codebook {
        packed_code_words,
        row_scales,
        codebook_bit_width,
    }
}

#[test]
#[file_serial]
fn should_rebuild_a_page_over_its_own_arrays_and_refuse_any_other_count() {
    let runtime = test_runtime();
    let native = native_page(&runtime, 2);
    let mut page_arrays = Vec::new();
    native.append_page_arrays(&mut page_arrays);
    let mut retained_arrays = Vec::new();
    for page_array in &page_arrays {
        retained_arrays.push(page_array.retain().expect("the array is retained"));
    }
    let rebuilt = native
        .with_page_arrays(retained_arrays)
        .expect("a page rebuilds over its own arrays");
    assert_eq!(
        rebuilt.resident_payload_byte_count(),
        native.resident_payload_byte_count()
    );
    assert!(matches!(
        rebuilt.gate_projection,
        Qwen3_5AffineWeights::Unquantized { .. }
    ));
    let too_few = vec![page_arrays[0].retain().expect("the array is retained")];
    assert!(native.with_page_arrays(too_few).is_err());
    let mut too_many = Vec::new();
    for page_array in page_arrays.iter().chain(page_arrays.iter().take(1)) {
        too_many.push(page_array.retain().expect("the array is retained"));
    }
    assert!(native.with_page_arrays(too_many).is_err());
}
