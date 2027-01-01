//! Direct-MLX contracts for `astro_expert_cache` table slot writes of packed
//! affine pages: the table stays packed, a row write moves one expert's packed
//! words, scales, and biases, mismatched encodings or widths are rejected, and
//! table growth materializes weights and single-expert views in one GPU sync.

use super::qwen_expert_slot_page::write_expert_into_slot;
use super::*;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_text::expert_streaming::expert_slot_storage_fill_tests::test_runtime;
use engine_core::expert_paging::{ExpertSlotPage, ExpertWeightPage};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

const OUTPUT_ROWS: usize = 2;
const PACKED_WORDS_PER_ROW: usize = 8;
const SCALE_GROUPS_PER_ROW: usize = 1;
const FOUR_BIT_WIDTH: i32 = 4;
const EIGHT_BIT_WIDTH: i32 = 8;
const GROUP_SIZE: i32 = 64;

fn test_page(
    gate_projection: Qwen3_5AffineWeights,
    up_projection: Qwen3_5AffineWeights,
    down_projection: Qwen3_5AffineWeights,
) -> Qwen3_5PagedExpertWeights {
    Qwen3_5PagedExpertWeights {
        gate_projection,
        up_projection,
        down_projection,
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    }
}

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
    test_page(
        native_projection(1.0),
        native_projection(2.0),
        native_projection(3.0),
    )
}

/// One packed affine projection whose words encode their own expert and row,
/// tagged so the gate, up, and down pages carry distinct values.
fn tagged_affine_projection(
    runtime: &MlxRuntime,
    expert_count: usize,
    quantization_bits: i32,
    projection_tag: u32,
) -> Qwen3_5AffineWeights {
    let packed_words: Vec<u32> = (0..expert_count * OUTPUT_ROWS * PACKED_WORDS_PER_ROW)
        .map(|word_index| projection_tag * 1_000_000 + word_index as u32)
        .collect();
    let packed_weight = MlxArray::from_u32(
        &packed_words,
        &[
            expert_count as i32,
            OUTPUT_ROWS as i32,
            PACKED_WORDS_PER_ROW as i32,
        ],
    )
    .expect("the packed test page should upload");
    let scale_values: Vec<f32> = (0..expert_count * OUTPUT_ROWS * SCALE_GROUPS_PER_ROW)
        .map(|group_index| (projection_tag as f32) + (group_index as f32) / 8.0)
        .collect();
    let scales_shape = [
        expert_count as i32,
        OUTPUT_ROWS as i32,
        SCALE_GROUPS_PER_ROW as i32,
    ];
    let quantization_scales = runtime
        .astype(
            &runtime
                .array_from_f32(&scale_values, &scales_shape)
                .expect("the affine scales should upload"),
            MlxDtype::BFloat16,
        )
        .expect("the affine scales should convert to bfloat16");
    let quantization_biases = runtime
        .zeros(&scales_shape, MlxDtype::BFloat16)
        .expect("the affine biases should allocate");
    Qwen3_5AffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        quantization_bits,
        quantization_group_size: GROUP_SIZE,
    }
}

fn tagged_affine_page(
    runtime: &MlxRuntime,
    expert_count: usize,
    quantization_bits: i32,
) -> Qwen3_5PagedExpertWeights {
    test_page(
        tagged_affine_projection(runtime, expert_count, quantization_bits, 1),
        tagged_affine_projection(runtime, expert_count, quantization_bits, 2),
        tagged_affine_projection(runtime, expert_count, quantization_bits, 3),
    )
}

fn packed_words_and_scales(
    runtime: &MlxRuntime,
    projection: &Qwen3_5AffineWeights,
) -> (Vec<u32>, Vec<f32>, i32) {
    match projection {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_bits,
            ..
        } => (
            packed_weight
                .to_vec_u32()
                .expect("the packed words should read back"),
            runtime
                .array_to_vec_f32(
                    &runtime
                        .astype(quantization_scales, MlxDtype::Float32)
                        .expect("the affine scales should widen"),
                )
                .expect("the affine scales should read back"),
            *quantization_bits,
        ),
        other => panic!("the table must stay a packed affine page, got {other:?}"),
    }
}

fn assert_page_rebuilds_and_rejects_mismatched_array_counts(runtime: &MlxRuntime) {
    let native = native_page(runtime, 2);
    let mut page_arrays = Vec::new();
    native.append_page_arrays(&mut page_arrays);
    let retained_arrays: Vec<MlxArray> = page_arrays
        .iter()
        .map(|page_array| page_array.retain().expect("the array is retained"))
        .collect();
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
    let too_many: Vec<MlxArray> = page_arrays
        .iter()
        .chain(page_arrays.iter().take(1))
        .map(|page_array| page_array.retain().expect("the array is retained"))
        .collect();
    assert!(native.with_page_arrays(too_many).is_err());
}

fn affine_quantized_projection(
    runtime: &MlxRuntime,
    expert_count: i32,
    output_rows: i32,
    input_width: i32,
) -> Qwen3_5AffineWeights {
    let packed_columns = (input_width * 4) / 32;
    let scale_columns = input_width / 64;
    Qwen3_5AffineWeights::Quantized {
        packed_weight: runtime
            .zeros(
                &[expert_count, output_rows, packed_columns],
                MlxDtype::UInt32,
            )
            .expect("packed weights allocate lazily"),
        quantization_scales: runtime
            .zeros(
                &[expert_count, output_rows, scale_columns],
                MlxDtype::BFloat16,
            )
            .expect("scales allocate lazily"),
        quantization_biases: runtime
            .zeros(
                &[expert_count, output_rows, scale_columns],
                MlxDtype::BFloat16,
            )
            .expect("biases allocate lazily"),
        quantization_bits: 4,
        quantization_group_size: 64,
    }
}

fn affine_quantized_page(runtime: &MlxRuntime, expert_count: i32) -> Qwen3_5PagedExpertWeights {
    test_page(
        affine_quantized_projection(runtime, expert_count, 16, 512),
        affine_quantized_projection(runtime, expert_count, 16, 512),
        affine_quantized_projection(runtime, expert_count, 512, 64),
    )
}

fn assert_slot_writer_rejects_mismatched_representations(
    runtime: &MlxRuntime,
    four_bit_source: &Qwen3_5PagedExpertWeights,
) {
    let mut native_table = native_page(runtime, 2)
        .zeroed_table_like(runtime, 2)
        .expect("the native table should allocate");
    let native_mismatch_error =
        write_expert_into_slot(runtime, &mut native_table, four_bit_source, 0, 0)
            .expect_err("a packed affine row cannot land in a bfloat16 table");
    assert!(
        native_mismatch_error
            .to_string()
            .contains("mismatched quantization")
    );

    let mut four_bit_table = four_bit_source
        .zeroed_table_like(runtime, 2)
        .expect("the four-bit table should allocate");
    let native_source = native_page(runtime, 2);
    let reverse_mismatch_error =
        write_expert_into_slot(runtime, &mut four_bit_table, &native_source, 0, 0)
            .expect_err("a native row cannot land in a packed affine table");
    assert!(
        reverse_mismatch_error
            .to_string()
            .contains("mismatched quantization")
    );

    let eight_bit_source = tagged_affine_page(runtime, 2, EIGHT_BIT_WIDTH);
    let width_mismatch_error =
        write_expert_into_slot(runtime, &mut four_bit_table, &eight_bit_source, 0, 0)
            .expect_err("rows of another bit width must be rejected");
    assert!(
        width_mismatch_error
            .to_string()
            .contains("mismatched quantization")
    );
}

#[test]
#[file_serial]
fn should_keep_affine_tables_packed_write_single_slots_and_reject_mismatched_pages() {
    let runtime = test_runtime();
    let streamed_three_experts = tagged_affine_page(&runtime, 3, FOUR_BIT_WIDTH);
    let mut affine_table = streamed_three_experts
        .zeroed_table_like(&runtime, 5)
        .expect("the astro_expert_cache table should allocate");
    let (zero_words, zero_scales, quantization_bits) =
        packed_words_and_scales(&runtime, &affine_table.gate_projection);
    assert_eq!(quantization_bits, FOUR_BIT_WIDTH);
    assert_eq!(zero_words.len(), 5 * OUTPUT_ROWS * PACKED_WORDS_PER_ROW);
    assert!(zero_words.iter().all(|word| *word == 0));
    assert!(zero_scales.iter().all(|scale| *scale == 0.0));
    let packed_bytes_per_slot = (OUTPUT_ROWS * PACKED_WORDS_PER_ROW * 4
        + 2 * OUTPUT_ROWS * SCALE_GROUPS_PER_ROW * 2) as u64;
    assert_eq!(
        affine_table.resident_payload_byte_count(),
        5 * 3 * packed_bytes_per_slot
    );

    write_expert_into_slot(&runtime, &mut affine_table, &streamed_three_experts, 2, 1)
        .expect("the row write should succeed");
    let (table_words, table_scales, _) =
        packed_words_and_scales(&runtime, &affine_table.down_projection);
    let (source_words, source_scales, _) =
        packed_words_and_scales(&runtime, &streamed_three_experts.down_projection);
    let row_word_count = OUTPUT_ROWS * PACKED_WORDS_PER_ROW;
    assert_eq!(
        &table_words[row_word_count..2 * row_word_count],
        &source_words[2 * row_word_count..3 * row_word_count]
    );
    assert_eq!(
        &table_scales[OUTPUT_ROWS..2 * OUTPUT_ROWS],
        &source_scales[2 * OUTPUT_ROWS..3 * OUTPUT_ROWS]
    );
    assert!(
        table_words[..row_word_count].iter().all(|word| *word == 0)
            && table_words[2 * row_word_count..]
                .iter()
                .all(|word| *word == 0)
    );

    assert_slot_writer_rejects_mismatched_representations(&runtime, &streamed_three_experts);
    assert_page_rebuilds_and_rejects_mismatched_array_counts(&runtime);
}

#[test]
#[file_serial]
fn should_materialize_table_weights_and_single_expert_views_in_one_eval_and_skip_unquantized_views()
{
    let runtime = test_runtime();
    let mut astro_expert_cache = AstroExpertCache::new(2);
    astro_expert_cache.set_capacity(1024 * 1024 * 1024);
    for layer_index in 0..2 {
        let seed_page = affine_quantized_page(&runtime, 2);
        astro_expert_cache
            .queue_pending_routed_expert_insert(layer_index, &[0, 1], &seed_page, 2)
            .expect("seed insert queues");
    }
    astro_expert_cache
        .flush_pending_inserts(&runtime)
        .expect("seed tables flush");

    // Grow both 2-slot tables to 6 slots in one batch: resized table tensors and
    // 1-expert fused-MoE views must evaluate together in one blocking GPU sync (issue #2570).
    let counts_before_growth = graph_host_step::evaluation_counts();
    let growth_outcomes =
        astro_expert_cache.grow_tables_ahead_of_lookups_batch(&runtime, &[(0, 6), (1, 6)], 4);
    let growth_counts = graph_host_step::evaluation_counts().since(counts_before_growth);
    assert_eq!(growth_outcomes.len(), 2);
    for (_, growth_outcome) in growth_outcomes {
        assert!(growth_outcome.expect("table growth succeeds"));
    }
    assert_eq!(growth_counts.blocking_evaluations, 1);

    let counts_before_lookup = graph_host_step::evaluation_counts();
    for layer_index in 0..2 {
        let (grown_page, _) = astro_expert_cache
            .full_coverage_page(layer_index, &[0, 1], 16)
            .expect("grown table holds seeded experts");
        assert!(
            grown_page
                .retained_single_expert_views(&runtime)
                .expect("views lookup succeeds")
                .is_some()
        );
        assert!(
            grown_page
                .prepare_derived_views(&runtime)
                .expect("idempotent prepare succeeds")
                .is_none()
        );
    }
    assert_eq!(
        graph_host_step::evaluation_counts()
            .since(counts_before_lookup)
            .blocking_evaluations,
        0
    );

    let unquantized_page = native_page(&runtime, 3);
    astro_expert_cache::materialize_and_detach_table_weights(&runtime, &unquantized_page)
        .expect("unquantized table should materialize cleanly");
    let counts_before_unquantized_lookup = graph_host_step::evaluation_counts();
    assert!(
        unquantized_page
            .retained_single_expert_views(&runtime)
            .expect("views lookup should succeed")
            .is_none()
    );
    assert_eq!(
        graph_host_step::evaluation_counts()
            .since(counts_before_unquantized_lookup)
            .blocking_evaluations,
        0
    );
}
