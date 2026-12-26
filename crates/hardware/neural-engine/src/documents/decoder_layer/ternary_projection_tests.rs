use super::{
    SMALL_INPUT_GAIN, amplified_lookup_table_projection, dense_projection, lookup_table_projection,
};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::ternary_tables;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_sum_contraction_parts_into_the_whole_projection() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));
    let parts = [ternary_tables(6, 8), ternary_tables(6, 4)];

    let projected =
        lookup_table_projection(&mut graph, &x, "test", &parts, 6).expect("parts cover inputs");

    assert_eq!(projected.dimensions(), [1, 6, 1, 2]);
}

#[test]
fn should_refuse_parts_that_do_not_cover_every_input() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));
    let parts = [ternary_tables(6, 8)];

    let refused = lookup_table_projection(&mut graph, &x, "test", &parts, 6);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ProjectionPartsMismatch {
            covered_inputs: 8,
            expected_inputs: 12,
            ..
        })
    ));
}

#[test]
fn should_refuse_parts_with_another_output_width_and_an_empty_list() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 1).expect("feature"));

    let wrong_width = lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(4, 8)], 6);
    let no_parts = lookup_table_projection(&mut graph, &x, "test", &[], 6);

    assert!(matches!(
        wrong_width,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
    assert!(matches!(
        no_parts,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
}

#[test]
fn should_project_a_dense_weight_and_refuse_one_of_the_wrong_size() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));

    let projected = dense_projection(&mut graph, &x, "dense", &[0.5; 16], 2).expect("fits");
    let refused = dense_projection(&mut graph, &x, "dense", &[0.5; 15], 2);

    assert_eq!(projected.dimensions(), [1, 2, 1, 3]);
    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength { expected: 16, .. })
    ));
}

#[test]
fn should_keep_the_shape_and_add_two_scales_for_an_amplified_projection() {
    let mut plain_graph = MilGraph::new();
    let plain_input = plain_graph.input(GraphFeature::new("x", 8, 2).expect("feature"));
    lookup_table_projection(
        &mut plain_graph,
        &plain_input,
        "test",
        &[ternary_tables(6, 8)],
        6,
    )
    .expect("the projection builds");
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 2).expect("feature"));

    let projected =
        amplified_lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(6, 8)], 6)
            .expect("the projection builds");

    assert_eq!(projected.dimensions(), [1, 6, 1, 2]);
    assert!(graph.operation_count() > plain_graph.operation_count());
}

#[test]
fn should_use_a_gain_that_scales_and_unscales_without_rounding() {
    // A power of two only moves fp16's exponent.
    assert_eq!(SMALL_INPUT_GAIN.log2().fract(), 0.0);
    assert_eq!((0.1_f32 * SMALL_INPUT_GAIN) / SMALL_INPUT_GAIN, 0.1);
}

#[test]
fn should_refuse_an_amplified_projection_whose_parts_miss_inputs() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));

    let refused =
        amplified_lookup_table_projection(&mut graph, &x, "test", &[ternary_tables(6, 8)], 6);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::ProjectionPartsMismatch { .. })
    ));
}

#[test]
fn should_reject_factored_scales_with_mismatched_channel_length() {
    use crate::weights::factored_lookup_tables::FactoredProjectionScales;

    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 2).expect("feature"));
    let mut bad_part = ternary_tables(6, 8);
    bad_part.factored_scales = Some(FactoredProjectionScales {
        input_scales_fp16: vec![0x3c00; 7],
        row_scales_fp16: vec![0x3c00; 6],
    });

    let refused = lookup_table_projection(&mut graph, &x, "test", &[bad_part], 6);
    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            expected: 8,
            actual: 7,
            ..
        })
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn should_execute_factored_uint2_and_uint3_projections_on_ane_matching_reference() {
    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
    use crate::documents::package_layout::write_named_ml_package;
    use crate::weights::half_precision::{f16_bits_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits};
    use crate::weights::shared_lookup_tables::{LookupTableBits, SharedLookupTables};

    // 1024x1024 at width 256 crosses Core ML's standalone ANE dispatch cost
    // threshold so MLComputePlan places every op on the Neural Engine (off_ane = 0).
    let out_ch = 1024_usize;
    let in_ch = 1024_usize;
    let tokens = 256_usize;
    let checked_tokens = 16_usize;
    let mut fp16_weights = Vec::with_capacity(out_ch * in_ch);
    for row_index in 0..out_ch {
        let r_scale = 0.008_f32 + 0.00002 * (row_index as f32);
        for col_index in 0..in_ch {
            let b_scale = 0.75_f32 + 0.10 * ((col_index / 128) as f32);
            let sign = match (row_index * 5 + col_index * 11) % 4 {
                0 => 1.0_f32,
                1 => -1.0_f32,
                _ => 0.0_f32,
            };
            fp16_weights.push(f32_to_f16_bits(r_scale * b_scale * sign));
        }
    }
    let inputs_f32: Vec<f32> = (0..(in_ch * tokens))
        .map(|idx| ((idx % 17) as f32 - 8.0) * 0.0625)
        .collect();

    for code_bits in [LookupTableBits::Bits2, LookupTableBits::Bits3] {
        let part = SharedLookupTables::from_fp16_weights_with_factored_scales(
            &fp16_weights,
            out_ch,
            in_ch,
            8,
            128,
            code_bits,
        )
        .expect("factored encode");
        let expected = reference_projection_f32(
            &part.reconstructed_fp16(),
            &inputs_f32,
            out_ch,
            in_ch,
            tokens,
            checked_tokens,
        );

        let mut graph = MilGraph::new();
        let x = graph.input(GraphFeature::new("x", in_ch, tokens).expect("feature"));
        let y = lookup_table_projection(&mut graph, &x, "w", &[part], out_ch).expect("project");
        graph.output("y", &y).expect("output");
        let (interface, package) = graph.finish().expect("finish");
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let pkg_path =
            write_named_ml_package(temp_dir.path(), "factored_subbyte", &package).expect("write");
        let mut program =
            CoreMlGraphProgram::load(&pkg_path, interface, CoreMlComputeUnits::CpuAndNeuralEngine)
                .expect("load on ANE");
        if crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
            let report = program.placement_report().expect("placement report");
            assert!(
                report.operations_off_neural_engine().is_empty(),
                "{code_bits:?} placed operations off ANE: {report:?}"
            );
        }

        program
            .write_input("x", &f32_slice_to_f16_bits(&inputs_f32))
            .expect("write input");
        program.predict().expect("predict");
        let mut out_bits = vec![0_u16; out_ch * tokens];
        program.read_output("y", &mut out_bits).expect("read");
        for row_index in 0..out_ch {
            for tok_index in 0..checked_tokens {
                let exp = expected[row_index * checked_tokens + tok_index];
                let got = f16_bits_to_f32(out_bits[row_index * tokens + tok_index]);
                assert!(
                    (exp - got).abs() < 4.5e-2,
                    "{code_bits:?} ({row_index},{tok_index}) mismatch: exp={exp}, got={got}"
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn reference_projection_f32(
    weights_fp16: &[u16],
    inputs_f32: &[f32],
    out_ch: usize,
    in_ch: usize,
    tokens: usize,
    checked_tokens: usize,
) -> Vec<f32> {
    use crate::weights::half_precision::f16_bits_to_f32;
    let mut expected = vec![0.0_f32; out_ch * checked_tokens];
    for row_index in 0..out_ch {
        for tok_index in 0..checked_tokens {
            let mut sum = 0.0_f32;
            for col_index in 0..in_ch {
                sum += f16_bits_to_f32(weights_fp16[row_index * in_ch + col_index])
                    * inputs_f32[col_index * tokens + tok_index];
            }
            expected[row_index * checked_tokens + tok_index] = sum;
        }
    }
    expected
}
