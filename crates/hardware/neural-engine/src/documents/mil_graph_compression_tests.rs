use super::{LutWeightSpec, SubByteLutBits};
use crate::documents::mil_graph::{MilGraph, MilGraphError};

#[test]
fn should_reject_mismatched_lut_and_sparse_lengths() {
    let mut graph = MilGraph::new();
    let bad_lut = graph.lut_to_dense_weight(&LutWeightSpec {
        indices_dimensions: &[2, 2, 1, 1],
        indices: &[0, 1],
        code_bits: SubByteLutBits::Bits2,
        lut_dimensions: &[1, 1, 1, 1, 4, 1],
        lut_fp16: &[0; 4],
        vector_axis: None,
    });
    assert!(matches!(
        bad_lut,
        Err(MilGraphError::ConstantValueCount { .. })
    ));

    let bad_sparse = graph.sparse_fp16_weight(&[2, 2, 1, 1], &[1, 0, 1, 0], &[0x3c00]);
    assert!(matches!(
        bad_sparse,
        Err(MilGraphError::ConstantValueCount {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}

#[cfg(target_os = "macos")]
mod macos_core_ml_contracts {
    use super::super::SparseLutWeightSpec;
    use super::*;
    use crate::documents::mil_graph::GraphValue;
    use crate::documents::test_support::run_single_input_graph_cpu;
    use crate::graph_interface::GraphFeature;
    use crate::weights::half_precision::f32_slice_to_f16_bits;

    const TERNARY_WEIGHTS: [f32; 16] = [
        0.5, 0.0, -0.5, 0.0, 0.0, 0.25, 0.0, -0.25, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25,
    ];
    const ROW_SCALES: [f32; 4] = [0.5, 0.25, 0.5, 0.25];
    const INPUT_ACTIVATIONS: [f32; 8] = [1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.5, -0.25];

    fn reference_conv_output() -> Vec<f32> {
        let mut expected = vec![0.0_f32; 8];
        for row_index in 0..4 {
            for col_index in 0..2 {
                for in_index in 0..4 {
                    expected[row_index * 2 + col_index] += TERNARY_WEIGHTS
                        [row_index * 4 + in_index]
                        * INPUT_ACTIVATIONS[in_index * 2 + col_index];
                }
            }
        }
        expected
    }

    fn verify_conv_matches_reference(
        label: &str,
        build_weight: impl FnOnce(&mut MilGraph) -> GraphValue,
    ) {
        let mut graph = MilGraph::new();
        let input_tensor = graph.input(GraphFeature::new("x", 4, 2).expect("feature"));
        let weight_tensor = build_weight(&mut graph);
        let output_tensor = graph
            .convolution(&input_tensor, &weight_tensor, [0, 0, 0, 0], 1)
            .expect("convolution");
        graph.output("y", &output_tensor).expect("output");
        let actual = run_single_input_graph_cpu(graph, label, "x", &INPUT_ACTIVATIONS, "y", 8);
        let expected = reference_conv_output();
        for (slot_index, (&ref_val, &got_val)) in expected.iter().zip(actual.iter()).enumerate() {
            let abs_err = (ref_val - got_val).abs();
            assert!(
                abs_err < 1.0e-3,
                "{label} slot {slot_index} mismatch: ref={ref_val}, got={got_val}, abs_err={abs_err}"
            );
        }
    }

    #[test]
    fn should_compile_and_match_reference_for_uint2_lut_op() {
        let mut lut_fp16 = Vec::with_capacity(16);
        let mut indices = Vec::with_capacity(16);
        for (row_index, &scale) in ROW_SCALES.iter().enumerate() {
            lut_fp16.extend_from_slice(&f32_slice_to_f16_bits(&[0.0, scale, -scale, 0.0]));
            for in_index in 0..4 {
                let weight = TERNARY_WEIGHTS[row_index * 4 + in_index];
                indices.push(if weight > 0.0 {
                    1
                } else if weight < 0.0 {
                    2
                } else {
                    0
                });
            }
        }
        verify_conv_matches_reference("uint2_lut", |graph| {
            graph
                .lut_to_dense_weight(&LutWeightSpec {
                    indices_dimensions: &[4, 4, 1, 1],
                    indices: &indices,
                    code_bits: SubByteLutBits::Bits2,
                    lut_dimensions: &[4, 1, 1, 1, 4, 1],
                    lut_fp16: &lut_fp16,
                    vector_axis: None,
                })
                .expect("uint2 lut")
        });
    }

    #[test]
    fn should_compile_and_match_reference_for_vector_uint2_lut_op() {
        let mut vec_lut = Vec::with_capacity(32);
        let mut vec_indices = Vec::with_capacity(8);
        for row_index in 0..4 {
            let pair_zero = [
                TERNARY_WEIGHTS[row_index * 4],
                TERNARY_WEIGHTS[row_index * 4 + 1],
            ];
            let pair_one = [
                TERNARY_WEIGHTS[row_index * 4 + 2],
                TERNARY_WEIGHTS[row_index * 4 + 3],
            ];
            vec_lut.extend_from_slice(&f32_slice_to_f16_bits(&[
                pair_zero[0],
                pair_zero[1],
                pair_one[0],
                pair_one[1],
                0.0,
                0.0,
                0.0,
                0.0,
            ]));
            vec_indices.extend_from_slice(&[0_u8, 1_u8]);
        }
        verify_conv_matches_reference("vector_uint2_lut", |graph| {
            graph
                .lut_to_dense_weight(&LutWeightSpec {
                    indices_dimensions: &[4, 2, 1, 1],
                    indices: &vec_indices,
                    code_bits: SubByteLutBits::Bits2,
                    lut_dimensions: &[4, 1, 1, 1, 4, 2],
                    lut_fp16: &vec_lut,
                    vector_axis: Some(1),
                })
                .expect("vector uint2 lut")
        });
    }

    fn ternary_nonzero_mask() -> Vec<u8> {
        TERNARY_WEIGHTS
            .iter()
            .map(|&weight| u8::from(weight != 0.0))
            .collect()
    }

    #[test]
    fn should_compile_and_match_reference_for_sparse_fp16_op() {
        let mask_uint1 = ternary_nonzero_mask();
        let nonzero_f32: Vec<f32> = TERNARY_WEIGHTS
            .iter()
            .copied()
            .filter(|&weight| weight != 0.0)
            .collect();
        let nonzero_fp16 = f32_slice_to_f16_bits(&nonzero_f32);
        verify_conv_matches_reference("sparse_fp16", |graph| {
            graph
                .sparse_fp16_weight(&[4, 4, 1, 1], &mask_uint1, &nonzero_fp16)
                .expect("sparse fp16")
        });
    }

    #[test]
    fn should_compile_and_match_reference_for_sparse_uint1_lut_op() {
        let mask_uint1 = ternary_nonzero_mask();
        let mut lut_fp16 = Vec::with_capacity(8);
        let mut nonzero_indices = Vec::with_capacity(8);
        for (row_index, &scale) in ROW_SCALES.iter().enumerate() {
            lut_fp16.extend_from_slice(&f32_slice_to_f16_bits(&[scale, -scale]));
            for in_index in 0..4 {
                let weight = TERNARY_WEIGHTS[row_index * 4 + in_index];
                if weight != 0.0 {
                    nonzero_indices.push(u8::from(weight < 0.0));
                }
            }
        }
        verify_conv_matches_reference("sparse_uint1_lut", |graph| {
            graph
                .sparse_lut_weight(&SparseLutWeightSpec {
                    dimensions: &[4, 4, 1, 1],
                    mask_uint1: &mask_uint1,
                    nonzero_indices: &nonzero_indices,
                    code_bits: SubByteLutBits::Bits1,
                    lut_dimensions: &[4, 1, 1, 1, 2, 1],
                    lut_fp16: &lut_fp16,
                })
                .expect("sparse uint1 lut")
        });
    }
}
