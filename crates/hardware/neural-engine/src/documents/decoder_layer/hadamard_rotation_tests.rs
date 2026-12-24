use super::{
    hadamard_rotated, hadamard_rotated_by_matmul, hadamard_rotated_factored,
    hadamard_rotated_in_stages, signed_hadamard_blocks,
};
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::MilGraph;
use crate::documents::package_layout::write_named_ml_package;
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::{
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};

#[test]
fn should_fold_each_blocks_signs_into_the_columns_of_the_hadamard_matrix() {
    // H₂ = [[1, 1], [1, −1]]; block 0 negates column 1, block 1 column 0.
    let positive = f32_to_f16_bits(1.0);
    let negative = f32_to_f16_bits(-1.0);

    let signed_blocks = signed_hadamard_blocks(&[1.0, -1.0, -1.0, 1.0], 2).expect("unit signs");

    assert_eq!(
        signed_blocks,
        [
            positive, negative, positive, positive, negative, positive, negative, negative
        ]
    );
}

#[test]
fn should_write_a_one_token_rotation_without_a_matmul() {
    let document = written_rotation(1, RotationChoice::ByWidth);
    assert!(!document_contains_matmul(&document));
}

#[test]
fn should_write_a_wider_rotation_as_a_matmul() {
    let document = written_rotation(3, RotationChoice::ByWidth);
    assert!(document_contains_matmul(&document));
}

#[test]
fn should_keep_the_matmul_for_one_token_when_asked() {
    let document = written_rotation(1, RotationChoice::Matmul);
    assert!(document_contains_matmul(&document));
}

#[test]
fn should_rotate_into_the_same_shape() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));
    let operation_count = graph.operation_count();

    let rotated = hadamard_rotated(&mut graph, &x, &[1.0; 8], 4).expect("rotation builds");

    assert_eq!(rotated.dimensions(), [1, 8, 1, 3]);
    assert!(graph.operation_count() > operation_count);
}

#[test]
fn should_refuse_a_sign_that_is_not_plus_or_minus_one() {
    let refused = signed_hadamard_blocks(&[1.0, 0.5, -1.0, 1.0], 2);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::RotationSignNotUnit { sign_index: 1, .. })
    ));
}

#[test]
fn should_refuse_channels_that_do_not_fill_whole_blocks() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 6, 1).expect("feature"));

    let refused = hadamard_rotated(&mut graph, &x, &[1.0; 6], 4);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::UnevenRotationBlocks {
            channel_count: 6,
            block_size: 4
        })
    ));
}

#[test]
fn should_refuse_a_rotation_block_that_is_not_a_power_of_two() {
    let mut graph = MilGraph::new();
    let activations = graph.input(GraphFeature::new("activations", 6, 1).expect("feature"));

    let refused = hadamard_rotated_in_stages(
        &mut graph,
        &activations,
        &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        6,
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::RotationBlockNotPowerOfTwo { block_size: 6 })
    ));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_match_the_matmul_rotation_on_one_channel_blocks() {
    assert_stages_match_the_matmul(&[0.5, -0.25], &[1.0, -1.0], 1, 1);
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_match_the_matmul_rotation_on_a_short_block() {
    // Eight channels, two tokens, channel-major: each channel's tokens are adjacent.
    let activations = [
        0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.8, -0.6, 0.2, 0.9, -0.4, 0.15, 0.55, -0.35, 0.05, -0.85,
    ];
    let signs = [1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0];
    assert_stages_match_the_matmul(&activations, &signs, 8, 2);
}

fn assert_stages_match_the_matmul(
    activations: &[f32],
    signs: &[f32],
    block_size: usize,
    token_count: usize,
) {
    let channel_count = activations.len() / token_count;
    let matmul_output = predict_rotation(false, activations, signs, block_size, token_count);
    let staged_output = predict_rotation(true, activations, signs, block_size, token_count);
    let reference = reference_rotation(activations, signs, block_size);
    assert_near_reference(&matmul_output, &reference, channel_count);
    assert_near_reference(&staged_output, &reference, channel_count);
}

fn assert_near_reference(fp16_output: &[u16], reference: &[f32], channel_count: usize) {
    let output = f16_bits_slice_to_f32(fp16_output);
    for (element_index, (actual, expected)) in output.iter().zip(reference).enumerate() {
        let scale = expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= scale * 2.0e-2,
            "element {element_index} of {channel_count} channels: {actual} against {expected}"
        );
    }
}

fn predict_rotation(
    in_stages: bool,
    activations: &[f32],
    signs: &[f32],
    block_size: usize,
    token_count: usize,
) -> Vec<u16> {
    let channel_count = activations.len() / token_count;
    let mut graph = MilGraph::new();
    let input =
        graph.input(GraphFeature::new("activations", channel_count, token_count).expect("feature"));
    let rotated = if in_stages {
        hadamard_rotated_in_stages(&mut graph, &input, signs, block_size).expect("stages build")
    } else {
        hadamard_rotated_by_matmul(&mut graph, &input, signs, block_size).expect("matmul builds")
    };
    graph.output("rotated", &rotated).expect("output");
    let directory = tempfile::tempdir().expect("scratch");
    let (interface, contents) = graph.finish().expect("program");
    let package_path =
        write_named_ml_package(directory.path(), "rotation", &contents).expect("package");
    let mut program =
        CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
            .expect("Core ML loads the rotation");
    program
        .write_input("activations", &f32_slice_to_f16_bits(activations))
        .expect("input");
    program.predict().expect("prediction");
    let mut fp16_output = vec![0_u16; activations.len()];
    program
        .read_output("rotated", &mut fp16_output)
        .expect("output");
    fp16_output
}

/// `1/√B · H (s ⊙ x)` with `H[r][c] = (−1)^popcount(r & c)`, in f32.
fn reference_rotation(activations: &[f32], signs: &[f32], block_size: usize) -> Vec<f32> {
    let scale = 1.0 / (block_size as f32).sqrt();
    let mut rotated = vec![0.0; activations.len()];
    let channel_count = signs.len();
    let token_count = activations.len() / channel_count;
    for token_index in 0..token_count {
        for channel_index in 0..channel_count {
            let mut sum = 0.0;
            let block_row = channel_index % block_size;
            let block_first = channel_index - block_row;
            for column in 0..block_size {
                let hadamard_sign = if (block_row & column).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let source = activations[(block_first + column) * token_count + token_index];
                sum += hadamard_sign * signs[block_first + column] * source;
            }
            rotated[channel_index * token_count + token_index] = sum * scale;
        }
    }
    rotated
}

enum RotationChoice {
    ByWidth,
    Matmul,
}

fn written_rotation(token_count: usize, choice: RotationChoice) -> Vec<u8> {
    let mut graph = MilGraph::new();
    if let RotationChoice::Matmul = choice {
        graph.use_matmul_hadamard();
    }
    let activations =
        graph.input(GraphFeature::new("activations", 8, token_count).expect("feature"));
    let rotated = hadamard_rotated(
        &mut graph,
        &activations,
        &[1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0],
        4,
    )
    .expect("the rotation builds");
    graph.output("rotated", &rotated).expect("output");
    let (_interface, contents) = graph.finish().expect("a complete program");
    contents.model_document
}

fn document_contains_matmul(document: &[u8]) -> bool {
    let needle = b"matmul";
    if document.len() < needle.len() {
        return false;
    }
    let last_start = document.len() - needle.len();
    for start in 0..=last_start {
        if &document[start..start + needle.len()] == needle {
            return true;
        }
    }
    false
}

#[test]
fn should_refuse_a_sign_count_that_differs_from_the_channels() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 1).expect("feature"));

    assert!(matches!(
        hadamard_rotated(&mut graph, &x, &[1.0; 4], 4),
        Err(DecoderLayerError::WeightLength {
            expected: 8,
            actual: 4,
            ..
        })
    ));
}

#[test]
fn should_route_block_size_4096_to_compact_factored_kronecker_hadamard() {
    let mut graph = MilGraph::new();
    let activations = graph.input(GraphFeature::new("activations", 4096, 32).expect("feature"));
    let signs: Vec<f32> = (0..4096)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let rotated =
        hadamard_rotated(&mut graph, &activations, &signs, 4096).expect("factored builds");
    graph.output("rotated", &rotated).expect("output");
    let (_interface, contents) = graph.finish().expect("finish");
    assert!(!document_contains_matmul(&contents.model_document));
    // Dense H_4096 would require 32 MiB; factored H_64 ⊗ H_64 stays tiny (< 64 KiB).
    assert!(
        contents.weight_blob_file.len() < 64 * 1024,
        "expected compact factored weight blob, got {} bytes",
        contents.weight_blob_file.len()
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_match_exact_fwht_for_factored_4096_block_and_be_ane_supported() {
    for (block_count, token_count) in [(1_usize, 1_usize), (1, 32), (3, 128)] {
        let block_size = 4096;
        let channel_count = block_count * block_size;
        let signs: Vec<f32> = (0..channel_count)
            .map(|i| if (i * 7 + 3) % 5 < 2 { -1.0 } else { 1.0 })
            .collect();
        let mut activations = Vec::with_capacity(channel_count * token_count);
        for c in 0..channel_count {
            for t in 0..token_count {
                let phase = ((c * 13 + t * 29) % 97) as f32 / 97.0 - 0.5;
                activations.push(phase);
            }
        }

        let mut graph = MilGraph::new();
        let input =
            graph.input(GraphFeature::new("activations", channel_count, token_count).unwrap());
        let rotated =
            hadamard_rotated_factored(&mut graph, &input, &signs, block_size).expect("factored");
        graph.output("rotated", &rotated).expect("output");
        let directory = tempfile::tempdir().expect("tempdir");
        let (interface, contents) = graph.finish().expect("finish");
        let package_path =
            write_named_ml_package(directory.path(), "factored_4096", &contents).expect("pkg");
        let mut program = CoreMlGraphProgram::load(
            &package_path,
            interface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .expect("Core ML loads factored 4096 rotation");
        if crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
            let report = program.placement_report().expect("placement");
            let unsupported: Vec<_> = report
                .operations
                .iter()
                .filter(|op| !op.is_neural_engine_supported)
                .collect();
            assert!(
                unsupported.is_empty(),
                "factored 4096 (blocks={block_count}, T={token_count}) has ANE-unsupported ops: {unsupported:?}"
            );
        }
        program
            .write_input("activations", &f32_slice_to_f16_bits(&activations))
            .expect("write");
        program.predict().expect("predict");
        let mut fp16_output = vec![0_u16; activations.len()];
        program
            .read_output("rotated", &mut fp16_output)
            .expect("read");
        let actual = f16_bits_slice_to_f32(&fp16_output);

        let inv_sqrt = 1.0 / (block_size as f32).sqrt();
        for token_index in [0, token_count - 1] {
            for block_index in 0..block_count {
                let mut expected = vec![0.0_f32; block_size];
                let base_channel = block_index * block_size;
                for (channel_offset, expected_slot) in expected.iter_mut().enumerate() {
                    let channel_index = base_channel + channel_offset;
                    *expected_slot = activations[channel_index * token_count + token_index]
                        * signs[channel_index];
                }
                crate::weights::walsh_hadamard::walsh_hadamard_in_place(&mut expected);
                for val in &mut expected {
                    *val *= inv_sqrt;
                }
                let mut max_err = 0.0_f32;
                for (channel_offset, &expected_value) in expected.iter().enumerate() {
                    let channel_index = base_channel + channel_offset;
                    let got = actual[channel_index * token_count + token_index];
                    assert!(got.is_finite());
                    max_err = max_err.max((got - expected_value).abs());
                }
                assert!(
                    max_err < 2.0e-2,
                    "factored 4096 (blocks={block_count}, T={token_count}) block {block_index} token {token_index} max_err={max_err}"
                );
            }
        }
    }
}
