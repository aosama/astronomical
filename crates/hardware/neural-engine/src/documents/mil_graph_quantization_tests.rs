use super::{SymmetricInt8WeightError, SymmetricInt8Weights};
use crate::documents::mil_graph::{MilGraph, MilGraphError};
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::f16_bits_to_f32;
use crate::wire::mil_program::MilDataType;

#[test]
fn should_quantize_per_channel_symmetric_int8_weights_accurately() {
    let weights = vec![
        -1.0_f32, -0.5, 0.0, 1.0, // row 0 peak 1.0
        -0.25, 0.125, 0.0, 0.25, // row 1 peak 0.25
    ];
    let quantized = SymmetricInt8Weights::quantize_per_channel(&weights, 2, 4).expect("quantize");

    assert_eq!(quantized.output_channels(), 2);
    assert_eq!(quantized.input_channels(), 4);
    assert!(!quantized.is_per_tensor_scale());
    assert_eq!(quantized.fp16_scales().len(), 2);
    assert_eq!(
        quantized.quantized_values(),
        &[-127, -64, 0, 127, -127, 64, 0, 127]
    );

    let decoded: Vec<f32> = quantized
        .dequantized_fp16()
        .into_iter()
        .map(f16_bits_to_f32)
        .collect();
    for (original, reconstructed) in weights.iter().zip(decoded.iter()) {
        assert!(
            (original - reconstructed).abs() < 0.01,
            "original={original} reconstructed={reconstructed}"
        );
    }
}

#[test]
fn should_keep_all_zero_weight_rows_finite_with_positive_floor_scale() {
    let quantized = SymmetricInt8Weights::quantize_per_channel(&[0.0; 8], 2, 4).expect("zeros");

    assert!(quantized.quantized_values().iter().all(|&value| value == 0));
    assert!(
        quantized
            .fp16_scales()
            .iter()
            .all(|&scale_bits| f16_bits_to_f32(scale_bits) > 0.0)
    );
}

#[test]
fn should_reject_zero_dimensions_and_mismatched_weight_lengths() {
    assert_eq!(
        SymmetricInt8Weights::quantize_per_channel(&[], 0, 4),
        Err(SymmetricInt8WeightError::ZeroDimension {
            output_channels: 0,
            input_channels: 4
        })
    );
    assert_eq!(
        SymmetricInt8Weights::quantize_per_tensor(&[1.0, 2.0], 2, 2),
        Err(SymmetricInt8WeightError::WeightCountMismatch {
            output_channels: 2,
            input_channels: 2,
            expected: 4,
            actual: 2
        })
    );
}

#[test]
fn should_reject_invalid_quantize_and_dequantize_scales_and_dtypes() {
    let mut graph = MilGraph::new();
    let input = graph.input(GraphFeature::new("x", 4, 2).expect("feature"));

    assert!(matches!(
        graph.quantize_fp16_to_int8(&input, 0.0),
        Err(MilGraphError::InvalidQuantizationScale {
            operation: "quantize",
            ..
        })
    ));
    assert!(matches!(
        graph.quantize_fp16_to_int8(&input, -0.125),
        Err(MilGraphError::InvalidQuantizationScale {
            operation: "quantize",
            ..
        })
    ));
    assert!(matches!(
        graph.quantize_fp16_to_int8(&input, f32::NAN),
        Err(MilGraphError::InvalidQuantizationScale {
            operation: "quantize",
            ..
        })
    ));
    assert!(matches!(
        graph.dequantize_int8_to_fp16(&input, 0.125),
        Err(MilGraphError::QuantizationTypeMismatch {
            operation: "dequantize",
            expected: MilDataType::Int8,
            actual: MilDataType::Float16
        })
    ));

    let quantized = graph
        .quantize_fp16_to_int8(&input, 0.125)
        .expect("fp16 -> int8");
    assert!(matches!(
        graph.quantize_fp16_to_int8(&quantized, 0.125),
        Err(MilGraphError::QuantizationTypeMismatch {
            operation: "quantize",
            expected: MilDataType::Float16,
            actual: MilDataType::Int8
        })
    ));
}

#[cfg(target_os = "macos")]
mod macos_core_ml_contracts {
    use super::*;
    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
    use crate::documents::package_layout::write_named_ml_package;
    use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

    #[test]
    fn should_compile_and_run_symmetric_int8_w8a8_conv_on_core_ml() {
        let weights_f32 = vec![
            0.5_f32, -0.25, 0.125, 0.0, -0.5, 0.5, -0.25, 0.25, 0.25, 0.25, 0.5, -0.5, 0.0, -0.5,
            0.25, 0.5,
        ];
        let per_channel =
            SymmetricInt8Weights::quantize_per_channel(&weights_f32, 4, 4).expect("quantize");
        let per_tensor =
            SymmetricInt8Weights::quantize_per_tensor(&weights_f32, 4, 4).expect("quantize");

        let inputs_f32 = vec![1.0_f32, -0.5, -0.25, 0.75, 0.5, 0.5, -1.0, 0.25];

        // Expected fp32 matmul [4x4] * [4x2].
        let mut expected = vec![0.0_f32; 8];
        for row in 0..4 {
            for col in 0..2 {
                let mut sum = 0.0_f32;
                for k in 0..4 {
                    sum += weights_f32[row * 4 + k] * inputs_f32[k * 2 + col];
                }
                expected[row * 2 + col] = sum;
            }
        }

        for (label, use_affine_dequantize, weights) in [
            ("blockwise_per_channel", false, &per_channel),
            ("affine_per_channel", true, &per_channel),
            ("affine_per_tensor", true, &per_tensor),
        ] {
            let mut graph = MilGraph::new();
            let x = graph.input(GraphFeature::new("x", 4, 2).expect("feature"));
            let x_qdq = graph.quantize_dequantize_int8(&x, 1.0 / 64.0).expect("qdq");
            let w = if use_affine_dequantize {
                graph.affine_dequantize_int8_weight(weights)
            } else {
                graph.symmetric_int8_weight(weights)
            };
            let y = graph
                .convolution(&x_qdq, &w, [0, 0, 0, 0], 1)
                .expect("conv");
            graph.output("y", &y).expect("output");

            let (interface, contents) = graph.finish().expect("finish");
            let directory = tempfile::tempdir().expect("tempdir");
            let package_path =
                write_named_ml_package(directory.path(), label, &contents).expect("write");
            let mut program =
                CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
                    .unwrap_or_else(|error| panic!("{label} failed to compile/load: {error}"));
            program
                .write_input("x", &f32_slice_to_f16_bits(&inputs_f32))
                .expect("write");
            program.predict().expect("predict");
            let mut out_bits = vec![0_u16; 8];
            program.read_output("y", &mut out_bits).expect("read");
            let out_f32 = f16_bits_slice_to_f32(&out_bits);
            let max_diff = expected
                .iter()
                .zip(out_f32.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 0.05,
                "{label} drifted from reference: max_diff={max_diff}, expected={expected:?}, got={out_f32:?}"
            );
        }
    }

    fn synthetic_weights(channels: usize) -> Vec<f32> {
        let weight_scale = (channels as f32).sqrt().recip();
        let mut weights = Vec::with_capacity(channels * channels);
        let mut state = 0x9e37_79b9_bf58_476d_u64;
        for _ in 0..channels * channels {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = ((state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32
                / ((1_u32 << 24) as f32))
                * 2.0
                - 1.0;
            weights.push(sample * weight_scale);
        }
        weights
    }

    fn hadamard_rotate_slice(values: &mut [f32], block_size: usize) {
        use crate::weights::walsh_hadamard::walsh_hadamard_in_place;

        let norm_factor = (block_size as f32).sqrt().recip();
        for chunk in values.chunks_exact_mut(block_size) {
            walsh_hadamard_in_place(chunk);
            for value in chunk.iter_mut() {
                *value *= norm_factor;
            }
        }
    }

    fn build_outlier_projection_fixture(
        channels: usize,
        width: usize,
        block_size: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let weights = synthetic_weights(channels);
        let mut x_raw = vec![0.0_f32; channels * width];
        for channel in 0..channels {
            let amplitude = if channel % 64 == 0 { 20.0_f32 } else { 1.0_f32 };
            for token in 0..width {
                let sample = (((channel * 37 + token * 17 + 13) % 199) as f32 - 99.0) / 99.0;
                x_raw[channel * width + token] = sample * amplitude;
            }
        }

        let mut y_ref = vec![0.0_f32; channels * width];
        for row in 0..channels {
            let w_row = &weights[row * channels..(row + 1) * channels];
            for col in 0..width.min(16) {
                y_ref[row * width + col] = (0..channels)
                    .map(|k| f64::from(w_row[k]) * f64::from(x_raw[k * width + col]))
                    .sum::<f64>() as f32;
            }
        }

        let mut x_rotated = vec![0.0_f32; channels * width];
        for token in 0..width {
            let mut column: Vec<f32> = (0..channels).map(|c| x_raw[c * width + token]).collect();
            hadamard_rotate_slice(&mut column, block_size);
            for (channel, value) in column.into_iter().enumerate() {
                x_rotated[channel * width + token] = value;
            }
        }

        let mut w_rotated = weights;
        for row in 0..channels {
            hadamard_rotate_slice(
                &mut w_rotated[row * channels..(row + 1) * channels],
                block_size,
            );
        }
        (w_rotated, x_rotated, y_ref)
    }

    #[test]
    fn should_place_w8a8_hadamard_projection_on_neural_engine_within_accuracy_gate() {
        use crate::core_ml::compute_device_report::report_compute_devices;

        // 1024x1024 at width 256 crosses Core ML's ANE dispatch threshold so
        // real Apple Silicon places every op on the Neural Engine (off_ane = 0).
        let channels = 1024_usize;
        let width = 256_usize;
        let reference_tokens = 16_usize;
        let (w_rotated, x_rotated, y_ref) = build_outlier_projection_fixture(channels, width, 128);

        let peak = x_rotated
            .iter()
            .fold(0.0_f32, |max_val, value| max_val.max(value.abs()));
        let act_scale = (peak / 127.0).max(1.0e-4);
        let quantized_weights =
            SymmetricInt8Weights::quantize_per_channel(&w_rotated, channels, channels)
                .expect("quantize");

        let mut graph = MilGraph::new();
        let x_input = graph.input(GraphFeature::new("x", channels, width).expect("feature"));
        let x_qdq = graph
            .quantize_dequantize_int8(&x_input, act_scale)
            .expect("qdq");
        let w_value = graph.affine_dequantize_int8_weight(&quantized_weights);
        let y_value = graph
            .convolution(&x_qdq, &w_value, [0, 0, 0, 0], 1)
            .expect("conv");
        graph.output("y", &y_value).expect("output");

        let (interface, contents) = graph.finish().expect("finish");
        let directory = tempfile::tempdir().expect("tempdir");
        let package_path = write_named_ml_package(directory.path(), "w8a8_hadamard_ane", &contents)
            .expect("write");
        let mut program = CoreMlGraphProgram::load(
            &package_path,
            interface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .expect("Core ML loads W8A8 Hadamard projection");

        if report_compute_devices().has_neural_engine() {
            let placement = program.placement_report().expect("placement");
            assert!(
                placement.operations_off_neural_engine().is_empty(),
                "W8A8 projection fell off ANE: {:?}",
                placement.operations_off_neural_engine()
            );
        }

        program
            .write_input("x", &f32_slice_to_f16_bits(&x_rotated))
            .expect("write");
        program.predict().expect("predict");
        let mut out_bits = vec![0_u16; channels * width];
        program.read_output("y", &mut out_bits).expect("read");
        let out_f32 = f16_bits_slice_to_f32(&out_bits);

        let mut dot = 0.0_f64;
        let mut norm_ref = 0.0_f64;
        let mut norm_out = 0.0_f64;
        for row in 0..channels {
            for col in 0..reference_tokens {
                let index = row * width + col;
                dot += f64::from(y_ref[index]) * f64::from(out_f32[index]);
                norm_ref += f64::from(y_ref[index]) * f64::from(y_ref[index]);
                norm_out += f64::from(out_f32[index]) * f64::from(out_f32[index]);
            }
        }
        let cosine = dot / (norm_ref.sqrt() * norm_out.sqrt());
        assert!(
            cosine >= 0.998,
            "Hadamard-rotated W8A8 cosine {cosine:.6} fell below 0.998 gate"
        );
    }
}
