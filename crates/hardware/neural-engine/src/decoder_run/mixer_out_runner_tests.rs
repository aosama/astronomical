use std::path::PathBuf;

use super::MixerOutRunner;
use crate::core_ml::CoreMlComputeUnits;
#[cfg(target_os = "macos")]
use crate::core_ml::compile_model_to;
use crate::decoder_run::run_error::DecoderRunError;
use crate::documents::mixer_out::MixerOutShape;
#[cfg(target_os = "macos")]
use crate::documents::mixer_out::{MixerOutBuildOptions, mixer_out_multifunction_package};
#[cfg(target_os = "macos")]
use crate::documents::package_layout::write_named_ml_package;
#[cfg(target_os = "macos")]
use crate::documents::w8a8_linear_projection::LinearProjectionEncoding;
#[cfg(target_os = "macos")]
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

#[test]
fn should_reject_zero_layers_or_mismatched_tile_lengths() {
    let shape = MixerOutShape::new(128, 64, 16);
    assert!(matches!(
        MixerOutRunner::open(
            PathBuf::from("nonexistent.mlmodelc"),
            shape,
            0,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        ),
        Err(DecoderRunError::MixerOut(_))
    ));

    let mut runner = MixerOutRunner::open(
        PathBuf::from("nonexistent.mlmodelc"),
        shape,
        2,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy runner");
    assert_eq!(runner.loaded_layer_count(), 0);
    let mut output = Vec::new();
    assert!(matches!(
        runner.project_layer_fp16_tiles(0, &[0_u16; 10], 1, &mut output),
        Err(DecoderRunError::MixerOut(_))
    ));
    assert!(matches!(
        runner.project_layer_fp16_tiles(5, &[], 0, &mut output),
        Ok(())
    ));
    assert!(matches!(
        runner.verify_layer_placement(5),
        Err(DecoderRunError::MixerOut(_))
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn should_compile_verify_and_execute_two_layer_dynamic_w8a8_mixer_out_on_ane() {
    // Use ANE-sized tensor dimensions (`2,048 -> 1,024`, `T = 256`, `1.07 GFLOP`):
    // for tiny single-projection graphs (`<= 0.03 GFLOP`), Core ML's cost model
    // intentionally keeps all ops on CPU even when `is_neural_engine_supported == true`.
    let shape = MixerOutShape::new(2_048, 1_024, 256);
    let mut layer0_weights = vec![0.0_f32; shape.output_channels * shape.input_channels];
    let mut layer1_weights = vec![0.0_f32; shape.output_channels * shape.input_channels];
    for row in 0..shape.output_channels {
        for col in 0..shape.input_channels {
            let phase = ((row * 31 + col * 17) % 97) as f32 / 97.0 - 0.5;
            layer0_weights[row * shape.input_channels + col] = phase * 0.25;
            layer1_weights[row * shape.input_channels + col] = -phase * 0.2;
        }
    }
    let layer_refs = [layer0_weights.as_slice(), layer1_weights.as_slice()];
    let (_interfaces, package_contents) = mixer_out_multifunction_package(
        shape,
        &layer_refs,
        MixerOutBuildOptions {
            encoding: LinearProjectionEncoding::DynamicW8A8,
            contraction_part_width: 1_024,
        },
    )
    .expect("build multifunction Mixer OUT package");

    let scratch = tempfile::tempdir().expect("tempdir");
    let package_path =
        write_named_ml_package(scratch.path(), "mixer_out", &package_contents).expect("write pkg");
    let compiled_path = scratch.path().join("mixer_out.mlmodelc");
    compile_model_to(&package_path, &compiled_path).expect("compile mixer_out");

    let mut runner = MixerOutRunner::open(
        compiled_path,
        shape,
        2,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open compiled runner");
    assert_eq!(runner.loaded_layer_count(), 0);
    let report = runner.layer_placement_report(0).expect("verify L0");
    let off_ane = report.operations_off_neural_engine().len();
    assert!(!report.has_operation_on_gpu());
    if crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
        assert_eq!(
            off_ane,
            0,
            "expected 100% ANE placement for Mixer OUT:\n{}\n{:#?}",
            report.summary(),
            report.operations_off_neural_engine()
        );
    }

    let tile_count = 2;
    let mut input_tiles = vec![0_u16; tile_count * shape.input_channels * shape.token_count];
    for tile in 0..tile_count {
        for channel in 0..shape.input_channels {
            for token in 0..shape.token_count {
                let value = (((tile * 7 + channel * 13 + token * 5) % 89) as f32 / 89.0 - 0.5)
                    * if tile == 0 { 1.0 } else { 8.0 };
                let offset = (tile * shape.input_channels + channel) * shape.token_count + token;
                input_tiles[offset] = f32_to_f16_bits(value);
            }
        }
    }
    let mut output_tiles = Vec::new();
    runner
        .project_layer_fp16_tiles(1, &input_tiles, tile_count, &mut output_tiles)
        .expect("project 2 tiles on layer 1");
    assert_eq!(runner.loaded_layer_count(), 2);

    let cosine = compute_tiled_reference_cosine(
        shape,
        tile_count,
        &input_tiles,
        &layer1_weights,
        &output_tiles,
    );
    assert!(
        cosine >= 0.999,
        "expected DynamicW8A8 Mixer OUT cosine >= 0.999, got {cosine:.6}"
    );
    assert_eq!(runner.release_loaded_layers(), 2);
    assert_eq!(runner.loaded_layer_count(), 0);
}

#[cfg(target_os = "macos")]
fn compute_tiled_reference_cosine(
    shape: MixerOutShape,
    tile_count: usize,
    input_tiles: &[u16],
    layer_weights: &[f32],
    output_tiles: &[u16],
) -> f64 {
    for &output_bits in output_tiles {
        assert!(f16_bits_to_f32(output_bits).is_finite());
    }
    let mut dot = 0.0_f64;
    let mut norm_ref = 0.0_f64;
    let mut norm_actual = 0.0_f64;
    for tile in 0..tile_count {
        for out_channel in (0..shape.output_channels).step_by(8) {
            for token in (0..shape.token_count).step_by(8) {
                let mut reference_sum = 0.0_f64;
                for in_channel in 0..shape.input_channels {
                    let input_offset =
                        (tile * shape.input_channels + in_channel) * shape.token_count + token;
                    let weight_offset = out_channel * shape.input_channels + in_channel;
                    reference_sum += f64::from(f16_bits_to_f32(input_tiles[input_offset]))
                        * f64::from(layer_weights[weight_offset]);
                }
                let output_offset =
                    (tile * shape.output_channels + out_channel) * shape.token_count + token;
                let actual = f64::from(f16_bits_to_f32(output_tiles[output_offset]));
                dot += reference_sum * actual;
                norm_ref += reference_sum * reference_sum;
                norm_actual += actual * actual;
            }
        }
    }
    dot / (norm_ref.sqrt() * norm_actual.sqrt())
}
