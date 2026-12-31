use std::path::PathBuf;

use super::AttentionInRunner;
use crate::core_ml::CoreMlComputeUnits;
use crate::decoder_run::run_error::DecoderRunError;

#[test]
fn should_reject_zero_dimensions_or_empty_layers_when_opening_attention_in_runner() {
    assert!(matches!(
        AttentionInRunner::open(
            PathBuf::from("/nonexistent"),
            0,
            512,
            vec![128],
            CoreMlComputeUnits::CpuAndNeuralEngine,
        ),
        Err(DecoderRunError::AttentionIn(_))
    ));
    assert!(matches!(
        AttentionInRunner::open(
            PathBuf::from("/nonexistent"),
            64,
            512,
            vec![],
            CoreMlComputeUnits::CpuAndNeuralEngine,
        ),
        Err(DecoderRunError::AttentionIn(_))
    ));
    assert!(matches!(
        AttentionInRunner::open(
            PathBuf::from("/nonexistent"),
            64,
            512,
            vec![128, 0],
            CoreMlComputeUnits::CpuAndNeuralEngine,
        ),
        Err(DecoderRunError::AttentionIn(_))
    ));
}

#[test]
fn should_track_heterogeneous_layer_widths_and_reject_mismatched_tile_lengths() {
    let mut runner = AttentionInRunner::open(
        PathBuf::from("/nonexistent"),
        64,
        32,
        vec![192, 128],
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy runner");

    assert_eq!(runner.layer_count(), 2);
    assert_eq!(runner.loaded_layer_count(), 0);
    assert_eq!(runner.layer_output_channels(0), Some(192));
    assert_eq!(runner.layer_output_channels(1), Some(128));
    assert_eq!(runner.layer_output_channels(2), None);

    let mut wrong_out = vec![0_u16; 10];
    let ok_in = vec![0_u16; 64 * 32];
    assert!(matches!(
        runner.project_heterogeneous_layer_tiles_into(
            crate::decoder_run::mixer_out_runner::TiledFp16Run {
                layer_index: 0,
                input_tiles_fp16: &ok_in,
                tile_count: 1,
                output_tiles_fp16: &mut wrong_out,
            }
        ),
        Err(DecoderRunError::AttentionIn(_))
    ));
    assert_eq!(runner.release_loaded_layers(), 0);
}
