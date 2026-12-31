use std::path::PathBuf;

use super::{AsyncLayerTileInput, AsyncTileRunner};
use crate::core_ml::CoreMlComputeUnits;
use crate::decoder_run::mixer_out_runner::MixerOutRunner;
use crate::documents::mixer_out::MixerOutShape;

#[test]
fn should_start_report_zero_loaded_layers_and_shut_down_cleanly() {
    let runner = MixerOutRunner::open(
        PathBuf::from("/nonexistent"),
        MixerOutShape::new(64, 64, 32),
        2,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy runner");
    let async_runner = AsyncTileRunner::spawn(runner, "ane-test-worker").expect("spawn worker");
    assert_eq!(async_runner.loaded_layer_count(), 0);
    assert_eq!(async_runner.release_loaded_layers(), 0);

    let output = vec![0_u16; 64 * 32];
    let input = vec![0_u16; 16];
    let tile_input = AsyncLayerTileInput {
        layer_index: 0,
        input_slice_ptr: input.as_ptr(),
        input_slice_len: input.len(),
        tile_count: 1,
    };
    // SAFETY: `input` stays alive inside `job` until `wait()` completes.
    let job = unsafe {
        async_runner
            .submit_layer_tiles(tile_input, output, Vec::as_mut_slice, input)
            .expect("submit invalid length job")
    };
    assert!(job.wait().is_err());
}
