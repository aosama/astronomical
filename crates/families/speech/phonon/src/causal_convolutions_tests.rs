use serial_test::file_serial;

use super::{CausalConv1d, CausalConvTranspose1d, CausalGeometry};
use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::speech_test_support::{
    assert_close, checkpoint_from_arrays, initialize_test_runtime, read_back, upload,
};

#[test]
#[file_serial]
fn should_preserve_causal_history_and_upsampled_prefixes_and_refuse_missing_weights() {
    let runtime = initialize_test_runtime();
    let tensors = checkpoint_from_arrays(
        &runtime,
        &[
            // Kernel (1, 10, 100): y[t] = x[t-2] + 10 x[t-1] + 100 x[t], zero-padded before t=0.
            (
                "conv.weight",
                upload(&runtime, &[1.0, 10.0, 100.0], &[1, 1, 3]),
            ),
            // Kernel (1, 2, 3, 4), stride 2: each step lays four samples, half overlapping the next.
            (
                "up.weight",
                upload(&runtime, &[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]),
            ),
        ],
    );
    let checkpoint = CheckpointTensors {
        runtime: &runtime,
        tensors: &tensors,
    };

    assert!(CausalConv1d::load(&checkpoint, "missing", CausalGeometry::PLAIN).is_err());

    let convolution =
        CausalConv1d::load(&checkpoint, "conv", CausalGeometry::PLAIN).expect("conv loads");
    let causal_output = read_back(
        &runtime,
        &convolution
            .forward(&runtime, &upload(&runtime, &[1.0, 2.0, 3.0], &[3, 1]))
            .expect("conv forward"),
    );
    assert_close(&causal_output, &[100.0, 210.0, 321.0], 1e-4);

    let upsampler = CausalConvTranspose1d::load(&checkpoint, "up", 2, 1).expect("upsampler loads");
    let shorter_upsampled = read_back(
        &runtime,
        &upsampler
            .forward(&runtime, &upload(&runtime, &[1.0, 10.0], &[2, 1]))
            .expect("shorter upsample"),
    );
    // Full overlap-add is (1, 2, 13, 24, 30, 40); the last two samples await a later step.
    assert_close(&shorter_upsampled, &[1.0, 2.0, 13.0, 24.0], 1e-4);

    // Edge: a prefix of the input gives a prefix of the output.
    let longer_upsampled = read_back(
        &runtime,
        &upsampler
            .forward(&runtime, &upload(&runtime, &[1.0, 10.0, 5.0], &[3, 1]))
            .expect("longer upsample"),
    );
    assert_close(&longer_upsampled[..2], &shorter_upsampled[..2], 1e-4);
}
