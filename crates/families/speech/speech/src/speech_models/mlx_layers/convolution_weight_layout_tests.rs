//! The weight-layout conversions against hand-computed convolutions: if a
//! transpose or reshape were wrong, the taps would land on the wrong samples.

use serial_test::file_serial;

use super::{
    convolution_weight_for_mlx, pytorch_convolution_weight, transposed_convolution_weight_for_mlx,
};
use crate::speech_models::checkpoint_tensors::CheckpointTensors;
use crate::speech_models::speech_test_support::{
    assert_close, checkpoint_from_arrays, initialize_test_runtime, read_back, upload,
};

#[test]
#[file_serial]
fn should_resolve_checkpoint_convolution_weights_and_refuse_missing_layers() {
    let runtime = initialize_test_runtime();
    // One output row with direction (3, 4) has norm 5, so magnitude 10 folds to (6, 8).
    let tensors = checkpoint_from_arrays(
        &runtime,
        &[
            ("folded.weight_v", upload(&runtime, &[3.0, 4.0], &[1, 2, 1])),
            ("folded.weight_g", upload(&runtime, &[10.0], &[1, 1, 1])),
            ("plain.weight", upload(&runtime, &[1.5, -2.0], &[1, 2, 1])),
        ],
    );
    let checkpoint = CheckpointTensors {
        runtime: &runtime,
        tensors: &tensors,
    };

    let folded_weight = pytorch_convolution_weight(&checkpoint, "folded").expect("the pair folds");
    assert_close(&read_back(&runtime, &folded_weight), &[6.0, 8.0], 1e-5);

    let plain_weight = pytorch_convolution_weight(&checkpoint, "plain").expect("the weight reads");
    assert_close(&read_back(&runtime, &plain_weight), &[1.5, -2.0], 0.0);

    assert!(pytorch_convolution_weight(&checkpoint, "missing").is_err());
}

#[test]
#[file_serial]
fn should_arrange_standard_and_transposed_convolution_taps_for_mlx() {
    let runtime = initialize_test_runtime();

    // PyTorch weight [out 1, in 1, kernel 2] = (1, 10): y[t] = x[t] + 10 x[t + 1].
    let standard_weight =
        convolution_weight_for_mlx(&runtime, &upload(&runtime, &[1.0, 10.0], &[1, 1, 2]))
            .expect("standard layout");
    let sequence_input = upload(&runtime, &[1.0, 2.0, 3.0], &[1, 3, 1]);
    let convolved = runtime
        .conv1d(&sequence_input, &standard_weight, 1, 0, 1, 1)
        .expect("convolution");
    assert_close(&read_back(&runtime, &convolved), &[21.0, 32.0], 1e-5);

    // PyTorch weight [in 1, out 1, kernel 3] = (1, 2, 3), stride 2: input (1, 10)
    // places (1, 2, 3) at 0 and (10, 20, 30) at 2, overlapping at 2.
    let transposed_weight = transposed_convolution_weight_for_mlx(
        &runtime,
        &upload(&runtime, &[1.0, 2.0, 3.0], &[1, 1, 3]),
        1,
    )
    .expect("transposed layout");
    let two_step_input = upload(&runtime, &[1.0, 10.0], &[1, 2, 1]);
    let upsampled = runtime
        .conv_transpose1d(&two_step_input, &transposed_weight, 2, 0, 1, 0, 1)
        .expect("transposed convolution");
    assert_close(
        &read_back(&runtime, &upsampled),
        &[1.0, 2.0, 13.0, 20.0, 30.0],
        1e-5,
    );

    // Boundary: depthwise (groups == channels) keeps each channel's own kernel.
    let depthwise_pytorch = upload(&runtime, &[1.0, 2.0, 5.0, 7.0], &[2, 1, 2]);
    let depthwise_weight =
        transposed_convolution_weight_for_mlx(&runtime, &depthwise_pytorch, 2).expect("depthwise");
    let two_channel_step = upload(&runtime, &[1.0, 10.0], &[1, 1, 2]);
    let depthwise_upsampled = runtime
        .conv_transpose1d(&two_channel_step, &depthwise_weight, 2, 0, 1, 0, 2)
        .expect("depthwise transposed convolution");
    assert_close(
        &read_back(&runtime, &depthwise_upsampled),
        &[1.0, 50.0, 2.0, 70.0],
        1e-5,
    );
}
