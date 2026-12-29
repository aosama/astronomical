use serial_test::file_serial;

use super::{elu, leaky_relu, modulate};
use crate::speech_models::speech_test_support::{
    assert_close, initialize_test_runtime, read_back, upload,
};

#[test]
#[file_serial]
fn should_apply_leaky_relu_elu_and_adaptive_modulation() {
    let runtime = initialize_test_runtime();

    let signed_samples = upload(&runtime, &[-2.0, 0.0, 3.0], &[3]);
    let leaky_activated = read_back(
        &runtime,
        &leaky_relu(&runtime, &signed_samples, 0.2).expect("leaky_relu activation"),
    );
    assert_close(&leaky_activated, &[-0.4, 0.0, 3.0], 1e-6);

    // Includes extreme negative (-80.0) approaching -1 without overflow and 0.0 boundary.
    let elu_samples = upload(&runtime, &[-80.0, -1.0, 0.0, 2.5], &[4]);
    let elu_activated = read_back(&runtime, &elu(&runtime, &elu_samples).expect("elu"));
    assert_close(
        &elu_activated,
        &[-1.0, (-1.0f32).exp() - 1.0, 0.0, 2.5],
        1e-6,
    );

    let normalized = upload(&runtime, &[1.0, -2.0], &[1, 2]);
    let shift = upload(&runtime, &[0.5, 0.0], &[1, 2]);
    let scale = upload(&runtime, &[1.0, -1.0], &[1, 2]);
    let modulated = read_back(
        &runtime,
        &modulate(&runtime, &normalized, &shift, &scale).expect("modulation"),
    );
    assert_close(&modulated, &[2.5, 0.0], 1e-6);

    let mismatched_shift = upload(&runtime, &[0.5, 0.0, 1.0], &[1, 3]);
    assert!(modulate(&runtime, &normalized, &mismatched_shift, &scale).is_err());
}
