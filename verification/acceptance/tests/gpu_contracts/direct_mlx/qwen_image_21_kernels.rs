//! Direct-MLX exactness contract for the 7 custom Qwen-Image-2.1 DiT and VAE
//! Metal shaders against their composed MLX references (#3536).
//!
//! Run with `cargo contract qwen-image-21-kernels`. Needs no model on disk.

use model_serving::verify_qwen_image_21_custom_kernels;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::serial;

fn kernel_runtime() -> MlxRuntime {
    let one_gigabyte = 1_073_741_824;
    let limits = MlxMemoryLimits::new(one_gigabyte, one_gigabyte / 4).expect("valid limits");
    MlxRuntime::initialize_or_adopt_active_limits(limits).expect("MLX starts")
}

#[test]
#[ignore = "runs custom Qwen-Image-2.1 Metal kernels on the local GPU"]
#[serial]
fn should_match_composed_mlx_across_all_qwen_image_21_custom_metal_kernels() {
    let verified =
        verify_qwen_image_21_custom_kernels(&kernel_runtime()).expect("custom kernels execute");
    assert!(
        verified,
        "a macOS GPU build must execute and verify all 7 Qwen-Image-2.1 custom Metal kernels"
    );
}
