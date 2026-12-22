//! The runtime a probe test launches its probe on. The probes are custom
//! Metal kernels, so their tests are ignored where there is no Metal GPU.

use runtime_integration::{MlxMemoryLimits, MlxRuntime};

pub(in crate::kernel_capability) fn probe_test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the probe test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}
