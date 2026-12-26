//! Runtime availability and Apple Silicon architecture queries for macOS 27+
//! `CoreAI.framework`.

use std::sync::OnceLock;

use super::native_calls::{
    query_device_architecture_name, query_has_neural_engine_compute, query_is_available,
};

/// Returns `true` when running on macOS 27.0+ with Apple's public
/// `CoreAI.framework` dynamically loaded.
#[must_use]
pub fn is_core_ai_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(query_is_available)
}

/// Returns `true` when `CoreAI` is available and reports `.neuralEngine` in
/// `ComputeUnitKind.availableKinds`.
#[must_use]
pub fn has_core_ai_neural_engine() -> bool {
    static HAS_ANE: OnceLock<bool> = OnceLock::new();
    *HAS_ANE.get_or_init(query_has_neural_engine_compute)
}

/// Returns Apple's SoC Neural Engine target architecture identifier reported by
/// `AIModel.deviceArchitectureName` on macOS 27+ (for example `"h17s"`), or
/// `None` on older macOS releases and non-macOS hosts.
#[must_use]
pub fn device_architecture_name() -> Option<&'static str> {
    static ARCHITECTURE: OnceLock<Option<String>> = OnceLock::new();
    ARCHITECTURE
        .get_or_init(query_device_architecture_name)
        .as_deref()
}
