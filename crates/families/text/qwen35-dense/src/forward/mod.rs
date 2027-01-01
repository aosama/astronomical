//! Native 1-lane dense Qwen 3.5 forward execution.

mod dflash_target;
pub mod layer_forward;
pub mod model;
pub mod prefill;
pub mod shared_projection;

pub use model::{DenseLayerWeightGuard, Qwen35DenseModel};
pub use prefill::DensePrefillChunkOutcome;
