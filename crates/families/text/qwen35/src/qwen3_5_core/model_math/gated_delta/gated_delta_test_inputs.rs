//! What the gated-delta recurrence tests share: one MLX runtime, and the
//! recurrence's six inputs held together.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;

/// A direct MLX runtime sized for the small recurrence tests.
pub(in crate::qwen3_5_core::model_math) fn gated_delta_test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the gated-delta test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

/// The recurrence's inputs, owned, in the order the layer passes them.
pub(in crate::qwen3_5_core::model_math) struct RecurrenceInputs {
    pub(in crate::qwen3_5_core::model_math) queries: MlxArray,
    pub(in crate::qwen3_5_core::model_math) keys: MlxArray,
    pub(in crate::qwen3_5_core::model_math) values: MlxArray,
    pub(in crate::qwen3_5_core::model_math) decays: MlxArray,
    pub(in crate::qwen3_5_core::model_math) update_rates: MlxArray,
    pub(in crate::qwen3_5_core::model_math) recurrent_state: MlxArray,
}

impl RecurrenceInputs {
    pub(in crate::qwen3_5_core::model_math) fn as_gated_delta_inputs(
        &self,
    ) -> GatedDeltaInputs<'_> {
        GatedDeltaInputs {
            queries: &self.queries,
            keys: &self.keys,
            values: &self.values,
            decays: &self.decays,
            update_rates: &self.update_rates,
            recurrent_state: &self.recurrent_state,
        }
    }
}
