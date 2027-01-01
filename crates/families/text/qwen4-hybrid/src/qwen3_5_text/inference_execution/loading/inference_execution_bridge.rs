//! The engine's side of the execution contract; see the macro.

use crate::qwen3_5_core::neural_engine::neural_engine_prefill_lifecycle::qwen3_5_inference_execution_bridge;
use crate::qwen3_5_text::inference_execution::engine_state::{
    Qwen3_5EngineState, Qwen3_5InferenceExecution,
};

qwen3_5_inference_execution_bridge!(Qwen3_5InferenceExecution, Qwen3_5EngineState);
