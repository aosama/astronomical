//! Thin re-export of `text_generation::speculative::hosted_drafter_bytes`.

pub(in crate::qwen3_5_text::inference_execution) use text_generation::speculative::hosted_drafter_bytes::{
    MemoryAroundALoad, bytes_a_load_added,
};
