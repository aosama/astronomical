//! Contracts that need Core ML but no Neural Engine, no MLX runtime, and no real
//! model, so they are not ignored and run in the integration lane.

mod attention_contracts;
mod document_compile_contracts;
mod gated_delta_contracts;
mod graph_program_contracts;
mod multifunction_state_contracts;
mod vision_tower_contracts;
