//! Sorted-expert affine matmul on M5 matrix units: the multiply a
//! mixture-of-experts layer makes for a prompt chunk, after its rows are
//! sorted by expert, with the same bits as MLX's `gather_qmm`.
//!
//! `sorted_expert_quantized_matmul` reads 4-bit group-64 stacks. The tiled
//! kernels in `tiled_expert_projection` read 2-bit, 4-bit, 6-bit, and 8-bit
//! group-64 stacks (including mixed 4/8 and 8/4 gate/up pairs), and they read
//! each row and weight block fewer times.

pub mod dispatch_plan;
#[cfg(feature = "direct-mlx")]
pub mod sorted_expert_quantized_matmul;
#[cfg(feature = "direct-mlx")]
pub mod tiled_expert_projection;
#[cfg(feature = "direct-mlx")]
mod tiled_expert_schedule;
#[cfg(feature = "direct-mlx")]
mod tiled_expert_stack_shape;

#[cfg(test)]
mod dispatch_plan_tests;

pub use dispatch_plan::{
    SortedExpertDispatchPlan, SortedExpertDispatchRefusal, SortedExpertLayout,
};
#[cfg(feature = "direct-mlx")]
pub use sorted_expert_quantized_matmul::{
    ExpertStack, SORTED_EXPERT_LAYOUT, SortedExpertMatmulKernels, SortedExpertProjectionError,
    sorted_expert_quantized_matmul, sorted_expert_quantized_matmul_from_token_rows,
    sorted_expert_quantized_matmul_with_layout,
};
#[cfg(feature = "direct-mlx")]
pub use tiled_expert_projection::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
    NARROW_GATE_UP_SCHEDULE, TILED_WEIGHT_BITS, TiledExpertKernels, TiledExpertSchedule,
    WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT, WIDE_GATE_UP_SCHEDULE,
    gate_up_schedule_for_average_rows_per_expert, sorted_expert_swiglu_from_token_rows,
    sorted_expert_swiglu_from_token_rows_with_schedule, tiled_sorted_expert_matmul,
    tiled_sorted_expert_matmul_with_schedule,
};
