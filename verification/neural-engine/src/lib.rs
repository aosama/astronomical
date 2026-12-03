//! The Neural Engine research bench (issue #161): what the hardware journeys in
//! `tests/` measure against and report in.
//!
//! - [`accelerate_reference`]: the fp32 numerical oracle.
//! - [`gated_delta_reference`] and [`deltanet_layer_reference`]: the exact fp32
//!   DeltaNet recurrence and decoder layer of issue #2900.
//! - [`numerical_comparison`], [`grouped_error`], [`timing_summary`], and
//!   [`process_memory`]: the evidence format.
//!
//! `experiments.md` beside this crate logs the A/B series run on real models.

pub mod accelerate_reference;
pub mod attention_layer_reference;
pub mod deltanet_layer_reference;
pub mod gated_delta_reference;
pub mod grouped_error;
pub mod numerical_comparison;
pub mod process_memory;
pub mod timing_summary;
