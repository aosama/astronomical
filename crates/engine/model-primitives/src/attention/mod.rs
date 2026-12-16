//! Architecture-neutral attention math used by more than one model family.
//!
//! CPU helpers live here so unit tests can prove YaRN denominators and
//! sliding-window visibility without linking MLX or importing a concrete
//! family. Family owners supply geometry; they do not fork these formulas.

#[cfg(feature = "direct-mlx")]
mod mlx_sliding_window_mask;
mod sliding_window_visibility;
mod yarn_frequencies;

#[cfg(test)]
mod sliding_window_visibility_tests;
#[cfg(test)]
mod yarn_frequencies_tests;

#[cfg(feature = "direct-mlx")]
pub use mlx_sliding_window_mask::build_causal_sliding_window_mask;
pub use sliding_window_visibility::{
    SlidingWindowVisibilityError, sliding_window_position_is_visible,
    sliding_window_visibility_table,
};
pub use yarn_frequencies::{
    RopeFrequencyError, YarnRopeFrequencyDenominators, compute_default_rope_frequency_denominators,
    compute_linear_rope_frequency_denominators, compute_yarn_mscale,
    compute_yarn_rope_frequency_denominators,
};
