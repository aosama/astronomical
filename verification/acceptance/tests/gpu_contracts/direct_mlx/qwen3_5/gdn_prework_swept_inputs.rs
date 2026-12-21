//! Deterministic pseudo-random bf16 sweep generator shared by GDN prework
//! numerics GPU contracts.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

/// Pseudo-random bf16 arrays from one xorshift state, so a failure repeats.
pub(super) struct SweptInputs<'sweep> {
    pub(super) runtime: &'sweep MlxRuntime,
    pub(super) generator_state: &'sweep mut u64,
}

impl SweptInputs<'_> {
    /// Values spread evenly over `-magnitude..magnitude`.
    pub(super) fn array(&mut self, shape: &[i32], magnitude: f32) -> MlxArray {
        let mut element_count = 1_usize;
        for dimension in shape {
            element_count *= *dimension as usize;
        }
        let mut sample_values = Vec::with_capacity(element_count);
        for _ in 0..element_count {
            *self.generator_state ^= *self.generator_state << 13;
            *self.generator_state ^= *self.generator_state >> 7;
            *self.generator_state ^= *self.generator_state << 17;
            let unit_interval_value = (*self.generator_state >> 40) as f32 / (1_u64 << 24) as f32;
            sample_values.push((unit_interval_value * 2.0 - 1.0) * magnitude);
        }
        self.runtime
            .astype(
                &self
                    .runtime
                    .array_from_f32(&sample_values, shape)
                    .expect("the swept array should be valid"),
                MlxDtype::BFloat16,
            )
            .expect("the swept array should cast to bf16")
    }

    /// Values spread evenly over `-magnitude..magnitude`, cast from bf16 to `dtype`.
    pub(super) fn typed_array(
        &mut self,
        shape: &[i32],
        magnitude: f32,
        dtype: MlxDtype,
    ) -> MlxArray {
        let bf16 = self.array(shape, magnitude);
        if dtype == MlxDtype::BFloat16 {
            bf16
        } else {
            self.runtime.astype(&bf16, dtype).expect("cast swept array")
        }
    }
}
