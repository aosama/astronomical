//! Candidate-selector codebook storage: full-precision or compact 8-bit
//! group-64 affine packing for DFlash2 drafters (issue #3172).

use mlx_bridge::MlxArray;
use model_primitives::dflash_bilinear_lattice::{
    BILINEAR_LATTICE_Q8_BITS, BILINEAR_LATTICE_Q8_GROUP_SIZE,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Minimum vocabulary width at which serving quantizes BF16 selector codebooks
/// to 8-bit group-64 affine packing (~0.11 GB binary savings at 248,320 x 256).
const CODEBOOK_QUANTIZATION_MIN_VOCABULARY: i32 = 4_096;

/// One candidate-selector codebook `[vocabulary, rank]`, kept either in full
/// precision (for small test fixtures or unquantizable widths) or in compact
/// 8-bit group-64 affine packing (halving wired memory on real 248K drafters).
pub enum SelectorCodebook {
    FullPrecision(MlxArray),
    Quantized8Bit {
        packed_weight: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        rank: i32,
    },
}

impl SelectorCodebook {
    #[must_use]
    pub fn rank(&self) -> i32 {
        match self {
            Self::FullPrecision(array) => array.shape()[1],
            Self::Quantized8Bit { rank, .. } => *rank,
        }
    }

    /// Gathers `token_ids` (`[count]`) and returns `[count, rank]` rows in the
    /// codebook's native float precision (dequantizing only the gathered rows).
    pub fn gather_rows(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match self {
            Self::FullPrecision(array) => Ok(runtime.take_axis(array, token_ids, 0)?),
            Self::Quantized8Bit {
                packed_weight,
                scales,
                biases,
                ..
            } => {
                let taken_packed = runtime.take_axis(packed_weight, token_ids, 0)?;
                let taken_scales = runtime.take_axis(scales, token_ids, 0)?;
                let taken_biases = runtime.take_axis(biases, token_ids, 0)?;
                Ok(runtime.dequantize_affine(
                    &taken_packed,
                    &taken_scales,
                    &taken_biases,
                    BILINEAR_LATTICE_Q8_GROUP_SIZE,
                    BILINEAR_LATTICE_Q8_BITS,
                )?)
            }
        }
    }

    pub fn quantize_to_8bit_in_place(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<(), MlxRuntimeError> {
        let Self::FullPrecision(array) = self else {
            return Ok(());
        };
        let shape = array.shape();
        if shape.len() != 2
            || shape[0] < CODEBOOK_QUANTIZATION_MIN_VOCABULARY
            || shape[1] % BILINEAR_LATTICE_Q8_GROUP_SIZE != 0
        {
            return Ok(());
        }
        let rank = shape[1];
        let (packed_weight, scales, biases) = runtime.quantize_affine(
            array,
            BILINEAR_LATTICE_Q8_GROUP_SIZE,
            BILINEAR_LATTICE_Q8_BITS,
        )?;
        runtime.evaluate_arrays(&[&packed_weight, &scales, &biases])?;
        *self = Self::Quantized8Bit {
            packed_weight,
            scales,
            biases,
            rank,
        };
        Ok(())
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::FullPrecision(array) => arrays.push(array),
            Self::Quantized8Bit {
                packed_weight,
                scales,
                biases,
                ..
            } => {
                arrays.push(packed_weight);
                arrays.push(scales);
                arrays.push(biases);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use serial_test::file_serial;

    use super::{CODEBOOK_QUANTIZATION_MIN_VOCABULARY, SelectorCodebook};

    #[test]
    #[file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_quantize_large_aligned_selector_codebooks_and_skip_small_or_unaligned() {
        let runtime = MlxRuntime::initialize(
            MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits"),
        )
        .expect("runtime");
        let key = runtime.random_key(13).expect("key");
        let large_rows = runtime
            .random_normal(
                &[CODEBOOK_QUANTIZATION_MIN_VOCABULARY, 64],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &key,
            )
            .expect("large");
        let mut large = SelectorCodebook::FullPrecision(large_rows.retain().expect("retain"));
        large.quantize_to_8bit_in_place(&runtime).expect("quantize");
        assert!(matches!(
            large,
            SelectorCodebook::Quantized8Bit { rank: 64, .. }
        ));
        let indices = runtime
            .array_from_u32(&[0, 17, 4095], &[3])
            .expect("indices");
        let gathered = large.gather_rows(&runtime, &indices).expect("gather");
        let expected = runtime.take_axis(&large_rows, &indices, 0).expect("take");
        let diff = runtime
            .astype(&gathered, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("read")
            .into_iter()
            .zip(
                runtime
                    .astype(&expected, MlxDtype::Float32)
                    .expect("f32")
                    .to_vec_f32()
                    .expect("read"),
            )
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff < 0.05, "q8 codebook gather diff={diff}");

        // Boundary: small vocabulary or unaligned rank remains FullPrecision.
        let mut small = SelectorCodebook::FullPrecision(
            runtime
                .zeros(&[128, 64], MlxDtype::BFloat16)
                .expect("small"),
        );
        small.quantize_to_8bit_in_place(&runtime).expect("small ok");
        assert!(matches!(small, SelectorCodebook::FullPrecision(_)));

        let mut unaligned = SelectorCodebook::FullPrecision(
            runtime
                .zeros(
                    &[CODEBOOK_QUANTIZATION_MIN_VOCABULARY, 60],
                    MlxDtype::BFloat16,
                )
                .expect("unaligned"),
        );
        unaligned
            .quantize_to_8bit_in_place(&runtime)
            .expect("unaligned ok");
        assert!(matches!(unaligned, SelectorCodebook::FullPrecision(_)));
    }
}
