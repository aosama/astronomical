//! Candidate-selector codebook storage: full-precision or compact 8-bit
//! group-64 affine packing for DFlash2 drafters (issue #3172).

#[cfg(feature = "direct-mlx")]
use mlx_bridge::{MlxArray, MlxDtype};
#[cfg(feature = "direct-mlx")]
use model_primitives::dflash_bilinear_lattice::BILINEAR_LATTICE_Q8_BITS;
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Group size for 8-bit affine selector codebook packing (`[V, R]` -> `R / 64` groups).
pub const HOST_Q8_CODEBOOK_GROUP_SIZE: usize = 64;

/// Minimum vocabulary width at which serving quantizes BF16 selector codebooks
/// to 8-bit group-64 affine packing (~0.11 GB binary savings at 248,320 x 256).
#[cfg(feature = "direct-mlx")]
const CODEBOOK_QUANTIZATION_MIN_VOCABULARY: i32 = 4_096;

/// Host-resident 8-bit group-64 affine quantized codebook (`[vocabulary, rank]`).
///
/// Linear-chain targets (`children_per_node == 1`, such as Qwen 4 / MoE) only
/// read 1 parent row and `K = 16` candidate rows per slot (~15 µs on CPU).
/// Holding the Q8 codebooks in pageable host memory frees ~135 MiB of wired MLX
/// GPU active memory for `astro_expert_cache` and avoids launching the GPU
/// `K x K` bilinear lattice kernel.
#[derive(Debug, Clone)]
pub struct HostQ8Codebook {
    packed_words: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    vocabulary_size: usize,
    rank: usize,
    words_per_row: usize,
    groups_per_row: usize,
}

impl HostQ8Codebook {
    /// Builds a host Q8 codebook from raw packed words (`[V, R/4]`), float32
    /// group scales (`[V, R/64]`), and float32 group biases (`[V, R/64]`).
    #[must_use]
    pub fn from_parts(
        packed_words: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
        vocabulary_size: usize,
        rank: usize,
    ) -> Option<Self> {
        let group_size = HOST_Q8_CODEBOOK_GROUP_SIZE;
        if vocabulary_size == 0 || rank == 0 || !rank.is_multiple_of(group_size) {
            return None;
        }
        let words_per_row = rank / 4;
        let groups_per_row = rank / group_size;
        let expected_words = vocabulary_size.checked_mul(words_per_row)?;
        let expected_groups = vocabulary_size.checked_mul(groups_per_row)?;
        if packed_words.len() != expected_words
            || scales.len() != expected_groups
            || biases.len() != expected_groups
        {
            return None;
        }
        Some(Self {
            packed_words,
            scales,
            biases,
            vocabulary_size,
            rank,
            words_per_row,
            groups_per_row,
        })
    }

    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub const fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Computes `predecessor[token_id] * projected_row` into `destination`,
    /// zeroing `destination` when `token_id` is out of vocabulary bounds.
    pub fn fill_weighted_row(&self, token_id: u32, projected_row: &[f32], destination: &mut [f32]) {
        let row_index = token_id as usize;
        if row_index >= self.vocabulary_size
            || projected_row.len() < self.rank
            || destination.len() < self.rank
        {
            destination.fill(0.0);
            return;
        }
        let word_row = &self.packed_words
            [row_index * self.words_per_row..(row_index + 1) * self.words_per_row];
        let scale_row =
            &self.scales[row_index * self.groups_per_row..(row_index + 1) * self.groups_per_row];
        let bias_row =
            &self.biases[row_index * self.groups_per_row..(row_index + 1) * self.groups_per_row];
        for (word_index, &packed) in word_row.iter().enumerate() {
            let group_index = word_index >> 4;
            let scale = scale_row[group_index];
            let bias = bias_row[group_index];
            let rank_offset = word_index * 4;
            destination[rank_offset] =
                ((packed & 0xFF) as f32).mul_add(scale, bias) * projected_row[rank_offset];
            destination[rank_offset + 1] = (((packed >> 8) & 0xFF) as f32).mul_add(scale, bias)
                * projected_row[rank_offset + 1];
            destination[rank_offset + 2] = (((packed >> 16) & 0xFF) as f32).mul_add(scale, bias)
                * projected_row[rank_offset + 2];
            destination[rank_offset + 3] = (((packed >> 24) & 0xFF) as f32).mul_add(scale, bias)
                * projected_row[rank_offset + 3];
        }
    }

    /// Computes the dot product `dot(dequantize(row[token_id]), weighted_parent)`
    /// in float32, returning `0.0` for out-of-range token IDs.
    #[must_use]
    pub fn dot_weighted_row(&self, token_id: u32, weighted_parent: &[f32]) -> f32 {
        let row_index = token_id as usize;
        if row_index >= self.vocabulary_size || weighted_parent.len() < self.rank {
            return 0.0;
        }
        let word_row = &self.packed_words
            [row_index * self.words_per_row..(row_index + 1) * self.words_per_row];
        let scale_row =
            &self.scales[row_index * self.groups_per_row..(row_index + 1) * self.groups_per_row];
        let bias_row =
            &self.biases[row_index * self.groups_per_row..(row_index + 1) * self.groups_per_row];
        let mut total = 0.0_f32;
        for group_index in 0..self.groups_per_row {
            let scale = scale_row[group_index];
            let bias = bias_row[group_index];
            let first_word = group_index * 16;
            let mut weighted_code_sum = 0.0_f32;
            let mut parent_weight_sum = 0.0_f32;
            for word_offset in 0..16 {
                let packed = word_row[first_word + word_offset];
                let rank_offset = (first_word + word_offset) * 4;
                let w0 = weighted_parent[rank_offset];
                let w1 = weighted_parent[rank_offset + 1];
                let w2 = weighted_parent[rank_offset + 2];
                let w3 = weighted_parent[rank_offset + 3];
                weighted_code_sum = ((packed & 0xFF) as f32).mul_add(w0, weighted_code_sum);
                weighted_code_sum = (((packed >> 8) & 0xFF) as f32).mul_add(w1, weighted_code_sum);
                weighted_code_sum = (((packed >> 16) & 0xFF) as f32).mul_add(w2, weighted_code_sum);
                weighted_code_sum = (((packed >> 24) & 0xFF) as f32).mul_add(w3, weighted_code_sum);
                parent_weight_sum += (w0 + w1) + (w2 + w3);
            }
            total = scale.mul_add(weighted_code_sum, bias.mul_add(parent_weight_sum, total));
        }
        total
    }
}

/// One candidate-selector codebook `[vocabulary, rank]`, kept in full precision
/// (small test fixtures), in device 8-bit group-64 affine packing (branching
/// trees on dense targets), or in host 8-bit group-64 affine packing (linear
/// causal chains on MoE / Qwen 4 targets).
#[cfg(feature = "direct-mlx")]
pub enum SelectorCodebook {
    FullPrecision(MlxArray),
    Quantized8Bit {
        packed_weight: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        rank: i32,
    },
    HostQuantized8Bit(HostQ8Codebook),
}

#[cfg(feature = "direct-mlx")]
impl SelectorCodebook {
    #[must_use]
    pub fn rank(&self) -> i32 {
        match self {
            Self::FullPrecision(array) => array.shape()[1],
            Self::Quantized8Bit { rank, .. } => *rank,
            Self::HostQuantized8Bit(host) => host.rank as i32,
        }
    }

    #[must_use]
    pub fn as_host_q8(&self) -> Option<&HostQ8Codebook> {
        match self {
            Self::HostQuantized8Bit(host) => Some(host),
            Self::FullPrecision(_) | Self::Quantized8Bit { .. } => None,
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
                    HOST_Q8_CODEBOOK_GROUP_SIZE as i32,
                    BILINEAR_LATTICE_Q8_BITS,
                )?)
            }
            Self::HostQuantized8Bit(_) => Err(MlxRuntimeError::RuntimeOperation {
                operation: "gather selector codebook rows on device",
                description:
                    "host-resident Q8 selector codebook must be queried through the host linear-chain selector"
                        .to_owned(),
            }),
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
            || shape[1] % HOST_Q8_CODEBOOK_GROUP_SIZE as i32 != 0
        {
            return Ok(());
        }
        let rank = shape[1];
        let (packed_weight, scales, biases) = runtime.quantize_affine(
            array,
            HOST_Q8_CODEBOOK_GROUP_SIZE as i32,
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

    /// Moves a device Q8 codebook into host memory and releases its MLX GPU
    /// buffers, freeing ~68 MiB per codebook from MLX's active memory budget.
    pub fn move_to_host_q8_in_place(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<(), MlxRuntimeError> {
        self.quantize_to_8bit_in_place(runtime)?;
        let Self::Quantized8Bit {
            packed_weight,
            scales,
            biases,
            rank,
        } = self
        else {
            return Ok(());
        };
        let vocabulary_size = usize::try_from(packed_weight.shape()[0]).unwrap_or(0);
        let rank_usize = usize::try_from(*rank).unwrap_or(0);
        let scales_f32 = runtime.astype(scales, MlxDtype::Float32)?;
        let biases_f32 = runtime.astype(biases, MlxDtype::Float32)?;
        runtime.evaluate_arrays(&[packed_weight, &scales_f32, &biases_f32])?;
        let Some(host_codebook) = HostQ8Codebook::from_parts(
            packed_weight.to_vec_u32()?,
            scales_f32.to_vec_f32()?,
            biases_f32.to_vec_f32()?,
            vocabulary_size,
            rank_usize,
        ) else {
            return Ok(());
        };
        *self = Self::HostQuantized8Bit(host_codebook);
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
            Self::HostQuantized8Bit(_) => {}
        }
    }
}

#[cfg(all(test, feature = "direct-mlx"))]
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
