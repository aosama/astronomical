use runtime_integration::MlxRuntimeError;

use crate::qwen3_5_core::dense::mlp::Qwen3_5DenseMlpWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_core::model_math::fused_projections::{
    FusedFullAttentionQkv, FusedLinearAttentionInputs,
};
use crate::qwen4_exp::layer_weights::FlashNextLayerWeights;
use mlx_bridge::MlxArray;

/// One pre-bound affine module used directly by Qwen3.5 execution.
///
/// Each quantized module carries its own bit width and group size, enabling
/// mixed-precision models where different layers use different quantization
/// parameters (e.g., 8-bit/64-group attention, 6-bit/128-group output projections).
///
/// Also used by expert paging for prefill and decode expert weights, where the
/// weight arrays have shape `[selected_count, ...]` instead of `[256, ...]`.
#[derive(Debug)]
pub enum Qwen3_5AffineWeights {
    /// A weight multiplied as it is, with no scales or biases: bfloat16 or
    /// float16 as the artifact stores it, or float32 where half-precision
    /// tensors are widened at bind because MLX computes on its CPU.
    Unquantized { weight: MlxArray },
    Quantized {
        packed_weight: MlxArray,
        quantization_scales: MlxArray,
        quantization_biases: MlxArray,
        quantization_bits: i32,
        quantization_group_size: i32,
    },
    /// A jangtq2 codebook expert page kept in its packed on-disk form:
    /// `[experts, output_rows, words]` uint32 codes plus `[experts, output_rows]`
    /// float16 row scales. Routed experts only. The page is never decoded for
    /// retention — decoded bfloat16 is eight times larger, which is what kept
    /// the 122B bundle's expert set from fitting in RAM. Decode tokens
    /// multiply straight from the codes through the fused gathered projection
    /// kernel; multi-token prefill decodes a transient bfloat16 copy at
    /// forward time and gathers through `gather_mm`.
    Jangtq2Codebook {
        packed_code_words: MlxArray,
        row_scales: MlxArray,
        codebook_bit_width: u32,
    },
}

/// Borrowed view of an affine-quantized projection's arrays and parameters.
#[derive(Clone, Copy)]
pub struct QuantizedAffineView<'weights> {
    pub packed_weight: &'weights MlxArray,
    pub scales: &'weights MlxArray,
    pub biases: &'weights MlxArray,
    pub bits: i32,
    pub group_size: i32,
}

impl QuantizedAffineView<'_> {
    /// Applies transposed affine quantized matmul (`activations @ W^T`).
    pub fn quantized_matmul_transposed(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        activations: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.quantized_matmul_affine(
            activations,
            self.packed_weight,
            self.scales,
            self.biases,
            true,
            self.group_size,
            self.bits,
        )?)
    }
}

impl Qwen3_5AffineWeights {
    /// Returns the borrowed quantized arrays and parameters when this weight is
    /// stored in affine-quantized form.
    #[must_use]
    pub const fn as_quantized(&self) -> Option<QuantizedAffineView<'_>> {
        match self {
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_bits,
                quantization_group_size,
            } => Some(QuantizedAffineView {
                packed_weight,
                scales: quantization_scales,
                biases: quantization_biases,
                bits: *quantization_bits,
                group_size: *quantization_group_size,
            }),
            Self::Unquantized { .. } | Self::Jangtq2Codebook { .. } => None,
        }
    }

    pub fn retained_reference(&self) -> Result<Self, MlxRuntimeError> {
        match self {
            Self::Unquantized { weight } => Ok(Self::Unquantized {
                weight: weight.retain()?,
            }),
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_bits,
                quantization_group_size,
            } => Ok(Self::Quantized {
                packed_weight: packed_weight.retain()?,
                quantization_scales: quantization_scales.retain()?,
                quantization_biases: quantization_biases.retain()?,
                quantization_bits: *quantization_bits,
                quantization_group_size: *quantization_group_size,
            }),
            Self::Jangtq2Codebook {
                packed_code_words,
                row_scales,
                codebook_bit_width,
            } => Ok(Self::Jangtq2Codebook {
                packed_code_words: packed_code_words.retain()?,
                row_scales: row_scales.retain()?,
                codebook_bit_width: *codebook_bit_width,
            }),
        }
    }

    /// The size of the stacked expert axis (axis 0) of this projection.
    pub fn expert_count(&self) -> usize {
        let leading_dimension = match self {
            Self::Unquantized { weight } => weight.shape().first().copied(),
            Self::Quantized { packed_weight, .. } => packed_weight.shape().first().copied(),
            Self::Jangtq2Codebook {
                packed_code_words, ..
            } => packed_code_words.shape().first().copied(),
        };
        leading_dimension
            .and_then(|dimension| usize::try_from(dimension).ok())
            .unwrap_or(0)
    }

    /// Gathers the experts named by `expert_axis_indices` (axis 0 of every
    /// stacked array) into a new, smaller stacked owner, keeping the
    /// representation and its metadata. The gather is lazy; the subset
    /// materializes with whatever consumes it.
    pub fn select_experts(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        expert_axis_indices: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(match self {
            Self::Unquantized { weight } => Self::Unquantized {
                weight: runtime.take_axis(weight, expert_axis_indices, 0)?,
            },
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_bits,
                quantization_group_size,
            } => Self::Quantized {
                packed_weight: runtime.take_axis(packed_weight, expert_axis_indices, 0)?,
                quantization_scales: runtime.take_axis(
                    quantization_scales,
                    expert_axis_indices,
                    0,
                )?,
                quantization_biases: runtime.take_axis(
                    quantization_biases,
                    expert_axis_indices,
                    0,
                )?,
                quantization_bits: *quantization_bits,
                quantization_group_size: *quantization_group_size,
            },
            Self::Jangtq2Codebook {
                packed_code_words,
                row_scales,
                codebook_bit_width,
            } => Self::Jangtq2Codebook {
                packed_code_words: runtime.take_axis(packed_code_words, expert_axis_indices, 0)?,
                row_scales: runtime.take_axis(row_scales, expert_axis_indices, 0)?,
                codebook_bit_width: *codebook_bit_width,
            },
        })
    }

    /// These weights read as a compressed lexicon, one entry a row, when
    /// they are affine-quantized; `None` for any other storage.
    #[must_use]
    pub fn as_compressed_lexicon(
        &self,
    ) -> Option<crate::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon<'_>> {
        let Self::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } = self
        else {
            return None;
        };
        Some(
            crate::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon {
                packed_entries: packed_weight,
                entry_scales: quantization_scales,
                entry_offsets: quantization_biases,
                bits_per_number: *quantization_bits,
                numbers_per_group: *quantization_group_size,
            },
        )
    }

    /// Stacks `appended` after this projection on the expert axis.
    ///
    /// A refused prefill completion already holds the missing experts in memory.
    /// Concatenating them with the retained rows builds one page the existing
    /// single-page forward can multiply, so the chunk does not open the file
    /// again for experts that are already in RAM. The two sides must share a
    /// representation; a mixed quantization would not gather as one expert axis.
    pub fn concatenate_experts(
        &self,
        runtime: &runtime_integration::MlxRuntime,
        appended: &Self,
    ) -> Result<Self, MlxRuntimeError> {
        const CONCATENATE_EXPERT_PROJECTIONS: &str = "concatenate Qwen3.5 expert projections";
        match (self, appended) {
            (Self::Unquantized { weight }, Self::Unquantized { weight: appended_weight }) => {
                Ok(Self::Unquantized {
                    weight: runtime.concatenate_axis(&[weight, appended_weight], 0)?,
                })
            }
            (
                Self::Quantized {
                    packed_weight,
                    quantization_scales,
                    quantization_biases,
                    quantization_bits,
                    quantization_group_size,
                },
                Self::Quantized {
                    packed_weight: appended_packed_weight,
                    quantization_scales: appended_quantization_scales,
                    quantization_biases: appended_quantization_biases,
                    quantization_bits: appended_quantization_bits,
                    quantization_group_size: appended_quantization_group_size,
                },
            ) if *quantization_bits == *appended_quantization_bits
                && *quantization_group_size == *appended_quantization_group_size =>
            {
                Ok(Self::Quantized {
                    packed_weight: runtime
                        .concatenate_axis(&[packed_weight, appended_packed_weight], 0)?,
                    quantization_scales: runtime.concatenate_axis(
                        &[quantization_scales, appended_quantization_scales],
                        0,
                    )?,
                    quantization_biases: runtime.concatenate_axis(
                        &[quantization_biases, appended_quantization_biases],
                        0,
                    )?,
                    quantization_bits: *quantization_bits,
                    quantization_group_size: *quantization_group_size,
                })
            }
            (
                Self::Jangtq2Codebook {
                    packed_code_words,
                    row_scales,
                    codebook_bit_width,
                },
                Self::Jangtq2Codebook {
                    packed_code_words: appended_packed_code_words,
                    row_scales: appended_row_scales,
                    codebook_bit_width: appended_codebook_bit_width,
                },
            ) if codebook_bit_width == appended_codebook_bit_width => Ok(Self::Jangtq2Codebook {
                packed_code_words: runtime
                    .concatenate_axis(&[packed_code_words, appended_packed_code_words], 0)?,
                row_scales: runtime.concatenate_axis(&[row_scales, appended_row_scales], 0)?,
                codebook_bit_width: *codebook_bit_width,
            }),
            _ => Err(MlxRuntimeError::RuntimeOperation {
                operation: CONCATENATE_EXPERT_PROJECTIONS,
                description: "expert pages must share one quantization representation to be multiplied as one page"
                    .to_owned(),
            }),
        }
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Unquantized { weight } => arrays.push(weight),
            Self::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                ..
            } => {
                arrays.push(packed_weight);
                arrays.push(quantization_scales);
                arrays.push(quantization_biases);
            }
            Self::Jangtq2Codebook {
                packed_code_words,
                row_scales,
                ..
            } => {
                arrays.push(packed_code_words);
                arrays.push(row_scales);
            }
        }
    }
}

/// Pre-bound weights for one Qwen3.5 GatedDeltaNet attention layer.
#[derive(Debug)]
pub struct Qwen3_5LinearAttentionWeights {
    pub input_queries_keys_values_projection: Qwen3_5DenseProjection,
    pub output_gate_projection: Qwen3_5DenseProjection,
    pub update_rate_projection: Qwen3_5DenseProjection,
    pub decay_interval_projection: Qwen3_5DenseProjection,
    pub convolution_weight: MlxArray,
    pub decay_interval_bias: MlxArray,
    pub decay_rate_logarithm: MlxArray,
    pub normalization_weight: MlxArray,
    pub output_projection: Qwen3_5DenseProjection,
    pub fused_input_projections: Option<FusedLinearAttentionInputs>,
}

impl Qwen3_5LinearAttentionWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.convolution_weight);
        if let Some(fused) = &self.fused_input_projections {
            fused.combined.append_array_references(arrays);
            if let Some(combined_rates) = &fused.combined_rates {
                combined_rates.append_array_references(arrays);
            }
        } else {
            self.input_queries_keys_values_projection
                .append_array_references(arrays);
            self.output_gate_projection.append_array_references(arrays);
            self.update_rate_projection.append_array_references(arrays);
            self.decay_interval_projection
                .append_array_references(arrays);
        }
        self.output_projection.append_array_references(arrays);
        arrays.push(&self.decay_interval_bias);
        arrays.push(&self.decay_rate_logarithm);
        arrays.push(&self.normalization_weight);
    }
}

/// Pre-bound weights for one Qwen3.5 full-attention layer.
#[derive(Debug)]
pub struct Qwen3_5FullAttentionWeights {
    pub query_projection: Qwen3_5DenseProjection,
    pub key_projection: Qwen3_5DenseProjection,
    pub value_projection: Qwen3_5DenseProjection,
    pub output_projection: Qwen3_5DenseProjection,
    pub query_normalization_weight: MlxArray,
    pub key_normalization_weight: MlxArray,
    pub fused_qkv_projection: Option<FusedFullAttentionQkv>,
}

impl Qwen3_5FullAttentionWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        if let Some(fused) = &self.fused_qkv_projection {
            fused.combined.append_array_references(arrays);
        } else {
            self.query_projection.append_array_references(arrays);
            self.key_projection.append_array_references(arrays);
            self.value_projection.append_array_references(arrays);
        }
        self.output_projection.append_array_references(arrays);
        arrays.push(&self.query_normalization_weight);
        arrays.push(&self.key_normalization_weight);
    }
}

/// The pre-bound attention family for one decoder layer.
#[derive(Debug)]
pub enum Qwen3_5AttentionWeights {
    Linear(Qwen3_5LinearAttentionWeights),
    Full(Qwen3_5FullAttentionWeights),
}

impl Qwen3_5AttentionWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Linear(linear_attention_weights) => {
                linear_attention_weights.append_array_references(arrays);
            }
            Self::Full(full_attention_weights) => {
                full_attention_weights.append_array_references(arrays);
            }
        }
    }
}

/// Mutually exclusive feed-forward weights for one Qwen3.5 decoder layer.
#[derive(Debug)]
pub enum Qwen3_5DecoderFeedForwardWeights {
    Dense(Qwen3_5DenseMlpWeights),
    MixtureOfExperts(Qwen3_5MoEFeedForwardWeights),
}

impl Qwen3_5DecoderFeedForwardWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Dense(dense_mlp_weights) => dense_mlp_weights.append_array_references(arrays),
            Self::MixtureOfExperts(mixture_of_experts_weights) => {
                mixture_of_experts_weights.append_array_references(arrays);
            }
        }
    }
}

/// All pre-bound weights for one Qwen3.5 decoder layer.
///
/// For Flash-Next the two norms are its hyper-connections' lane norms (the
/// norm before attention and the one before the experts, over all lanes),
/// and `flash_next` holds the mixing projections that follow them.
#[derive(Debug)]
pub struct Qwen3_5DecoderLayerWeights {
    pub input_normalization_weight: MlxArray,
    pub attention_weights: Qwen3_5AttentionWeights,
    pub post_attention_normalization_weight: MlxArray,
    pub mlp_weights: Qwen3_5DecoderFeedForwardWeights,
    /// What Flash-Next adds to the layer; absent on Qwen 3.5.
    pub flash_next: Option<Box<FlashNextLayerWeights>>,
}

impl Qwen3_5DecoderLayerWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.input_normalization_weight);
        self.attention_weights.append_array_references(arrays);
        arrays.push(&self.post_attention_normalization_weight);
        self.mlp_weights.append_array_references(arrays);
        append_flash_next_layer_arrays(self.flash_next.as_deref(), arrays);
    }

    /// What Flash-Next adds to this layer, when it is a Flash-Next layer.
    #[must_use]
    pub fn flash_next(&self) -> Option<&FlashNextLayerWeights> {
        self.flash_next.as_deref()
    }
}

fn append_flash_next_layer_arrays<'weights>(
    flash_next: Option<&'weights FlashNextLayerWeights>,
    arrays: &mut Vec<&'weights MlxArray>,
) {
    if let Some(flash_next) = flash_next {
        flash_next.append_array_references(arrays);
    }
}
