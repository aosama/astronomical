use std::collections::HashSet;

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;

use super::layout_error::AstroDecoderStateCacheLayoutError;

/// Scalar type required by one persisted astro decoder state cache tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AstroDecoderStateCacheTensorDtype {
    Float16,
    BFloat16,
    Float32,
    Int32,
    UInt8,
}

impl AstroDecoderStateCacheTensorDtype {
    /// Returns the scalar payload width used by this astro decoder state cache tensor.
    #[must_use]
    pub const fn scalar_byte_count(self) -> usize {
        match self {
            Self::Float16 => 2,
            Self::BFloat16 => 2,
            Self::Float32 => 4,
            Self::Int32 => 4,
            Self::UInt8 => 1,
        }
    }

    /// Returns the scalar label written by MLX safetensors serialization.
    #[must_use]
    pub const fn safetensors_dtype_name(self) -> &'static str {
        match self {
            Self::Float16 => "F16",
            Self::BFloat16 => "BF16",
            Self::Float32 => "F32",
            Self::Int32 => "I32",
            Self::UInt8 => "U8",
        }
    }

    /// Parses a safetensors dtype label into the matching storage contract dtype.
    #[must_use]
    pub fn from_safetensors_dtype_name(safetensors_dtype_name: &str) -> Option<Self> {
        match safetensors_dtype_name {
            "F16" => Some(Self::Float16),
            "BF16" => Some(Self::BFloat16),
            "F32" => Some(Self::Float32),
            "I32" => Some(Self::Int32),
            "U8" => Some(Self::UInt8),
            _ => None,
        }
    }

    /// Returns the exact MLX execution dtype represented by this storage contract.
    #[cfg(feature = "direct-mlx")]
    #[must_use]
    pub const fn mlx_dtype(self) -> mlx_bridge::MlxDtype {
        match self {
            Self::Float16 => mlx_bridge::MlxDtype::Float16,
            Self::BFloat16 => mlx_bridge::MlxDtype::BFloat16,
            Self::Float32 => mlx_bridge::MlxDtype::Float32,
            Self::Int32 => mlx_bridge::MlxDtype::Int32,
            Self::UInt8 => mlx_bridge::MlxDtype::UInt8,
        }
    }
}

/// Static tensor contract for one named astro decoder state cache state component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroDecoderStateCacheTensorLayout {
    tensor_role_name: String,
    dtype: AstroDecoderStateCacheTensorDtype,
    dimensions: Vec<usize>,
    sequence_axis: Option<usize>,
    /// Number of committed tokens summarized by one element along
    /// `sequence_axis` (`1` for ordinary per-token KV tensors, `compress_ratio`
    /// for block-compressed sparse-attention indexer keys).
    tokens_per_sequence_element: usize,
}

/// One flattened tensor contract used by a decoder-state persistence file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroDecoderStateCachePersistedTensorLayout {
    decoder_layer_index: usize,
    tensor_layout: AstroDecoderStateCacheTensorLayout,
}

impl AstroDecoderStateCachePersistedTensorLayout {
    pub(super) fn new(
        decoder_layer_index: usize,
        tensor_layout: AstroDecoderStateCacheTensorLayout,
    ) -> Self {
        Self {
            decoder_layer_index,
            tensor_layout,
        }
    }

    /// Returns the zero-based decoder-layer position.
    #[must_use]
    pub const fn decoder_layer_index(&self) -> usize {
        self.decoder_layer_index
    }

    /// Returns the tensor contract for this persisted decoder-state component.
    #[must_use]
    pub const fn tensor_layout(&self) -> &AstroDecoderStateCacheTensorLayout {
        &self.tensor_layout
    }

    /// Returns the deterministic safetensors name for this component.
    #[must_use]
    pub fn persistent_tensor_name(&self) -> String {
        format!(
            "layer_{}_{}",
            self.decoder_layer_index,
            self.tensor_layout.tensor_role_name()
        )
    }
}

impl AstroDecoderStateCacheTensorLayout {
    /// Creates a fixed-shape tensor restored only from a boundary snapshot.
    #[must_use]
    pub fn fixed(
        tensor_role_name: impl Into<String>,
        dtype: AstroDecoderStateCacheTensorDtype,
        dimensions: Vec<usize>,
    ) -> Self {
        Self {
            tensor_role_name: tensor_role_name.into(),
            dtype,
            dimensions,
            sequence_axis: None,
            tokens_per_sequence_element: 1,
        }
    }

    /// Creates a tensor sliced and concatenated along one token axis.
    #[must_use]
    pub fn sequence(
        tensor_role_name: impl Into<String>,
        dtype: AstroDecoderStateCacheTensorDtype,
        dimensions: Vec<usize>,
        sequence_axis: usize,
    ) -> Self {
        Self::sequence_grouped(tensor_role_name, dtype, dimensions, sequence_axis, 1)
    }

    /// Creates a sequence tensor where one element along `sequence_axis`
    /// summarizes `tokens_per_sequence_element` committed tokens (for example,
    /// block-folded sparse-attention indexer keys).
    #[must_use]
    pub fn sequence_grouped(
        tensor_role_name: impl Into<String>,
        dtype: AstroDecoderStateCacheTensorDtype,
        dimensions: Vec<usize>,
        sequence_axis: usize,
        tokens_per_sequence_element: usize,
    ) -> Self {
        Self {
            tensor_role_name: tensor_role_name.into(),
            dtype,
            dimensions,
            sequence_axis: Some(sequence_axis),
            tokens_per_sequence_element,
        }
    }

    /// Returns the deterministic tensor role name.
    #[must_use]
    pub fn tensor_role_name(&self) -> &str {
        &self.tensor_role_name
    }

    /// Returns the exact scalar type expected in memory and on disk.
    #[must_use]
    pub const fn dtype(&self) -> AstroDecoderStateCacheTensorDtype {
        self.dtype
    }

    /// Returns static tensor dimensions; a sequence dimension is represented by zero.
    #[must_use]
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    /// Returns the token axis for a sequence-sliceable tensor.
    #[must_use]
    pub const fn sequence_axis(&self) -> Option<usize> {
        self.sequence_axis
    }

    /// Returns how many committed tokens one element along `sequence_axis`
    /// summarizes (`1` for per-token tensors).
    #[must_use]
    pub const fn tokens_per_sequence_element(&self) -> usize {
        self.tokens_per_sequence_element
    }

    /// Returns the sequence-axis length persisted for `token_count` committed
    /// tokens (`token_count / tokens_per_sequence_element`).
    #[must_use]
    pub const fn sequence_element_count_for_tokens(&self, token_count: usize) -> usize {
        match token_count.checked_div(self.tokens_per_sequence_element) {
            Some(element_count) => element_count,
            None => 0,
        }
    }

    /// Returns the checked payload bytes for a fixed-shape tensor.
    pub fn fixed_payload_byte_count(&self) -> Result<usize, AstroDecoderStateCacheLayoutError> {
        if self.sequence_axis.is_some() || self.dimensions.contains(&0) {
            return Err(
                AstroDecoderStateCacheLayoutError::InvalidTensorPayloadGeometry {
                    tensor_role_name: self.tensor_role_name.clone(),
                    description: "a fixed tensor must not contain a sequence axis or dynamic dimension",
                },
            );
        }
        checked_tensor_payload_byte_count(&self.tensor_role_name, &self.dimensions, self.dtype)
    }

    /// Returns checked payload bytes for one element along the sequence axis.
    pub fn sequence_payload_byte_count_per_element(
        &self,
    ) -> Result<usize, AstroDecoderStateCacheLayoutError> {
        let Some(sequence_axis) = self.sequence_axis else {
            return Err(
                AstroDecoderStateCacheLayoutError::InvalidTensorPayloadGeometry {
                    tensor_role_name: self.tensor_role_name.clone(),
                    description: "a sequence tensor must declare a sequence axis",
                },
            );
        };
        if self.tokens_per_sequence_element == 0 {
            return Err(
                AstroDecoderStateCacheLayoutError::InvalidTensorPayloadGeometry {
                    tensor_role_name: self.tensor_role_name.clone(),
                    description: "a sequence tensor must cover at least one token per element",
                },
            );
        }
        if sequence_axis >= self.dimensions.len() || self.dimensions[sequence_axis] != 0 {
            return Err(
                AstroDecoderStateCacheLayoutError::InvalidTensorPayloadGeometry {
                    tensor_role_name: self.tensor_role_name.clone(),
                    description: "the sequence axis must contain the dynamic dimension",
                },
            );
        }
        let mut one_element_dimensions = self.dimensions.clone();
        one_element_dimensions[sequence_axis] = 1;
        checked_tensor_payload_byte_count(
            &self.tensor_role_name,
            &one_element_dimensions,
            self.dtype,
        )
    }

    /// Returns checked payload bytes persisted for `token_count` tokens of this
    /// sequence tensor.
    pub fn sequence_payload_byte_count_for_tokens(
        &self,
        token_count: usize,
    ) -> Result<usize, AstroDecoderStateCacheLayoutError> {
        let bytes_per_element = self.sequence_payload_byte_count_per_element()?;
        let element_count = self.sequence_element_count_for_tokens(token_count);
        bytes_per_element
            .checked_mul(element_count)
            .ok_or(AstroDecoderStateCacheLayoutError::SequenceTensorPayloadByteCountOverflow)
    }

    /// Returns checked payload bytes amortized to one token of a sequence tensor.
    pub fn sequence_payload_byte_count_per_token(
        &self,
    ) -> Result<usize, AstroDecoderStateCacheLayoutError> {
        let bytes_per_element = self.sequence_payload_byte_count_per_element()?;
        Ok(bytes_per_element.div_ceil(self.tokens_per_sequence_element))
    }
}

fn checked_tensor_payload_byte_count(
    tensor_role_name: &str,
    dimensions: &[usize],
    dtype: AstroDecoderStateCacheTensorDtype,
) -> Result<usize, AstroDecoderStateCacheLayoutError> {
    let element_count = dimensions
        .iter()
        .try_fold(1_usize, |current_element_count, dimension| {
            current_element_count.checked_mul(*dimension)
        });
    let Some(element_count) = element_count else {
        return Err(
            AstroDecoderStateCacheLayoutError::TensorPayloadByteCountOverflow {
                tensor_role_name: tensor_role_name.to_owned(),
            },
        );
    };
    element_count
        .checked_mul(dtype.scalar_byte_count())
        .ok_or_else(
            || AstroDecoderStateCacheLayoutError::TensorPayloadByteCountOverflow {
                tensor_role_name: tensor_role_name.to_owned(),
            },
        )
}

/// One exhaustive astro decoder state cache state family in a model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AstroDecoderStateCacheLayerLayout {
    /// Append-only attention state, stored in token-sliceable blocks.
    AppendOnlyAttention {
        keys: AstroDecoderStateCacheTensorLayout,
        values: AstroDecoderStateCacheTensorLayout,
        capacity_growth_tokens: usize,
    },
    /// Bounded rotating attention state persisted at complete boundaries.
    RotatingWindowAttention {
        keys: AstroDecoderStateCacheTensorLayout,
        values: AstroDecoderStateCacheTensorLayout,
        window_size: usize,
    },
    /// Single token-sliceable state tensor persisted in every sequence block
    /// (for family-owned per-token state such as sparse-attention indexer keys).
    SequenceTensor {
        tensor: AstroDecoderStateCacheTensorLayout,
    },
    /// Fixed state restored only from the newest complete prompt boundary.
    RecurrentTensor {
        tensor: AstroDecoderStateCacheTensorLayout,
    },
    /// Ordered state components for hybrid decoder layers.
    Composite {
        components: Vec<AstroDecoderStateCacheLayerLayout>,
    },
}

impl AstroDecoderStateCacheLayerLayout {
    /// Defines append-only attention key/value state.
    #[must_use]
    pub fn append_only_attention(
        keys: AstroDecoderStateCacheTensorLayout,
        values: AstroDecoderStateCacheTensorLayout,
        capacity_growth_tokens: usize,
    ) -> Self {
        Self::AppendOnlyAttention {
            keys,
            values,
            capacity_growth_tokens,
        }
    }

    /// Defines one token-sliceable per-block state tensor.
    #[must_use]
    pub fn sequence_tensor(tensor: AstroDecoderStateCacheTensorLayout) -> Self {
        Self::SequenceTensor { tensor }
    }

    /// Defines one complete-boundary state tensor.
    #[must_use]
    pub fn recurrent_tensor(tensor: AstroDecoderStateCacheTensorLayout) -> Self {
        Self::RecurrentTensor { tensor }
    }

    /// Defines an ordered hybrid layer state.
    #[must_use]
    pub fn composite(components: Vec<AstroDecoderStateCacheLayerLayout>) -> Self {
        Self::Composite { components }
    }
}

/// Validated, architecture-neutral request astro decoder state cache layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroDecoderStateCacheLayout {
    layers: Vec<AstroDecoderStateCacheLayerLayout>,
    sequence_tensor_count: usize,
    boundary_tensor_count: usize,
    kv_format: AstroDecoderStateCacheKvFormat,
    rope_scaling_signature: String,
}

impl AstroDecoderStateCacheLayout {
    /// Validates a model-owned astro decoder state cache layout before it creates live state or opens SSD files.
    pub fn new(
        layers: Vec<AstroDecoderStateCacheLayerLayout>,
    ) -> Result<Self, AstroDecoderStateCacheLayoutError> {
        Self::new_with_contract_metadata(
            layers,
            AstroDecoderStateCacheKvFormat::Unquantized,
            String::new(),
        )
    }

    /// Validates a model-owned astro decoder state cache layout tagged with its
    /// active KV quantization format and target RoPE scaling signature.
    pub fn new_with_contract_metadata(
        layers: Vec<AstroDecoderStateCacheLayerLayout>,
        kv_format: AstroDecoderStateCacheKvFormat,
        rope_scaling_signature: impl Into<String>,
    ) -> Result<Self, AstroDecoderStateCacheLayoutError> {
        let mut sequence_tensor_count = 0_usize;
        let mut boundary_tensor_count = 0_usize;
        for (layer_index, layer_layout) in layers.iter().enumerate() {
            let mut layer_tensor_role_names = HashSet::new();
            validate_layer_layout(
                layer_layout,
                layer_index,
                kv_format,
                &mut layer_tensor_role_names,
                &mut sequence_tensor_count,
                &mut boundary_tensor_count,
            )?;
        }
        Ok(Self {
            layers,
            sequence_tensor_count,
            boundary_tensor_count,
            kv_format,
            rope_scaling_signature: rope_scaling_signature.into(),
        })
    }

    /// Returns the active KV quantization format for full-attention layers.
    #[must_use]
    pub const fn kv_format(&self) -> AstroDecoderStateCacheKvFormat {
        self.kv_format
    }

    /// Returns the deterministic target RoPE scaling signature bound into
    /// `astro_ssd_prompt_cache` contracts (`""` for default unscaled RoPE).
    #[must_use]
    pub fn rope_scaling_signature(&self) -> &str {
        &self.rope_scaling_signature
    }

    /// Returns the number of decoder layers with astro decoder state cache state.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns one model-owned layer layout by its decoder position.
    #[must_use]
    pub fn layer(&self, layer_index: usize) -> Option<&AstroDecoderStateCacheLayerLayout> {
        self.layers.get(layer_index)
    }

    /// Returns the number of tensors persisted in every sequence-state block.
    #[must_use]
    pub const fn sequence_tensor_count(&self) -> usize {
        self.sequence_tensor_count
    }

    #[must_use]
    pub const fn boundary_tensor_count(&self) -> usize {
        self.boundary_tensor_count
    }
}

fn validate_layer_layout(
    layer_layout: &AstroDecoderStateCacheLayerLayout,
    layer_index: usize,
    kv_format: AstroDecoderStateCacheKvFormat,
    layer_tensor_role_names: &mut HashSet<String>,
    sequence_tensor_count: &mut usize,
    boundary_tensor_count: &mut usize,
) -> Result<(), AstroDecoderStateCacheLayoutError> {
    match layer_layout {
        AstroDecoderStateCacheLayerLayout::AppendOnlyAttention {
            keys,
            values,
            capacity_growth_tokens,
        } => {
            if *capacity_growth_tokens == 0 {
                return Err(
                    AstroDecoderStateCacheLayoutError::ZeroCapacityGrowthTokens { layer_index },
                );
            }
            validate_sequence_tensor(keys, layer_index, layer_tensor_role_names)?;
            validate_sequence_tensor(values, layer_index, layer_tensor_role_names)?;
            if !append_only_attention_tensors_match_format(keys, values, kv_format) {
                return Err(
                    AstroDecoderStateCacheLayoutError::AttentionTensorContractMismatch {
                        layer_index,
                    },
                );
            }
            *sequence_tensor_count = sequence_tensor_count.saturating_add(2);
        }
        AstroDecoderStateCacheLayerLayout::RotatingWindowAttention {
            keys,
            values,
            window_size,
        } => {
            validate_rotating_window_attention_layer(
                keys,
                values,
                *window_size,
                layer_index,
                layer_tensor_role_names,
                boundary_tensor_count,
            )?;
        }
        AstroDecoderStateCacheLayerLayout::SequenceTensor { tensor } => {
            validate_sequence_tensor(tensor, layer_index, layer_tensor_role_names)?;
            *sequence_tensor_count = sequence_tensor_count.saturating_add(1);
        }
        AstroDecoderStateCacheLayerLayout::RecurrentTensor { tensor } => {
            validate_boundary_tensor(tensor, layer_index, layer_tensor_role_names)?;
            *boundary_tensor_count = boundary_tensor_count.saturating_add(1);
        }
        AstroDecoderStateCacheLayerLayout::Composite { components } => {
            if components.is_empty() {
                return Err(AstroDecoderStateCacheLayoutError::EmptyComposite { layer_index });
            }
            for component_layout in components {
                validate_layer_layout(
                    component_layout,
                    layer_index,
                    kv_format,
                    layer_tensor_role_names,
                    sequence_tensor_count,
                    boundary_tensor_count,
                )?;
            }
        }
    }
    Ok(())
}

fn append_only_attention_tensors_match_format(
    keys: &AstroDecoderStateCacheTensorLayout,
    values: &AstroDecoderStateCacheTensorLayout,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> bool {
    if keys.sequence_axis != values.sequence_axis
        || keys.tokens_per_sequence_element != values.tokens_per_sequence_element
    {
        return false;
    }
    if !kv_format.is_quantized() {
        return keys.dimensions == values.dimensions;
    }
    keys.dtype == AstroDecoderStateCacheTensorDtype::UInt8
        && values.dtype == AstroDecoderStateCacheTensorDtype::UInt8
        && keys.dimensions.len() == 4
        && values.dimensions.len() == 4
        && keys.dimensions[..3] == values.dimensions[..3]
        && keys.dimensions[3] > 0
        && keys.dimensions[3].is_multiple_of(4)
        && values.dimensions[3] > 0
        && values.dimensions[3].is_multiple_of(4)
}

fn validate_rotating_window_attention_layer(
    keys: &AstroDecoderStateCacheTensorLayout,
    values: &AstroDecoderStateCacheTensorLayout,
    window_size: usize,
    layer_index: usize,
    layer_tensor_role_names: &mut HashSet<String>,
    boundary_tensor_count: &mut usize,
) -> Result<(), AstroDecoderStateCacheLayoutError> {
    if window_size == 0 {
        return Err(AstroDecoderStateCacheLayoutError::ZeroRotatingWindowSize { layer_index });
    }
    validate_boundary_tensor(keys, layer_index, layer_tensor_role_names)?;
    validate_boundary_tensor(values, layer_index, layer_tensor_role_names)?;
    if keys.dimensions != values.dimensions || keys.dimensions.get(2).copied() != Some(window_size)
    {
        return Err(
            AstroDecoderStateCacheLayoutError::AttentionTensorContractMismatch { layer_index },
        );
    }
    *boundary_tensor_count = boundary_tensor_count.saturating_add(2);
    for counter_layout in super::rotating_layout::rotating_window_counter_layouts() {
        validate_boundary_tensor(&counter_layout, layer_index, layer_tensor_role_names)?;
        *boundary_tensor_count = boundary_tensor_count.saturating_add(1);
    }
    Ok(())
}

fn validate_sequence_tensor(
    tensor_layout: &AstroDecoderStateCacheTensorLayout,
    layer_index: usize,
    layer_tensor_role_names: &mut HashSet<String>,
) -> Result<(), AstroDecoderStateCacheLayoutError> {
    let Some(sequence_axis) = tensor_layout.sequence_axis else {
        return Err(
            AstroDecoderStateCacheLayoutError::SequenceTensorMissingAxis {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
            },
        );
    };
    validate_tensor_role_and_dimensions(tensor_layout, layer_index, layer_tensor_role_names)?;
    if sequence_axis >= tensor_layout.dimensions.len() {
        return Err(
            AstroDecoderStateCacheLayoutError::SequenceAxisOutsideTensorRank {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
                sequence_axis,
                tensor_rank: tensor_layout.dimensions.len(),
            },
        );
    }
    if tensor_layout.tokens_per_sequence_element == 0 {
        return Err(
            AstroDecoderStateCacheLayoutError::ZeroSequenceTokensPerElement {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
            },
        );
    }
    if tensor_layout.dimensions[sequence_axis] != 0 {
        return Err(
            AstroDecoderStateCacheLayoutError::SequenceAxisMustUseDynamicDimension {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
            },
        );
    }
    Ok(())
}

fn validate_boundary_tensor(
    tensor_layout: &AstroDecoderStateCacheTensorLayout,
    layer_index: usize,
    layer_tensor_role_names: &mut HashSet<String>,
) -> Result<(), AstroDecoderStateCacheLayoutError> {
    if tensor_layout.sequence_axis.is_some() {
        return Err(
            AstroDecoderStateCacheLayoutError::BoundaryTensorHasSequenceAxis {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
            },
        );
    }
    validate_tensor_role_and_dimensions(tensor_layout, layer_index, layer_tensor_role_names)?;
    if tensor_layout.dimensions.contains(&0) {
        return Err(
            AstroDecoderStateCacheLayoutError::BoundaryTensorHasDynamicDimension {
                layer_index,
                tensor_role_name: tensor_layout.tensor_role_name.clone(),
            },
        );
    }
    Ok(())
}

fn validate_tensor_role_and_dimensions(
    tensor_layout: &AstroDecoderStateCacheTensorLayout,
    layer_index: usize,
    layer_tensor_role_names: &mut HashSet<String>,
) -> Result<(), AstroDecoderStateCacheLayoutError> {
    if tensor_layout.tensor_role_name.is_empty() {
        return Err(AstroDecoderStateCacheLayoutError::EmptyTensorRole { layer_index });
    }
    if tensor_layout.dimensions.is_empty() {
        return Err(AstroDecoderStateCacheLayoutError::ZeroTensorRank {
            layer_index,
            tensor_role_name: tensor_layout.tensor_role_name.clone(),
        });
    }
    if !layer_tensor_role_names.insert(tensor_layout.tensor_role_name.clone()) {
        return Err(AstroDecoderStateCacheLayoutError::DuplicateTensorRole {
            layer_index,
            tensor_role_name: tensor_layout.tensor_role_name.clone(),
        });
    }
    Ok(())
}
