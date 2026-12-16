//! Quantized `astro_decoder_state_cache` format geometry and automatic
//! memory-policy selection (issue #3176).
//!
//! Defines three Pareto-optimal quantized KV storage formats alongside native
//! 16-bit floating point:
//! - [`AstroDecoderStateCacheKvFormat::Int8`]: symmetric `int8` (`[-127, 127]`,
//!   group size 64, `Float16` scale per group, zero rotation overhead, ~48%
//!   smaller than 16-bit).
//! - [`AstroDecoderStateCacheKvFormat::K8V5`]: normalized `FWHT-D` rotation on
//!   `Q`, `K`, and `V`, symmetric `int8` keys (`group = 32`, `Float16` scale),
//!   asymmetric 5-bit `uint5` values (`[0, 31]`, `group = 32`, `Float16` scale
//!   and `Float16` minimum, 24 bytes/group, ~55% smaller than 16-bit with
//!   `< 0.001` nats teacher-forced KL delta).
//! - [`AstroDecoderStateCacheKvFormat::Kv4`]: opt-in normalized `FWHT-D`
//!   rotation on `Q`, `K`, and `V` with symmetric 4-bit codes (`[-7, 7]`
//!   biased `+8`, `group = 16`) and `uint8` micro-scales + `Float16` head
//!   super-scale (~71% smaller than 16-bit for 256K-1M context serving).
//!
//! Every packed format pads per-head strides to a 4-byte multiple so Metal
//! kernels can read contiguous codes and scales directly via aligned 32-bit
//! word loads without separate scale allocations or `mlx_buffer_cache` churn.

/// Group size for symmetric `INT8` KV quantization.
pub const KV_INT8_GROUP_SIZE: usize = 64;
/// Group size for Walsh-Hadamard `K8V5` keys and asymmetric 5-bit values.
pub const KV_K8V5_GROUP_SIZE: usize = 32;
/// Packed byte width of one 32-element `uint5` value group: 4 low-nibble
/// `uint32` words (16 B) + 1 high-bit `uint32` word (4 B) + `half scale`
/// (2 B) + `half min` (2 B) = 24 bytes.
pub const KV_K8V5_VALUE_GROUP_BYTES: usize = 24;
/// Group size for opt-in Walsh-Hadamard `KV4` quantization.
pub const KV_KV4_GROUP_SIZE: usize = 16;
/// Header bytes for one `KV4` head vector: `half super_scale` (2 B) + 2 B pad
/// to keep per-token head strides 4-byte aligned.
pub const KV_KV4_SUPER_SCALE_HEADER_BYTES: usize = 4;
/// Minimum head dimension supported by power-of-two `FWHT-D` KV rotation.
pub const MINIMUM_ROTATED_KV_HEAD_DIM: usize = 64;
/// Maximum head dimension supported by single-threadgroup `FWHT-D` KV rotation.
pub const MAXIMUM_ROTATED_KV_HEAD_DIM: usize = 256;

/// Active storage format of full-attention `astro_decoder_state_cache` slabs.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum AstroDecoderStateCacheKvFormat {
    /// Native 16-bit floating point (`BFloat16` or `Float16`).
    #[default]
    Unquantized,
    /// Symmetric `int8` (`group = 64`, `Float16` scale per group, no rotation).
    Int8,
    /// Normalized `FWHT-D` + symmetric `int8` keys (`group = 32`) + asymmetric
    /// `uint5` values (`group = 32`, `Float16` scale + minimum).
    K8V5,
    /// Opt-in normalized `FWHT-D` + symmetric 4-bit K/V (`group = 16`,
    /// `uint8` micro-scales + `Float16` head super-scale).
    Kv4,
}

/// Configured policy mode for selecting [`AstroDecoderStateCacheKvFormat`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum AstroDecoderStateCacheKvMode {
    /// Selects `Unquantized` when ample headroom exists, stepping down to
    /// `Int8` and then `K8V5` as context memory pressure grows (`Kv4` remains
    /// strictly opt-in).
    #[default]
    Auto,
    /// Always use native 16-bit floating point.
    Unquantized,
    /// Always use symmetric `INT8` when the model's head dimension supports it.
    Int8,
    /// Always use Walsh-Hadamard `K8V5` when the model's head dimension supports it.
    K8V5,
    /// Opt-in Walsh-Hadamard 4-bit `KV4` for extreme 256K-1M contexts.
    Kv4,
}

impl AstroDecoderStateCacheKvFormat {
    /// Stable wire/header tag encoded in `astro_ssd_prompt_cache` contracts and
    /// `PagedKvStore` headers so incompatible KV slabs are never mixed.
    #[must_use]
    pub const fn format_tag(self) -> &'static str {
        match self {
            Self::Unquantized => "unquantized",
            Self::Int8 => "int8",
            Self::K8V5 => "k8v5",
            Self::Kv4 => "kv4",
        }
    }

    /// Parses a persisted format tag back into an [`AstroDecoderStateCacheKvFormat`].
    #[must_use]
    pub fn from_format_tag(format_tag: &str) -> Option<Self> {
        match format_tag {
            "unquantized" => Some(Self::Unquantized),
            "int8" => Some(Self::Int8),
            "k8v5" => Some(Self::K8V5),
            "kv4" => Some(Self::Kv4),
            _ => None,
        }
    }

    /// Numeric kernel template ID shared with `.metal` quantized KV kernels.
    #[must_use]
    pub const fn metal_format_id(self) -> i32 {
        match self {
            Self::Unquantized => 0,
            Self::Int8 => 1,
            Self::K8V5 => 2,
            Self::Kv4 => 3,
        }
    }

    /// Returns whether this format stores packed `UInt8` quantized slabs instead
    /// of native floating-point slabs.
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::Unquantized)
    }

    /// Returns whether `Q`, `K`, `V`, and inverse attention output apply
    /// normalized orthonormal `FWHT-D` rotation.
    #[must_use]
    pub const fn uses_hadamard_rotation(self) -> bool {
        matches!(self, Self::K8V5 | Self::Kv4)
    }

    /// Returns whether `head_dim` satisfies the alignment and power-of-two
    /// requirements of this KV format (`{64, 128, 256}` for quantized codecs).
    #[must_use]
    pub const fn supports_head_dimension(self, head_dim: usize) -> bool {
        match self {
            Self::Unquantized => head_dim > 0,
            // Metal quantized codecs instantiate ELEMS = D / 32 in {2, 4, 8}
            // (D in {64, 128, 256}) across INT8, K8V5, and KV4.
            Self::Int8 | Self::K8V5 | Self::Kv4 => {
                head_dim >= MINIMUM_ROTATED_KV_HEAD_DIM
                    && head_dim <= MAXIMUM_ROTATED_KV_HEAD_DIM
                    && head_dim.is_power_of_two()
            }
        }
    }

    /// Exact byte width of one token's key vector for one KV head.
    /// Returns `None` when `head_dim` is unsupported or `native_scalar_bytes == 0`.
    #[must_use]
    pub const fn packed_key_bytes_per_head(
        self,
        head_dim: usize,
        native_scalar_bytes: usize,
    ) -> Option<usize> {
        self.packed_head_bytes(head_dim, native_scalar_bytes, false)
    }

    /// Exact byte width of one token's value vector for one KV head.
    /// Returns `None` when `head_dim` is unsupported or `native_scalar_bytes == 0`.
    #[must_use]
    pub const fn packed_value_bytes_per_head(
        self,
        head_dim: usize,
        native_scalar_bytes: usize,
    ) -> Option<usize> {
        self.packed_head_bytes(head_dim, native_scalar_bytes, true)
    }

    const fn packed_head_bytes(
        self,
        head_dim: usize,
        native_scalar_bytes: usize,
        is_value: bool,
    ) -> Option<usize> {
        if !self.supports_head_dimension(head_dim) || native_scalar_bytes == 0 {
            return None;
        }
        let raw_bytes = match self {
            Self::Unquantized => head_dim.saturating_mul(native_scalar_bytes),
            Self::Int8 => head_dim + (head_dim / KV_INT8_GROUP_SIZE) * 2,
            Self::K8V5 if is_value => (head_dim / KV_K8V5_GROUP_SIZE) * KV_K8V5_VALUE_GROUP_BYTES,
            Self::K8V5 => head_dim + (head_dim / KV_K8V5_GROUP_SIZE) * 2,
            Self::Kv4 => {
                (head_dim / 2) + (head_dim / KV_KV4_GROUP_SIZE) + KV_KV4_SUPER_SCALE_HEADER_BYTES
            }
        };
        if self.is_quantized() {
            Some(align_up_4(raw_bytes))
        } else {
            Some(raw_bytes)
        }
    }

    /// Total K+V payload bytes per token across all full-attention layers and KV heads.
    #[must_use]
    pub const fn kv_bytes_per_token(
        self,
        full_attention_layer_count: usize,
        kv_head_count: usize,
        head_dim: usize,
        native_scalar_bytes: usize,
    ) -> Option<u64> {
        let Some(key_bytes) = self.packed_key_bytes_per_head(head_dim, native_scalar_bytes) else {
            return None;
        };
        let Some(value_bytes) = self.packed_value_bytes_per_head(head_dim, native_scalar_bytes)
        else {
            return None;
        };
        let per_head = (key_bytes as u64).saturating_add(value_bytes as u64);
        Some(
            per_head
                .saturating_mul(kv_head_count as u64)
                .saturating_mul(full_attention_layer_count as u64),
        )
    }
}

impl AstroDecoderStateCacheKvMode {
    /// Stable config label written to `config.json` and logs.
    #[must_use]
    pub const fn config_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Unquantized => "unquantized",
            Self::Int8 => "int8",
            Self::K8V5 => "k8v5",
            Self::Kv4 => "kv4",
        }
    }

    /// Parses a config label into an [`AstroDecoderStateCacheKvMode`].
    #[must_use]
    pub fn from_config_name(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Self::Auto),
            "unquantized" => Some(Self::Unquantized),
            "int8" => Some(Self::Int8),
            "k8v5" => Some(Self::K8V5),
            "kv4" => Some(Self::Kv4),
            _ => None,
        }
    }
}

/// Inputs to [`select_astro_decoder_state_cache_kv_format`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvFormatPolicyInputs {
    /// Requested policy mode from explicit model/global configuration.
    pub configured_mode: AstroDecoderStateCacheKvMode,
    /// Number of full-attention layers whose KV slabs live in `astro_decoder_state_cache`.
    pub full_attention_layer_count: usize,
    /// Number of KV heads per full-attention layer.
    pub kv_head_count: usize,
    /// Per-head dimension (`128`, `256`, etc.).
    pub head_dim: usize,
    /// Native uncompressed scalar width in bytes (`2` for BF16/FP16, `4` for FP32).
    pub native_scalar_bytes: usize,
    /// Context-length horizon being planned for (capped at
    /// [`AUTO_DEFAULT_WORKING_CONTEXT_TOKENS`] during model startup).
    pub target_context_tokens: u64,
    /// Memory headroom remaining under the MLX active memory ceiling after
    /// core model weights (`active_memory_limit_bytes - core_weight_bytes`).
    pub available_headroom_bytes: u64,
    /// Total streamable expert weight payload across all sparse layers (`0`
    /// only when all weights are already counted inside `core_weight_bytes`,
    /// such as dense models).
    pub streamable_weight_bytes: u64,
}

/// Reason why [`select_astro_decoder_state_cache_kv_format`] picked a format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvFormatSelectionReason {
    ExplicitConfiguration,
    UnsupportedHeadDimensionFallback,
    AutoAmpleHeadroom,
    AutoContextPressureInt8,
    AutoHighContextPressureK8V5,
}

/// Result of [`select_astro_decoder_state_cache_kv_format`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvFormatPolicyDecision {
    pub format: AstroDecoderStateCacheKvFormat,
    pub reason: KvFormatSelectionReason,
    pub bytes_per_token: u64,
    pub projected_target_context_bytes: u64,
}

/// Minimum context length where `Auto` considers quantized KV compression so
/// short-context sessions keep zero-overhead native 16-bit slabs.
pub const AUTO_QUANTIZED_KV_MINIMUM_CONTEXT_TOKENS: u64 = 16_384;
/// Default working-context horizon used by `Auto` startup KV-format selection
/// when evaluating memory pressure at model load. Using a model's raw
/// architectural RoPE ceiling (`262,144`–`1,048,576`) would force quantized KV
/// unconditionally at startup even on machines with ample headroom for normal
/// serving, incurring quantization overhead on short/medium prompts.
pub const AUTO_DEFAULT_WORKING_CONTEXT_TOKENS: u64 = 16_384;
const _: () =
    assert!(AUTO_DEFAULT_WORKING_CONTEXT_TOKENS >= AUTO_QUANTIZED_KV_MINIMUM_CONTEXT_TOKENS);
/// Share of available headroom (`25%`) that native 16-bit KV may occupy before
/// `Auto` steps down to `INT8` to protect `astro_expert_cache`,
/// `mlx_working_buffers`, and `mlx_buffer_cache`.
const AUTO_UNQUANTIZED_HEADROOM_NUMERATOR: u64 = 1;
const AUTO_UNQUANTIZED_HEADROOM_DENOMINATOR: u64 = 4;
/// Share of available headroom (`35%`) that `INT8` KV may occupy before `Auto`
/// steps down to near-lossless Walsh-Hadamard `K8V5`.
const AUTO_INT8_HEADROOM_NUMERATOR: u64 = 7;
const AUTO_INT8_HEADROOM_DENOMINATOR: u64 = 20;

/// Selects the active [`AstroDecoderStateCacheKvFormat`] from explicit
/// configuration and memory-ledger headroom.
///
/// Under [`AstroDecoderStateCacheKvMode::Auto`], short contexts and ample-headroom
/// machines stay in 16-bit `Unquantized`; long contexts under tight memory
/// ceilings step down to `Int8` and then `K8V5`. `Kv4` is strictly opt-in.
#[must_use]
pub fn select_astro_decoder_state_cache_kv_format(
    inputs: KvFormatPolicyInputs,
) -> KvFormatPolicyDecision {
    match inputs.configured_mode {
        AstroDecoderStateCacheKvMode::Unquantized => build_decision(
            inputs,
            AstroDecoderStateCacheKvFormat::Unquantized,
            KvFormatSelectionReason::ExplicitConfiguration,
        ),
        AstroDecoderStateCacheKvMode::Int8 => {
            explicit_or_fallback(inputs, AstroDecoderStateCacheKvFormat::Int8)
        }
        AstroDecoderStateCacheKvMode::K8V5 => {
            explicit_or_fallback(inputs, AstroDecoderStateCacheKvFormat::K8V5)
        }
        AstroDecoderStateCacheKvMode::Kv4 => {
            explicit_or_fallback(inputs, AstroDecoderStateCacheKvFormat::Kv4)
        }
        AstroDecoderStateCacheKvMode::Auto => select_auto_kv_format(inputs),
    }
}

fn explicit_or_fallback(
    inputs: KvFormatPolicyInputs,
    requested: AstroDecoderStateCacheKvFormat,
) -> KvFormatPolicyDecision {
    if requested.supports_head_dimension(inputs.head_dim) {
        build_decision(
            inputs,
            requested,
            KvFormatSelectionReason::ExplicitConfiguration,
        )
    } else {
        build_decision(
            inputs,
            AstroDecoderStateCacheKvFormat::Unquantized,
            KvFormatSelectionReason::UnsupportedHeadDimensionFallback,
        )
    }
}

fn select_auto_kv_format(inputs: KvFormatPolicyInputs) -> KvFormatPolicyDecision {
    let unquantized_decision = build_decision(
        inputs,
        AstroDecoderStateCacheKvFormat::Unquantized,
        KvFormatSelectionReason::AutoAmpleHeadroom,
    );
    if inputs.target_context_tokens < AUTO_QUANTIZED_KV_MINIMUM_CONTEXT_TOKENS
        || inputs.full_attention_layer_count == 0
        || !AstroDecoderStateCacheKvFormat::Int8.supports_head_dimension(inputs.head_dim)
    {
        return unquantized_decision;
    }
    // Subtract the full streamable expert payload so fully resident models
    // judge KV against true post-weight headroom while SSD-streaming MoE models
    // (where streamable weights exceed headroom) treat KV bytes as directly
    // displacing hot `astro_expert_cache` slots.
    let effective_headroom_bytes = inputs
        .available_headroom_bytes
        .saturating_sub(inputs.streamable_weight_bytes);
    let unquantized_budget_bytes = effective_headroom_bytes
        .saturating_mul(AUTO_UNQUANTIZED_HEADROOM_NUMERATOR)
        / AUTO_UNQUANTIZED_HEADROOM_DENOMINATOR;
    if unquantized_decision.projected_target_context_bytes <= unquantized_budget_bytes {
        return unquantized_decision;
    }

    let int8_decision = build_decision(
        inputs,
        AstroDecoderStateCacheKvFormat::Int8,
        KvFormatSelectionReason::AutoContextPressureInt8,
    );
    let int8_budget_bytes = effective_headroom_bytes.saturating_mul(AUTO_INT8_HEADROOM_NUMERATOR)
        / AUTO_INT8_HEADROOM_DENOMINATOR;
    if int8_decision.projected_target_context_bytes <= int8_budget_bytes
        || !AstroDecoderStateCacheKvFormat::K8V5.supports_head_dimension(inputs.head_dim)
    {
        return int8_decision;
    }
    build_decision(
        inputs,
        AstroDecoderStateCacheKvFormat::K8V5,
        KvFormatSelectionReason::AutoHighContextPressureK8V5,
    )
}

fn build_decision(
    inputs: KvFormatPolicyInputs,
    format: AstroDecoderStateCacheKvFormat,
    reason: KvFormatSelectionReason,
) -> KvFormatPolicyDecision {
    let bytes_per_token = format
        .kv_bytes_per_token(
            inputs.full_attention_layer_count,
            inputs.kv_head_count,
            inputs.head_dim,
            inputs.native_scalar_bytes,
        )
        .unwrap_or(0);
    let projected_target_context_bytes =
        bytes_per_token.saturating_mul(inputs.target_context_tokens);
    KvFormatPolicyDecision {
        format,
        reason,
        bytes_per_token,
        projected_target_context_bytes,
    }
}

const fn align_up_4(byte_count: usize) -> usize {
    (byte_count + 3) & !3
}

#[cfg(test)]
#[path = "kv_cache_format_tests.rs"]
mod kv_cache_format_tests;
