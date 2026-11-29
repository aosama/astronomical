//! The loaded weights of the language model, shaped the way the forward
//! reads them.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, PackedExpertFormat, PackedExpertStack};

/// A projection stored as affine 4-bit codes.
pub struct AffineProjection {
    pub(crate) quantized_weights: MlxArray,
    pub(crate) scales: MlxArray,
    pub(crate) biases: MlxArray,
    pub(crate) group_size: i32,
    pub(crate) bits: i32,
}

impl AffineProjection {
    /// Projects rows without unpacking the weights. The product takes the
    /// rows' type, which is what keeps activations in bfloat16.
    pub(crate) fn project(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.quantized_matmul_affine(
            rows,
            &self.quantized_weights,
            &self.scales,
            &self.biases,
            true,
            self.group_size,
            self.bits,
        )?)
    }
}

/// One expert projection of a layer: all experts in one packed tensor.
pub struct PackedExperts {
    pub(crate) quantized_weights: MlxArray,
    pub(crate) scales: MlxArray,
    pub(crate) per_expert_scale: Option<MlxArray>,
    pub(crate) format: PackedExpertFormat,
}

impl PackedExperts {
    pub(crate) fn stack(&self) -> PackedExpertStack<'_> {
        PackedExpertStack {
            quantized_weights: &self.quantized_weights,
            scales: &self.scales,
            per_expert_scale: self.per_expert_scale.as_ref(),
            format: self.format,
        }
    }
}

/// The short causal convolution over keys or values.
pub enum KeyValueConvolution {
    /// A sliding layer: one fixed kernel per channel.
    Static { kernel: MlxArray },
    /// A full-attention layer: a fixed kernel plus taps each token chooses
    /// for each key-value head.
    Dynamic {
        static_kernel: MlxArray,
        tap_projection: AffineProjection,
    },
}

/// The learned norms on the attention inputs.
pub enum AttentionInputNorms {
    /// A sliding layer norms its one input stream.
    Shared { norm: MlxArray },
    /// A full-attention layer norms query, key and value streams apart.
    PerStream {
        query: MlxArray,
        key: MlxArray,
        value: MlxArray,
    },
}

pub struct AttentionWeights {
    pub(crate) query_projection: AffineProjection,
    pub(crate) key_projection: AffineProjection,
    pub(crate) value_projection: AffineProjection,
    pub(crate) relative_projection: AffineProjection,
    pub(crate) output_projection: AffineProjection,
    pub(crate) gate_projection: AffineProjection,
    pub(crate) sink_projection: AffineProjection,
    /// `[relative_dimension, relative_extent]`.
    pub(crate) relative_logits: MlxArray,
    pub(crate) query_clip_scale: MlxArray,
    pub(crate) relative_clip_scale: MlxArray,
    pub(crate) input_norms: AttentionInputNorms,
    pub(crate) key_convolution: KeyValueConvolution,
    pub(crate) value_convolution: KeyValueConvolution,
    /// Zero for a full-attention layer.
    pub(crate) sliding_window_tokens: i32,
}

/// One gate that mixes a loop message into a stream. Each matrix is stored
/// transposed, ready to multiply rows from the left.
pub struct MessageGate {
    pub(crate) reduce: MlxArray,
    pub(crate) forget: MlxArray,
    pub(crate) gain: MlxArray,
}

/// The four gates of a core layer, used on core passes after the first.
pub struct LoopMessageGates {
    pub(crate) query: MessageGate,
    pub(crate) key: MessageGate,
    pub(crate) value: MessageGate,
    pub(crate) expert_input: MessageGate,
}

pub struct LayerWeights {
    pub(crate) attention: AttentionWeights,
    /// `[stream_count, hidden]`. The first physical layer has none: it
    /// attends to its input directly.
    pub(crate) attention_input_queries: Option<MlxArray>,
    /// `[1, hidden]`.
    pub(crate) expert_input_query: MlxArray,
    pub(crate) expert_input_norm: MlxArray,
    /// `[hidden, expert_count]`, float32.
    pub(crate) router_transposed: MlxArray,
    pub(crate) router_score_bias: MlxArray,
    pub(crate) gate_up_experts: PackedExperts,
    pub(crate) down_experts: PackedExperts,
    pub(crate) post_attention_kernel: MlxArray,
    pub(crate) post_expert_kernel: MlxArray,
    pub(crate) loop_message_gates: Option<LoopMessageGates>,
    pub(crate) opens_residual_block: bool,
}

pub struct LanguageModelWeights {
    pub(crate) token_embedding: AffineProjection,
    pub(crate) embedding_norm: MlxArray,
    pub(crate) layers: Vec<LayerWeights>,
    /// `[core_layer_count, 4, hidden]`: query, key, value and expert-input
    /// message queries of each core layer.
    pub(crate) loop_message_queries: Option<MlxArray>,
    /// `[1, hidden]`.
    pub(crate) final_input_query: MlxArray,
    pub(crate) final_norm: MlxArray,
    pub(crate) output_head: AffineProjection,
}

impl AffineProjection {
    fn arrays(&self) -> [&MlxArray; 3] {
        [&self.quantized_weights, &self.scales, &self.biases]
    }
}

impl PackedExperts {
    fn arrays(&self) -> Vec<&MlxArray> {
        let mut arrays = vec![&self.quantized_weights, &self.scales];
        arrays.extend(self.per_expert_scale.as_ref());
        arrays
    }
}

impl MessageGate {
    fn arrays(&self) -> [&MlxArray; 3] {
        [&self.reduce, &self.forget, &self.gain]
    }
}

impl KeyValueConvolution {
    fn append_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Static { kernel } => arrays.push(kernel),
            Self::Dynamic {
                static_kernel,
                tap_projection,
            } => {
                arrays.push(static_kernel);
                arrays.extend(tap_projection.arrays());
            }
        }
    }
}

impl AttentionWeights {
    fn append_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        let projections = [
            &self.query_projection,
            &self.key_projection,
            &self.value_projection,
            &self.relative_projection,
            &self.output_projection,
            &self.gate_projection,
            &self.sink_projection,
        ];
        for projection in projections {
            arrays.extend(projection.arrays());
        }
        arrays.extend([
            &self.relative_logits,
            &self.query_clip_scale,
            &self.relative_clip_scale,
        ]);
        match &self.input_norms {
            AttentionInputNorms::Shared { norm } => arrays.push(norm),
            AttentionInputNorms::PerStream { query, key, value } => {
                arrays.extend([query, key, value]);
            }
        }
        self.key_convolution.append_arrays(arrays);
        self.value_convolution.append_arrays(arrays);
    }
}

impl LayerWeights {
    /// Every array of the layer except its experts.
    fn core_arrays(&self) -> Vec<&MlxArray> {
        let mut arrays = Vec::new();
        self.attention.append_arrays(&mut arrays);
        arrays.extend(self.attention_input_queries.as_ref());
        arrays.extend([
            &self.expert_input_query,
            &self.expert_input_norm,
            &self.router_transposed,
            &self.router_score_bias,
            &self.post_attention_kernel,
            &self.post_expert_kernel,
        ]);
        if let Some(gates) = &self.loop_message_gates {
            for gate in [&gates.query, &gates.key, &gates.value, &gates.expert_input] {
                arrays.extend(gate.arrays());
            }
        }
        arrays
    }

    fn expert_arrays(&self) -> Vec<&MlxArray> {
        let mut arrays = self.gate_up_experts.arrays();
        arrays.extend(self.down_experts.arrays());
        arrays
    }
}

impl LanguageModelWeights {
    /// The weights in groups small enough to read into memory one at a
    /// time: each layer's core, each layer's experts, then the rest.
    pub(crate) fn array_groups(&self) -> Vec<Vec<&MlxArray>> {
        let mut array_groups = Vec::with_capacity(2 * self.layers.len() + 1);
        for layer in &self.layers {
            array_groups.push(layer.core_arrays());
            array_groups.push(layer.expert_arrays());
        }
        let mut shared_arrays = vec![
            &self.embedding_norm,
            &self.final_input_query,
            &self.final_norm,
        ];
        shared_arrays.extend(self.token_embedding.arrays());
        shared_arrays.extend(self.output_head.arrays());
        shared_arrays.extend(self.loop_message_queries.as_ref());
        array_groups.push(shared_arrays);
        array_groups
    }

    pub(crate) fn payload_bytes(&self) -> u64 {
        let mut payload_bytes = 0_u64;
        for array_group in self.array_groups() {
            payload_bytes = payload_bytes.saturating_add(byte_count_of(&array_group));
        }
        payload_bytes
    }

    pub(crate) fn expert_payload_bytes(&self) -> u64 {
        let mut expert_payload_bytes = 0_u64;
        for layer in &self.layers {
            expert_payload_bytes =
                expert_payload_bytes.saturating_add(byte_count_of(&layer.expert_arrays()));
        }
        expert_payload_bytes
    }

    /// Every layer routes among the same number of experts.
    pub(crate) fn experts_per_layer(&self) -> u32 {
        match self.layers.first() {
            Some(layer) => {
                u32::try_from(layer.gate_up_experts.quantized_weights.shape()[0]).unwrap_or(0)
            }
            None => 0,
        }
    }
}

fn byte_count_of(arrays: &[&MlxArray]) -> u64 {
    let mut byte_count = 0_u64;
    for array in arrays {
        byte_count = byte_count.saturating_add(array.byte_count() as u64);
    }
    byte_count
}
