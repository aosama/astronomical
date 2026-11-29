//! Reads the pack's tensors into [`LanguageModelWeights`], once, by the
//! names the pack's weight index lists.

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::path::Path;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, MlxSafetensors, PackedExpertFormat};
use serde_json::Value;

use crate::layer_weights::{
    AffineProjection, AttentionInputNorms, AttentionWeights, KeyValueConvolution,
    LanguageModelWeights, LayerWeights, LoopMessageGates, MessageGate, PackedExperts,
};
use crate::text_configuration::InklingTextConfiguration;

const LANGUAGE_MODEL: &str = "model.language_model";

/// The pack's open weight files. Tensors stay lazy until a forward
/// evaluates them, so opening costs no weight memory.
pub(crate) struct PackTensors<'runtime> {
    runtime: &'runtime MlxRuntime,
    shards: Vec<MlxSafetensors>,
    /// Every tensor the pack's weight index lists. Whether a layer has an
    /// optional tensor is read from here, never from a failed lookup, so a
    /// read error cannot pass for an absent tensor.
    indexed_tensor_names: HashSet<String>,
    configuration: &'runtime InklingTextConfiguration,
}

impl<'runtime> PackTensors<'runtime> {
    pub(crate) fn open(
        runtime: &'runtime MlxRuntime,
        model_directory: &Path,
        configuration: &'runtime InklingTextConfiguration,
    ) -> Result<Self, MlxRuntimeError> {
        let weight_index = WeightIndex::read(model_directory)?;
        let mut shards = Vec::with_capacity(weight_index.shard_file_names.len());
        for shard_file_name in &weight_index.shard_file_names {
            let shard_file = File::open(model_directory.join(shard_file_name))
                .map_err(|_| loading_error(format!("cannot open weight file {shard_file_name}")))?;
            shards.push(runtime.load_safetensors(shard_file, None)?);
        }
        Ok(Self {
            runtime,
            shards,
            indexed_tensor_names: weight_index.tensor_names,
            configuration,
        })
    }

    fn is_indexed(&self, tensor_name: &str) -> bool {
        self.indexed_tensor_names.contains(tensor_name)
    }

    fn required(&self, tensor_name: &str) -> Result<MlxArray, MlxRuntimeError> {
        if !self.is_indexed(tensor_name) {
            return Err(loading_error(format!(
                "the pack has no tensor {tensor_name}"
            )));
        }
        for shard in &self.shards {
            if let Ok(tensor) = shard.tensor(tensor_name) {
                return Ok(tensor);
            }
        }
        Err(loading_error(format!(
            "the pack indexes tensor {tensor_name} but no weight file holds it"
        )))
    }

    fn optional(&self, tensor_name: &str) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if self.is_indexed(tensor_name) {
            self.required(tensor_name).map(Some)
        } else {
            Ok(None)
        }
    }

    fn affine(&self, tensor_prefix: &str) -> Result<AffineProjection, MlxRuntimeError> {
        Ok(AffineProjection {
            quantized_weights: self.required(&format!("{tensor_prefix}.weight"))?,
            scales: self.required(&format!("{tensor_prefix}.scales"))?,
            biases: self.required(&format!("{tensor_prefix}.biases"))?,
            group_size: self.configuration.affine_group_size,
            bits: self.configuration.affine_bits,
        })
    }

    /// A dense matrix stored `[outputs, inputs]`, transposed once here so
    /// every forward multiplies rows by it directly.
    fn transposed(&self, tensor_name: &str) -> Result<MlxArray, MlxRuntimeError> {
        Ok(self
            .runtime
            .transpose_axes(&self.required(tensor_name)?, &[1, 0])?)
    }

    /// Depth-attention queries, stored as one row or several, as
    /// `[query_count, hidden]`.
    fn queries(&self, tensor_name: &str) -> Result<MlxArray, MlxRuntimeError> {
        let stored_queries = self.required(tensor_name)?;
        Ok(self
            .runtime
            .reshape(&stored_queries, &[-1, self.configuration.hidden_size])?)
    }

    /// NVFP4 layers carry one scale per expert; MXFP8 layers carry none, and
    /// that difference is how the pack states the format.
    fn packed_experts(&self, tensor_prefix: &str) -> Result<PackedExperts, MlxRuntimeError> {
        let per_expert_scale = self.optional(&format!("{tensor_prefix}.global_scale"))?;
        let format = if per_expert_scale.is_some() {
            PackedExpertFormat::NVFP4
        } else {
            PackedExpertFormat::MXFP8
        };
        Ok(PackedExperts {
            quantized_weights: self.required(&format!("{tensor_prefix}.weight"))?,
            scales: self.required(&format!("{tensor_prefix}.scales"))?,
            per_expert_scale,
            format,
        })
    }

    fn message_gate(&self, tensor_prefix: &str) -> Result<MessageGate, MlxRuntimeError> {
        Ok(MessageGate {
            reduce: self.transposed(&format!("{tensor_prefix}.down_proj.weight"))?,
            forget: self.transposed(&format!("{tensor_prefix}.forget_gate_proj.weight"))?,
            gain: self.transposed(&format!("{tensor_prefix}.message_gate_proj.weight"))?,
        })
    }

    /// Only the layers of the repeated core store message gates.
    fn loop_message_gates(
        &self,
        layer_prefix: &str,
    ) -> Result<Option<LoopMessageGates>, MlxRuntimeError> {
        let first_gate_tensor = format!("{layer_prefix}.q_message_gate.down_proj.weight");
        if !self.is_indexed(&first_gate_tensor) {
            return Ok(None);
        }
        Ok(Some(LoopMessageGates {
            query: self.message_gate(&format!("{layer_prefix}.q_message_gate"))?,
            key: self.message_gate(&format!("{layer_prefix}.k_message_gate"))?,
            value: self.message_gate(&format!("{layer_prefix}.v_message_gate"))?,
            expert_input: self.message_gate(&format!("{layer_prefix}.mlp_message_gate"))?,
        }))
    }

    fn key_value_convolution(
        &self,
        convolution_prefix: &str,
        layer_slides: bool,
    ) -> Result<KeyValueConvolution, MlxRuntimeError> {
        if layer_slides {
            return Ok(KeyValueConvolution::Static {
                kernel: self.required(&format!("{convolution_prefix}.conv1d.weight"))?,
            });
        }
        Ok(KeyValueConvolution::Dynamic {
            static_kernel: self.required(&format!("{convolution_prefix}.static_weight"))?,
            tap_projection: self.affine(&format!("{convolution_prefix}.weight_proj"))?,
        })
    }

    fn attention_input_norms(
        &self,
        layer_prefix: &str,
        layer_slides: bool,
    ) -> Result<AttentionInputNorms, MlxRuntimeError> {
        if layer_slides {
            return Ok(AttentionInputNorms::Shared {
                norm: self.required(&format!("{layer_prefix}.input_layernorm.weight"))?,
            });
        }
        Ok(AttentionInputNorms::PerStream {
            query: self.required(&format!("{layer_prefix}.q_input_layernorm.weight"))?,
            key: self.required(&format!("{layer_prefix}.k_input_layernorm.weight"))?,
            value: self.required(&format!("{layer_prefix}.v_input_layernorm.weight"))?,
        })
    }

    fn attention(
        &self,
        layer_prefix: &str,
        layer_slides: bool,
    ) -> Result<AttentionWeights, MlxRuntimeError> {
        let attention_prefix = format!("{layer_prefix}.self_attn");
        Ok(AttentionWeights {
            query_projection: self.affine(&format!("{attention_prefix}.q_proj"))?,
            key_projection: self.affine(&format!("{attention_prefix}.k_proj"))?,
            value_projection: self.affine(&format!("{attention_prefix}.v_proj"))?,
            relative_projection: self.affine(&format!("{attention_prefix}.r_proj"))?,
            output_projection: self.affine(&format!("{attention_prefix}.o_proj"))?,
            gate_projection: self.affine(&format!("{attention_prefix}.gate_proj"))?,
            sink_projection: self.affine(&format!("{attention_prefix}.sink_proj"))?,
            relative_logits: self.required(&format!("{attention_prefix}.rel_logits_proj.proj"))?,
            query_clip_scale: self.required(&format!("{attention_prefix}.q_l2_clip.scale"))?,
            relative_clip_scale: self.required(&format!("{attention_prefix}.rel_l2_clip.scale"))?,
            input_norms: self.attention_input_norms(layer_prefix, layer_slides)?,
            key_convolution: self
                .key_value_convolution(&format!("{attention_prefix}.k_sconv"), layer_slides)?,
            value_convolution: self
                .key_value_convolution(&format!("{attention_prefix}.v_sconv"), layer_slides)?,
            sliding_window_tokens: if layer_slides {
                self.configuration.sliding_window_tokens
            } else {
                0
            },
        })
    }

    fn layer(&self, physical_layer: usize) -> Result<LayerWeights, MlxRuntimeError> {
        let layer_prefix = format!("{LANGUAGE_MODEL}.layers.{physical_layer}");
        let layer_slides = self.configuration.layer_slides(physical_layer);
        let attention_query_tensor = format!("{layer_prefix}.attention_input.query");
        let attention_input_queries = if self.is_indexed(&attention_query_tensor) {
            Some(self.queries(&attention_query_tensor)?)
        } else {
            None
        };
        Ok(LayerWeights {
            attention: self.attention(&layer_prefix, layer_slides)?,
            attention_input_queries,
            expert_input_query: self.queries(&format!("{layer_prefix}.mlp_input.query"))?,
            expert_input_norm: self
                .required(&format!("{layer_prefix}.post_attention_layernorm.weight"))?,
            router_transposed: self.transposed(&format!("{layer_prefix}.mlp.gate.weight"))?,
            router_score_bias: self
                .required(&format!("{layer_prefix}.mlp.gate.e_score_correction_bias"))?,
            gate_up_experts: self
                .packed_experts(&format!("{layer_prefix}.mlp.experts.gate_up_proj"))?,
            down_experts: self.packed_experts(&format!("{layer_prefix}.mlp.experts.down_proj"))?,
            post_attention_kernel: self.required(&format!(
                "{layer_prefix}.post_attention_convolution.conv1d.weight"
            ))?,
            post_expert_kernel: self.required(&format!(
                "{layer_prefix}.post_mlp_convolution.conv1d.weight"
            ))?,
            loop_message_gates: self.loop_message_gates(&layer_prefix)?,
            opens_residual_block: self
                .configuration
                .layer_opens_residual_block(physical_layer),
        })
    }

    pub(crate) fn language_model(&self) -> Result<LanguageModelWeights, MlxRuntimeError> {
        let mut layers = Vec::with_capacity(self.configuration.physical_layer_count);
        for physical_layer in 0..self.configuration.physical_layer_count {
            layers.push(self.layer(physical_layer)?);
        }
        Ok(LanguageModelWeights {
            token_embedding: self.affine(&format!("{LANGUAGE_MODEL}.embed_tokens"))?,
            embedding_norm: self.required(&format!("{LANGUAGE_MODEL}.embed_norm.weight"))?,
            layers,
            loop_message_queries: self
                .optional(&format!("{LANGUAGE_MODEL}.message_input.query"))?,
            final_input_query: self.queries(&format!("{LANGUAGE_MODEL}.final_input.query"))?,
            final_norm: self.required(&format!("{LANGUAGE_MODEL}.norm.weight"))?,
            output_head: self.affine("lm_head")?,
        })
    }
}

/// What the pack's `model.safetensors.index.json` lists.
struct WeightIndex {
    tensor_names: HashSet<String>,
    /// Each weight file once, in name order.
    shard_file_names: Vec<String>,
}

impl WeightIndex {
    fn read(model_directory: &Path) -> Result<Self, MlxRuntimeError> {
        let index_text =
            std::fs::read_to_string(model_directory.join("model.safetensors.index.json"))
                .map_err(|_| loading_error("the pack has no weight index".to_owned()))?;
        let index: Value = serde_json::from_str(&index_text)
            .map_err(|_| loading_error("the pack's weight index is not JSON".to_owned()))?;
        let tensor_to_shard = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| loading_error("the pack's weight index has no weight map".to_owned()))?;
        let mut tensor_names = HashSet::with_capacity(tensor_to_shard.len());
        let mut shard_file_names = BTreeSet::new();
        for (tensor_name, shard_file_name) in tensor_to_shard {
            tensor_names.insert(tensor_name.clone());
            if let Some(shard_file_name) = shard_file_name.as_str() {
                shard_file_names.insert(shard_file_name.to_owned());
            }
        }
        Ok(Self {
            tensor_names,
            shard_file_names: shard_file_names.into_iter().collect(),
        })
    }
}

fn loading_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "load the Inkling 2 weights",
        description,
    }
}
