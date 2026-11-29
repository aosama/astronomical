//! The numbers of the pack's `text_config` the forward needs, read once.
//!
//! Every width, threshold and layer index comes from the pack, so a pack of
//! another size is either served correctly or refused here by name, never
//! computed with this pack's constants.

use serde_json::Value;

/// Why a pack's `config.json` cannot be served.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InklingConfigurationError {
    #[error("the pack's config has no {0}")]
    Missing(&'static str),
    #[error("the pack's {0} is outside the range this engine can address")]
    OutOfRange(&'static str),
    #[error(
        "sliding and full attention use different head shapes, which this engine does not serve"
    )]
    UnequalHeadShapes,
}

/// What the language model's forward reads from `text_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingTextConfiguration {
    pub physical_layer_count: usize,
    pub hidden_size: i32,
    pub scored_vocabulary_size: i32,
    pub query_head_count: i32,
    pub key_value_head_count: i32,
    pub head_dimension: i32,
    pub sliding_window_tokens: i32,
    pub convolution_kernel_tokens: i32,
    pub layers_per_residual_block: usize,
    pub experts_per_token: i32,
    pub route_scale: f32,
    pub expert_gate_softcap: f32,
    pub expert_up_softcap: f32,
    pub final_logit_softcap: f32,
    pub query_key_clip_threshold: f32,
    pub relative_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_floor_tokens: f32,
    pub rms_norm_epsilon: f32,
    /// Physical layers whose attention slides. Every other layer attends to
    /// the whole context.
    pub sliding_physical_layers: Vec<usize>,
    pub affine_group_size: i32,
    pub affine_bits: i32,
}

impl InklingTextConfiguration {
    /// Reads the pack's `config.json`.
    pub fn from_config(config: &Value) -> Result<Self, InklingConfigurationError> {
        let text = config
            .get("text_config")
            .ok_or(InklingConfigurationError::Missing("text_config"))?;
        let quantization = config
            .get("quantization")
            .ok_or(InklingConfigurationError::Missing("quantization"))?;
        confirm_equal_head_shapes(text)?;
        Ok(Self {
            physical_layer_count: index_field(text, "num_hidden_layers")?,
            hidden_size: width_field(text, "hidden_size")?,
            scored_vocabulary_size: width_field(text, "unpadded_vocab_size")?,
            query_head_count: width_field(text, "num_attention_heads")?,
            key_value_head_count: width_field(text, "num_key_value_heads")?,
            head_dimension: width_field(text, "head_dim")?,
            sliding_window_tokens: width_field(text, "sliding_window_size")?,
            convolution_kernel_tokens: width_field(text, "sconv_kernel_size")?,
            layers_per_residual_block: index_field(text, "n_layers_per_attn_res_block")?,
            experts_per_token: width_field(text, "num_experts_per_tok")?,
            route_scale: real_field(text, "route_scale")?,
            expert_gate_softcap: real_field(text, "mlp_gate_softcap")?,
            expert_up_softcap: real_field(text, "mlp_up_softcap")?,
            final_logit_softcap: real_field(text, "final_logit_softcapping")?,
            query_key_clip_threshold: real_field(text, "qk_l2_clip_threshold")?,
            relative_clip_threshold: real_field(text, "rel_l2_clip_threshold")?,
            log_scaling_alpha: real_field(text, "log_scaling_alpha")?,
            log_scaling_floor_tokens: real_field(text, "log_scaling_n_floor")?,
            rms_norm_epsilon: real_field(text, "rms_norm_eps")?,
            sliding_physical_layers: sliding_layers(text)?,
            affine_group_size: width_field(quantization, "group_size")?,
            affine_bits: width_field(quantization, "bits")?,
        })
    }

    /// True when the physical layer's attention sees only the sliding window.
    #[must_use]
    pub fn layer_slides(&self, physical_layer: usize) -> bool {
        self.sliding_physical_layers.contains(&physical_layer)
    }

    /// True when the physical layer starts a new attention-residual block.
    #[must_use]
    pub fn layer_opens_residual_block(&self, physical_layer: usize) -> bool {
        physical_layer.is_multiple_of(self.layers_per_residual_block)
    }
}

/// The forward keeps one head shape for both attention kinds. The pack
/// states them separately, so a pack where they differ is refused.
fn confirm_equal_head_shapes(text: &Value) -> Result<(), InklingConfigurationError> {
    let pairs = [
        ("num_attention_heads", "swa_num_attention_heads"),
        ("num_key_value_heads", "swa_num_key_value_heads"),
        ("head_dim", "swa_head_dim"),
    ];
    for (full_field, sliding_field) in pairs {
        if width_field(text, full_field)? != width_field(text, sliding_field)? {
            return Err(InklingConfigurationError::UnequalHeadShapes);
        }
    }
    Ok(())
}

fn sliding_layers(text: &Value) -> Result<Vec<usize>, InklingConfigurationError> {
    let listed_layers = text
        .get("local_layer_ids")
        .and_then(Value::as_array)
        .ok_or(InklingConfigurationError::Missing("local_layer_ids"))?;
    let mut sliding_physical_layers = Vec::with_capacity(listed_layers.len());
    for listed_layer in listed_layers {
        let Some(physical_layer) = listed_layer.as_u64() else {
            return Err(InklingConfigurationError::OutOfRange("local_layer_ids"));
        };
        let Ok(physical_layer) = usize::try_from(physical_layer) else {
            return Err(InklingConfigurationError::OutOfRange("local_layer_ids"));
        };
        sliding_physical_layers.push(physical_layer);
    }
    Ok(sliding_physical_layers)
}

fn index_field(document: &Value, field: &'static str) -> Result<usize, InklingConfigurationError> {
    let positive_width = width_field(document, field)?;
    usize::try_from(positive_width).map_err(|_| InklingConfigurationError::OutOfRange(field))
}

/// A count or width MLX takes as a positive `i32`.
fn width_field(document: &Value, field: &'static str) -> Result<i32, InklingConfigurationError> {
    let stated = document
        .get(field)
        .and_then(Value::as_u64)
        .ok_or(InklingConfigurationError::Missing(field))?;
    match i32::try_from(stated) {
        Ok(width) if width > 0 => Ok(width),
        _ => Err(InklingConfigurationError::OutOfRange(field)),
    }
}

fn real_field(document: &Value, field: &'static str) -> Result<f32, InklingConfigurationError> {
    let stated = document
        .get(field)
        .and_then(Value::as_f64)
        .ok_or(InklingConfigurationError::Missing(field))?;
    if stated.is_finite() {
        // The pack states these as doubles; the forward computes in float32.
        Ok(stated as f32)
    } else {
        Err(InklingConfigurationError::OutOfRange(field))
    }
}
