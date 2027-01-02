//! What one pack is: its layers, its loop and its numbers.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

use serde_json::{Value, json};

use super::config_reader::ConfigReader;
use super::refusal::{PackRefusal, UnservablePack};
use super::vision_description::{VisionDescription, vision_description};

/// How far back a layer's attention reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionSpan {
    /// Every earlier token.
    WholeContext,
    /// The most recent tokens only.
    SlidingWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerDescription {
    pub attention_span: AttentionSpan,
    /// Whether the layer files the block being summed as complete and
    /// starts a new one.
    pub opens_residual_block: bool,
}

/// A stretch of layers that runs more than once per token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopedCore {
    pub layers: Range<usize>,
    pub pass_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionShape {
    pub query_head_count: i32,
    pub key_value_head_count: i32,
    pub head_dimension: i32,
    pub sliding_window_tokens: i32,
    pub query_key_clip_threshold: f32,
    pub relative_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_floor_tokens: f32,
}

impl AttentionShape {
    /// The width of one token's keys, and of its values.
    #[must_use]
    pub fn key_value_width(&self) -> i32 {
        self.key_value_head_count * self.head_dimension
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertRouting {
    pub experts_per_token: i32,
    pub route_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
}

/// How the pack's affine projections are packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffinePacking {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackDescription {
    pub layers: Vec<LayerDescription>,
    /// `None` when every layer runs once.
    pub core: Option<LoopedCore>,
    pub hidden_size: i32,
    pub attention: AttentionShape,
    pub convolution_kernel_tokens: i32,
    pub experts: ExpertRouting,
    /// The vocabulary the model was trained to emit. The embedding table may
    /// be padded past it.
    pub scored_vocabulary_size: i32,
    /// The padded embedding / output-head vocabulary width (`vocab_size`),
    /// falling back to `scored_vocabulary_size` when omitted. Paired DFlash2
    /// drafters declare this padded width in their `config.json`.
    pub padded_vocabulary_size: i32,
    pub final_logit_softcap: f32,
    pub rms_norm_epsilon: f32,
    pub affine_packing: AffinePacking,
    /// Per-projection affine overrides (for example OptiQ mixed 4-bit/8-bit
    /// attention and embedding overrides in a pack whose default mode is
    /// `nvfp4` for routed experts).
    pub affine_packing_overrides: BTreeMap<String, AffinePacking>,
    /// The pack's own position range.
    pub maximum_position_count: u32,
    /// Bytes of one element of the compact type activations, keys and
    /// values are kept in.
    pub activation_element_bytes: u64,
    /// The vision tower, when the pack carries one.
    pub vision: Option<VisionDescription>,
}

impl PackDescription {
    /// Reads `config.json` from a pack's folder.
    pub fn read(model_directory: &Path) -> Result<Self, UnservablePack> {
        let unreadable = UnservablePack {
            refusals: vec![PackRefusal::Missing {
                field: "a readable config.json",
            }],
        };
        let Ok(config_text) = std::fs::read_to_string(model_directory.join("config.json")) else {
            return Err(unreadable);
        };
        match serde_json::from_str::<Value>(&config_text) {
            Ok(config) => Self::from_config(&config),
            Err(_) => Err(unreadable),
        }
    }

    /// Describes the pack, or lists every reason it cannot be served.
    pub fn from_config(config: &Value) -> Result<Self, UnservablePack> {
        let mut text = ConfigReader::over(config.get("text_config"));
        let mut quantization = ConfigReader::over(config.get("quantization"));
        refuse_unserved_variants(&mut text, &mut quantization);
        let layer_count = text.count("num_hidden_layers");
        let hidden_size = text.width("hidden_size");
        let mut vision_refusals = Vec::new();
        let vision = vision_description(config, hidden_size, &mut vision_refusals);
        let scored_vocabulary_size = text.width("unpadded_vocab_size");
        let padded_vocabulary_size = config
            .get("text_config")
            .and_then(|text_config| text_config.get("vocab_size"))
            .and_then(Value::as_i64)
            .and_then(|value| i32::try_from(value).ok())
            .filter(|&value| value >= scored_vocabulary_size)
            .unwrap_or(scored_vocabulary_size);
        let description = Self {
            layers: layers(&mut text, layer_count),
            core: looped_core(&mut text, layer_count),
            hidden_size,
            attention: attention_shape(&mut text),
            convolution_kernel_tokens: text.width("sconv_kernel_size"),
            experts: ExpertRouting {
                experts_per_token: text.width("num_experts_per_tok"),
                route_scale: text.real("route_scale"),
                gate_softcap: text.real("mlp_gate_softcap"),
                up_softcap: text.real("mlp_up_softcap"),
            },
            scored_vocabulary_size,
            padded_vocabulary_size,
            final_logit_softcap: text.real("final_logit_softcapping"),
            rms_norm_epsilon: text.real("rms_norm_eps"),
            affine_packing: AffinePacking {
                group_size: quantization.width("group_size"),
                bits: quantization.width("bits"),
            },
            affine_packing_overrides: read_affine_packing_overrides(
                config.get("quantization"),
                &mut quantization,
            ),
            maximum_position_count: maximum_position_count(&mut text),
            activation_element_bytes: activation_element_bytes(&mut text),
            vision,
        };
        let mut refusals = text.into_refusals();
        refusals.extend(quantization.into_refusals());
        refusals.extend(vision_refusals);
        if refusals.is_empty() {
            Ok(description)
        } else {
            Err(UnservablePack { refusals })
        }
    }

    /// The affine packing for the projection at `tensor_prefix`, honoring
    /// per-tensor overrides when present and falling back to the pack default.
    #[must_use]
    pub fn affine_packing_for(&self, tensor_prefix: &str) -> AffinePacking {
        self.affine_packing_overrides
            .get(tensor_prefix)
            .copied()
            .unwrap_or(self.affine_packing)
    }
}

/// The switches of the architecture this engine has one side of.
fn refuse_unserved_variants(text: &mut ConfigReader<'_>, quantization: &mut ConfigReader<'_>) {
    text.only_serves("q_bias", &json!(false), "the query projection has a bias");
    text.only_serves("o_bias", &json!(false), "the output projection has a bias");
    text.only_serves(
        "use_value_norm_no_gamma",
        &json!(true),
        "values are normed with a learned weight",
    );
    text.only_serves(
        "attn_res_normalize_values",
        &json!(true),
        "residual blocks are mixed without normalizing them",
    );
    text.only_serves("n_shared_experts", &json!(0), "the pack has shared experts");
    match quantization.stated("mode").and_then(Value::as_str) {
        Some("affine" | "nvfp4") => {}
        Some(_) => quantization.refuse(PackRefusal::Unsupported {
            what: "the projections are not packed as affine codes",
        }),
        None => quantization.refuse(PackRefusal::Missing { field: "mode" }),
    }
    // The engine keeps one head shape for both attention spans. The pack
    // states them separately, so a pack where they differ is refused.
    let head_shape_fields = [
        ("num_attention_heads", "swa_num_attention_heads"),
        ("num_key_value_heads", "swa_num_key_value_heads"),
        ("head_dim", "swa_head_dim"),
    ];
    for (whole_context_field, sliding_field) in head_shape_fields {
        if let (Some(whole_context), Some(sliding)) =
            (text.stated(whole_context_field), text.stated(sliding_field))
            && whole_context != sliding
        {
            text.refuse(PackRefusal::Unsupported {
                what: "sliding and whole-context attention use different head shapes",
            });
            return;
        }
    }
}

fn layers(text: &mut ConfigReader<'_>, layer_count: usize) -> Vec<LayerDescription> {
    let sliding_layers = text.counts("local_layer_ids");
    let layers_per_residual_block = text.count("n_layers_per_attn_res_block");
    refuse_a_core_inside_a_block(text, layers_per_residual_block);
    if layers_per_residual_block == 0 {
        text.refuse(PackRefusal::Unusable {
            field: "n_layers_per_attn_res_block",
        });
        return Vec::new();
    }
    for sliding_layer in &sliding_layers {
        if *sliding_layer >= layer_count {
            text.refuse(PackRefusal::Unusable {
                field: "local_layer_ids",
            });
            break;
        }
    }
    let mut layers = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let attention_span = if sliding_layers.contains(&layer_index) {
            AttentionSpan::SlidingWindow
        } else {
            AttentionSpan::WholeContext
        };
        layers.push(LayerDescription {
            attention_span,
            opens_residual_block: layer_index.is_multiple_of(layers_per_residual_block),
        });
    }
    layers
}

/// A later core pass hears the blocks the pass before it filed after the one
/// its first layer filed. That reading is only defined, and only checked
/// against the published pack, when the core's first layer opens a block,
/// so a core that starts inside a block is refused rather than guessed at.
fn refuse_a_core_inside_a_block(text: &mut ConfigReader<'_>, layers_per_residual_block: usize) {
    let core_start = text
        .stated("loop_config")
        .and_then(|loop_config| loop_config.get("core_start"))
        .and_then(Value::as_u64);
    if let Some(core_start) = core_start
        && layers_per_residual_block > 0
        && !(core_start as usize).is_multiple_of(layers_per_residual_block)
    {
        text.refuse(PackRefusal::Unsupported {
            what: "the repeated core starts inside a residual block",
        });
    }
}

/// The repeated core. A pack with no `loop_config`, an empty core or one
/// pass has no loop.
fn looped_core(text: &mut ConfigReader<'_>, layer_count: usize) -> Option<LoopedCore> {
    let stated_loop = text.stated("loop_config")?;
    let mut loop_reader = ConfigReader::over(Some(stated_loop));
    loop_reader.only_serves(
        "is_varloop",
        &json!(false),
        "the core runs a variable number of times",
    );
    let core_start = loop_reader.count("core_start");
    let core_end = loop_reader.count("core_end");
    let pass_count = loop_reader.count("num_passes");
    if core_start > core_end || core_end > layer_count {
        loop_reader.refuse(PackRefusal::Unusable {
            field: "loop_config core range",
        });
    }
    if pass_count == 0 {
        loop_reader.refuse(PackRefusal::Unusable {
            field: "num_passes",
        });
    }
    let loop_refusals = loop_reader.into_refusals();
    let has_refusals = !loop_refusals.is_empty();
    for loop_refusal in loop_refusals {
        text.refuse(loop_refusal);
    }
    if has_refusals || core_start == core_end || pass_count == 1 {
        return None;
    }
    Some(LoopedCore {
        layers: core_start..core_end,
        pass_count,
    })
}

fn attention_shape(text: &mut ConfigReader<'_>) -> AttentionShape {
    AttentionShape {
        query_head_count: text.width("num_attention_heads"),
        key_value_head_count: text.width("num_key_value_heads"),
        head_dimension: text.width("head_dim"),
        sliding_window_tokens: text.width("sliding_window_size"),
        query_key_clip_threshold: text.real("qk_l2_clip_threshold"),
        relative_clip_threshold: text.real("rel_l2_clip_threshold"),
        log_scaling_alpha: text.real("log_scaling_alpha"),
        log_scaling_floor_tokens: text.real("log_scaling_n_floor"),
    }
}

fn maximum_position_count(text: &mut ConfigReader<'_>) -> u32 {
    u32::try_from(text.width("model_max_length")).unwrap_or(0)
}

/// The size of the type the pack's weights, and so its activations, are
/// stored in.
fn activation_element_bytes(text: &mut ConfigReader<'_>) -> u64 {
    let Some(stated) = text.stated("torch_dtype") else {
        text.refuse(PackRefusal::Missing {
            field: "torch_dtype",
        });
        return 0;
    };
    match stated.as_str() {
        Some("bfloat16" | "float16") => 2,
        Some("float32") => 4,
        _ => {
            text.refuse(PackRefusal::Unusable {
                field: "torch_dtype",
            });
            0
        }
    }
}

fn read_affine_packing_overrides(
    quantization_section: Option<&Value>,
    quantization: &mut ConfigReader<'_>,
) -> BTreeMap<String, AffinePacking> {
    let mut overrides = BTreeMap::new();
    let Some(quantization_object) = quantization_section.and_then(Value::as_object) else {
        return overrides;
    };
    let top_mode_is_nvfp4 =
        quantization_object.get("mode").and_then(Value::as_str) == Some("nvfp4");
    for (tensor_prefix, entry_value) in quantization_object {
        let Some(entry_object) = entry_value.as_object() else {
            continue;
        };
        let entry_mode = entry_object.get("mode").and_then(Value::as_str);
        if entry_mode != Some("affine") {
            quantization.refuse(PackRefusal::Unsupported {
                what: "a per-tensor quantization override is not affine",
            });
            return overrides;
        }
        let bits = positive_i32(entry_object.get("bits"));
        let group_size = positive_i32(entry_object.get("group_size"));
        match (bits, group_size) {
            (Some(bits), Some(group_size)) => {
                overrides.insert(tensor_prefix.clone(), AffinePacking { group_size, bits });
            }
            _ => {
                quantization.refuse(PackRefusal::Unusable {
                    field: "quantization override",
                });
                return overrides;
            }
        }
    }
    if top_mode_is_nvfp4 && overrides.is_empty() {
        quantization.refuse(PackRefusal::Unsupported {
            what: "the projections are not packed as affine codes",
        });
    }
    overrides
}

fn positive_i32(value: Option<&Value>) -> Option<i32> {
    value
        .and_then(Value::as_i64)
        .and_then(|number| i32::try_from(number).ok())
        .filter(|number| *number > 0)
}

#[cfg(test)]
#[path = "description_tests.rs"]
mod description_tests;
