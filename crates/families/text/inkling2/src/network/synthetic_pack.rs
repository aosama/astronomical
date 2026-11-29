//! A tiny Inkling 2 pack with random weights, written to real files.
//!
//! No published pack has an odd shape, so the tests make one: a few narrow
//! layers, a short window, a handful of experts, and whatever loop a test
//! asks for. It is loaded through the same code as a published pack.

use std::fs::File;
use std::path::{Path, PathBuf};

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serde_json::json;

pub(super) const HIDDEN_SIZE: i32 = 64;
pub(super) const VOCABULARY_SIZE: i32 = 96;
/// Shorter than the sequences the tests run, so the window rolls over.
pub(super) const SLIDING_WINDOW_TOKENS: i32 = 8;
const QUERY_HEADS: i32 = 4;
const KEY_VALUE_HEADS: i32 = 2;
const HEAD_DIMENSION: i32 = 16;
const RELATIVE_DIMENSION: i32 = 8;
const RELATIVE_EXTENT: i32 = 8;
const KERNEL_TOKENS: i32 = 4;
const EXPERT_COUNT: i32 = 4;
/// The width of one expert, and so the input width of its down projection.
/// No narrower than 64: MLX 0.32.5's sorted NVFP4 gather intermittently
/// writes non-finite rows when that input width is 32 (two NVFP4 groups) and
/// some experts receive no rows (issue #2778). Published packs are far wider
/// (1,152 in the first), where it was not seen in 900 checked gathers.
const EXPERT_WIDTH: i32 = 64;
const GATE_RANK: i32 = 16;
const AFFINE_GROUP_SIZE: i32 = 32;
const AFFINE_BITS: i32 = 4;
/// Small on purpose: with large random weights a few layers amplify a
/// last-bit difference between two chunk shapes into something a test
/// cannot tell from a real error.
const WEIGHT_SPREAD: f32 = 0.05;

/// The shape of a synthetic pack.
pub(super) struct SyntheticShape {
    pub(super) layer_count: usize,
    /// `(core_start, core_end, pass_count)`.
    pub(super) core: Option<(usize, usize, usize)>,
    /// Layers that attend over a window; the rest see the whole context.
    pub(super) sliding_layers: Vec<usize>,
    pub(super) layers_per_residual_block: usize,
}

impl SyntheticShape {
    fn config(&self) -> serde_json::Value {
        let mut text_config = json!({
            "model_max_length": 4096, "hidden_size": HIDDEN_SIZE, "torch_dtype": "bfloat16",
            "num_hidden_layers": self.layer_count, "vocab_size": VOCABULARY_SIZE,
            "unpadded_vocab_size": VOCABULARY_SIZE - 6,
            "num_attention_heads": QUERY_HEADS, "num_key_value_heads": KEY_VALUE_HEADS,
            "head_dim": HEAD_DIMENSION, "sliding_window_size": SLIDING_WINDOW_TOKENS,
            "sconv_kernel_size": KERNEL_TOKENS, "local_layer_ids": self.sliding_layers,
            "n_layers_per_attn_res_block": self.layers_per_residual_block,
            "num_experts_per_tok": 2, "route_scale": 2.0, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "final_logit_softcapping": 30.0,
            "qk_l2_clip_threshold": 4.0, "rel_l2_clip_threshold": 4.0,
            // A floor inside the test sequences, so position scaling acts.
            "log_scaling_alpha": 0.1, "log_scaling_n_floor": 6, "rms_norm_eps": 1e-6,
        });
        if let Some((core_start, core_end, pass_count)) = self.core {
            text_config["loop_config"] = json!({
                "core_start": core_start, "core_end": core_end, "num_passes": pass_count,
            });
        }
        json!({
            "model_type": "inkling2_loop",
            "quantization": {"group_size": AFFINE_GROUP_SIZE, "bits": AFFINE_BITS, "mode": "affine"},
            "text_config": text_config,
        })
    }

    fn layer_is_in_repeated_core(&self, layer: usize) -> bool {
        match self.core {
            Some((core_start, core_end, pass_count)) => {
                pass_count > 1 && (core_start..core_end).contains(&layer)
            }
            None => false,
        }
    }
}

/// Collects a pack's tensors under their names.
struct TensorWriter<'runtime> {
    runtime: &'runtime MlxRuntime,
    named_tensors: Vec<(String, MlxArray)>,
}

impl TensorWriter<'_> {
    /// Random values around `center`, seeded by the tensor's place in the
    /// pack so every tensor differs and every run is the same.
    fn random(&self, shape: &[i32], center: f32) -> MlxArray {
        let seed = 1_000 + self.named_tensors.len() as u64;
        let key = self.runtime.random_key(seed).expect("a random key");
        self.runtime
            .random_normal(shape, MlxDtype::Float32, center, WEIGHT_SPREAD, &key)
            .expect("random weights")
    }

    fn wide(&mut self, name: String, shape: &[i32], center: f32) {
        let tensor = self.random(shape, center);
        self.named_tensors.push((name, tensor));
    }

    /// A tensor the published packs store in the compact activation type.
    fn compact(&mut self, name: String, shape: &[i32], center: f32) {
        let tensor = self
            .runtime
            .astype(&self.random(shape, center), MlxDtype::BFloat16)
            .expect("a compact tensor");
        self.named_tensors.push((name, tensor));
    }

    fn affine(&mut self, prefix: &str, output_width: i32, input_width: i32) {
        let weights = self.random(&[output_width, input_width], 0.0);
        let (quantized_weights, scales, biases) = self
            .runtime
            .quantize_affine(&weights, AFFINE_GROUP_SIZE, AFFINE_BITS)
            .expect("affine codes");
        let compact_scales = self
            .runtime
            .astype(&scales, MlxDtype::BFloat16)
            .expect("scales");
        let compact_biases = self
            .runtime
            .astype(&biases, MlxDtype::BFloat16)
            .expect("biases");
        self.named_tensors
            .push((format!("{prefix}.weight"), quantized_weights));
        self.named_tensors
            .push((format!("{prefix}.scales"), compact_scales));
        self.named_tensors
            .push((format!("{prefix}.biases"), compact_biases));
    }

    /// One NVFP4 expert projection with a scale per expert.
    fn packed_experts(&mut self, prefix: &str, output_width: i32, input_width: i32) {
        let weights = self.random(&[EXPERT_COUNT, output_width, input_width], 0.0);
        let (quantized_weights, scales) =
            self.runtime.quantize_nvfp4(&weights).expect("NVFP4 codes");
        self.named_tensors
            .push((format!("{prefix}.weight"), quantized_weights));
        self.named_tensors
            .push((format!("{prefix}.scales"), scales));
        self.wide(format!("{prefix}.global_scale"), &[EXPERT_COUNT], 1.0);
    }

    fn attention(&mut self, prefix: &str, layer_slides: bool) {
        let key_value_width = KEY_VALUE_HEADS * HEAD_DIMENSION;
        let query_width = QUERY_HEADS * HEAD_DIMENSION;
        self.affine(&format!("{prefix}.q_proj"), query_width, HIDDEN_SIZE);
        self.affine(&format!("{prefix}.k_proj"), key_value_width, HIDDEN_SIZE);
        self.affine(&format!("{prefix}.v_proj"), key_value_width, HIDDEN_SIZE);
        self.affine(
            &format!("{prefix}.r_proj"),
            QUERY_HEADS * RELATIVE_DIMENSION,
            HIDDEN_SIZE,
        );
        self.affine(&format!("{prefix}.o_proj"), HIDDEN_SIZE, query_width);
        self.affine(&format!("{prefix}.gate_proj"), query_width, HIDDEN_SIZE);
        self.affine(&format!("{prefix}.sink_proj"), QUERY_HEADS, HIDDEN_SIZE);
        self.compact(
            format!("{prefix}.rel_logits_proj.proj"),
            &[RELATIVE_DIMENSION, RELATIVE_EXTENT],
            0.0,
        );
        self.compact(
            format!("{prefix}.q_l2_clip.scale"),
            &[QUERY_HEADS, HEAD_DIMENSION],
            1.0,
        );
        self.compact(
            format!("{prefix}.rel_l2_clip.scale"),
            &[QUERY_HEADS, RELATIVE_DIMENSION],
            1.0,
        );
        for convolution in ["k_sconv", "v_sconv"] {
            if layer_slides {
                self.compact(
                    format!("{prefix}.{convolution}.conv1d.weight"),
                    &[key_value_width, KERNEL_TOKENS, 1],
                    0.0,
                );
            } else {
                self.compact(
                    format!("{prefix}.{convolution}.static_weight"),
                    &[KERNEL_TOKENS, key_value_width],
                    0.0,
                );
                self.affine(
                    &format!("{prefix}.{convolution}.weight_proj"),
                    KEY_VALUE_HEADS * KERNEL_TOKENS,
                    HIDDEN_SIZE,
                );
            }
        }
    }

    fn layer(&mut self, layer: usize, shape: &SyntheticShape) {
        let prefix = format!("model.language_model.layers.{layer}");
        let layer_slides = shape.sliding_layers.contains(&layer);
        self.attention(&format!("{prefix}.self_attn"), layer_slides);
        if layer_slides {
            self.compact(
                format!("{prefix}.input_layernorm.weight"),
                &[HIDDEN_SIZE],
                1.0,
            );
        } else {
            for input in ["q", "k", "v"] {
                self.compact(
                    format!("{prefix}.{input}_input_layernorm.weight"),
                    &[HIDDEN_SIZE],
                    1.0,
                );
            }
        }
        if layer > 0 {
            let stream_count = if layer_slides { 1 } else { 3 };
            self.wide(
                format!("{prefix}.attention_input.query"),
                &[stream_count, HIDDEN_SIZE],
                0.0,
            );
        }
        self.wide(format!("{prefix}.mlp_input.query"), &[HIDDEN_SIZE], 0.0);
        self.compact(
            format!("{prefix}.post_attention_layernorm.weight"),
            &[HIDDEN_SIZE],
            1.0,
        );
        self.wide(
            format!("{prefix}.mlp.gate.weight"),
            &[EXPERT_COUNT, HIDDEN_SIZE],
            0.0,
        );
        self.wide(
            format!("{prefix}.mlp.gate.e_score_correction_bias"),
            &[EXPERT_COUNT],
            0.0,
        );
        self.packed_experts(
            &format!("{prefix}.mlp.experts.gate_up_proj"),
            2 * EXPERT_WIDTH,
            HIDDEN_SIZE,
        );
        self.packed_experts(
            &format!("{prefix}.mlp.experts.down_proj"),
            HIDDEN_SIZE,
            EXPERT_WIDTH,
        );
        for convolution in ["post_attention_convolution", "post_mlp_convolution"] {
            self.compact(
                format!("{prefix}.{convolution}.conv1d.weight"),
                &[HIDDEN_SIZE, KERNEL_TOKENS, 1],
                0.0,
            );
        }
        if shape.layer_is_in_repeated_core(layer) {
            for gate in ["q", "k", "v", "mlp"] {
                let gate_prefix = format!("{prefix}.{gate}_message_gate");
                self.compact(
                    format!("{gate_prefix}.down_proj.weight"),
                    &[GATE_RANK, 2 * HIDDEN_SIZE],
                    0.0,
                );
                self.wide(
                    format!("{gate_prefix}.forget_gate_proj.weight"),
                    &[HIDDEN_SIZE, GATE_RANK],
                    0.0,
                );
                self.wide(
                    format!("{gate_prefix}.message_gate_proj.weight"),
                    &[HIDDEN_SIZE, GATE_RANK],
                    0.0,
                );
            }
        }
    }

    fn shared(&mut self, shape: &SyntheticShape) {
        let prefix = "model.language_model";
        self.affine(
            &format!("{prefix}.embed_tokens"),
            VOCABULARY_SIZE,
            HIDDEN_SIZE,
        );
        self.compact(format!("{prefix}.embed_norm.weight"), &[HIDDEN_SIZE], 1.0);
        self.wide(format!("{prefix}.final_input.query"), &[HIDDEN_SIZE], 0.0);
        self.compact(format!("{prefix}.norm.weight"), &[HIDDEN_SIZE], 1.0);
        self.affine("lm_head", VOCABULARY_SIZE, HIDDEN_SIZE);
        if let Some((core_start, core_end, pass_count)) = shape.core
            && pass_count > 1
            && core_end > core_start
        {
            self.wide(
                format!("{prefix}.message_input.query"),
                &[(core_end - core_start) as i32, 4, HIDDEN_SIZE],
                0.0,
            );
        }
    }
}

/// Writes a pack of `shape` into a new folder and returns it. The caller
/// removes the folder.
pub(super) fn write_synthetic_pack(
    runtime: &MlxRuntime,
    shape: &SyntheticShape,
    folder_name: &str,
) -> PathBuf {
    let pack_directory = std::env::temp_dir().join(format!(
        "inkling2-synthetic-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&pack_directory).expect("the pack folder is created");
    let mut writer = TensorWriter {
        runtime,
        named_tensors: Vec::new(),
    };
    for layer in 0..shape.layer_count {
        writer.layer(layer, shape);
    }
    writer.shared(shape);
    write_pack_files(
        runtime,
        &pack_directory,
        &shape.config(),
        &writer.named_tensors,
    );
    pack_directory
}

const WEIGHT_FILE_NAME: &str = "model.safetensors";

fn write_pack_files(
    runtime: &MlxRuntime,
    pack_directory: &Path,
    config: &serde_json::Value,
    named_tensors: &[(String, MlxArray)],
) {
    let mut borrowed_tensors = Vec::with_capacity(named_tensors.len());
    let mut weight_map = serde_json::Map::new();
    for (name, tensor) in named_tensors {
        borrowed_tensors.push((name.as_str(), tensor));
        weight_map.insert(name.clone(), json!(WEIGHT_FILE_NAME));
    }
    let weight_file =
        File::create(pack_directory.join(WEIGHT_FILE_NAME)).expect("the weight file is created");
    runtime
        .save_safetensors(weight_file, &borrowed_tensors, &[])
        .expect("the weights are written");
    std::fs::write(
        pack_directory.join("model.safetensors.index.json"),
        json!({"weight_map": weight_map}).to_string(),
    )
    .expect("the weight index is written");
    std::fs::write(pack_directory.join("config.json"), config.to_string())
        .expect("the config is written");
}
