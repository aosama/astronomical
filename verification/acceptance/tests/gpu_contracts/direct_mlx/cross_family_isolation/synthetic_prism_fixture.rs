//! Builds the compact synthetic Prism 2-bit group-128 folded ternary pack
//! (`model_type = "prism_hadamard_qwen35"`) with signed Hadamard rotations.

use std::fs;
use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serde_json::{Value, json};

use super::synthetic_four_family_fixtures::{
    GDN_CONV_KERNEL_SIZE, GDN_HEAD_DIMENSION, GDN_KEY_HEADS, GDN_VALUE_HEADS, QWEN4_EOS_TOKEN_ID,
    STANDARD_LAYER_TYPES, SYNTHETIC_CODING_SOURCE, SYNTHETIC_MAX_POSITION_EMBEDDINGS,
    SYNTHETIC_VOCAB_SIZE, float_tensor_distribution, quantized_weight_triplets,
    upload_deterministic_array, write_safetensors_file,
};

const PRISM_HADAMARD_BLOCK_SIZE: u32 = 512;
const PRISM_INTERMEDIATE_SIZE: u32 = 512;
const PRISM_NUM_ATTENTION_HEADS: u32 = 2;
const PRISM_NUM_KV_HEADS: u32 = 1;
const PRISM_HEAD_DIMENSION: u32 = 256;

struct PrismPackedModule {
    path: String,
    is_embedding: bool,
    rows: i32,
    input_width: i32,
}

pub(super) fn write_prism_ternary_fixture(runtime: &MlxRuntime, model_directory: &Path) {
    let packed_modules = prism_packed_modules();
    let sign_values: Vec<f32> = (0..PRISM_HADAMARD_BLOCK_SIZE as usize)
        .map(|sign_index| {
            let source_byte =
                SYNTHETIC_CODING_SOURCE.as_bytes()[sign_index % SYNTHETIC_CODING_SOURCE.len()];
            if source_byte.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let (config_json, hadamard_json) = prism_metadata_documents(&packed_modules, &sign_values);
    let named_tensors = populate_prism_tensors(runtime, &packed_modules, &sign_values);
    write_safetensors_file(runtime, model_directory, &named_tensors);
    fs::write(
        model_directory.join("config.json"),
        serde_json::to_vec_pretty(&config_json).expect("prism config serializes"),
    )
    .expect("prism config writes");
    fs::write(
        model_directory.join("hadamard.json"),
        serde_json::to_vec_pretty(&hadamard_json).expect("hadamard manifest serializes"),
    )
    .expect("hadamard manifest writes");
    fs::write(model_directory.join("tokenizer.json"), b"{}").expect("tokenizer stub writes");
}

fn prism_packed_modules() -> Vec<PrismPackedModule> {
    let hidden = PRISM_HADAMARD_BLOCK_SIZE as i32;
    let intermediate = PRISM_INTERMEDIATE_SIZE as i32;
    let vocab = SYNTHETIC_VOCAB_SIZE as i32;
    let qkv_width =
        (2 * GDN_KEY_HEADS * GDN_HEAD_DIMENSION + GDN_VALUE_HEADS * GDN_HEAD_DIMENSION) as i32;
    let value_width = (GDN_VALUE_HEADS * GDN_HEAD_DIMENSION) as i32;
    let mut modules = vec![
        PrismPackedModule {
            path: "lm_head".to_owned(),
            is_embedding: false,
            rows: vocab,
            input_width: hidden,
        },
        PrismPackedModule {
            path: "model.embed_tokens".to_owned(),
            is_embedding: true,
            rows: vocab,
            input_width: hidden,
        },
    ];
    for (layer_index, layer_type) in STANDARD_LAYER_TYPES.iter().enumerate() {
        append_prism_layer_modules(
            &mut modules,
            layer_index,
            layer_type,
            hidden,
            intermediate,
            qkv_width,
            value_width,
        );
    }
    modules
}

fn append_prism_layer_modules(
    modules: &mut Vec<PrismPackedModule>,
    layer_index: usize,
    layer_type: &str,
    hidden: i32,
    intermediate: i32,
    qkv_width: i32,
    value_width: i32,
) {
    let mut push = |suffix: &str, rows: i32, input_width: i32| {
        modules.push(PrismPackedModule {
            path: format!("model.layers.{layer_index}.{suffix}"),
            is_embedding: false,
            rows,
            input_width,
        });
    };
    if layer_type == "full_attention" {
        let attn_q_rows = (2 * PRISM_NUM_ATTENTION_HEADS * PRISM_HEAD_DIMENSION) as i32;
        let attn_kv_rows = (PRISM_NUM_KV_HEADS * PRISM_HEAD_DIMENSION) as i32;
        push("self_attn.q_proj", attn_q_rows, hidden);
        push("self_attn.k_proj", attn_kv_rows, hidden);
        push("self_attn.v_proj", attn_kv_rows, hidden);
        push("self_attn.o_proj", hidden, hidden);
    } else {
        push("linear_attn.in_proj_qkv", qkv_width, hidden);
        push("linear_attn.in_proj_z", value_width, hidden);
        push("linear_attn.out_proj", hidden, value_width);
    }
    push("mlp.gate_proj", intermediate, hidden);
    push("mlp.up_proj", intermediate, hidden);
    push("mlp.down_proj", hidden, intermediate);
}

fn prism_metadata_documents(
    packed_modules: &[PrismPackedModule],
    sign_values: &[f32],
) -> (Value, Value) {
    let module_records: Vec<Value> = packed_modules
        .iter()
        .map(|module| {
            json!({
                "path": module.path,
                "block": PRISM_HADAMARD_BLOCK_SIZE,
                "embedding": module.is_embedding,
                "dtype": "float16",
            })
        })
        .collect();
    let mut rotated_names = Vec::new();
    let mut inverse_names = Vec::new();
    for module in packed_modules {
        let weight_name = format!("language_model.{}.weight", module.path);
        if module.is_embedding {
            inverse_names.push(weight_name);
        } else {
            rotated_names.push(weight_name);
        }
    }
    let config_json = json!({
        "schema_version": 2,
        "model_type": "prism_hadamard_qwen35",
        "base_model_type": "qwen3_5",
        "hadamard_config": "hadamard.json",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "components": {"text": true, "vision": false, "mtp": false},
        "text_config": prism_text_config_json(),
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "modules": module_records,
        "tie_word_embeddings": false,
    });
    let sign_ints: Vec<i32> = sign_values.iter().map(|sign| *sign as i32).collect();
    let hadamard_json = json!({
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": PRISM_HADAMARD_BLOCK_SIZE,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.weight_names": rotated_names,
        "prism.hadamard.inverse_weight_names": inverse_names,
        "prism.hadamard.sign_widths": [PRISM_HADAMARD_BLOCK_SIZE],
        "prism.hadamard.sign_values": sign_ints,
        "prism.hadamard.gdn_v_grouped": true,
    });
    (config_json, hadamard_json)
}

fn prism_text_config_json() -> Value {
    json!({
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "hidden_act": "silu",
        "hidden_size": PRISM_HADAMARD_BLOCK_SIZE,
        "intermediate_size": PRISM_INTERMEDIATE_SIZE,
        "num_hidden_layers": STANDARD_LAYER_TYPES.len(),
        "num_attention_heads": PRISM_NUM_ATTENTION_HEADS,
        "num_key_value_heads": PRISM_NUM_KV_HEADS,
        "head_dim": PRISM_HEAD_DIMENSION,
        "vocab_size": SYNTHETIC_VOCAB_SIZE,
        "max_position_embeddings": SYNTHETIC_MAX_POSITION_EMBEDDINGS,
        "full_attention_interval": 3,
        "layer_types": STANDARD_LAYER_TYPES,
        "linear_num_value_heads": GDN_VALUE_HEADS,
        "linear_num_key_heads": GDN_KEY_HEADS,
        "linear_key_head_dim": GDN_HEAD_DIMENSION,
        "linear_value_head_dim": GDN_HEAD_DIMENSION,
        "linear_conv_kernel_dim": GDN_CONV_KERNEL_SIZE,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
        },
        "eos_token_id": QWEN4_EOS_TOKEN_ID,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "attn_output_gate": true,
        "output_gate_type": "swish",
        "mamba_ssm_dtype": "float32",
    })
}

fn populate_prism_tensors(
    runtime: &MlxRuntime,
    packed_modules: &[PrismPackedModule],
    sign_values: &[f32],
) -> Vec<(String, MlxArray)> {
    let mut named_tensors = Vec::new();
    let mut byte_offset = 19_usize;
    let sign_array = runtime
        .array_from_f32(sign_values, &[sign_values.len() as i32])
        .expect("prism sign vector uploads");
    for module in packed_modules {
        let stem = format!("language_model.{}", module.path);
        let (packed_weight, scales, biases) = quantized_weight_triplets(
            runtime,
            &[module.rows, module.input_width],
            byte_offset,
            128,
            2,
            MlxDtype::Float16,
        );
        byte_offset += 193;
        named_tensors.push((format!("{stem}.weight"), packed_weight));
        named_tensors.push((format!("{stem}.scales"), scales));
        named_tensors.push((format!("{stem}.biases"), biases));
        named_tensors.push((
            format!("{stem}.signs"),
            sign_array.retain().expect("sign array retains"),
        ));
    }
    push_prism_auxiliary_tensors(runtime, &mut named_tensors, byte_offset);
    named_tensors
}

fn push_prism_auxiliary_tensors(
    runtime: &MlxRuntime,
    named_tensors: &mut Vec<(String, MlxArray)>,
    mut byte_offset: usize,
) {
    let hidden = PRISM_HADAMARD_BLOCK_SIZE as i32;
    let mut push_f32 = |name: String, shape: &[i32]| {
        let (center, spread) = float_tensor_distribution(&name);
        let tensor = upload_deterministic_array(
            runtime,
            shape,
            byte_offset,
            center,
            spread,
            MlxDtype::Float32,
        );
        byte_offset += 59;
        named_tensors.push((name, tensor));
    };
    push_f32("language_model.model.norm.weight".to_owned(), &[hidden]);
    let conv_channels =
        (2 * GDN_KEY_HEADS * GDN_HEAD_DIMENSION + GDN_VALUE_HEADS * GDN_HEAD_DIMENSION) as i32;
    for (layer_index, layer_type) in STANDARD_LAYER_TYPES.iter().enumerate() {
        let prefix = format!("language_model.model.layers.{layer_index}.");
        push_f32(format!("{prefix}input_layernorm.weight"), &[hidden]);
        push_f32(
            format!("{prefix}post_attention_layernorm.weight"),
            &[hidden],
        );
        if *layer_type == "full_attention" {
            push_f32(
                format!("{prefix}self_attn.q_norm.weight"),
                &[PRISM_HEAD_DIMENSION as i32],
            );
            push_f32(
                format!("{prefix}self_attn.k_norm.weight"),
                &[PRISM_HEAD_DIMENSION as i32],
            );
        } else {
            push_f32(
                format!("{prefix}linear_attn.A_log"),
                &[GDN_VALUE_HEADS as i32],
            );
            push_f32(
                format!("{prefix}linear_attn.dt_bias"),
                &[GDN_VALUE_HEADS as i32],
            );
            push_f32(
                format!("{prefix}linear_attn.conv1d.weight"),
                &[conv_channels, GDN_CONV_KERNEL_SIZE as i32, 1],
            );
            push_f32(
                format!("{prefix}linear_attn.in_proj_a.weight"),
                &[GDN_VALUE_HEADS as i32, hidden],
            );
            push_f32(
                format!("{prefix}linear_attn.in_proj_b.weight"),
                &[GDN_VALUE_HEADS as i32, hidden],
            );
            push_f32(
                format!("{prefix}linear_attn.norm.weight"),
                &[GDN_HEAD_DIMENSION as i32],
            );
        }
    }
}
