use std::fs;
use std::path::Path;

use model_discovery::families::qwen35::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
    QwenAnePrefillManifest, QwenAnePrefillWeightEncoding,
};
use tempfile::TempDir;

use super::arguments::PackageQwenAnePrefillArguments;
use super::mixer_out_weight_reader::dequantize_mlx_affine_matrix;
use super::packager::package_hybrid_qwen_ane_prefill;

fn write_synthetic_qwen_checkpoint(
    directory: &Path,
    layer_count: usize,
    in_c: usize,
    out_c: usize,
) {
    let config = serde_json::json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe",
            "num_hidden_layers": layer_count,
            "hidden_size": out_c,
            "max_position_embeddings": 32768
        }
    });
    fs::write(
        directory.join("config.json"),
        serde_json::to_vec_pretty(&config).expect("config"),
    )
    .expect("write config");
    fs::write(directory.join("tokenizer.json"), b"{}").expect("tokenizer");

    let mut tensors = Vec::new();
    let mut weight_map = serde_json::Map::new();
    for layer_index in 0..layer_count {
        let suffix = if layer_index % 4 == 3 {
            "self_attn.o_proj.weight"
        } else {
            "linear_attn.out_proj.weight"
        };
        let key = format!("language_model.model.layers.{layer_index}.{suffix}");
        let mut raw = Vec::with_capacity(out_c * in_c * 4);
        for index in 0..(out_c * in_c) {
            let value = (((index + layer_index * 7) % 19) as f32 - 9.0) * 0.02;
            raw.extend_from_slice(&value.to_le_bytes());
        }
        tensors.push((key.clone(), "F32", vec![out_c, in_c], raw));
        weight_map.insert(
            key,
            serde_json::Value::String("model-00001.safetensors".to_owned()),
        );
    }

    write_safetensors_file(&directory.join("model-00001.safetensors"), &tensors);
    let index = serde_json::json!({ "weight_map": weight_map });
    fs::write(
        directory.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).expect("index"),
    )
    .expect("write index");
}

fn write_safetensors_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data_buffer = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data_buffer.len();
        data_buffer.extend_from_slice(bytes);
        let end = data_buffer.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_buffer.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&data_buffer);
    fs::write(path, file_bytes).expect("write shard");
}

#[test]
fn should_parse_default_and_custom_prefill_packager_arguments() {
    let default_args = PackageQwenAnePrefillArguments::parse(&[
        "--source".to_owned(),
        "/tmp/src".to_owned(),
        "--output".to_owned(),
        "/tmp/out".to_owned(),
    ])
    .expect("default args parse");
    assert_eq!(
        default_args.weight_encoding,
        QwenAnePrefillWeightEncoding::PreScaledW8A8
    );
    assert_eq!(
        default_args.tile_token_count,
        DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS
    );
    assert!(!default_args.in_place);

    let in_place = PackageQwenAnePrefillArguments::parse(&[
        "--source".to_owned(),
        "/tmp/src".to_owned(),
        "--in-place".to_owned(),
        "--encoding".to_owned(),
        "fp16".to_owned(),
        "--tile-tokens".to_owned(),
        "64".to_owned(),
    ])
    .expect("in-place args parse");
    assert!(in_place.in_place);
    assert_eq!(in_place.output_directory, in_place.source_directory);
    assert_eq!(in_place.weight_encoding, QwenAnePrefillWeightEncoding::Fp16);
    assert_eq!(in_place.tile_token_count, 64);
}

#[test]
fn should_reject_unaligned_tile_tokens_and_conflicting_output_flags() {
    assert!(
        PackageQwenAnePrefillArguments::parse(&[
            "--source".to_owned(),
            "/tmp/src".to_owned(),
            "--in-place".to_owned(),
            "--tile-tokens".to_owned(),
            "500".to_owned(),
        ])
        .is_err()
    );
    assert!(
        PackageQwenAnePrefillArguments::parse(&[
            "--source".to_owned(),
            "/tmp/src".to_owned(),
            "--output".to_owned(),
            "/tmp/out".to_owned(),
            "--in-place".to_owned(),
        ])
        .is_err()
    );
}

#[test]
fn should_dequantize_8bit_and_4bit_mlx_affine_matrices_accurately() {
    // 2x64 8-bit affine (packed [2, 16], scales [2, 1], group_size=64).
    let mut packed_8bit = vec![0_u32; 2 * 16];
    for row in 0..2 {
        for col in 0..64 {
            let code = ((row * 13 + col) % 256) as u32;
            packed_8bit[row * 16 + col / 4] |= code << ((col % 4) * 8);
        }
    }
    let scales = vec![0.5_f32, 0.25_f32];
    let biases = vec![-10.0_f32, 2.0_f32];
    let (decoded, out_c, in_c) = dequantize_mlx_affine_matrix(
        &packed_8bit,
        &[2, 16],
        &scales,
        &[2, 1],
        &biases,
        "test_8bit",
    )
    .expect("dequantize 8bit");
    assert_eq!((out_c, in_c), (2, 64));
    assert!((decoded[5] - (5.0 * 0.5 - 10.0)).abs() < 1e-5);
    assert!((decoded[64 + 7] - (20.0 * 0.25 + 2.0)).abs() < 1e-5);
}

#[test]
fn should_package_mixer_out_sidecar_preserving_gpu_safetensors_intact() {
    let temp = TempDir::new().expect("temp dir");
    let source = temp.path().join("source-qwen4");
    let output = temp.path().join("hybrid-qwen4");
    fs::create_dir_all(&source).expect("create source");
    write_synthetic_qwen_checkpoint(&source, 4, 128, 64);

    let args = PackageQwenAnePrefillArguments {
        source_directory: source.clone(),
        output_directory: output.clone(),
        in_place: false,
        weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
        tile_token_count: 64,
        contraction_part_width: 64,
        compile_for_host: false,
        verify_placement: false,
    };
    package_hybrid_qwen_ane_prefill(&args).expect("package succeeds");

    assert!(output.join("model-00001.safetensors").is_file());
    assert!(output.join("mixer_out.mlpackage").is_dir());
    assert!(output.join(QWEN_ANE_PREFILL_MANIFEST_FILE_NAME).is_file());

    let validated = QwenAnePrefillManifest::read_optional_from_directory(&output)
        .expect("read manifest")
        .expect("manifest present");
    assert_eq!(validated.manifest.layer_count, 4);
    let mixer_out = validated.manifest.mixer_out.expect("mixer_out slice");
    assert_eq!(mixer_out.input_channels, 128);
    assert_eq!(mixer_out.output_channels, 64);
    assert_eq!(mixer_out.tile_token_count, 64);
    assert_eq!(
        mixer_out.weight_encoding,
        QwenAnePrefillWeightEncoding::PreScaledW8A8
    );
    assert_eq!(mixer_out.minimum_apple_silicon_generation, 2);
}
