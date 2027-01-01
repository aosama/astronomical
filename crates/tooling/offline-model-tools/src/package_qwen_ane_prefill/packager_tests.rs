use std::fs;
use std::path::Path;

use model_discovery::families::qwen4_hybrid::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
    QwenAnePrefillManifest, QwenAnePrefillWeightEncoding,
};
use tempfile::TempDir;

use super::arguments::{PackageQwenAnePrefillArguments, PrefillSliceSelection};
use super::dual_engine_weight_reader::{
    deinterleave_q_gate_rows_f32, read_all_attention_in_and_gate_weights,
};
use super::mixer_out_weight_reader::dequantize_mlx_affine_matrix;
use super::packager::package_hybrid_qwen_ane_prefill;

fn write_synthetic_qwen_checkpoint(
    directory: &Path,
    layer_count: usize,
    in_c: usize,
    out_c: usize,
) {
    let mut tensors = Vec::new();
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
        tensors.push((key, "F32", vec![out_c, in_c], raw));
    }
    write_synthetic_qwen_config_and_shards(directory, layer_count, out_c, &tensors);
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
        slices: PrefillSliceSelection::default(),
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

#[test]
fn should_package_all_dual_engine_slices_and_parse_slices_flag() {
    let parsed = PackageQwenAnePrefillArguments::parse(&[
        "--source".to_owned(),
        "/tmp/src".to_owned(),
        "--in-place".to_owned(),
        "--slices".to_owned(),
        "dual-engine".to_owned(),
    ])
    .expect("parse dual-engine slices");
    assert_eq!(parsed.slices, PrefillSliceSelection::dual_engine());
    assert!(
        PackageQwenAnePrefillArguments::parse(&[
            "--source".to_owned(),
            "/tmp/src".to_owned(),
            "--in-place".to_owned(),
            "--slices".to_owned(),
            "bogus".to_owned(),
        ])
        .is_err()
    );

    let temp = TempDir::new().expect("temp dir");
    let source = temp.path().join("source-qwen4-dual");
    let output = temp.path().join("hybrid-qwen4-dual");
    fs::create_dir_all(&source).expect("create source");
    write_synthetic_dual_engine_qwen_checkpoint(&source, 4, 64, 32);

    let args = PackageQwenAnePrefillArguments {
        source_directory: source,
        output_directory: output.clone(),
        in_place: false,
        slices: PrefillSliceSelection::all(),
        weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
        tile_token_count: 64,
        contraction_part_width: 64,
        compile_for_host: false,
        verify_placement: false,
    };
    package_hybrid_qwen_ane_prefill(&args).expect("package all dual-engine slices");

    assert!(output.join("mixer_out.mlpackage").is_dir());
    assert!(output.join("shared_expert.mlpackage").is_dir());
    assert!(output.join("in_proj_z.mlpackage").is_dir());
    assert!(output.join("attn_in.mlpackage").is_dir());

    let validated = QwenAnePrefillManifest::read_optional_from_directory(&output)
        .expect("read manifest")
        .expect("manifest present");
    assert!(validated.manifest.supports_concurrent_overlap());
    assert!(validated.manifest.supports_thermal_offload());
    assert_eq!(
        validated.manifest.attn_gate.as_ref().unwrap().layer_indices,
        vec![0, 1, 2]
    );
    assert_eq!(
        validated
            .manifest
            .attn_in
            .as_ref()
            .unwrap()
            .layer_output_channels,
        vec![320, 320, 320, 256]
    );
    assert_eq!(
        validated
            .manifest
            .shared_expert
            .as_ref()
            .unwrap()
            .weight_encoding,
        QwenAnePrefillWeightEncoding::Fp16
    );
}

fn write_synthetic_qwen_config_and_shards(
    directory: &Path,
    layer_count: usize,
    hidden: usize,
    tensors: &[(String, &str, Vec<usize>, Vec<u8>)],
) {
    let config = serde_json::json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe",
            "num_hidden_layers": layer_count,
            "hidden_size": hidden,
            "max_position_embeddings": 32768
        }
    });
    fs::write(
        directory.join("config.json"),
        serde_json::to_vec_pretty(&config).expect("config"),
    )
    .expect("write config");
    fs::write(directory.join("tokenizer.json"), b"{}").expect("tokenizer");
    let mut weight_map = serde_json::Map::new();
    for (key, _, _, _) in tensors {
        weight_map.insert(
            key.clone(),
            serde_json::Value::String("model-00001.safetensors".to_owned()),
        );
    }
    write_safetensors_file(&directory.join("model-00001.safetensors"), tensors);
    let index = serde_json::json!({ "weight_map": weight_map });
    fs::write(
        directory.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).expect("index"),
    )
    .expect("write index");
}

fn write_synthetic_dual_engine_qwen_checkpoint(
    directory: &Path,
    layer_count: usize,
    hidden: usize,
    shared_inter: usize,
) {
    let mut tensors = Vec::new();
    let mut push_f32 = |key: String, rows: usize, cols: usize| {
        let mut raw = Vec::with_capacity(rows * cols * 4);
        for idx in 0..(rows * cols) {
            let value = ((idx % 17) as f32 - 8.0) * 0.02;
            raw.extend_from_slice(&value.to_le_bytes());
        }
        tensors.push((key, "F32", vec![rows, cols], raw));
    };
    for layer_index in 0..layer_count {
        let base = format!("language_model.model.layers.{layer_index}");
        push_f32(
            format!("{base}.mlp.shared_expert.gate_proj.weight"),
            shared_inter,
            hidden,
        );
        push_f32(
            format!("{base}.mlp.shared_expert.up_proj.weight"),
            shared_inter,
            hidden,
        );
        push_f32(
            format!("{base}.mlp.shared_expert.down_proj.weight"),
            hidden,
            shared_inter,
        );
        push_f32(format!("{base}.mlp.shared_expert_gate.weight"), 1, hidden);
        if layer_index % 4 == 3 {
            push_f32(format!("{base}.self_attn.q_proj.weight"), 192, hidden);
            push_f32(format!("{base}.self_attn.k_proj.weight"), 32, hidden);
            push_f32(format!("{base}.self_attn.v_proj.weight"), 32, hidden);
            push_f32(format!("{base}.self_attn.o_proj.weight"), hidden, 128);
        } else {
            push_f32(
                format!("{base}.linear_attn.in_proj_qkv.weight"),
                192,
                hidden,
            );
            push_f32(format!("{base}.linear_attn.in_proj_b.weight"), 32, hidden);
            push_f32(format!("{base}.linear_attn.in_proj_a.weight"), 32, hidden);
            push_f32(format!("{base}.linear_attn.in_proj_z.weight"), 64, hidden);
            push_f32(format!("{base}.linear_attn.out_proj.weight"), hidden, 128);
        }
    }
    write_synthetic_qwen_config_and_shards(directory, layer_count, hidden, &tensors);
}

#[test]
fn should_extract_deinterleaved_full_attention_q_gate_into_all_layer_attn_gate_slice() {
    // 2 heads * 2 * 4 head_dim = 16 rows, hidden = 3. Gate half is 8 rows.
    let mut q_proj = Vec::with_capacity(16 * 3);
    for row in 0..16_usize {
        for col in 0..3_usize {
            q_proj.push((row * 10 + col) as f32);
        }
    }
    let (gate, gate_out) = deinterleave_q_gate_rows_f32(&q_proj, 16, 3, 4).expect("deinterleave");
    assert_eq!(gate_out, 8);
    // Head 0 gate = rows 4..8; Head 1 gate = rows 12..16.
    let expected_rows = [4_usize, 5, 6, 7, 12, 13, 14, 15];
    for (dst_row, &src_row) in expected_rows.iter().enumerate() {
        for col in 0..3_usize {
            assert_eq!(gate[dst_row * 3 + col], (src_row * 10 + col) as f32);
        }
    }
    assert!(deinterleave_q_gate_rows_f32(&q_proj, 16, 3, 0).is_none());
    assert!(deinterleave_q_gate_rows_f32(&q_proj, 15, 3, 4).is_none());

    // Synthetic 4-layer checkpoint where full-attention layer 3 has q_proj=128
    // and q_norm=[32] (gate half = 64 == GDN in_proj_z=64) -> packs all 4 layers.
    let temp = TempDir::new().expect("temp dir");
    let source = temp.path().join("source-qwen4-40l-gate");
    fs::create_dir_all(&source).expect("create source");
    write_synthetic_matching_full_gate_checkpoint(&source, 4, 64, 32);

    let (gate_weights, _) =
        read_all_attention_in_and_gate_weights(&source, true, false).expect("extract 40L gate");
    let gate_weights = gate_weights.expect("attn_gate extracted");
    assert_eq!(gate_weights.layer_indices, vec![0, 1, 2, 3]);
    assert_eq!(gate_weights.output_channels, 64);
    assert_eq!(gate_weights.layer_matrices_f32.len(), 4);
}

fn write_synthetic_matching_full_gate_checkpoint(
    directory: &Path,
    layer_count: usize,
    hidden: usize,
    head_dim: usize,
) {
    let mut tensors = Vec::new();
    let mut push_f32 = |key: String, shape: Vec<usize>| {
        let count: usize = shape.iter().product();
        let mut raw = Vec::with_capacity(count * 4);
        for idx in 0..count {
            raw.extend_from_slice(&(((idx % 13) as f32) * 0.05).to_le_bytes());
        }
        tensors.push((key, "F32", shape, raw));
    };
    for layer_index in 0..layer_count {
        let base = format!("language_model.model.layers.{layer_index}");
        if layer_index % 4 == 3 {
            push_f32(
                format!("{base}.self_attn.q_proj.weight"),
                vec![head_dim * 4, hidden],
            );
            push_f32(format!("{base}.self_attn.q_norm.weight"), vec![head_dim]);
            push_f32(
                format!("{base}.self_attn.k_proj.weight"),
                vec![head_dim, hidden],
            );
            push_f32(
                format!("{base}.self_attn.v_proj.weight"),
                vec![head_dim, hidden],
            );
        } else {
            push_f32(
                format!("{base}.linear_attn.in_proj_z.weight"),
                vec![head_dim * 2, hidden],
            );
        }
    }
    write_synthetic_qwen_config_and_shards(directory, layer_count, hidden, &tensors);
}
