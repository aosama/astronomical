//! Builders, compilers, and placement verifiers for Phase 3 dual-engine Qwen4
//! ANE prefill slices (`shared_expert.mlpackage`, `in_proj_z.mlpackage`, and
//! `attn_in.mlpackage`, issue #3662).

use std::path::Path;
use std::time::Instant;

use model_discovery::families::qwen4_hybrid::{
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest, QwenAnePrefillWeightEncoding,
    QwenAneSharedExpertSliceManifest,
};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::attention_in_runner::AttentionInRunner;
use neural_engine::documents::attention_in::{
    AttentionInBuildOptions, AttentionInLayerSpec, attention_in_multifunction_package,
};
use neural_engine::documents::mixer_out::{
    MixerOutBuildOptions, MixerOutShape, mixer_out_multifunction_package,
};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::shared_expert::{
    SharedExpertBuildOptions, SharedExpertLayerWeights, SharedExpertShape,
    shared_expert_multifunction_package,
};
use neural_engine::documents::w8a8_linear_projection::LinearProjectionEncoding;

use super::arguments::PackageQwenAnePrefillArguments;
use super::dual_engine_weight_reader::{
    read_all_attention_in_and_gate_weights, read_all_shared_expert_weights,
};
use super::packager::verify_all_mixer_out_layers;
use crate::qwen_ane_packaging_common::{
    PackageCompileOptions, compile_package_and_optionally_verify, compute_ml_package_sha256,
};

pub(crate) const SHARED_EXPERT_PACKAGE_FILE: &str = "shared_expert.mlpackage";
pub(crate) const SHARED_EXPERT_COMPILED_FILE: &str = "shared_expert.mlmodelc";
pub(crate) const ATTN_GATE_PACKAGE_FILE: &str = "in_proj_z.mlpackage";
pub(crate) const ATTN_GATE_COMPILED_FILE: &str = "in_proj_z.mlmodelc";
pub(crate) const ATTN_IN_PACKAGE_FILE: &str = "attn_in.mlpackage";
pub(crate) const ATTN_IN_COMPILED_FILE: &str = "attn_in.mlmodelc";

pub(crate) struct BuiltDualEngineSlices {
    pub(crate) layer_count: Option<usize>,
    pub(crate) shared_expert: Option<QwenAneSharedExpertSliceManifest>,
    pub(crate) attn_gate: Option<QwenAneAttnGateSliceManifest>,
    pub(crate) attn_in: Option<QwenAneAttentionInSliceManifest>,
    pub(crate) slice_digests: Vec<String>,
    pub(crate) total_blob_bytes: usize,
}

/// Builds, writes, and optionally compiles/placement-verifies every selected
/// Phase 3 dual-engine slice (`shared_expert`, `attn_gate`, `attn_in`).
pub(crate) fn build_selected_dual_engine_slices(
    args: &PackageQwenAnePrefillArguments,
    mil_encoding: LinearProjectionEncoding,
    started: Instant,
) -> Result<BuiltDualEngineSlices, String> {
    let mut result = BuiltDualEngineSlices {
        layer_count: None,
        shared_expert: None,
        attn_gate: None,
        attn_in: None,
        slice_digests: Vec::new(),
        total_blob_bytes: 0,
    };
    if args.slices.shared_expert {
        let (manifest, digest, blob_bytes) = build_shared_expert_slice(args, started)?;
        result.layer_count = Some(manifest.1);
        result.shared_expert = Some(manifest.0);
        result.slice_digests.push(digest);
        result.total_blob_bytes += blob_bytes;
    }
    if args.slices.attn_gate || args.slices.attn_in {
        let (extracted_gate, extracted_in) = read_all_attention_in_and_gate_weights(
            &args.source_directory,
            args.slices.attn_gate,
            args.slices.attn_in,
        )?;
        if let Some(gate) = extracted_gate {
            result.layer_count = Some(gate.layer_count);
            let (manifest, digest, blob_bytes) =
                build_attn_gate_slice(args, &gate, mil_encoding, started)?;
            result.attn_gate = Some(manifest);
            result.slice_digests.push(digest);
            result.total_blob_bytes += blob_bytes;
        }
        if let Some(attn_in) = extracted_in {
            result.layer_count = Some(attn_in.layer_count);
            let (manifest, digest, blob_bytes) =
                build_attn_in_slice(args, &attn_in, mil_encoding, started)?;
            result.attn_in = Some(manifest);
            result.slice_digests.push(digest);
            result.total_blob_bytes += blob_bytes;
        }
    }
    Ok(result)
}

fn build_shared_expert_slice(
    args: &PackageQwenAnePrefillArguments,
    started: Instant,
) -> Result<((QwenAneSharedExpertSliceManifest, usize), String, usize), String> {
    let extracted = read_all_shared_expert_weights(&args.source_directory)?;
    let layer_specs: Vec<SharedExpertLayerWeights<'_>> = extracted
        .layers
        .iter()
        .map(|layer| SharedExpertLayerWeights {
            gate_projection_f32: &layer.gate_f32,
            up_projection_f32: &layer.up_f32,
            down_projection_f32: &layer.down_f32,
            output_gate_projection_f32: &layer.output_gate_f32,
        })
        .collect();
    let shape = SharedExpertShape::new(
        extracted.hidden_channels,
        extracted.intermediate_channels,
        args.tile_token_count,
    );
    // Shared Expert stays Dense FP16 (faster, 40x more accurate, universal M1–M5).
    let (_, contents) = shared_expert_multifunction_package(
        shape,
        &layer_specs,
        SharedExpertBuildOptions {
            encoding: LinearProjectionEncoding::DenseFp16,
            contraction_part_width: args.contraction_part_width,
        },
    )
    .map_err(|error| format!("failed to build ANE Shared Expert MIL package: {error}"))?;
    let package_path =
        write_named_ml_package(&args.output_directory, "shared_expert", &contents)
            .map_err(|error| format!("failed to write {SHARED_EXPERT_PACKAGE_FILE}: {error}"))?;
    let digest = compute_ml_package_sha256(&contents, &[]);
    let runner_shape = MixerOutShape::new(
        extracted.hidden_channels,
        extracted.hidden_channels,
        args.tile_token_count,
    );
    let compiled_package_file = compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-prefill",
            output_directory: &args.output_directory,
            package_path: &package_path,
            compiled_file_name: SHARED_EXPERT_COMPILED_FILE,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |compiled_path| {
            verify_all_mixer_out_layers(compiled_path, runner_shape, extracted.layer_count)
        },
    )?;
    let manifest = QwenAneSharedExpertSliceManifest {
        package_file: SHARED_EXPERT_PACKAGE_FILE.to_owned(),
        compiled_package_file,
        hidden_channels: extracted.hidden_channels,
        intermediate_channels: extracted.intermediate_channels,
        tile_token_count: args.tile_token_count,
        contraction_part_width: args.contraction_part_width,
        weight_encoding: QwenAnePrefillWeightEncoding::Fp16,
        minimum_apple_silicon_generation: QwenAnePrefillWeightEncoding::Fp16
            .minimum_apple_silicon_generation(),
    };
    Ok((
        (manifest, extracted.layer_count),
        digest,
        contents.weight_blob_file.len(),
    ))
}

fn build_attn_gate_slice(
    args: &PackageQwenAnePrefillArguments,
    extracted: &super::dual_engine_weight_reader::ExtractedAttnGateWeights,
    mil_encoding: LinearProjectionEncoding,
    started: Instant,
) -> Result<(QwenAneAttnGateSliceManifest, String, usize), String> {
    let shape = MixerOutShape::new(
        extracted.input_channels,
        extracted.output_channels,
        args.tile_token_count,
    );
    let refs: Vec<&[f32]> = extracted
        .layer_matrices_f32
        .iter()
        .map(Vec::as_slice)
        .collect();
    let (_, contents) = mixer_out_multifunction_package(
        shape,
        &refs,
        MixerOutBuildOptions {
            encoding: mil_encoding,
            contraction_part_width: args.contraction_part_width,
        },
    )
    .map_err(|error| format!("failed to build ANE in_proj_z MIL package: {error}"))?;
    let package_path = write_named_ml_package(&args.output_directory, "in_proj_z", &contents)
        .map_err(|error| format!("failed to write {ATTN_GATE_PACKAGE_FILE}: {error}"))?;
    let digest = compute_ml_package_sha256(&contents, &[]);
    let compiled_package_file = compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-prefill",
            output_directory: &args.output_directory,
            package_path: &package_path,
            compiled_file_name: ATTN_GATE_COMPILED_FILE,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |compiled_path| {
            verify_all_mixer_out_layers(compiled_path, shape, extracted.layer_indices.len())
        },
    )?;
    let manifest = QwenAneAttnGateSliceManifest {
        package_file: ATTN_GATE_PACKAGE_FILE.to_owned(),
        compiled_package_file,
        input_channels: extracted.input_channels,
        output_channels: extracted.output_channels,
        layer_indices: extracted.layer_indices.clone(),
        tile_token_count: args.tile_token_count,
        contraction_part_width: args.contraction_part_width,
        weight_encoding: args.weight_encoding,
        minimum_apple_silicon_generation: args.weight_encoding.minimum_apple_silicon_generation(),
    };
    Ok((manifest, digest, contents.weight_blob_file.len()))
}

fn build_attn_in_slice(
    args: &PackageQwenAnePrefillArguments,
    extracted: &super::dual_engine_weight_reader::ExtractedAttentionInWeights,
    mil_encoding: LinearProjectionEncoding,
    started: Instant,
) -> Result<(QwenAneAttentionInSliceManifest, String, usize), String> {
    let specs: Vec<AttentionInLayerSpec<'_>> = (0..extracted.layer_count)
        .map(|idx| AttentionInLayerSpec {
            layer_index: idx,
            output_channels: extracted.layer_output_channels[idx],
            weights_f32: &extracted.layer_matrices_f32[idx],
        })
        .collect();
    let (_, contents) = attention_in_multifunction_package(
        extracted.input_channels,
        args.tile_token_count,
        &specs,
        AttentionInBuildOptions {
            encoding: mil_encoding,
            contraction_part_width: args.contraction_part_width,
        },
    )
    .map_err(|error| format!("failed to build ANE Attention-IN MIL package: {error}"))?;
    let package_path = write_named_ml_package(&args.output_directory, "attn_in", &contents)
        .map_err(|error| format!("failed to write {ATTN_IN_PACKAGE_FILE}: {error}"))?;
    let digest = compute_ml_package_sha256(&contents, &[]);
    let compiled_package_file = compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-prefill",
            output_directory: &args.output_directory,
            package_path: &package_path,
            compiled_file_name: ATTN_IN_COMPILED_FILE,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |compiled_path| {
            verify_attention_in_layers(
                compiled_path,
                extracted.input_channels,
                args.tile_token_count,
                &extracted.layer_output_channels,
            )
        },
    )?;
    let manifest = QwenAneAttentionInSliceManifest {
        package_file: ATTN_IN_PACKAGE_FILE.to_owned(),
        compiled_package_file,
        input_channels: extracted.input_channels,
        layer_output_channels: extracted.layer_output_channels.clone(),
        tile_token_count: args.tile_token_count,
        contraction_part_width: args.contraction_part_width,
        weight_encoding: args.weight_encoding,
        minimum_apple_silicon_generation: args.weight_encoding.minimum_apple_silicon_generation(),
    };
    Ok((manifest, digest, contents.weight_blob_file.len()))
}

fn verify_attention_in_layers(
    compiled_path: &Path,
    input_channels: usize,
    tile_token_count: usize,
    layer_output_channels: &[usize],
) -> Result<(), String> {
    let mut runner = AttentionInRunner::open(
        compiled_path.to_path_buf(),
        input_channels,
        tile_token_count,
        layer_output_channels.to_vec(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| format!("failed to open compiled Attention-IN package: {error}"))?;
    for layer_index in 0..layer_output_channels.len() {
        let (off_ane, has_gpu) = runner
            .verify_layer_placement(layer_index)
            .map_err(|error| format!("placement check failed at layer {layer_index}: {error}"))?;
        if off_ane != 0 || has_gpu {
            return Err(format!(
                "Attention-IN layer {layer_index} failed fail-closed ANE placement check: off_ane={off_ane}, has_gpu={has_gpu}"
            ));
        }
    }
    Ok(())
}
