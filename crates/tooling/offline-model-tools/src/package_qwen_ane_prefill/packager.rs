//! Top-level orchestration for `cargo xtask package-qwen-ane-prefill` (#3661).

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use model_discovery::families::qwen4_hybrid::{
    QWEN_ANE_PREFILL_FORMAT_VERSION, QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
    QwenAneMixerOutSliceManifest, QwenAnePrefillManifest, QwenAnePrefillWeightEncoding,
};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::mixer_out_runner::MixerOutRunner;
use neural_engine::documents::mixer_out::{
    MixerOutBuildOptions, MixerOutShape, mixer_out_multifunction_package,
};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::w8a8_linear_projection::LinearProjectionEncoding;

use super::arguments::PackageQwenAnePrefillArguments;
use super::dual_engine_packager::{
    ATTN_GATE_COMPILED_FILE, ATTN_GATE_PACKAGE_FILE, ATTN_IN_COMPILED_FILE, ATTN_IN_PACKAGE_FILE,
    SHARED_EXPERT_COMPILED_FILE, SHARED_EXPERT_PACKAGE_FILE, build_selected_dual_engine_slices,
};
use super::mixer_out_weight_reader::read_all_mixer_out_weights;
use crate::qwen_ane_packaging_common::{
    PackageCompileOptions, compile_package_and_optionally_verify, compute_ml_package_sha256,
    derive_source_revision, write_manifest_bytes_and_discover_qwen,
};
use sha2::{Digest, Sha256};

const MIXER_OUT_PACKAGE_FILE_NAME: &str = "mixer_out.mlpackage";
const MIXER_OUT_COMPILED_FILE_NAME: &str = "mixer_out.mlmodelc";
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const PROGRESS_REPORT_INTERVAL: Duration = Duration::from_secs(5);

/// Entry point for `cargo xtask package-qwen-ane-prefill`.
pub fn run(raw_arguments: &[String]) -> Result<(), String> {
    let args = PackageQwenAnePrefillArguments::parse(raw_arguments)?;
    package_hybrid_qwen_ane_prefill(&args)
}

pub(crate) fn package_hybrid_qwen_ane_prefill(
    args: &PackageQwenAnePrefillArguments,
) -> Result<(), String> {
    let started = Instant::now();
    let source_revision = derive_source_revision(&args.source_directory)?;
    println!(
        "[package-qwen-ane-prefill] stage=start slices={:?} encoding={:?} tile_tokens={} in_place={}",
        args.slices, args.weight_encoding, args.tile_token_count, args.in_place
    );
    if !args.in_place {
        clone_source_directory_intact(&args.source_directory, &args.output_directory, started)?;
    } else {
        prune_unselected_prefill_sidecars_in_place(args)?;
    }

    let mil_encoding = to_mil_encoding(args.weight_encoding);
    let mut all_digests = Vec::new();
    let mut total_blob_bytes = 0_usize;
    let mut layer_count: Option<usize> = None;

    let mixer_out = if args.slices.mixer_out {
        let (manifest_slice, layers, digest, blob_bytes) =
            package_mixer_out_slice(args, mil_encoding, started)?;
        layer_count = Some(layers);
        all_digests.push(digest);
        total_blob_bytes += blob_bytes;
        Some(manifest_slice)
    } else {
        None
    };

    let dual = build_selected_dual_engine_slices(args, mil_encoding, started)?;
    if layer_count.is_none() {
        layer_count = dual.layer_count;
    }
    all_digests.extend(dual.slice_digests);
    total_blob_bytes += dual.total_blob_bytes;

    let resolved_layers =
        layer_count.ok_or_else(|| "no ANE prefill slices were packaged".to_owned())?;
    let content_sha256 = combine_slice_digests(&all_digests);
    let manifest = QwenAnePrefillManifest {
        format_version: QWEN_ANE_PREFILL_FORMAT_VERSION,
        source_revision,
        layer_count: resolved_layers,
        mixer_out,
        shared_expert: dual.shared_expert,
        attn_gate: dual.attn_gate,
        attn_in: dual.attn_in,
        content_sha256,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|error| {
        format!("failed to serialize {QWEN_ANE_PREFILL_MANIFEST_FILE_NAME}: {error}")
    })?;
    let discovered = write_manifest_bytes_and_discover_qwen(
        &args.output_directory,
        QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
        "qwen-hybrid-ane-prefill",
        &manifest_bytes,
    )?;
    println!(
        "[package-qwen-ane-prefill] status=done elapsed={:.1}s ane_blob_gb={:.3} total_model_gb={:.2} revision={}",
        started.elapsed().as_secs_f64(),
        total_blob_bytes as f64 / BYTES_PER_GIGABYTE,
        discovered.model_size_bytes as f64 / BYTES_PER_GIGABYTE,
        discovered.revision
    );
    Ok(())
}

fn package_mixer_out_slice(
    args: &PackageQwenAnePrefillArguments,
    mil_encoding: LinearProjectionEncoding,
    started: Instant,
) -> Result<(QwenAneMixerOutSliceManifest, usize, String, usize), String> {
    let extracted = read_all_mixer_out_weights(&args.source_directory)?;
    let shape = MixerOutShape::new(
        extracted.input_channels,
        extracted.output_channels,
        args.tile_token_count,
    );
    let weight_refs: Vec<&[f32]> = extracted
        .layer_matrices_f32
        .iter()
        .map(Vec::as_slice)
        .collect();
    let (_interfaces, package_contents) = mixer_out_multifunction_package(
        shape,
        &weight_refs,
        MixerOutBuildOptions {
            encoding: mil_encoding,
            contraction_part_width: args.contraction_part_width,
        },
    )
    .map_err(|error| format!("failed to build ANE Mixer OUT MIL package: {error}"))?;
    let package_path =
        write_named_ml_package(&args.output_directory, "mixer_out", &package_contents)
            .map_err(|error| format!("failed to write {MIXER_OUT_PACKAGE_FILE_NAME}: {error}"))?;
    let digest = compute_ml_package_sha256(&package_contents, &[]);
    let blob_bytes = package_contents.weight_blob_file.len();
    let compiled_package_file = compile_and_optionally_verify_mixer_out(
        args,
        &package_path,
        shape,
        extracted.layer_count,
        started,
    )?;
    let slice_manifest = QwenAneMixerOutSliceManifest {
        package_file: MIXER_OUT_PACKAGE_FILE_NAME.to_owned(),
        compiled_package_file,
        input_channels: extracted.input_channels,
        output_channels: extracted.output_channels,
        tile_token_count: args.tile_token_count,
        contraction_part_width: args.contraction_part_width,
        weight_encoding: args.weight_encoding,
        minimum_apple_silicon_generation: args.weight_encoding.minimum_apple_silicon_generation(),
    };
    Ok((slice_manifest, extracted.layer_count, digest, blob_bytes))
}

fn prune_unselected_prefill_sidecars_in_place(
    args: &PackageQwenAnePrefillArguments,
) -> Result<(), String> {
    let candidates = [
        (
            args.slices.mixer_out,
            [MIXER_OUT_PACKAGE_FILE_NAME, MIXER_OUT_COMPILED_FILE_NAME],
        ),
        (
            args.slices.shared_expert,
            [SHARED_EXPERT_PACKAGE_FILE, SHARED_EXPERT_COMPILED_FILE],
        ),
        (
            args.slices.attn_gate,
            [ATTN_GATE_PACKAGE_FILE, ATTN_GATE_COMPILED_FILE],
        ),
        (
            args.slices.attn_in,
            [ATTN_IN_PACKAGE_FILE, ATTN_IN_COMPILED_FILE],
        ),
    ];
    for (is_selected, bundle_names) in candidates {
        if is_selected {
            continue;
        }
        for name in bundle_names {
            let bundle_path = args.output_directory.join(name);
            if bundle_path.exists() {
                fs::remove_dir_all(&bundle_path).map_err(|error| {
                    format!(
                        "failed to remove superseded ANE sidecar {}: {error}",
                        bundle_path.display()
                    )
                })?;
            }
        }
    }
    Ok(())
}

fn combine_slice_digests(digests: &[String]) -> String {
    if digests.len() == 1 {
        return digests[0].clone();
    }
    let mut hasher = Sha256::new();
    for digest in digests {
        hasher.update(digest.as_bytes());
        hasher.update(b"\n");
    }
    lowercase_hex::encode_lowercase_hex(&hasher.finalize())
}

fn clone_source_directory_intact(
    source_directory: &Path,
    output_directory: &Path,
    started: Instant,
) -> Result<(), String> {
    fs::create_dir_all(output_directory)
        .map_err(|error| format!("failed to create output directory: {error}"))?;
    let entries: Vec<_> = fs::read_dir(source_directory)
        .map_err(|error| format!("failed to list source directory: {error}"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("failed to read source entry: {error}"))?;
    let total = entries.len().max(1);
    let mut last_report = Instant::now();
    for (index, entry) in entries.into_iter().enumerate() {
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            QWEN_ANE_PREFILL_MANIFEST_FILE_NAME
                | MIXER_OUT_PACKAGE_FILE_NAME
                | MIXER_OUT_COMPILED_FILE_NAME
                | SHARED_EXPERT_PACKAGE_FILE
                | SHARED_EXPERT_COMPILED_FILE
                | ATTN_GATE_PACKAGE_FILE
                | ATTN_GATE_COMPILED_FILE
                | ATTN_IN_PACKAGE_FILE
                | ATTN_IN_COMPILED_FILE
                | ".astronomical-library-provenance.json"
        ) {
            continue;
        }
        let source_path = entry.path();
        let target_path = output_directory.join(&file_name);
        copy_entry_recursively(&source_path, &target_path)?;
        if last_report.elapsed() >= PROGRESS_REPORT_INTERVAL {
            let elapsed = started.elapsed().as_secs_f64();
            let done = index + 1;
            let eta = elapsed * (total.saturating_sub(done)) as f64 / done.max(1) as f64;
            println!(
                "[package-qwen-ane-prefill] stage=clone-source progress={done}/{total} elapsed={elapsed:.1}s eta={eta:.1}s"
            );
            last_report = Instant::now();
        }
    }
    Ok(())
}

fn copy_entry_recursively(source: &Path, destination: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(source)
        .map_err(|error| format!("failed to stat {}: {error}", source.display()))?;
    if metadata.is_dir() {
        fs::create_dir_all(destination)
            .map_err(|error| format!("failed to create {}: {error}", destination.display()))?;
        for child in fs::read_dir(source)
            .map_err(|error| format!("failed to read dir {}: {error}", source.display()))?
        {
            let child = child
                .map_err(|error| format!("failed to iterate {}: {error}", source.display()))?;
            copy_entry_recursively(&child.path(), &destination.join(child.file_name()))?;
        }
    } else if metadata.is_file() {
        // Hard-link when on the same APFS volume so 33 GB of intact GPU shards
        // cost zero extra disk blocks; fall back to copy across volumes.
        if fs::hard_link(source, destination).is_err() {
            fs::copy(source, destination).map_err(|error| {
                format!(
                    "failed to copy {} -> {}: {error}",
                    source.display(),
                    destination.display()
                )
            })?;
        }
    }
    Ok(())
}

fn compile_and_optionally_verify_mixer_out(
    args: &PackageQwenAnePrefillArguments,
    package_path: &Path,
    shape: MixerOutShape,
    layer_count: usize,
    started: Instant,
) -> Result<Option<String>, String> {
    compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-prefill",
            output_directory: &args.output_directory,
            package_path,
            compiled_file_name: MIXER_OUT_COMPILED_FILE_NAME,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |compiled_path| verify_all_mixer_out_layers(compiled_path, shape, layer_count),
    )
}

pub(crate) fn verify_all_mixer_out_layers(
    compiled_path: &Path,
    shape: MixerOutShape,
    layer_count: usize,
) -> Result<(), String> {
    let mut runner = MixerOutRunner::open(
        compiled_path.to_path_buf(),
        shape,
        layer_count,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| format!("failed to open compiled Mixer OUT package: {error}"))?;
    let verify_started = Instant::now();
    let mut last_report = Instant::now();
    for layer_index in 0..layer_count {
        let (off_ane, has_gpu) = runner
            .verify_layer_placement(layer_index)
            .map_err(|error| format!("placement check failed at layer {layer_index}: {error}"))?;
        if off_ane != 0 || has_gpu {
            return Err(format!(
                "layer {layer_index} failed fail-closed ANE placement check: off_ane={off_ane}, has_gpu={has_gpu}"
            ));
        }
        if last_report.elapsed() >= PROGRESS_REPORT_INTERVAL {
            let done = layer_index + 1;
            let elapsed = verify_started.elapsed().as_secs_f64();
            let eta = elapsed * (layer_count - done) as f64 / done as f64;
            println!(
                "[package-qwen-ane-prefill] stage=verify-placement layers={done}/{layer_count} elapsed={elapsed:.1}s eta={eta:.1}s"
            );
            last_report = Instant::now();
        }
    }
    println!(
        "[package-qwen-ane-prefill] stage=verify-placement status=passed layers={layer_count} off_ane=0 gpu_layers=0"
    );
    Ok(())
}

const fn to_mil_encoding(encoding: QwenAnePrefillWeightEncoding) -> LinearProjectionEncoding {
    match encoding {
        QwenAnePrefillWeightEncoding::PreScaledW8A8 => LinearProjectionEncoding::PreScaledW8A8,
        QwenAnePrefillWeightEncoding::DynW8 => LinearProjectionEncoding::DynamicW8A8,
        QwenAnePrefillWeightEncoding::Fp16 => LinearProjectionEncoding::DenseFp16,
    }
}
