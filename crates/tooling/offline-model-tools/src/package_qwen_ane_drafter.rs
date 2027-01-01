//! Offline packager for standalone Qwen4 Apple Neural Engine DFlash2 drafters
//! (`cargo xtask package-qwen-ane-drafter`, issue #3783).
//!
//! Reads a Speculators-format DFlash2 drafter checkpoint (`config.json` +
//! `model.safetensors`), quantizes its 5-layer transformer + tap-fusion +
//! dynamic-conv + selector hidden projection weights into output-grouped
//! 4-bit Lloyd-Max LUTs (`constexpr_lut_to_dense`, `~170 MiB`), writes portable
//! `drafter.mlpackage` + host-Q8 `selector_codebooks.bin` + manifest JSON, and
//! optionally compiles and verifies `off_ane == 0` on Apple Silicon.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use neural_engine::documents::dflash_drafter::{
    DrafterWeightEncoding, build_dflash_drafter_package,
};
use neural_engine::documents::lut4_quantization::DEFAULT_LUT_ROWS_PER_TABLE;
use neural_engine::documents::package_layout::write_named_ml_package;

use crate::package_bonsai_ane::checkpoint_reader::SourceCheckpoint;
use crate::package_bonsai_ane::drafter_encoder::{
    SELECTOR_CODEBOOKS_FILE_NAME, SourceDrafterConfig, package_selector_codebooks,
    read_drafter_package_weights, verify_drafter_placement,
};
use crate::qwen_ane_packaging_common::{
    PackageCompileOptions, compile_package_and_optionally_verify, next_cli_flag_value,
    parse_positive_usize_flag,
};

const USAGE: &str = "usage: cargo xtask package-qwen-ane-drafter --source DIRECTORY --output DIRECTORY [--encoding lut4|lut6|int8|fp16] [--rows-per-table 32] [--compile-for-host] [--verify-placement]";
const DRAFTER_COMPILED_FILE_NAME: &str = "drafter.mlmodelc";
const DRAFTER_MANIFEST_FILE_NAME: &str = "astronomical-ane-drafter.json";
const BYTES_PER_MEBIBYTE: f64 = 1_048_576.0;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PackageQwenAneDrafterArguments {
    source_directory: PathBuf,
    output_directory: PathBuf,
    encoding: DrafterWeightEncoding,
    compile_for_host: bool,
    verify_placement: bool,
}

/// Entry point for `cargo xtask package-qwen-ane-drafter`.
pub fn run(raw_arguments: &[String]) -> Result<(), String> {
    let args = parse_arguments(raw_arguments)?;
    package_qwen_ane_drafter(&args)
}

struct RawDrafterOptions {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    encoding_name: String,
    rows_per_table: usize,
    compile_for_host: bool,
    verify_placement: bool,
}

fn parse_arguments(raw_arguments: &[String]) -> Result<PackageQwenAneDrafterArguments, String> {
    let mut raw = RawDrafterOptions {
        source_directory: None,
        output_directory: None,
        encoding_name: "lut4".to_owned(),
        rows_per_table: DEFAULT_LUT_ROWS_PER_TABLE,
        compile_for_host: false,
        verify_placement: false,
    };
    let mut index = 0;
    while index < raw_arguments.len() {
        apply_drafter_flag(raw_arguments, &mut index, &mut raw)?;
        index += 1;
    }
    finalize_drafter_arguments(raw)
}

fn apply_drafter_flag(
    raw_arguments: &[String],
    index: &mut usize,
    raw: &mut RawDrafterOptions,
) -> Result<(), String> {
    match raw_arguments[*index].as_str() {
        "--source" => {
            raw.source_directory = Some(PathBuf::from(next_cli_flag_value(
                raw_arguments,
                index,
                "--source",
                USAGE,
            )?));
        }
        "--output" => {
            raw.output_directory = Some(PathBuf::from(next_cli_flag_value(
                raw_arguments,
                index,
                "--output",
                USAGE,
            )?));
        }
        "--encoding" => {
            raw.encoding_name = next_cli_flag_value(raw_arguments, index, "--encoding", USAGE)?;
        }
        "--rows-per-table" => {
            let value = next_cli_flag_value(raw_arguments, index, "--rows-per-table", USAGE)?;
            raw.rows_per_table = parse_positive_usize_flag(&value, "--rows-per-table")?;
        }
        "--compile-for-host" => raw.compile_for_host = true,
        "--verify-placement" => raw.verify_placement = true,
        "--help" | "-h" => return Err(USAGE.to_owned()),
        other => return Err(format!("unknown flag `{other}`\n{USAGE}")),
    }
    Ok(())
}

fn finalize_drafter_arguments(
    raw: RawDrafterOptions,
) -> Result<PackageQwenAneDrafterArguments, String> {
    let source_directory = raw
        .source_directory
        .ok_or_else(|| format!("missing required --source\n{USAGE}"))?;
    let output_directory = raw
        .output_directory
        .ok_or_else(|| format!("missing required --output\n{USAGE}"))?;
    if source_directory == output_directory {
        return Err("--source and --output must be distinct directories".to_owned());
    }
    let encoding = match raw.encoding_name.as_str() {
        "lut4" => DrafterWeightEncoding::Lut4OutputGroup {
            rows_per_table: raw.rows_per_table,
        },
        "lut6" => DrafterWeightEncoding::Lut6OutputGroup {
            rows_per_table: raw.rows_per_table,
        },
        "int8" => DrafterWeightEncoding::SymmetricInt8,
        "fp16" => DrafterWeightEncoding::Fp16,
        other => {
            return Err(format!(
                "unsupported --encoding `{other}` (expected lut4, lut6, int8, or fp16)"
            ));
        }
    };
    Ok(PackageQwenAneDrafterArguments {
        source_directory,
        output_directory,
        encoding,
        compile_for_host: raw.compile_for_host,
        verify_placement: raw.verify_placement,
    })
}

fn package_qwen_ane_drafter(args: &PackageQwenAneDrafterArguments) -> Result<(), String> {
    let started = Instant::now();
    fs::create_dir_all(&args.output_directory).map_err(|error| {
        format!(
            "failed to create drafter output directory {}: {error}",
            args.output_directory.display()
        )
    })?;

    let drafter_config = SourceDrafterConfig::read_standalone(&args.source_directory)?;
    let shape = drafter_config.to_drafter_shape();
    println!(
        "[package-qwen-ane-drafter] stage=read-weights layers={} hidden={} intermediate={} block_size={} encoding={:?}",
        shape.layer_count(),
        shape.hidden_size,
        shape.intermediate_size,
        shape.block_size,
        args.encoding
    );
    let mut checkpoint = SourceCheckpoint::open(&args.source_directory)?;
    let weights = read_drafter_package_weights(&mut checkpoint, &drafter_config, &shape)?;

    println!(
        "[package-qwen-ane-drafter] stage=build-mil-package elapsed={:.1}s",
        started.elapsed().as_secs_f64()
    );
    let (_, package_contents) = build_dflash_drafter_package(&shape, &weights, args.encoding)
        .map_err(|error| format!("failed to build ANE DFlash2 drafter MIL package: {error}"))?;
    let package_path = write_named_ml_package(&args.output_directory, "drafter", &package_contents)
        .map_err(|error| format!("failed to write drafter.mlpackage: {error}"))?;

    let selector_codebooks_file = if let Some(rank) = drafter_config.selector_rank {
        println!(
            "[package-qwen-ane-drafter] stage=quantize-selector-codebooks vocab={} rank={} elapsed={:.1}s",
            drafter_config.vocabulary_size,
            rank,
            started.elapsed().as_secs_f64()
        );
        package_selector_codebooks(
            &mut checkpoint,
            drafter_config.vocabulary_size,
            rank,
            &args.output_directory.join(SELECTOR_CODEBOOKS_FILE_NAME),
        )?;
        Some(SELECTOR_CODEBOOKS_FILE_NAME.to_owned())
    } else {
        None
    };

    let manifest = drafter_config.to_manifest(selector_codebooks_file);
    let _compiled = compile_package_and_optionally_verify(
        PackageCompileOptions {
            tool_tag: "package-qwen-ane-drafter",
            output_directory: &args.output_directory,
            package_path: &package_path,
            compiled_file_name: DRAFTER_COMPILED_FILE_NAME,
            compile_for_host: args.compile_for_host,
            verify_placement: args.verify_placement,
            started,
        },
        |_compiled_path| verify_drafter_placement(&args.output_directory, &manifest, started),
    )?;

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| format!("failed to serialize {DRAFTER_MANIFEST_FILE_NAME}: {error}"))?;
    fs::write(
        args.output_directory.join(DRAFTER_MANIFEST_FILE_NAME),
        manifest_bytes,
    )
    .map_err(|error| format!("failed to write {DRAFTER_MANIFEST_FILE_NAME}: {error}"))?;

    let weight_mib = package_contents.weight_blob_file.len() as f64 / BYTES_PER_MEBIBYTE;
    println!(
        "[package-qwen-ane-drafter] status=done elapsed={:.1}s drafter_weights_mib={:.1}",
        started.elapsed().as_secs_f64(),
        weight_mib
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_arguments;
    use neural_engine::documents::dflash_drafter::DrafterWeightEncoding;

    #[test]
    fn should_parse_qwen_ane_drafter_arguments_and_reject_invalid_flags() {
        let parsed = parse_arguments(&[
            "--source".to_owned(),
            "in_dir".to_owned(),
            "--output".to_owned(),
            "out_dir".to_owned(),
            "--encoding".to_owned(),
            "lut4".to_owned(),
            "--rows-per-table".to_owned(),
            "16".to_owned(),
        ])
        .expect("valid args");
        assert_eq!(
            parsed.encoding,
            DrafterWeightEncoding::Lut4OutputGroup { rows_per_table: 16 }
        );
        assert!(!parsed.compile_for_host);

        assert!(parse_arguments(&["--source".to_owned(), "a".to_owned()]).is_err());
        assert!(
            parse_arguments(&[
                "--source".to_owned(),
                "same".to_owned(),
                "--output".to_owned(),
                "same".to_owned()
            ])
            .is_err()
        );
        assert!(
            parse_arguments(&[
                "--source".to_owned(),
                "a".to_owned(),
                "--output".to_owned(),
                "b".to_owned(),
                "--encoding".to_owned(),
                "invalid".to_owned()
            ])
            .is_err()
        );
    }
}
