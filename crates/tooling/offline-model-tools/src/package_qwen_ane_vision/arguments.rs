//! Argument parsing for `cargo xtask package-qwen-ane-vision`.

use std::path::PathBuf;

use model_discovery::families::qwen4_hybrid::{
    DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS, QwenAneVisionAttentionTiling,
    QwenAneVisionWeightEncoding,
};
use neural_engine::documents::vision_tower_projection::DEFAULT_VISION_CONTRACTION_PART_WIDTH;

use crate::qwen_ane_packaging_common::{next_cli_flag_value, parse_positive_usize_flag};

const USAGE: &str = "usage: cargo xtask package-qwen-ane-vision --source DIRECTORY --output DIRECTORY [--encoding fp16|dyn-w8|fp16-attn-dyn-w8-mlp|lut4|fp16-attn-lut4-mlp] [--buckets 256,576,1024,2304,4096] [--tiling split-head-query-tiled|query-tiled|adaptive|split-head|untiled] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement]";

/// Parsed CLI options for `package-qwen-ane-vision`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageQwenAneVisionArguments {
    pub(crate) source_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) weight_encoding: QwenAneVisionWeightEncoding,
    pub(crate) patch_buckets: Vec<usize>,
    pub(crate) attention_tiling: QwenAneVisionAttentionTiling,
    pub(crate) contraction_part_width: usize,
    pub(crate) compile_for_host: bool,
    pub(crate) verify_placement: bool,
}

struct RawPackageOptions {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    weight_encoding: QwenAneVisionWeightEncoding,
    patch_buckets: Vec<usize>,
    attention_tiling: QwenAneVisionAttentionTiling,
    contraction_part_width: usize,
    compile_for_host: bool,
    verify_placement: bool,
}

impl Default for RawPackageOptions {
    fn default() -> Self {
        // Real Apple Silicon Qwen4-35B-A3B vision measurements (#3660, #3799):
        // - Dense FP16 holds 0.9905-0.9991 cosine across all 5 buckets (256..4096)
        //   with zero non-finite values, runs natively on M1-M6 without net disk
        //   growth, and avoids the 27-block quantization drift of DynW8 (0.947-0.976).
        // - SplitHead4dQueryTiled (tile = 2,048 with contiguous-D [P, D] Q/K) runs
        //   1.19x-1.21x faster at 1,024p (141.6-147.1 ms), 1.44x faster at 2,304p
        //   (456.5-459.4 ms), and 1.53x faster at 4,096p (1,299.5 ms vs 1,984.8 ms,
        //   off_ane = 0, cos = 0.9905-0.9990 vs MLX GPU BF16) on full 27-block weights.
        Self {
            source_directory: None,
            output_directory: None,
            weight_encoding: QwenAneVisionWeightEncoding::Fp16,
            patch_buckets: DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS.to_vec(),
            attention_tiling: QwenAneVisionAttentionTiling::SplitHead4dQueryTiled,
            contraction_part_width: DEFAULT_VISION_CONTRACTION_PART_WIDTH,
            compile_for_host: false,
            verify_placement: false,
        }
    }
}

impl PackageQwenAneVisionArguments {
    pub(crate) fn parse(raw_arguments: &[String]) -> Result<Self, String> {
        let mut options = RawPackageOptions::default();
        let mut argument_index = 0;
        while argument_index < raw_arguments.len() {
            apply_flag(raw_arguments, &mut argument_index, &mut options)?;
            argument_index += 1;
        }
        finalize_options(options)
    }
}

fn apply_flag(
    raw_arguments: &[String],
    argument_index: &mut usize,
    options: &mut RawPackageOptions,
) -> Result<(), String> {
    let flag = raw_arguments[*argument_index].as_str();
    if apply_path_or_toggle_flag(flag, raw_arguments, argument_index, options)? {
        return Ok(());
    }
    apply_build_option_flag(flag, raw_arguments, argument_index, options)
}

fn apply_path_or_toggle_flag(
    flag: &str,
    raw_arguments: &[String],
    argument_index: &mut usize,
    options: &mut RawPackageOptions,
) -> Result<bool, String> {
    match flag {
        "--source" => {
            options.source_directory = Some(PathBuf::from(next_value(
                raw_arguments,
                argument_index,
                "--source",
            )?));
        }
        "--output" => {
            options.output_directory = Some(PathBuf::from(next_value(
                raw_arguments,
                argument_index,
                "--output",
            )?));
        }
        "--compile-for-host" => options.compile_for_host = true,
        "--verify-placement" => options.verify_placement = true,
        "--help" | "-h" => return Err(USAGE.to_owned()),
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_build_option_flag(
    flag: &str,
    raw_arguments: &[String],
    argument_index: &mut usize,
    options: &mut RawPackageOptions,
) -> Result<(), String> {
    match flag {
        "--encoding" => {
            options.weight_encoding =
                parse_encoding(&next_value(raw_arguments, argument_index, "--encoding")?)?;
        }
        "--buckets" => {
            options.patch_buckets =
                parse_patch_buckets(&next_value(raw_arguments, argument_index, "--buckets")?)?;
        }
        "--tiling" => {
            options.attention_tiling =
                parse_tiling(&next_value(raw_arguments, argument_index, "--tiling")?)?;
        }
        "--contraction-part-width" => {
            let raw = next_value(raw_arguments, argument_index, "--contraction-part-width")?;
            options.contraction_part_width =
                parse_positive_usize_flag(&raw, "--contraction-part-width")?;
        }
        unknown_flag => return Err(format!("unknown flag `{unknown_flag}`\n{USAGE}")),
    }
    Ok(())
}

fn finalize_options(options: RawPackageOptions) -> Result<PackageQwenAneVisionArguments, String> {
    let source_directory = options
        .source_directory
        .ok_or_else(|| format!("missing required --source\n{USAGE}"))?;
    let output_directory = options
        .output_directory
        .ok_or_else(|| format!("missing required --output\n{USAGE}"))?;
    if source_directory == output_directory {
        return Err("--source and --output must be distinct directories".to_owned());
    }
    Ok(PackageQwenAneVisionArguments {
        source_directory,
        output_directory,
        weight_encoding: options.weight_encoding,
        patch_buckets: options.patch_buckets,
        attention_tiling: options.attention_tiling,
        contraction_part_width: options.contraction_part_width,
        compile_for_host: options.compile_for_host,
        verify_placement: options.verify_placement,
    })
}

fn next_value(arguments: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    next_cli_flag_value(arguments, index, flag, USAGE)
}

fn parse_encoding(raw: &str) -> Result<QwenAneVisionWeightEncoding, String> {
    match raw {
        "fp16" => Ok(QwenAneVisionWeightEncoding::Fp16),
        "dyn-w8" | "dyn_w8" | "w8a8" => Ok(QwenAneVisionWeightEncoding::DynW8),
        "fp16-attn-dyn-w8-mlp" | "fp16_attn_dyn_w8_mlp" => {
            Ok(QwenAneVisionWeightEncoding::Fp16AttnDynW8Mlp)
        }
        "lut4" => Ok(QwenAneVisionWeightEncoding::Lut4),
        "fp16-attn-lut4-mlp" | "fp16_attn_lut4_mlp" => {
            Ok(QwenAneVisionWeightEncoding::Fp16AttnLut4Mlp)
        }
        other => Err(format!(
            "unsupported --encoding `{other}` (expected fp16, dyn-w8, fp16-attn-dyn-w8-mlp, lut4, or fp16-attn-lut4-mlp)"
        )),
    }
}

fn parse_tiling(raw: &str) -> Result<QwenAneVisionAttentionTiling, String> {
    match raw {
        "adaptive" | "adaptive-sram" => Ok(QwenAneVisionAttentionTiling::AdaptiveSram),
        "query-tiled" => Ok(QwenAneVisionAttentionTiling::QueryTiled),
        "split-head" | "split-head-4d" => Ok(QwenAneVisionAttentionTiling::SplitHead4d),
        "split-head-query-tiled" | "split-head-4d-query-tiled" => {
            Ok(QwenAneVisionAttentionTiling::SplitHead4dQueryTiled)
        }
        "untiled" => Ok(QwenAneVisionAttentionTiling::Untiled),
        other => Err(format!(
            "unsupported --tiling `{other}` (expected split-head-query-tiled, query-tiled, adaptive, split-head, or untiled)"
        )),
    }
}

fn parse_patch_buckets(raw: &str) -> Result<Vec<usize>, String> {
    let mut buckets = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return Err("--buckets contains an empty entry".to_owned());
        }
        buckets.push(parse_positive_usize_flag(trimmed, "--buckets")?);
    }
    if buckets.is_empty() {
        return Err("--buckets must declare at least one positive patch count".to_owned());
    }
    buckets.sort_unstable();
    buckets.dedup();
    Ok(buckets)
}
