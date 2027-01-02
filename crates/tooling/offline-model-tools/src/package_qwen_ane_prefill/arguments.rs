//! Argument parsing for `cargo xtask package-qwen-ane-prefill`.

use std::path::PathBuf;

use model_discovery::families::qwen4_hybrid::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, QwenAnePrefillWeightEncoding,
};
use neural_engine::documents::w8a8_linear_projection::DEFAULT_CONTRACTION_PART_WIDTH;

use crate::qwen_ane_packaging_common::{next_cli_flag_value, parse_positive_usize_flag};

const USAGE: &str = "usage: cargo xtask package-qwen-ane-prefill --source DIRECTORY (--output DIRECTORY | --in-place) [--slices mixer-out|shared-expert|attn-gate|attn-in|dual-engine|all] [--encoding pre-scaled-w8a8|dyn-w8|fp16] [--tile-tokens 512] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement]";

/// Which ANE text-prefill slices `package-qwen-ane-prefill` exports (#3661, #3662).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillSliceSelection {
    pub(crate) mixer_out: bool,
    pub(crate) shared_expert: bool,
    pub(crate) attn_gate: bool,
    pub(crate) attn_in: bool,
}

impl Default for PrefillSliceSelection {
    fn default() -> Self {
        Self {
            mixer_out: true,
            shared_expert: false,
            attn_gate: false,
            attn_in: false,
        }
    }
}

impl PrefillSliceSelection {
    pub(crate) const fn dual_engine() -> Self {
        // `attn_in.mlpackage` (40L heterogeneous `[qkv;b;a;z]` + `[q;k;v]`)
        // paired with `shared_expert.mlpackage` (40L FP16) fills the 80-slot
        // Dual-Engine Pipelined Overlap budget while already containing all 40
        // output gates (`in_proj_z` / `q_gate`), saving ~340 MB vs bundling a
        // separate `in_proj_z.mlpackage`.
        Self {
            mixer_out: false,
            shared_expert: true,
            attn_gate: false,
            attn_in: true,
        }
    }

    pub(crate) const fn all() -> Self {
        Self {
            mixer_out: true,
            shared_expert: true,
            attn_gate: true,
            attn_in: true,
        }
    }
}

/// Parsed CLI options for `package-qwen-ane-prefill`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageQwenAnePrefillArguments {
    pub(crate) source_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) in_place: bool,
    pub(crate) slices: PrefillSliceSelection,
    pub(crate) weight_encoding: QwenAnePrefillWeightEncoding,
    pub(crate) tile_token_count: usize,
    pub(crate) contraction_part_width: usize,
    pub(crate) compile_for_host: bool,
    pub(crate) verify_placement: bool,
}

struct RawPrefillOptions {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    in_place: bool,
    slices: PrefillSliceSelection,
    weight_encoding: QwenAnePrefillWeightEncoding,
    tile_token_count: usize,
    contraction_part_width: usize,
    compile_for_host: bool,
    verify_placement: bool,
}

impl Default for RawPrefillOptions {
    fn default() -> Self {
        // Real Apple M5 Pro 40-layer Qwen4-35B-A3B benchmark (#3661, #3662):
        // - PreScaledW8A8 at T=512 hits 0 ops off ANE and 32/32 exact greedy argmax.
        Self {
            source_directory: None,
            output_directory: None,
            in_place: false,
            slices: PrefillSliceSelection::default(),
            weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
            tile_token_count: DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS,
            contraction_part_width: DEFAULT_CONTRACTION_PART_WIDTH,
            compile_for_host: false,
            verify_placement: false,
        }
    }
}

impl PackageQwenAnePrefillArguments {
    pub(crate) fn parse(raw_arguments: &[String]) -> Result<Self, String> {
        let mut options = RawPrefillOptions::default();
        let mut argument_index = 0;
        while argument_index < raw_arguments.len() {
            apply_prefill_flag(raw_arguments, &mut argument_index, &mut options)?;
            argument_index += 1;
        }
        finalize_prefill_options(options)
    }
}

fn apply_prefill_flag(
    raw_arguments: &[String],
    argument_index: &mut usize,
    options: &mut RawPrefillOptions,
) -> Result<(), String> {
    match raw_arguments[*argument_index].as_str() {
        "--in-place" => options.in_place = true,
        "--compile-for-host" => options.compile_for_host = true,
        "--verify-placement" => options.verify_placement = true,
        "--help" | "-h" => return Err(USAGE.to_owned()),
        flag => apply_prefill_value_flag(flag, raw_arguments, argument_index, options)?,
    }
    Ok(())
}

fn apply_prefill_value_flag(
    flag: &str,
    raw_arguments: &[String],
    argument_index: &mut usize,
    options: &mut RawPrefillOptions,
) -> Result<(), String> {
    if !matches!(
        flag,
        "--source"
            | "--output"
            | "--slices"
            | "--encoding"
            | "--tile-tokens"
            | "--contraction-part-width"
    ) {
        return Err(format!("unknown flag `{flag}`\n{USAGE}"));
    }
    let raw = next_cli_flag_value(raw_arguments, argument_index, flag, USAGE)?;
    match flag {
        "--source" => options.source_directory = Some(PathBuf::from(raw)),
        "--output" => options.output_directory = Some(PathBuf::from(raw)),
        "--slices" => options.slices = parse_slice_selection(&raw)?,
        "--encoding" => options.weight_encoding = parse_prefill_encoding(&raw)?,
        "--tile-tokens" => options.tile_token_count = parse_aligned_tile_tokens(&raw)?,
        "--contraction-part-width" => {
            options.contraction_part_width =
                parse_positive_usize_flag(&raw, "--contraction-part-width")?;
        }
        _ => unreachable!("checked flag whitelist above"),
    }
    Ok(())
}

fn parse_aligned_tile_tokens(raw: &str) -> Result<usize, String> {
    let parsed = parse_positive_usize_flag(raw, "--tile-tokens")?;
    if !parsed.is_multiple_of(32) {
        return Err(format!(
            "--tile-tokens must be a multiple of 32 for 64-byte IOSurface alignment, got {parsed}"
        ));
    }
    Ok(parsed)
}

fn finalize_prefill_options(
    options: RawPrefillOptions,
) -> Result<PackageQwenAnePrefillArguments, String> {
    let source_directory = options
        .source_directory
        .ok_or_else(|| format!("missing required --source\n{USAGE}"))?;
    let output_directory = if options.in_place {
        if options.output_directory.is_some() {
            return Err("pass either --output DIRECTORY or --in-place, not both".to_owned());
        }
        source_directory.clone()
    } else {
        let output = options
            .output_directory
            .ok_or_else(|| format!("missing required --output or --in-place\n{USAGE}"))?;
        if output == source_directory {
            return Err(
                "--output matches --source; pass --in-place explicitly to add the sidecar in place"
                    .to_owned(),
            );
        }
        output
    };
    Ok(PackageQwenAnePrefillArguments {
        source_directory,
        output_directory,
        in_place: options.in_place,
        slices: options.slices,
        weight_encoding: options.weight_encoding,
        tile_token_count: options.tile_token_count,
        contraction_part_width: options.contraction_part_width,
        compile_for_host: options.compile_for_host,
        verify_placement: options.verify_placement,
    })
}

fn parse_slice_selection(raw: &str) -> Result<PrefillSliceSelection, String> {
    let mut selection = PrefillSliceSelection {
        mixer_out: false,
        shared_expert: false,
        attn_gate: false,
        attn_in: false,
    };
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match part {
            "mixer-out" | "mixer_out" => selection.mixer_out = true,
            "shared-expert" | "shared_expert" => selection.shared_expert = true,
            "attn-gate" | "attn_gate" | "in-proj-z" | "in_proj_z" => selection.attn_gate = true,
            "attn-in" | "attn_in" => selection.attn_in = true,
            "dual-engine" | "dual_engine" => {
                let dual = PrefillSliceSelection::dual_engine();
                selection.shared_expert |= dual.shared_expert;
                selection.attn_gate |= dual.attn_gate;
                selection.attn_in |= dual.attn_in;
            }
            "all" => return Ok(PrefillSliceSelection::all()),
            other => {
                return Err(format!(
                    "unsupported --slices entry `{other}` (expected mixer-out, shared-expert, attn-gate, attn-in, dual-engine, or all)"
                ));
            }
        }
    }
    if !selection.mixer_out
        && !selection.shared_expert
        && !selection.attn_gate
        && !selection.attn_in
    {
        return Err("at least one slice must be selected via --slices".to_owned());
    }
    Ok(selection)
}

fn parse_prefill_encoding(raw: &str) -> Result<QwenAnePrefillWeightEncoding, String> {
    match raw {
        "pre-scaled-w8a8" | "pre_scaled_w8a8" | "pre-w8" => {
            Ok(QwenAnePrefillWeightEncoding::PreScaledW8A8)
        }
        "dyn-w8" | "dyn_w8" | "w8a8" => Ok(QwenAnePrefillWeightEncoding::DynW8),
        "fp16" => Ok(QwenAnePrefillWeightEncoding::Fp16),
        other => Err(format!(
            "unsupported --encoding `{other}` (expected pre-scaled-w8a8, dyn-w8, or fp16)"
        )),
    }
}
