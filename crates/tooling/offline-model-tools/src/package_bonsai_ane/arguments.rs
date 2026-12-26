//! CLI argument parsing and ANE context-tier validation for
//! `cargo xtask package-bonsai-ane`.

use std::path::PathBuf;

use model_discovery::families::bonsai_ane::BonsaiAneLayerKind;
use neural_engine::documents::decoder_layer::stateful_decoder::{
    DecoderLayerKind, MAX_ANE_FUNCTION_STATE_COUNT, stateful_chunk_state_count,
};
use neural_engine::documents::dflash_drafter::DrafterWeightEncoding;
use neural_engine::weights::shared_lookup_tables::LookupTableBits;

use super::checkpoint_reader::SourceModelConfig;

const USAGE: &str = "usage: cargo xtask package-bonsai-ane --source DIRECTORY --output DIRECTORY [--model-name NAME] [--context-slots N] [--bank-slots N] [--context-tiers N1,N2,...] [--layers-per-chunk N] [--widths 128,32,1] [--lut-bits 8|6|4|3|2] [--factored-lut-scales | --no-factored-lut-scales] [--drafter DIRECTORY | --no-drafter] [--drafter-encoding int8|lut4|lut6] [--drafter-only] [--matmul-hadamard] [--verify-placement]";
/// Default 128K (`131,072`) context window packed into `8,192`-slot SRAM-resident
/// KV banks across 5 progressive tiers (`8K`, `16K`, `32K`, `64K`, `128K`).
const DEFAULT_CONTEXT_SLOTS: usize = 131_072;
/// `8,192` slots keep `[2, 8192, 4, 128]` (16 MiB) SRAM-resident on ANE
/// (`1.37x-1.47x` faster than 16K banks) while packing 128K into 45 states per
/// 12-layer chunk (under Core ML's 64-state ANE function ceiling).
const DEFAULT_BANK_SLOTS: usize = 8_192;
const MAX_ANE_BANK_SLOTS: usize = 16_384;
const DEFAULT_LAYERS_PER_CHUNK: usize = 12;
const DEFAULT_FUNCTION_WIDTHS: [usize; 3] = [128, 32, 1];

/// Lookup-table bit width and scale-factorization choice for packaged decoder
/// and vocabulary projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LutEncodingSpec {
    pub(crate) bits: LookupTableBits,
    pub(crate) factored_scales: bool,
}

/// Parsed arguments for `cargo xtask package-bonsai-ane`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackageBonsaiAneInvocation {
    pub(crate) source_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) model_name: Option<String>,
    pub(crate) context_slots: usize,
    pub(crate) bank_slots: usize,
    pub(crate) context_tiers: Vec<usize>,
    pub(crate) layers_per_chunk: usize,
    pub(crate) function_widths: Vec<usize>,
    pub(crate) lut_bits: LookupTableBits,
    pub(crate) factored_lut_scales: bool,
    pub(crate) drafter_directory: Option<PathBuf>,
    pub(crate) disable_drafter: bool,
    pub(crate) drafter_encoding: DrafterWeightEncoding,
    pub(crate) drafter_only: bool,
    pub(crate) use_matmul_hadamard: bool,
    pub(crate) verify_placement: bool,
}

struct ParsedInvocationBuilder {
    source_directory: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    model_name: Option<String>,
    context_slots: usize,
    explicit_bank_slots: Option<usize>,
    explicit_context_tiers: Option<Vec<usize>>,
    layers_per_chunk: usize,
    function_widths: Vec<usize>,
    lut_bits: LookupTableBits,
    explicit_factored_lut_scales: Option<bool>,
    drafter_directory: Option<PathBuf>,
    disable_drafter: bool,
    drafter_encoding: DrafterWeightEncoding,
    drafter_only: bool,
    use_matmul_hadamard: bool,
    verify_placement: bool,
}

impl ParsedInvocationBuilder {
    fn default_values() -> Self {
        Self {
            source_directory: None,
            output_directory: None,
            model_name: None,
            context_slots: DEFAULT_CONTEXT_SLOTS,
            explicit_bank_slots: None,
            explicit_context_tiers: None,
            layers_per_chunk: DEFAULT_LAYERS_PER_CHUNK,
            function_widths: DEFAULT_FUNCTION_WIDTHS.to_vec(),
            lut_bits: LookupTableBits::Bits8,
            explicit_factored_lut_scales: None,
            drafter_directory: None,
            disable_drafter: false,
            drafter_encoding: DrafterWeightEncoding::SymmetricInt8,
            drafter_only: false,
            use_matmul_hadamard: false,
            verify_placement: false,
        }
    }

    fn apply_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--verify-placement" => self.verify_placement = true,
            "--matmul-hadamard" => self.use_matmul_hadamard = true,
            "--source" => self.source_directory = Some(PathBuf::from(next_value(arg_iter, flag)?)),
            "--output" => self.output_directory = Some(PathBuf::from(next_value(arg_iter, flag)?)),
            "--model-name" => self.model_name = Some(next_value(arg_iter, flag)?.to_owned()),
            other => self.apply_context_flag(other, arg_iter)?,
        }
        Ok(())
    }

    fn apply_context_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--context-slots" => {
                self.context_slots = parse_positive_usize(next_value(arg_iter, flag)?, flag)?
            }
            "--bank-slots" => {
                self.explicit_bank_slots =
                    Some(parse_positive_usize(next_value(arg_iter, flag)?, flag)?)
            }
            "--context-tiers" => {
                self.explicit_context_tiers =
                    Some(parse_context_tiers(next_value(arg_iter, flag)?)?)
            }
            other => self.apply_layout_flag(other, arg_iter)?,
        }
        Ok(())
    }

    fn apply_layout_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--layers-per-chunk" => {
                self.layers_per_chunk = parse_positive_usize(next_value(arg_iter, flag)?, flag)?
            }
            "--widths" => self.function_widths = parse_widths(next_value(arg_iter, flag)?)?,
            "--lut-bits" => self.lut_bits = parse_lut_bits(next_value(arg_iter, flag)?)?,
            "--factored-lut-scales" => self.explicit_factored_lut_scales = Some(true),
            "--no-factored-lut-scales" => self.explicit_factored_lut_scales = Some(false),
            other => self.apply_drafter_flag(other, arg_iter)?,
        }
        Ok(())
    }

    fn apply_drafter_flag(
        &mut self,
        flag: &str,
        arg_iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), String> {
        match flag {
            "--drafter" => {
                self.drafter_directory = Some(PathBuf::from(next_value(arg_iter, flag)?))
            }
            "--no-drafter" => self.disable_drafter = true,
            "--drafter-encoding" => {
                self.drafter_encoding = parse_drafter_encoding(next_value(arg_iter, flag)?)?
            }
            "--drafter-only" => self.drafter_only = true,
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
        Ok(())
    }

    fn build(self) -> Result<PackageBonsaiAneInvocation, String> {
        let Some(source_directory) = self.source_directory else {
            return Err(format!("--source is required\n{USAGE}"));
        };
        let Some(output_directory) = self.output_directory else {
            return Err(format!("--output is required\n{USAGE}"));
        };
        if !self.context_slots.is_multiple_of(32) {
            return Err(format!(
                "--context-slots must be a multiple of 32 for ANE state alignment\n{USAGE}"
            ));
        }
        let bank_slots = self
            .explicit_bank_slots
            .unwrap_or_else(|| self.context_slots.min(DEFAULT_BANK_SLOTS));
        let context_tiers = resolve_and_validate_context_tiers(
            self.context_slots,
            bank_slots,
            self.explicit_context_tiers,
        )?;
        let factored_lut_scales = self.explicit_factored_lut_scales.unwrap_or(matches!(
            self.lut_bits,
            LookupTableBits::Bits2 | LookupTableBits::Bits3
        ));
        Ok(PackageBonsaiAneInvocation {
            source_directory,
            output_directory,
            model_name: self.model_name,
            context_slots: self.context_slots,
            bank_slots,
            context_tiers,
            layers_per_chunk: self.layers_per_chunk,
            function_widths: self.function_widths,
            lut_bits: self.lut_bits,
            factored_lut_scales,
            drafter_directory: self.drafter_directory,
            disable_drafter: self.disable_drafter,
            drafter_encoding: self.drafter_encoding,
            drafter_only: self.drafter_only,
            use_matmul_hadamard: self.use_matmul_hadamard,
            verify_placement: self.verify_placement,
        })
    }
}

impl PackageBonsaiAneInvocation {
    pub(crate) fn parse(arguments: &[String]) -> Result<Self, String> {
        let mut builder = ParsedInvocationBuilder::default_values();
        let mut arg_iter = arguments.iter();
        while let Some(flag) = arg_iter.next() {
            builder.apply_flag(flag.as_str(), &mut arg_iter)?;
        }
        builder.build()
    }

    pub(crate) const fn lut_encoding(&self) -> LutEncodingSpec {
        LutEncodingSpec {
            bits: self.lut_bits,
            factored_scales: self.factored_lut_scales,
        }
    }
}

pub(crate) fn chunk_decoder_layer_kinds(
    manifest_kinds: &[BonsaiAneLayerKind],
) -> Vec<DecoderLayerKind> {
    manifest_kinds
        .iter()
        .map(|kind| match kind {
            BonsaiAneLayerKind::Deltanet => DecoderLayerKind::DeltaNet,
            BonsaiAneLayerKind::Attention => DecoderLayerKind::Attention,
        })
        .collect()
}

pub(crate) fn validate_chunk_ane_state_budget(
    model_config: &SourceModelConfig,
    invocation: &PackageBonsaiAneInvocation,
) -> Result<(), String> {
    let max_archive_banks = (invocation.context_slots / invocation.bank_slots).saturating_sub(1);
    let total_layers = model_config.layer_kinds.len();
    for (chunk_index, first_layer) in (0..total_layers)
        .step_by(invocation.layers_per_chunk)
        .enumerate()
    {
        let last_layer = (first_layer + invocation.layers_per_chunk).min(total_layers);
        let layer_kinds =
            chunk_decoder_layer_kinds(&model_config.layer_kinds[first_layer..last_layer]);
        let state_count =
            stateful_chunk_state_count(&layer_kinds, invocation.bank_slots, max_archive_banks);
        if state_count > MAX_ANE_FUNCTION_STATE_COUNT {
            return Err(format!(
                "chunk_{chunk_index:02} would declare {state_count} MLState buffers at context_slots={} (exceeds ANE per-function ceiling of {MAX_ANE_FUNCTION_STATE_COUNT}); reduce --layers-per-chunk or --context-slots",
                invocation.context_slots
            ));
        }
    }
    Ok(())
}

fn next_value<'args>(
    arg_iter: &mut std::slice::Iter<'args, String>,
    flag: &str,
) -> Result<&'args str, String> {
    arg_iter
        .next()
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value\n{USAGE}"))
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("{flag} expects a positive integer, got {raw:?}\n{USAGE}"))?;
    if parsed == 0 {
        return Err(format!("{flag} must be greater than zero\n{USAGE}"));
    }
    Ok(parsed)
}

fn parse_widths(raw: &str) -> Result<Vec<usize>, String> {
    let mut widths = Vec::new();
    for segment in raw.split(',') {
        let parsed = parse_positive_usize(segment.trim(), "--widths")?;
        if !widths.contains(&parsed) {
            widths.push(parsed);
        }
    }
    widths.sort_by_key(|&width| std::cmp::Reverse(width));
    if !widths.contains(&1) {
        return Err(format!("--widths must include 1\n{USAGE}"));
    }
    Ok(widths)
}

fn parse_lut_bits(raw: &str) -> Result<LookupTableBits, String> {
    match raw {
        "8" => Ok(LookupTableBits::Bits8),
        "6" => Ok(LookupTableBits::Bits6),
        "4" => Ok(LookupTableBits::Bits4),
        "3" => Ok(LookupTableBits::Bits3),
        "2" => Ok(LookupTableBits::Bits2),
        other => Err(format!(
            "--lut-bits must be 8, 6, 4, 3, or 2, got {other:?}\n{USAGE}"
        )),
    }
}

fn parse_drafter_encoding(raw: &str) -> Result<DrafterWeightEncoding, String> {
    match raw {
        "int8" => Ok(DrafterWeightEncoding::SymmetricInt8),
        "lut4" => Ok(DrafterWeightEncoding::Lut4OutputGroup { rows_per_table: 8 }),
        "lut6" => Ok(DrafterWeightEncoding::Lut6OutputGroup { rows_per_table: 8 }),
        other => Err(format!(
            "--drafter-encoding must be int8, lut4, or lut6, got {other:?}\n{USAGE}"
        )),
    }
}

fn parse_context_tiers(raw: &str) -> Result<Vec<usize>, String> {
    let mut tiers = Vec::new();
    for segment in raw.split(',') {
        let parsed = parse_positive_usize(segment.trim(), "--context-tiers")?;
        tiers.push(parsed);
    }
    if tiers.is_empty() {
        return Err(format!(
            "--context-tiers must list at least one tier\n{USAGE}"
        ));
    }
    Ok(tiers)
}

fn resolve_and_validate_context_tiers(
    context_slots: usize,
    bank_slots: usize,
    explicit_tiers: Option<Vec<usize>>,
) -> Result<Vec<usize>, String> {
    if bank_slots == 0 || bank_slots > MAX_ANE_BANK_SLOTS || !bank_slots.is_multiple_of(32) {
        return Err(format!(
            "--bank-slots must be a multiple of 32 in 32..={MAX_ANE_BANK_SLOTS}\n{USAGE}"
        ));
    }
    if !context_slots.is_multiple_of(bank_slots) {
        return Err(format!(
            "--context-slots ({context_slots}) must be an exact multiple of --bank-slots ({bank_slots})\n{USAGE}"
        ));
    }
    let tiers = match explicit_tiers {
        Some(custom) => custom,
        None => default_context_tier_ladder(context_slots, bank_slots),
    };
    if tiers[0] != bank_slots {
        return Err(format!(
            "first context tier ({}) must equal --bank-slots ({bank_slots})\n{USAGE}",
            tiers[0]
        ));
    }
    let mut previous = 0_usize;
    for &tier_slots in &tiers {
        if tier_slots <= previous || !tier_slots.is_multiple_of(bank_slots) {
            return Err(format!(
                "--context-tiers must be strictly ascending multiples of --bank-slots ({bank_slots})\n{USAGE}"
            ));
        }
        previous = tier_slots;
    }
    if previous != context_slots {
        return Err(format!(
            "largest context tier ({previous}) must equal --context-slots ({context_slots})\n{USAGE}"
        ));
    }
    Ok(tiers)
}

/// Builds a power-of-two ascending tier ladder from `bank_slots` up to
/// `context_slots` (e.g. `8192 -> 16384 -> 32768 -> 65536 -> 131072`).
fn default_context_tier_ladder(context_slots: usize, bank_slots: usize) -> Vec<usize> {
    let mut tiers = vec![bank_slots];
    let mut current = bank_slots;
    while current < context_slots {
        let next = current.saturating_mul(2).min(context_slots);
        tiers.push(next);
        current = next;
    }
    tiers
}
