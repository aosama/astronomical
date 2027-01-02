//! Argument parsing for `cargo xtask package-qwen-ane-vision`.

use crate::qwen_ane_packaging_common::PackageAneVisionArguments;

const USAGE: &str = "usage: cargo xtask package-qwen-ane-vision --source DIRECTORY --output DIRECTORY [--encoding fp16|dyn-w8|fp16-attn-dyn-w8-mlp|lut4|fp16-attn-lut4-mlp] [--buckets 256,576,1024,2304,4096] [--tiling split-head-query-tiled|query-tiled|adaptive|split-head|untiled] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement]";

pub(crate) type PackageQwenAneVisionArguments = PackageAneVisionArguments;

pub(crate) fn parse_qwen_ane_vision_arguments(
    raw_arguments: &[String],
) -> Result<PackageQwenAneVisionArguments, String> {
    PackageAneVisionArguments::parse(raw_arguments, USAGE, true)
}
