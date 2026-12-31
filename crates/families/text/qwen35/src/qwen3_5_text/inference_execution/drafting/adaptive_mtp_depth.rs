//! Thin re-export of `text_generation::speculative::adaptive_mtp_depth` with
//! seed conversions to `qwen-backbone`'s `MtpDepthLatencySeed`.

pub(in crate::qwen3_5_text) use text_generation::speculative::adaptive_mtp_depth::{
    AdaptiveMtpDepthController, MtpDepthLatencySeed as SharedMtpDepthLatencySeed,
};

use crate::qwen3_5_text::model::reply_stage_tally::MtpDepthLatencySeed as BackboneMtpDepthLatencySeed;

pub(in crate::qwen3_5_text) fn seed_from_backbone(
    seed: &BackboneMtpDepthLatencySeed,
) -> SharedMtpDepthLatencySeed {
    SharedMtpDepthLatencySeed {
        ordinary_step_durations_ms: seed.ordinary_step_durations_ms.clone(),
        per_depth_durations_ms: seed.per_depth_durations_ms.clone(),
        preferred_depth: seed.preferred_depth,
    }
}

pub(in crate::qwen3_5_text) fn seed_to_backbone(
    seed: SharedMtpDepthLatencySeed,
) -> BackboneMtpDepthLatencySeed {
    BackboneMtpDepthLatencySeed {
        ordinary_step_durations_ms: seed.ordinary_step_durations_ms,
        per_depth_durations_ms: seed.per_depth_durations_ms,
        preferred_depth: seed.preferred_depth,
    }
}
