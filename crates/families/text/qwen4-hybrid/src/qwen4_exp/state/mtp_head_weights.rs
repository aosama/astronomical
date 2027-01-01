//! The weights of Flash-Next's and Qwen4-MoE's multi-token-prediction head.
//!
//! The head guesses the token after next from the target's own residual
//! lanes: two projections fuse a token's embedding with the lanes, one more
//! Qwen4 decoder layer (full attention with its indexer, routed experts,
//! hyper-connections) refines them, and a final mixer hands the result to the
//! target's output head.
//!
//! Checkpoints such as `Qwen4-35B-A3B-*-DFLASH2` ship both `drafter/` and
//! `model-mtp.safetensors` (~519 MiB). [`plan_flash_next_mtp_head_load`]
//! captures only the shard index metadata before `ValidatedQwen3_5Artifact` is
//! consumed—opening zero files and allocating zero MLX arrays—so the engine
//! skips `model-mtp.safetensors` completely whenever a paired `DFlash2`
//! drafter binds first.

use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::qwen4_exp_mtp_tensor_spec::MTP_HEAD_TENSOR_PREFIX;
use crate::qwen3_5_core::artifacts::{Qwen3_5ShardIndex, ValidatedQwen3_5Artifact};
use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::flash_next_attachments::FlashNextMtpHeadAttachment;
use crate::qwen3_5_core::model_math::mtp_head_layer_weights::MtpHeadExperts;

use super::super::hyper_connection::HyperConnectionWeights;
use super::flash_next_mtp_head_binding::bind_flash_next_mtp_head_weights;

/// Everything the head owns.
#[derive(Debug)]
pub struct FlashNextMtpHeadWeights {
    /// Norm of a token's embedding before `embedding_projection`.
    pub embedding_norm_scale: MlxArray,
    /// One norm across all of the target's lanes before `lane_projection`.
    pub lane_norm_scale: MlxArray,
    pub embedding_projection: Qwen3_5DenseProjection,
    /// Applied to each lane separately.
    pub lane_projection: Qwen3_5DenseProjection,
    /// The head's decoder layer; its norm fields hold the two
    /// hyper-connection norms, as on a target layer.
    pub layer: Qwen3_5DecoderLayerWeights,
    /// All of the layer's experts.
    pub experts: MtpHeadExperts,
    pub final_norm_scale: MlxArray,
    pub final_mixer: HyperConnectionWeights,
    /// The opened shards, which the lazy arrays above read from.
    pub head_shards: MtpHeadShards,
    /// What the head occupies once a reply drafts with it.
    pub payload_byte_count: u64,
}

/// Zero-I/O plan for binding a Qwen4 / Flash-Next multi-token-prediction head
/// after paired `DFlash2` drafter admission settles.
#[derive(Clone, Debug)]
pub struct DeferredMtpHeadPlan {
    head_shard_file_names: BTreeSet<String>,
    shard_index: Qwen3_5ShardIndex,
}

impl DeferredMtpHeadPlan {
    /// Unique safetensors shard filenames holding `mtp.*` auxiliary tensors.
    #[must_use]
    pub const fn head_shard_file_names(&self) -> &BTreeSet<String> {
        &self.head_shard_file_names
    }

    /// Cloned shard index used to resolve `mtp.*` tensor locations once loaded.
    #[must_use]
    pub const fn shard_index(&self) -> &Qwen3_5ShardIndex {
        &self.shard_index
    }

    /// Opens the planned MTP head shards from `model_directory` and binds
    /// their tensors against `config`.
    pub fn load_from_directory(
        self,
        runtime: &MlxRuntime,
        config: &Qwen3_5Config,
        model_directory: &Path,
    ) -> Result<Option<FlashNextMtpHeadWeights>, TextExecutionError> {
        let mut head_shards = HashMap::with_capacity(self.head_shard_file_names.len());
        for shard_file_name in self.head_shard_file_names {
            let shard_file = std::fs::File::open(model_directory.join(&shard_file_name)).map_err(
                |open_error| TextExecutionError::WeightSourceDescriptor {
                    description: "the Qwen4 multi-token-prediction head's weight file could not be opened",
                    source: open_error,
                },
            )?;
            head_shards.insert(shard_file_name, runtime.load_safetensors(shard_file, None)?);
        }
        bind_flash_next_mtp_head_weights(runtime, config, &self.shard_index, head_shards)
    }
}

/// Captures a zero-I/O [`DeferredMtpHeadPlan`] when `validated_artifact`
/// belongs to a Qwen4 architecture and declares `mtp.*` auxiliary tensors.
#[must_use]
pub fn plan_flash_next_mtp_head_load(
    validated_artifact: &ValidatedQwen3_5Artifact,
) -> Option<DeferredMtpHeadPlan> {
    plan_flash_next_mtp_head_load_from_shard_index(
        validated_artifact.config(),
        validated_artifact.shard_index(),
    )
}

#[must_use]
pub(crate) fn plan_flash_next_mtp_head_load_from_shard_index(
    config: &Qwen3_5Config,
    shard_index: &Qwen3_5ShardIndex,
) -> Option<DeferredMtpHeadPlan> {
    config.qwen4_exp_architecture()?;
    let mut head_shard_file_names = BTreeSet::new();
    for (tensor_name, shard_file_name) in shard_index.auxiliary_tensor_name_to_shard_file_name() {
        if tensor_name.starts_with(MTP_HEAD_TENSOR_PREFIX) {
            head_shard_file_names.insert(shard_file_name.clone());
        }
    }
    if head_shard_file_names.is_empty() {
        return None;
    }
    Some(DeferredMtpHeadPlan {
        head_shard_file_names,
        shard_index: shard_index.clone(),
    })
}

/// Loads the head when the checkpoint ships one; `None` for Qwen 3.5 and
/// for a Qwen4 checkpoint without `mtp.*` tensors. Opens each head shard
/// lazily from `model_directory` so checkpoints whose `mtp.*` tensors share
/// language shards (`Qwen4-35B-A3B-oQ*-mtp`) and checkpoints with a dedicated
/// MTP shard (`Qwen3.8-Flash-Next-4bit-mtp`) bind identically.
pub fn load_flash_next_mtp_head_weights(
    runtime: &MlxRuntime,
    validated_artifact: &ValidatedQwen3_5Artifact,
    model_directory: &Path,
) -> Result<Option<FlashNextMtpHeadWeights>, TextExecutionError> {
    let Some(deferred_plan) = plan_flash_next_mtp_head_load(validated_artifact) else {
        return Ok(None);
    };
    deferred_plan.load_from_directory(runtime, validated_artifact.config(), model_directory)
}

/// The head's shards by file name, as [`DeferredMtpHeadPlan::load_from_directory`] opens them.
pub type MtpHeadShards = HashMap<String, MlxSafetensors>;

impl FlashNextMtpHeadAttachment for FlashNextMtpHeadWeights {
    fn payload_byte_count(&self) -> u64 {
        self.payload_byte_count
    }
}

/// Downcasts an opaque [`FlashNextMtpHeadAttachment`] back to [`FlashNextMtpHeadWeights`].
#[must_use]
pub fn flash_next_mtp_head_weights(
    head: &dyn FlashNextMtpHeadAttachment,
) -> Option<&FlashNextMtpHeadWeights> {
    (head as &dyn Any).downcast_ref::<FlashNextMtpHeadWeights>()
}

#[cfg(test)]
mod mtp_head_weights_tests {
    use std::collections::BTreeSet;

    use qwen_format::artifacts::shard_index_test_support::{
        SYNTHETIC_EMBEDDING_TENSOR_NAME, synthetic_shard_index,
    };

    use crate::qwen3_5_core::frozen_config_test_support::frozen_ornith_1_0_config;
    use crate::qwen3_5_core::qwen4_exp_config_test_support::{
        frozen_flash_next_config, frozen_qwen4_35b_a3b_config,
    };

    use super::plan_flash_next_mtp_head_load_from_shard_index;

    #[test]
    fn should_plan_deferred_mtp_head_shards_without_disk_io_when_mtp_tensors_exist() {
        // Positive: plans dedicated and shared MTP shards purely in memory
        // without accepting a directory path or touching any file on disk.
        let shard_index = synthetic_shard_index(&[
            (SYNTHETIC_EMBEDDING_TENSOR_NAME, "model-00001.safetensors"),
            ("mtp.fc_embedding.weight", "model-mtp.safetensors"),
            ("mtp.fc_hidden.weight", "model-mtp.safetensors"),
            (
                "mtp.pre_fc_norm_embedding.weight",
                "model-00001.safetensors",
            ),
            ("drafter.layers.0.weight", "unopened-drafter.safetensors"),
        ]);

        for config in [frozen_qwen4_35b_a3b_config(), frozen_flash_next_config()] {
            let deferred_plan =
                plan_flash_next_mtp_head_load_from_shard_index(&config, &shard_index)
                    .expect("Qwen4 checkpoints with mtp.* tensors should produce a deferred plan");
            let expected_shards = BTreeSet::from([
                "model-00001.safetensors".to_owned(),
                "model-mtp.safetensors".to_owned(),
            ]);
            assert_eq!(deferred_plan.head_shard_file_names(), &expected_shards);
            assert!(
                deferred_plan
                    .shard_index()
                    .auxiliary_tensor_name_to_shard_file_name()
                    .contains_key("mtp.fc_embedding.weight")
            );
        }
    }

    #[test]
    fn should_return_none_when_no_mtp_auxiliary_tensors_exist_or_prefix_does_not_match() {
        let qwen4_config = frozen_qwen4_35b_a3b_config();

        // Negative: target tensor only, zero auxiliary tensors.
        let target_only_index =
            synthetic_shard_index(&[(SYNTHETIC_EMBEDDING_TENSOR_NAME, "model-00001.safetensors")]);
        assert!(
            plan_flash_next_mtp_head_load_from_shard_index(&qwen4_config, &target_only_index)
                .is_none()
        );

        // Negative & boundary: auxiliary tensors exist, including `mtp_extra.weight`
        // without the `mtp.` dot boundary, so no real `mtp.*` tensor is present.
        let non_mtp_aux_index = synthetic_shard_index(&[
            (SYNTHETIC_EMBEDDING_TENSOR_NAME, "model-00001.safetensors"),
            ("drafter.layers.0.weight", "drafter.safetensors"),
            ("mtp_extra.weight", "not-an-mtp-head.safetensors"),
        ]);
        assert!(
            plan_flash_next_mtp_head_load_from_shard_index(&qwen4_config, &non_mtp_aux_index)
                .is_none()
        );
    }

    #[test]
    fn should_return_none_for_legacy_single_lane_qwen35_even_if_mtp_tensors_are_indexed() {
        let legacy_config = frozen_ornith_1_0_config();
        let shard_index = synthetic_shard_index(&[
            (SYNTHETIC_EMBEDDING_TENSOR_NAME, "model-00001.safetensors"),
            ("mtp.fc_embedding.weight", "model-mtp.safetensors"),
        ]);
        assert!(
            plan_flash_next_mtp_head_load_from_shard_index(&legacy_config, &shard_index).is_none()
        );
    }
}
