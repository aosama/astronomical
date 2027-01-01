//! Model-scoped pure-ANE DFlash2 drafter state (`drafter.mlmodelc` + host Q8
//! `selector_codebooks.bin`) and manifest-to-shape conversion.

use std::path::{Path, PathBuf};

use engine_core::speculative_decoding::dflash_drafter::HostQ8Codebook;
use model_discovery::families::bonsai_ane::{
    BonsaiAneDrafterAttentionKind, BonsaiAneDrafterManifest,
};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use neural_engine::decoder_run::dflash_selector_codebooks::read_selector_codebooks_file;
use neural_engine::documents::dflash_drafter::{DFlashDrafterShape, DrafterLayerAttentionKind};

use crate::dflash_chain_verification::HostSelectorCodebooks;
use crate::dflash_speculation::AneSpeculationError;

/// Converts a manifest's drafter entry into the `neural-engine` shape descriptor.
#[must_use]
pub fn drafter_shape_from_manifest(drafter: &BonsaiAneDrafterManifest) -> DFlashDrafterShape {
    DFlashDrafterShape {
        hidden_size: drafter.hidden_channels,
        intermediate_size: drafter.intermediate_channels,
        attention_head_count: drafter.attention_heads,
        key_value_head_count: drafter.key_value_heads,
        head_dimension: drafter.head_dimension,
        block_size: drafter.block_size,
        target_tap_count: drafter.target_layer_ids.len(),
        sliding_window: drafter.sliding_window,
        kv_slot_count: drafter.kv_slot_count,
        ingest_context_width: drafter.ingest_context_width,
        layer_attention: drafter
            .layer_attention
            .iter()
            .map(|kind| match kind {
                BonsaiAneDrafterAttentionKind::SlidingWindow => {
                    DrafterLayerAttentionKind::SlidingWindow
                }
                BonsaiAneDrafterAttentionKind::Full => DrafterLayerAttentionKind::Full,
            })
            .collect(),
        block_is_causal: drafter.block_is_causal,
        conv_kernel_size: drafter.conv_kernel_size,
        conv_group_size: drafter.conv_group_size,
        selector_rank: drafter.selector_rank,
        rms_norm_epsilon: drafter.rms_norm_epsilon,
        rope_theta: drafter.rope_theta,
    }
}

/// Model-scoped DFlash2 drafter handle held by `LoadedBonsaiAneModel`.
///
/// Defers loading `drafter.mlmodelc` and `selector_codebooks.bin` until
/// background warmup finishes or the first neural speculative decode round runs.
pub struct BonsaiAneDrafterState {
    pub(crate) bundle_directory: PathBuf,
    pub(crate) manifest: BonsaiAneDrafterManifest,
    pub(crate) runner: Option<DFlashDrafterRunner>,
    pub(crate) codebooks: Option<HostSelectorCodebooks>,
    pub(crate) block_embeddings_scratch: Vec<u16>,
}

impl BonsaiAneDrafterState {
    #[must_use]
    pub fn open(bundle_directory: &Path, manifest: BonsaiAneDrafterManifest) -> Self {
        let block_buf_len = manifest.hidden_channels * manifest.block_size;
        Self {
            bundle_directory: bundle_directory.to_path_buf(),
            manifest,
            runner: None,
            codebooks: None,
            block_embeddings_scratch: vec![0_u16; block_buf_len],
        }
    }

    #[must_use]
    pub fn manifest(&self) -> &BonsaiAneDrafterManifest {
        &self.manifest
    }

    #[must_use]
    pub(crate) fn is_runner_loaded(&self) -> bool {
        self.runner.is_some()
    }

    #[must_use]
    pub(crate) fn runner_load_target(&self) -> (PathBuf, DFlashDrafterShape) {
        (
            self.bundle_directory.join(&self.manifest.drafter_file),
            drafter_shape_from_manifest(&self.manifest),
        )
    }

    /// Rewinds the resident drafter KV buffer to `restored_prefix_tokens` when
    /// it already holds a valid window covering `[0 .. restored_prefix_tokens.len())`.
    #[must_use]
    pub(crate) fn rewind_to_restored_prefix(&mut self, restored_prefix_tokens: &[u32]) -> bool {
        if restored_prefix_tokens.is_empty() {
            return false;
        }
        self.runner
            .as_mut()
            .is_some_and(|runner| runner.rewind_to_matching_prefix(restored_prefix_tokens))
    }

    /// Installs a pre-loaded [`DFlashDrafterRunner`] and ensures host Q8
    /// `selector_codebooks.bin` is loaded so the first decode round never
    /// blocks on Core ML specialization.
    pub(crate) fn install_loaded_runner(
        &mut self,
        runner: DFlashDrafterRunner,
    ) -> Result<(), AneSpeculationError> {
        self.runner = Some(runner);
        self.ensure_codebooks_loaded()
    }

    /// Ensures `drafter.mlmodelc` and optional `selector_codebooks.bin` are resident.
    pub fn ensure_loaded(&mut self) -> Result<(), AneSpeculationError> {
        if self.runner.is_none() {
            let (model_path, shape) = self.runner_load_target();
            let runner = DFlashDrafterRunner::load(
                &model_path,
                shape,
                CoreMlComputeUnits::CpuAndNeuralEngine,
            )?;
            self.runner = Some(runner);
        }
        self.ensure_codebooks_loaded()
    }

    fn ensure_codebooks_loaded(&mut self) -> Result<(), AneSpeculationError> {
        if self.codebooks.is_none()
            && let Some(codebooks_file) = &self.manifest.selector_codebooks_file
        {
            let loaded = read_selector_codebooks_file(&self.bundle_directory.join(codebooks_file))?;
            let predecessor = HostQ8Codebook::from_parts(
                loaded.predecessor_words,
                loaded.predecessor_scales_f32,
                loaded.predecessor_biases_f32,
                loaded.vocabulary_size,
                loaded.rank,
            )
            .ok_or(AneSpeculationError::InvalidCodebookParts)?;
            let successor = HostQ8Codebook::from_parts(
                loaded.successor_words,
                loaded.successor_scales_f32,
                loaded.successor_biases_f32,
                loaded.vocabulary_size,
                loaded.rank,
            )
            .ok_or(AneSpeculationError::InvalidCodebookParts)?;
            self.codebooks = Some(HostSelectorCodebooks {
                predecessor,
                successor,
            });
        }
        Ok(())
    }
}
