//! The engine-owned DFlash drafter runtime, of either generation.
//!
//! Loading is permissive about absence (a library with no drafter runs the
//! classic decode path) and strict about pairing: a drafter is used only when
//! its configuration names this target's layer count, hidden width, and
//! vocabulary, because it borrows the target's embedding, head, and tapped
//! hidden rows. Installing the runtime declares the tree kernels and, on GPUs
//! with M5 matrix units, converts the target's and drafter's dense projections
//! into register order; on Apple GPUs without matrix units (M1–M4), both target
//! and drafter serve from MLX's own quantized layout (issue #2649). Only when
//! even the Metal 3 tree recurrence kernels are unavailable is no runtime
//! installed.

use std::path::{Path, PathBuf};

use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDrafterConfiguration, DFlashDrafterWeights, DFlashDrafterWeightsError, DraftTreeOptions,
    DrafterCheckpointFormat, DrafterCheckpointFormatError, bind_drafter_weights,
    drafter_load_peak_bytes, read_drafter_checkpoint_format,
};
use engine_core::speculative_decoding::drafter_discovery::{
    DrafterDiscoveryError, is_bundled_drafter_directory, paired_drafter_directory,
};
use ipc_protocol::DraftModelLocation;
use model_primitives::PerformanceAttribution;
use runtime_integration::MlxRuntimeError;

use super::draft_round_target::{DraftRoundModel, DrafterRoomDecision};
use super::draft_tree_size::draft_tree_options_for_target;
use crate::execution_error::TextExecutionError;

/// Headroom the drafter load insists on beyond its own weight bytes, so the
/// first verify workspace never starts life squeezed against the ceiling.
const DRAFTER_LOAD_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
const DRAFTER_WEIGHTS_FILE_NAME: &str = "model.safetensors";

/// What looking for and loading a drafter found.
pub enum DraftRuntimeLoadOutcome {
    /// A paired drafter is loaded; boxed because it holds the drafter's weights.
    Loaded(Box<SpeculativeDraftRuntime>),
    /// No drafter in the model's folder or the library pairs with it.
    NoPairedDrafter,
    /// A drafter pairs, but this GPU cannot run the kernels drafting needs.
    KernelsUnavailable,
}

/// `Bundled` when the drafter is one of the model's own drafter folders.
fn drafter_location(target_model_directory: &Path, drafter_directory: &Path) -> DraftModelLocation {
    if is_bundled_drafter_directory(target_model_directory, drafter_directory) {
        DraftModelLocation::Bundled
    } else {
        DraftModelLocation::Library
    }
}

/// The loaded drafter a session drafts with.
pub struct SpeculativeDraftRuntime {
    pub drafter_directory: PathBuf,
    pub drafter_configuration: DFlashDrafterConfiguration,
    pub drafter_weights: DFlashDrafterWeights,
    /// The tree size and search settings, chosen for this target's kind.
    pub tree_options: DraftTreeOptions,
    /// Whether the drafter came from the model's own folder or the library.
    pub drafter_location: DraftModelLocation,
    /// What the drafter's weights hold in memory, when the engine that
    /// hosts it measured that; zero where nobody plans memory around it.
    pub hosted_weight_bytes: u64,
}

/// Printed where a model's accelerators are: the weights themselves say
/// nothing a log line wants.
impl std::fmt::Debug for SpeculativeDraftRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SpeculativeDraftRuntime")
            .field("generation", &self.drafter_configuration.generation)
            .field("tree_node_budget", &self.tree_options.node_budget)
            .field("hosted_weight_bytes", &self.hosted_weight_bytes)
            .finish_non_exhaustive()
    }
}

impl SpeculativeDraftRuntime {
    /// Finds and loads the drafter for `model`, telling apart a library that
    /// holds none that pairs with it from a device that cannot run the Metal
    /// tree kernels drafting needs, because status reports the second as a
    /// drafter installed but unused.
    pub fn load_for_model<Target: DraftRoundModel>(
        model: &mut Target,
        active_memory_limit_bytes: usize,
        target_model_directory: &Path,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<DraftRuntimeLoadOutcome, SpeculativeDraftLoadingError> {
        Self::load_for_model_with_node_budget_override(
            model,
            active_memory_limit_bytes,
            target_model_directory,
            None,
            performance_attribution,
        )
    }

    /// Loads a paired DFlash drafter while applying an optional explicit
    /// `draft_tree_node_budget_override` from the family's execution policy.
    pub fn load_for_model_with_node_budget_override<Target: DraftRoundModel>(
        model: &mut Target,
        active_memory_limit_bytes: usize,
        target_model_directory: &Path,
        node_budget_override: Option<usize>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<DraftRuntimeLoadOutcome, SpeculativeDraftLoadingError> {
        let pairing = model.target_pairing();
        let Some((drafter_directory, drafter_configuration)) =
            paired_drafter_directory(target_model_directory, &pairing)?
        else {
            return Ok(DraftRuntimeLoadOutcome::NoPairedDrafter);
        };
        let drafter_location = drafter_location(target_model_directory, &drafter_directory);
        secure_room_for_the_drafter(
            model,
            active_memory_limit_bytes,
            &drafter_directory,
            &drafter_configuration,
        )?;
        let Some(preparation) = model
            .prepare_draft_tree_kernels(performance_attribution)
            .map_err(SpeculativeDraftLoadingError::Target)?
        else {
            return Ok(DraftRuntimeLoadOutcome::KernelsUnavailable);
        };
        let mut drafter_weights = load_drafter_weights(
            model,
            &drafter_directory,
            &drafter_configuration,
            preparation.uses_register_ordered_kernels,
        )?;
        let drafter_block_size = u32::try_from(drafter_configuration.block_size).unwrap_or(0);
        let tree_shape = model.target_tree_shape(drafter_block_size);
        let mut tree_options = draft_tree_options_for_target(tree_shape);
        tree_options.post_edge_logit_softcap = drafter_configuration.post_edge_logit_softcap();
        tree_options.bypass_slot0_selector = drafter_configuration.bypass_slot0_selector;
        if drafter_configuration.max_semi_ar_blocks() > 1 {
            let semi_ar_budget = drafter_configuration
                .max_semi_ar_blocks()
                .saturating_mul(drafter_configuration.block_size as usize)
                .saturating_sub(1);
            tree_options.node_budget = semi_ar_budget.max(tree_options.node_budget);
        }
        if let Some(override_budget) = node_budget_override {
            tree_options.node_budget = override_budget.max(1);
        }
        if tree_options.is_linear_chain()
            || drafter_configuration.max_semi_ar_blocks() > 1
            || tree_options.node_budget <= super::draft_tree_size::MIXTURE_OF_EXPERTS_NODE_BUDGET
        {
            drafter_weights
                .move_selector_codebooks_to_host(model.runtime())
                .map_err(SpeculativeDraftLoadingError::Runtime)?;
        }
        tracing::info!(
            drafter_directory = %drafter_directory.display(),
            drafter_generation = ?drafter_configuration.generation,
            uses_register_ordered_kernels = preparation.uses_register_ordered_kernels,
            converted_projection_count = preparation.converted_projection_count,
            tree_node_budget = tree_options.node_budget,
            expert_count = tree_shape.expert_count,
            query_heads_per_key_value_head = tree_shape.query_heads_per_key_value_head,
            drafter_block_size = tree_shape.drafter_block_size,
            "decode path: DFlash draft trees"
        );
        Ok(DraftRuntimeLoadOutcome::Loaded(Box::new(Self {
            drafter_directory,
            drafter_configuration,
            drafter_weights,
            tree_options,
            drafter_location,
            hosted_weight_bytes: 0,
        })))
    }
}

/// Binds the drafter's checkpoint and requantizes its linears for serving.
///
/// The checkpoint is let go as soon as its tensors are bound. Each bound
/// tensor keeps MLX's reader alive on its own, so the tensors that stay bf16
/// still read; and a linear's bf16 copy, once requantized, is held by nothing
/// and freed. Kept, the checkpoint held every bf16 linear it had been asked
/// for: 4.29 GB held after load for the 27B's drafter where 0.94 GB is
/// served, which refused that drafter at an 18 GB limit and displaced layers
/// below it (#2578).
fn load_drafter_weights<Target: DraftRoundModel>(
    model: &Target,
    drafter_directory: &Path,
    drafter_configuration: &DFlashDrafterConfiguration,
    use_register_order: bool,
) -> Result<DFlashDrafterWeights, SpeculativeDraftLoadingError> {
    let weights_file = match std::fs::File::open(drafter_directory.join(DRAFTER_WEIGHTS_FILE_NAME))
    {
        Ok(weights_file) => weights_file,
        Err(source) => {
            return Err(SpeculativeDraftLoadingError::WeightsUnreadable { source });
        }
    };
    let runtime = model.runtime();
    let drafter_checkpoint = runtime
        .load_safetensors(weights_file, None)
        .map_err(SpeculativeDraftLoadingError::Runtime)?;
    let mut drafter_weights =
        bind_drafter_weights(runtime, &drafter_checkpoint, drafter_configuration)
            .map_err(SpeculativeDraftLoadingError::Weights)?;
    drop(drafter_checkpoint);
    // Served at 4 bits (in register order on M5+ GPUs, or MLX's own affine
    // packing on M1–M4 GPUs without matrix units): about 1 GB streamed a round
    // instead of the checkpoint's 3.6 GB of bf16, with no kept-token loss
    // measured against the bf16 drafter on the 27B.
    drafter_weights
        .prepare_for_serving(runtime, use_register_order)
        .map_err(SpeculativeDraftLoadingError::Runtime)?;
    Ok(drafter_weights)
}

/// Has the target make room for the drafter's load, or, on an engine that
/// cannot, refuses the drafter unless the room is already there.
fn secure_room_for_the_drafter<Target: DraftRoundModel>(
    model: &mut Target,
    active_memory_limit_bytes: usize,
    drafter_directory: &Path,
    drafter_configuration: &DFlashDrafterConfiguration,
) -> Result<(), SpeculativeDraftLoadingError> {
    let drafter_load_bytes = drafter_load_byte_count(drafter_directory, drafter_configuration)?;
    match model.reclaim_memory_for_drafter(drafter_load_bytes) {
        DrafterRoomDecision::RoomSecured => Ok(()),
        DrafterRoomDecision::InsufficientRoom {
            free_bytes,
            required_bytes,
        } => Err(SpeculativeDraftLoadingError::InsufficientHeadroom {
            free_bytes,
            required_bytes,
        }),
        DrafterRoomDecision::Unsupported => {
            ensure_memory_headroom_for_drafter(model, active_memory_limit_bytes, drafter_load_bytes)
        }
    }
}

/// What loading the drafter needs under the limit: the peak of its load
/// (`drafter_load_peak_bytes`: about a third of a bf16 checkpoint, all of a
/// checkpoint published already quantized) and the headroom.
fn drafter_load_byte_count(
    drafter_directory: &Path,
    drafter_configuration: &DFlashDrafterConfiguration,
) -> Result<u64, SpeculativeDraftLoadingError> {
    let (drafter_weights_bytes, checkpoint_format) = drafter_checkpoint_facts(drafter_directory)?;
    Ok(drafter_load_peak_bytes(
        drafter_weights_bytes,
        checkpoint_format,
        drafter_configuration,
    ) + DRAFTER_LOAD_HEADROOM_BYTES)
}

/// The drafter checkpoint's size and how it stores its linears, from the
/// file system and its header alone.
fn drafter_checkpoint_facts(
    drafter_directory: &Path,
) -> Result<(u64, DrafterCheckpointFormat), SpeculativeDraftLoadingError> {
    let drafter_weights_path = drafter_directory.join(DRAFTER_WEIGHTS_FILE_NAME);
    let drafter_weights_bytes = std::fs::metadata(&drafter_weights_path)
        .map_err(|source| SpeculativeDraftLoadingError::WeightsUnreadable { source })?
        .len();
    let checkpoint_format = read_drafter_checkpoint_format(&drafter_weights_path)
        .map_err(SpeculativeDraftLoadingError::CheckpointFormat)?;
    Ok((drafter_weights_bytes, checkpoint_format))
}

/// Refuses the drafter when the active limit cannot hold its weights plus
/// headroom beside everything already resident.
fn ensure_memory_headroom_for_drafter<Target: DraftRoundModel>(
    model: &Target,
    active_memory_limit_bytes: usize,
    drafter_load_bytes: u64,
) -> Result<(), SpeculativeDraftLoadingError> {
    let memory_snapshot = model
        .runtime()
        .memory_snapshot()
        .map_err(SpeculativeDraftLoadingError::Runtime)?;
    let active_limit_bytes = u64::try_from(active_memory_limit_bytes).unwrap_or(u64::MAX);
    let active_memory_bytes = u64::try_from(memory_snapshot.active_memory_bytes()).unwrap_or(0);
    let free_bytes = active_limit_bytes.saturating_sub(active_memory_bytes);
    if free_bytes < drafter_load_bytes {
        return Err(SpeculativeDraftLoadingError::InsufficientHeadroom {
            free_bytes,
            required_bytes: drafter_load_bytes,
        });
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum SpeculativeDraftLoadingError {
    #[error(transparent)]
    LibraryUnlistable(#[from] DrafterDiscoveryError),
    #[error("the graphics-processor runtime rejected the DFlash drafter load: {0}")]
    Runtime(#[source] MlxRuntimeError),
    #[error("the target could not be prepared for drafting: {0}")]
    Target(#[source] TextExecutionError),
    #[error("the DFlash drafter's model.safetensors is unreadable: {source}")]
    WeightsUnreadable { source: std::io::Error },
    #[error("the DFlash drafter weights did not bind: {0}")]
    Weights(#[source] DFlashDrafterWeightsError),
    #[error("the DFlash drafter's model.safetensors header is unreadable: {0}")]
    CheckpointFormat(#[source] DrafterCheckpointFormatError),
    #[error(
        "the active memory limit cannot host the DFlash drafter: {free_bytes} bytes free, {required_bytes} bytes required"
    )]
    InsufficientHeadroom {
        free_bytes: u64,
        required_bytes: u64,
    },
}
