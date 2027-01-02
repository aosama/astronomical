//! The vision tower as the loaded model keeps it: run over a request's
//! pictures at its start, then let go.
//!
//! The tower's weights are read from the pack only when a picture needs
//! them. After a request's pictures the tower is opened again lazily, as the
//! Qwen family releases its tower, so the weights the pictures read leave
//! memory instead of sitting beside the language model for the rest of the
//! session.

use std::path::{Path, PathBuf};

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::ProcessedImage;

use engine_core::{
    AstroSsdPromptCacheDiskStore, PersistentVisualEmbeddingKey,
    PersistentVisualEmbeddingModelContract,
};

#[cfg(target_os = "macos")]
use super::ane_picture_tower::InklingAnePictureTower;
use crate::network::PackTensors;
use crate::pack::PackDescription;
use crate::vision::VisionTower;

/// Where a model's picture rows are kept between requests: the
/// `astro_ssd_prompt_cache` and the contract its picture files are checked
/// against.
pub(super) struct SavedPictureRows<'store> {
    pub(super) astro_ssd_prompt_cache: &'store AstroSsdPromptCacheDiskStore,
    pub(super) model_contract: &'store PersistentVisualEmbeddingModelContract,
}

impl SavedPictureRows<'_> {
    fn key(&self, processed_image: &ProcessedImage) -> PersistentVisualEmbeddingKey {
        PersistentVisualEmbeddingKey::for_image(
            processed_image.encoded_image_sha256,
            self.model_contract.model_id(),
            self.model_contract.model_revision(),
        )
    }

    /// The picture's kept rows, when the store has them in the shape the
    /// picture needs. A file that cannot be read is a miss: the tower
    /// computes the rows again.
    fn load(&self, runtime: &MlxRuntime, processed_image: &ProcessedImage) -> Option<MlxArray> {
        let loaded_rows = self
            .astro_ssd_prompt_cache
            .load_visual_embedding(runtime, &self.key(processed_image), self.model_contract)
            .ok()??;
        let expected_shape = [
            i32::try_from(processed_image.image_token_count_after_spatial_merge).ok()?,
            i32::try_from(self.model_contract.visual_embedding_hidden_size()).ok()?,
        ];
        (loaded_rows.shape() == expected_shape).then_some(loaded_rows)
    }

    /// Keeps the rows for the next request with the same picture. A save
    /// that fails only costs that request the tower's time.
    fn save(
        &self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
        picture_rows: &MlxArray,
    ) {
        if let Err(save_error) = self.astro_ssd_prompt_cache.save_visual_embedding(
            runtime,
            &self.key(processed_image),
            picture_rows,
        ) {
            tracing::warn!(%save_error, "a picture's rows could not be kept in the astro_ssd_prompt_cache");
        }
    }
}

pub(super) struct PictureTower {
    tower: VisionTower,
    #[cfg(target_os = "macos")]
    ane_tower: Option<InklingAnePictureTower>,
    model_directory: PathBuf,
    description: PackDescription,
    /// Whether a picture has read the GPU tower's weights since it was last
    /// opened, so a release has something to free.
    has_read_weights: bool,
}

impl PictureTower {
    /// The pack's tower, or `None` for a text-only pack.
    pub(super) fn open(
        tensors: &PackTensors<'_>,
        description: &PackDescription,
        model_directory: &Path,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        let Some(tower) = VisionTower::load(tensors, description)? else {
            return Ok(None);
        };
        #[cfg(target_os = "macos")]
        let ane_tower = InklingAnePictureTower::discover(model_directory, tower.output_dtype());
        Ok(Some(Self {
            tower,
            #[cfg(target_os = "macos")]
            ane_tower,
            model_directory: model_directory.to_path_buf(),
            description: description.clone(),
            has_read_weights: false,
        }))
    }

    /// Every picture's rows, `[regions of all pictures, text_hidden]`. A
    /// picture whose rows the `astro_ssd_prompt_cache` keeps is read from
    /// it; any other runs through the tower and is saved there. Each picture
    /// is evaluated before the next is built, so the tower's working memory
    /// is one picture's at a time.
    pub(super) fn picture_rows(
        &mut self,
        runtime: &MlxRuntime,
        processed_images: &[ProcessedImage],
        saved_picture_rows: Option<SavedPictureRows<'_>>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut rows_per_picture = Vec::with_capacity(processed_images.len());
        for processed_image in processed_images {
            let picture_rows = match &saved_picture_rows {
                Some(saved) => match saved.load(runtime, processed_image) {
                    Some(loaded_rows) => loaded_rows,
                    None => {
                        let computed_rows = self.computed_picture_rows(runtime, processed_image)?;
                        saved.save(runtime, processed_image, &computed_rows);
                        computed_rows
                    }
                },
                None => self.computed_picture_rows(runtime, processed_image)?,
            };
            rows_per_picture.push(picture_rows);
        }
        let row_references: Vec<&MlxArray> = rows_per_picture.iter().collect();
        let all_rows = runtime.concatenate_axis(&row_references, 0)?;
        runtime.evaluate_arrays(&[&all_rows])?;
        Ok(all_rows)
    }

    /// One picture through the pure-ANE sidecar when available and within
    /// bucket bounds, or through the GPU tower otherwise, evaluated.
    fn computed_picture_rows(
        &mut self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
    ) -> Result<MlxArray, MlxRuntimeError> {
        #[cfg(target_os = "macos")]
        if let Some(ane_tower) = self.ane_tower.as_mut()
            && ane_tower.can_encode(processed_image)
        {
            match ane_tower.encode_image(runtime, processed_image) {
                Ok(picture_rows) => {
                    runtime.evaluate_arrays(&[&picture_rows])?;
                    return Ok(picture_rows);
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "Inkling-2 ANE vision encode failed; falling back to GPU vision tower"
                    );
                }
            }
        }
        self.has_read_weights = true;
        let picture_rows = self.tower.picture_rows(runtime, processed_image)?;
        runtime.evaluate_arrays(&[&picture_rows])?;
        Ok(picture_rows)
    }

    /// Opens the GPU tower again lazily, dropping the weights the last pictures
    /// read. Returns whether GPU weights were dropped.
    pub(super) fn release_read_weights(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<bool, MlxRuntimeError> {
        if !self.has_read_weights {
            return Ok(false);
        }
        let tensors = PackTensors::open(runtime, &self.model_directory)?;
        if let Some(reopened) = VisionTower::load(&tensors, &self.description)? {
            self.tower = reopened;
        }
        self.has_read_weights = false;
        Ok(true)
    }

    /// Whether a pre-baked Apple Neural Engine vision sidecar is attached.
    #[cfg(target_os = "macos")]
    #[allow(dead_code)]
    pub(super) fn has_ane_sidecar(&self) -> bool {
        self.ane_tower.is_some()
    }

    /// Snapshot of the attached ANE vision sidecar for Observatory status
    /// reporting, or `None` when images run on the GPU tower.
    pub(super) fn neural_engine_vision_status(
        &self,
    ) -> Option<ipc_protocol::NeuralEngineVisionStatus> {
        #[cfg(target_os = "macos")]
        {
            self.ane_tower
                .as_ref()
                .map(InklingAnePictureTower::neural_engine_vision_status)
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    /// Returns an updated ANE vision telemetry snapshot when counters or
    /// loaded bucket state changed since the last poll.
    pub(super) fn poll_changed_neural_engine_vision_status(
        &mut self,
    ) -> Option<ipc_protocol::NeuralEngineVisionStatus> {
        #[cfg(target_os = "macos")]
        {
            self.ane_tower
                .as_mut()
                .and_then(InklingAnePictureTower::poll_changed_status)
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    /// Releases loaded ANE vision buckets (for model unload / idle cleanup).
    #[cfg(target_os = "macos")]
    #[allow(dead_code)]
    pub(super) fn release_ane_buckets(&mut self) {
        if let Some(ane_tower) = self.ane_tower.as_mut() {
            ane_tower.release_loaded_buckets();
        }
    }

    /// Maximum sub-patch count handled on the Apple Neural Engine, or `0`
    /// when no ANE vision sidecar is attached.
    pub(super) fn ane_max_patch_count(&self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            self.ane_tower
                .as_ref()
                .map_or(0, |tower| tower.max_patch_count() as u64)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// The bytes the tower's weights take while a picture runs.
    pub(super) fn payload_bytes(&self) -> u64 {
        self.tower.payload_bytes()
    }

    /// The bytes the tower holds in memory now: its weights while they are
    /// read, nothing once released.
    pub(super) fn resident_payload_bytes(&self) -> u64 {
        if self.has_read_weights {
            self.payload_bytes()
        } else {
            0
        }
    }
}
