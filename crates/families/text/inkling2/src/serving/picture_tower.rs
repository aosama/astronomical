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
    model_directory: PathBuf,
    description: PackDescription,
    /// Whether a picture has read the tower's weights since it was last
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
        Ok(Some(Self {
            tower,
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

    /// One picture through the tower, evaluated.
    fn computed_picture_rows(
        &mut self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.has_read_weights = true;
        let picture_rows = self.tower.picture_rows(runtime, processed_image)?;
        runtime.evaluate_arrays(&[&picture_rows])?;
        Ok(picture_rows)
    }

    /// Opens the tower again lazily, dropping the weights the last pictures
    /// read. Returns whether there was anything to drop.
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
