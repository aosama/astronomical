//! The pack's vision tower, as typed values.
//!
//! A pack whose `config.json` has a `vision_config` section carries a tower
//! that turns a picture into rows the language model reads in place of its
//! image tokens. The fields a pack may leave out take the values the
//! reference implementation (mlx-lm pull request 2086) gives them, which is
//! what a published pack means by leaving them out.

use serde_json::{Value, json};

use super::config_reader::ConfigReader;
use super::refusal::PackRefusal;

/// What the reference reads for a field a pack leaves out.
const DEFAULT_MLP_RATIO: f32 = 4.0;
const DEFAULT_LAYER_NORM_EPSILON: f32 = 1e-5;
const DEFAULT_ROTATION_BASE: f32 = 10_000.0;
/// The tower reads pictures as three colour channels; the processor turns
/// every picture into that before tiling.
const READ_CHANNEL_COUNT: i32 = 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionDescription {
    /// The edge of one sub-patch, in pixels.
    pub patch_edge_pixels: i32,
    /// Sub-patches per side of one region. A region of
    /// `patch_edge_pixels * merge_size` pixels on a side becomes one
    /// language-model token.
    pub merge_size: i32,
    pub hidden_size: i32,
    pub layer_count: i32,
    pub head_count: i32,
    pub mlp_hidden_size: i32,
    /// The learned position table is `position_grid_size²` rows, resampled
    /// to each picture's own grid.
    pub position_grid_size: i32,
    pub projection_hidden_size: i32,
    pub projector_has_bias: bool,
    pub layer_norm_epsilon: f32,
    pub rotation_base: f32,
    /// The token id the pack names for image tokens, when it names one.
    pub stated_image_token_id: Option<u32>,
}

impl VisionDescription {
    #[must_use]
    pub fn head_dimension(&self) -> i32 {
        self.hidden_size / self.head_count
    }

    /// Values in one sub-patch row the processor writes: its pixels in
    /// row, column, channel order.
    #[must_use]
    pub fn sub_patch_value_count(&self) -> i32 {
        self.patch_edge_pixels * self.patch_edge_pixels * READ_CHANNEL_COUNT
    }

    /// Sub-patches one region is read as.
    #[must_use]
    pub fn sub_patches_per_region(&self) -> i32 {
        self.merge_size * self.merge_size
    }
}

/// Reads the vision section, or `None` for a pack without one. Every reason
/// the section cannot be served is added to `refusals`.
pub(super) fn vision_description(
    config: &Value,
    text_hidden_size: i32,
    refusals: &mut Vec<PackRefusal>,
) -> Option<VisionDescription> {
    let stated_section = config
        .get("vision_config")
        .filter(|section| !section.is_null())?;
    let mut vision = ConfigReader::over(Some(stated_section));
    vision.only_serves(
        "num_channels",
        &json!(READ_CHANNEL_COUNT),
        "the vision tower reads other than three colour channels",
    );
    refuse_another_text_width(&mut vision, text_hidden_size);
    let hidden_size = vision.width("hidden_size");
    let head_count = vision.width("num_attention_heads");
    if head_count > 0 && hidden_size % head_count != 0 {
        vision.refuse(PackRefusal::Unusable {
            field: "vision_config num_attention_heads",
        });
    }
    let mlp_ratio = optional_real(&mut vision, "mlp_ratio", DEFAULT_MLP_RATIO);
    let description = VisionDescription {
        patch_edge_pixels: vision.width("native_patch_size"),
        merge_size: vision.width("adapter_merge_size"),
        hidden_size,
        layer_count: vision.width("num_hidden_layers"),
        head_count,
        // The reference truncates, as `int(hidden_size * mlp_ratio)`.
        mlp_hidden_size: (hidden_size as f32 * mlp_ratio) as i32,
        position_grid_size: vision.width("posemb_grid_size"),
        projection_hidden_size: vision.width("projection_hidden_dim"),
        projector_has_bias: vision
            .stated("projector_bias")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        layer_norm_epsilon: optional_real(
            &mut vision,
            "layer_norm_eps",
            DEFAULT_LAYER_NORM_EPSILON,
        ),
        rotation_base: optional_real(&mut vision, "rope_theta", DEFAULT_ROTATION_BASE),
        stated_image_token_id: stated_image_token_id(config, &mut vision),
    };
    let vision_refusals = vision.into_refusals();
    let has_refusals = !vision_refusals.is_empty();
    refusals.extend(vision_refusals);
    (!has_refusals).then_some(description)
}

/// The tower's output rows replace text embeddings, so they must be the text
/// model's width. The section restates that width; a pack that disagrees with
/// itself is refused rather than guessed at. A text width that could not be
/// read is already refused, and is not compared.
fn refuse_another_text_width(vision: &mut ConfigReader<'_>, text_hidden_size: i32) {
    if text_hidden_size > 0
        && let Some(stated) = vision.stated("text_hidden_size")
        && stated.as_i64() != Some(i64::from(text_hidden_size))
    {
        vision.refuse(PackRefusal::Unusable {
            field: "vision_config text_hidden_size",
        });
    }
}

/// A positive real number the pack may leave out.
fn optional_real(vision: &mut ConfigReader<'_>, field: &'static str, default: f32) -> f32 {
    if vision.stated(field).is_none() {
        return default;
    }
    let stated = vision.real(field);
    if stated > 0.0 {
        stated
    } else {
        vision.refuse(PackRefusal::Unusable { field });
        default
    }
}

fn stated_image_token_id(config: &Value, vision: &mut ConfigReader<'_>) -> Option<u32> {
    let stated = config
        .get("image_token_id")
        .filter(|stated| !stated.is_null())?;
    match stated.as_u64().map(u32::try_from) {
        Some(Ok(image_token_id)) => Some(image_token_id),
        _ => {
            vision.refuse(PackRefusal::Unusable {
                field: "image_token_id",
            });
            None
        }
    }
}

#[cfg(test)]
#[path = "vision_description_tests.rs"]
mod vision_description_tests;
