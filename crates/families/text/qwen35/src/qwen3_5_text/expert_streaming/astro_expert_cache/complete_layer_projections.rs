//! One routed-expert projection of a complete layer, read or replaced across
//! every expert at once: what the quantization sensitivity sweep does when it
//! re-encodes a layer's gate, up or down projection at another width, runs
//! the model and puts the original back.
//!
//! Only a complete layer can be read or replaced this way, one whose table holds every
//! expert with each expert in the slot of its own id (a complete layer is
//! seated with experts `0..capacity` in order). A replacement is then laid out
//! exactly as the router's expert ids index it, the same as the artifact's
//! own expert axis, so the caller can build it from the artifact.

use super::AstroExpertCache;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;

/// One of a routed expert's three projections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutedExpertProjection {
    Gate,
    Up,
    Down,
}

/// One projection of a complete layer, read or replaced across every expert.
pub trait CompleteLayerProjections {
    /// The projection's weights across every expert of a complete layer, or
    /// `None` when the layer is not held complete in expert order.
    #[must_use]
    fn complete_layer_projection(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        projection: RoutedExpertProjection,
    ) -> Option<&Qwen3_5AffineWeights>;

    /// Puts `replacement` in place of the projection across every expert of
    /// a complete layer and returns what was there, or gives `replacement`
    /// back unused when the layer is not held complete in expert order.
    ///
    /// The table's byte accounting is left as it was: a replacement lasts
    /// one probe and the original goes back before anything is admitted.
    fn replace_complete_layer_projection(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        projection: RoutedExpertProjection,
        replacement: Qwen3_5AffineWeights,
    ) -> Result<Qwen3_5AffineWeights, Qwen3_5AffineWeights>;
}

impl CompleteLayerProjections for AstroExpertCache {
    fn complete_layer_projection(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        projection: RoutedExpertProjection,
    ) -> Option<&Qwen3_5AffineWeights> {
        let complete_layer_page = self.complete_layer_page(layer_index, expert_capacity)?;
        Some(match projection {
            RoutedExpertProjection::Gate => &complete_layer_page.gate_projection,
            RoutedExpertProjection::Up => &complete_layer_page.up_projection,
            RoutedExpertProjection::Down => &complete_layer_page.down_projection,
        })
    }

    fn replace_complete_layer_projection(
        &mut self,
        layer_index: usize,
        expert_capacity: usize,
        projection: RoutedExpertProjection,
        replacement: Qwen3_5AffineWeights,
    ) -> Result<Qwen3_5AffineWeights, Qwen3_5AffineWeights> {
        let Some(complete_layer_page) = self.complete_layer_page_mut(layer_index, expert_capacity)
        else {
            return Err(replacement);
        };
        let held_projection = match projection {
            RoutedExpertProjection::Gate => &mut complete_layer_page.gate_projection,
            RoutedExpertProjection::Up => &mut complete_layer_page.up_projection,
            RoutedExpertProjection::Down => &mut complete_layer_page.down_projection,
        };
        Ok(std::mem::replace(held_projection, replacement))
    }
}
