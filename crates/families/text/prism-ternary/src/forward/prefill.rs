//! Embedding, chunked prefill, boundary checkpointing, and logits projection
//! for `PrismTernaryModel`, generated from `text_generation::impl_hybrid_forward_model!`.
//!
//! Folded ternary packs that store `embed_tokens.weight` in Hadamard-rotated
//! basis (`prism.hadamard.inverse_weight_names`) MUST apply
//! [`crate::rotation::HadamardRotation::rotate_inverse`] immediately after
//! gathering rows so both Layer 0 and any hosted `DFlash2` drafter receive
//! embeddings in the layers' unrotated residual basis.

use super::model::PrismTernaryModel;

text_generation::impl_hybrid_forward_model!(
    PrismTernaryModel,
    PrismPrefillChunkOutcome,
    embed = |this, indices| {
        let raw_rows = this
            .weights
            .embedding_weights
            .gather_rows(&this.runtime, indices)?;
        match &this.weights.embedding_rotation {
            Some(rotation) => Ok(rotation.rotate_inverse(&this.runtime, &raw_rows)?),
            None => Ok(raw_rows),
        }
    }
);

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    use crate::rotation::HadamardRotation;

    #[test]
    #[serial_test::file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_round_trip_embedding_rows_through_hadamard_forward_and_inverse_rotation() {
        let runtime = MlxRuntime::initialize(
            MlxMemoryLimits::new(512 << 20, 512 << 20).expect("valid MLX limits"),
        )
        .expect("MLX runtime initializes");
        let signs: Vec<i8> = (0..64)
            .map(|idx| if idx % 3 == 0 { -1 } else { 1 })
            .collect();
        let rotation =
            Rc::new(HadamardRotation::new(&runtime, 64, 64, &signs).expect("rotation builds"));
        let original_vals: Vec<f32> = (0..128).map(|idx| (idx as f32 - 40.0) * 0.03125).collect();
        let original = runtime
            .array_from_f32(&original_vals, &[1, 2, 64])
            .expect("embedding rows upload");
        let compiled =
            mlx_bridge::MlxCompiledElementwiseGraphs::new().expect("compiled graphs build");
        let stored_rotated = rotation
            .rotate(&runtime, &compiled, None, &original)
            .expect("forward Hadamard rotation runs")
            .into_activations();

        // Negative: raw stored rows in rotated basis diverge strongly from original basis.
        let raw_vec = stored_rotated.to_vec_f32().expect("rotated rows read");
        let raw_max_diff = original_vals
            .iter()
            .zip(&raw_vec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(raw_max_diff > 0.25);

        // Positive + boundary: `rotate_inverse` recovers the exact unrotated residual basis.
        let recovered = rotation
            .rotate_inverse(&runtime, &stored_rotated)
            .expect("inverse Hadamard rotation runs")
            .to_vec_f32()
            .expect("recovered rows read");
        let recovered_max_diff = original_vals
            .iter()
            .zip(&recovered)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            recovered_max_diff < 1e-5,
            "rotate_inverse max error {recovered_max_diff} exceeded 1e-5"
        );
    }
}
