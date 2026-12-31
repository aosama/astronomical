//! Pure-Rust model identity resolution helpers shared between `config`,
//! `model-discovery`, and narrow support crates such as `qwen-format`.

/// Resolves a requested model ID to one known model ID: the exact ID when known, else its leaf.
///
/// Clients may send a provider prefix such as `mlx-community/Ornith-1.5-35B-A3B-OptiQ-4bit`
/// (the full Hugging Face ID that the Library and `models download` use), while the local
/// registry stores only the leaf directory name. An unknown ID comes back unchanged, so the
/// caller's own unknown-model path reports what the person typed.
#[must_use]
pub fn resolve_model_id<'model_id>(
    requested_model_id: &'model_id str,
    known_model_ids: &[&str],
) -> &'model_id str {
    if known_model_ids.contains(&requested_model_id) {
        return requested_model_id;
    }
    let requested_leaf_model_id = leaf_model_id(requested_model_id);
    if known_model_ids.contains(&requested_leaf_model_id) {
        return requested_leaf_model_id;
    }
    requested_model_id
}

/// Returns the leaf model ID used for serving and request routing.
#[must_use]
pub fn leaf_model_id(model_id: &str) -> &str {
    model_id.rsplit('/').next().unwrap_or(model_id)
}
