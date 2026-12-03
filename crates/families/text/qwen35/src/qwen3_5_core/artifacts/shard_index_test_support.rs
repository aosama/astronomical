//! A shard index built from a few named tensors, for tests that only care
//! where tensors are filed: one embedding profile is enough for it to parse.

use std::collections::BTreeMap;

use serde_json::json;

use crate::TensorDtype;

use super::Qwen3_5ShardIndex;
use super::tensor_spec::qwen3_5_tensor_profile;

/// The one language tensor the synthetic index validates against.
pub(crate) const SYNTHETIC_EMBEDDING_TENSOR_NAME: &str = "language_model.model.embed_tokens.weight";

/// An index whose weight map is `weight_map`, as `(tensor name, file name)`.
pub(crate) fn synthetic_shard_index(weight_map: &[(&str, &str)]) -> Qwen3_5ShardIndex {
    let weight_map = weight_map
        .iter()
        .map(|(tensor_name, file_name)| ((*tensor_name).to_owned(), (*file_name).to_owned()))
        .collect::<BTreeMap<_, _>>();
    let index_bytes = serde_json::to_vec(&json!({
        "metadata": { "total_size": 64 },
        "weight_map": weight_map,
    }))
    .expect("the synthetic shard index should serialize");
    let embedding_profile = qwen3_5_tensor_profile(
        SYNTHETIC_EMBEDDING_TENSOR_NAME.to_owned(),
        TensorDtype::ModelFloat,
        vec![8, 4],
    );
    Qwen3_5ShardIndex::from_json_bytes(&index_bytes, &[embedding_profile])
        .expect("the synthetic shard index should parse")
}
