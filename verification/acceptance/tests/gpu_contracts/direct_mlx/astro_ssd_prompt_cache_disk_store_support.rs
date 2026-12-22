use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use model_serving::{
    AstroDecoderStateCachePersistedTensorLayout, AstroSsdPromptCacheBlockKey,
    AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig,
    AstroSsdPromptCacheDiskStoreError, AstroSsdPromptCacheModelContract,
};
use runtime_integration::MlxRuntime;

use crate::common::qwen3_5_moe;
use mlx_bridge::MlxArray;

pub(super) const LARGE_ASTRO_SSD_PROMPT_CACHE_LIMIT_BYTES: u64 = 10 * 1024 * 1024 * 1024;

pub(super) fn open_large_test_disk_store()
-> (MlxRuntime, tempfile::TempDir, AstroSsdPromptCacheDiskStore) {
    let runtime = runtime_with_shared_limits();
    let astro_ssd_prompt_cache_directory =
        tempfile::tempdir().expect("the test should create an astro SSD prompt cache directory");
    let astro_ssd_prompt_cache = open_astro_ssd_prompt_cache_disk_store(
        &astro_ssd_prompt_cache_directory,
        LARGE_ASTRO_SSD_PROMPT_CACHE_LIMIT_BYTES,
    )
    .expect("the astro SSD prompt cache should open");
    (
        runtime,
        astro_ssd_prompt_cache_directory,
        astro_ssd_prompt_cache,
    )
}

pub(super) fn open_disk_store_at(
    active_model_directory: PathBuf,
    global_root_directory: PathBuf,
    global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
) -> Result<AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreError> {
    AstroSsdPromptCacheDiskStore::open(
        AstroSsdPromptCacheDiskStoreConfig::new(
            active_model_directory,
            global_root_directory,
            global_astro_ssd_prompt_cache_maximum_size_bytes,
        ),
        qwen3_5_moe::astro_ssd_prompt_cache_model_contract(),
    )
}

pub(super) fn open_astro_ssd_prompt_cache_disk_store(
    astro_ssd_prompt_cache_directory: &tempfile::TempDir,
    global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
) -> Result<AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreError> {
    open_disk_store_at(
        astro_ssd_prompt_cache_directory.path().to_path_buf(),
        astro_ssd_prompt_cache_directory.path().to_path_buf(),
        global_astro_ssd_prompt_cache_maximum_size_bytes,
    )
}

pub(super) fn open_astro_ssd_prompt_cache_disk_store_with_contract(
    astro_ssd_prompt_cache_directory: &tempfile::TempDir,
    global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
    model_contract: AstroSsdPromptCacheModelContract,
) -> Result<AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreError> {
    AstroSsdPromptCacheDiskStore::open(
        AstroSsdPromptCacheDiskStoreConfig::new(
            astro_ssd_prompt_cache_directory.path().to_path_buf(),
            astro_ssd_prompt_cache_directory.path().to_path_buf(),
            global_astro_ssd_prompt_cache_maximum_size_bytes,
        ),
        model_contract,
    )
}

/// A block's sequence state and boundary state as MLX loads them back.
pub(super) struct LoadedBlockState {
    pub(super) sequence_state_tensors: HashMap<String, MlxArray>,
    pub(super) boundary_state_tensors: HashMap<String, MlxArray>,
}

pub(super) fn load_published_block_state(
    runtime: &MlxRuntime,
    astro_ssd_prompt_cache: &AstroSsdPromptCacheDiskStore,
    block_key: &AstroSsdPromptCacheBlockKey,
) -> LoadedBlockState {
    LoadedBlockState {
        sequence_state_tensors: astro_ssd_prompt_cache
            .load_kv_block(runtime, block_key, None)
            .expect("the published sequence state should load")
            .expect("the published sequence state should be present"),
        boundary_state_tensors: astro_ssd_prompt_cache
            .load_recurrent_snapshot(runtime, block_key, None)
            .expect("the published boundary state should load")
            .expect("the published boundary state should be present"),
    }
}

pub(super) fn runtime_with_shared_limits() -> MlxRuntime {
    crate::common::initialize_direct_mlx_test_runtime_without_guard()
}

pub(super) fn astro_ssd_prompt_cache_block_key_for_seed(
    token_seed: u32,
) -> AstroSsdPromptCacheBlockKey {
    AstroSsdPromptCacheBlockKey::for_root_block(
        &qwen3_5_moe::astro_ssd_prompt_cache_model_contract(),
        &block_tokens_for_seed(token_seed),
    )
    .expect("the test should hash the block tokens")
}

pub(super) fn block_tokens_for_seed(token_seed: u32) -> Vec<u32> {
    (0..qwen3_5_moe::astro_ssd_prompt_cache_model_contract().block_token_count())
        .map(|token_offset| token_seed + token_offset as u32)
        .collect()
}

pub(super) fn synthetic_kv_block_tensors(runtime: &MlxRuntime) -> HashMap<String, MlxArray> {
    synthetic_tensors_for_contract(
        runtime,
        &qwen3_5_moe::astro_ssd_prompt_cache_model_contract()
            .astro_decoder_state_cache_layout()
            .sequence_tensor_layouts(),
        qwen3_5_moe::astro_ssd_prompt_cache_model_contract().block_token_count(),
    )
}

pub(super) fn synthetic_recurrent_snapshot_tensors(
    runtime: &MlxRuntime,
) -> HashMap<String, MlxArray> {
    synthetic_tensors_for_contract(
        runtime,
        &qwen3_5_moe::astro_ssd_prompt_cache_model_contract()
            .astro_decoder_state_cache_layout()
            .boundary_tensor_layouts(),
        qwen3_5_moe::astro_ssd_prompt_cache_model_contract().block_token_count(),
    )
}

pub(super) fn synthetic_tensors_for_contract(
    runtime: &MlxRuntime,
    persisted_tensor_layouts: &[AstroDecoderStateCachePersistedTensorLayout],
    block_token_count: usize,
) -> HashMap<String, MlxArray> {
    persisted_tensor_layouts
        .iter()
        .map(|persisted_tensor_layout| {
            let tensor_layout = persisted_tensor_layout.tensor_layout();
            let tensor_dimensions = tensor_layout
                .dimensions()
                .iter()
                .enumerate()
                .map(|(dimension_index, tensor_dimension)| {
                    if Some(dimension_index) == tensor_layout.sequence_axis() {
                        block_token_count as i32
                    } else {
                        *tensor_dimension as i32
                    }
                })
                .collect::<Vec<_>>();
            let tensor = runtime
                .zeros(&tensor_dimensions, tensor_layout.dtype().mlx_dtype())
                .expect("the contract-derived test tensor should allocate");
            (persisted_tensor_layout.persistent_tensor_name(), tensor)
        })
        .collect()
}

pub(super) fn assert_split_tensor_shapes_match(
    loaded_tensors: &HashMap<String, MlxArray>,
    expected_tensors: &HashMap<String, MlxArray>,
) {
    assert_eq!(loaded_tensors.len(), expected_tensors.len());
    for (tensor_name, expected_tensor) in expected_tensors {
        let loaded_tensor = loaded_tensors
            .get(tensor_name)
            .expect("the loaded split file should contain every saved tensor");
        assert_eq!(loaded_tensor.shape(), expected_tensor.shape());
        assert_eq!(loaded_tensor.dtype(), expected_tensor.dtype());
    }
}

pub(super) fn write_block_manifest_json(
    block_directory: &Path,
    format_version: &str,
    block_hash_hex: &str,
    block_index: u32,
    parent_block_hash_hex: Option<&str>,
    storage_contract_fingerprint: &str,
) {
    let manifest_json = serde_json::json!({
        "format_version": format_version,
        "block_hash": block_hash_hex,
        "block_index": block_index,
        "parent_block_hash": parent_block_hash_hex,
        "storage_contract_fingerprint": storage_contract_fingerprint,
        "has_sequence_state": true,
        "has_boundary_state": true,
    });
    fs::write(
        block_directory.join("manifest.json"),
        manifest_json.to_string(),
    )
    .expect("the test should write the block manifest");
}

pub(super) mod hex {
    pub fn encode(block_hash_bytes: [u8; 32]) -> String {
        lowercase_hex::encode_lowercase_hex(&block_hash_bytes)
    }
}
