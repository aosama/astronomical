use std::collections::HashMap;

use model_serving::{
    AstroDecoderStateCachePersistedTensorLayout, AstroSsdPromptCacheBlockKey,
    AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig,
    AstroSsdPromptCacheDiskStoreError, AstroSsdPromptCacheModelContract,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::common::qwen3_5_moe;
use crate::common::{
    DIRECT_MLX_TEST_ACTIVE_MEMORY_LIMIT_BYTES, DIRECT_MLX_TEST_MLX_BUFFER_CACHE_LIMIT_BYTES,
};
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

pub(super) fn open_astro_ssd_prompt_cache_disk_store(
    astro_ssd_prompt_cache_directory: &tempfile::TempDir,
    global_astro_ssd_prompt_cache_maximum_size_bytes: u64,
) -> Result<AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreError> {
    AstroSsdPromptCacheDiskStore::open(
        AstroSsdPromptCacheDiskStoreConfig::new(
            astro_ssd_prompt_cache_directory.path().to_path_buf(),
            astro_ssd_prompt_cache_directory.path().to_path_buf(),
            global_astro_ssd_prompt_cache_maximum_size_bytes,
        ),
        qwen3_5_moe::astro_ssd_prompt_cache_model_contract(),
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
    let memory_limits = MlxMemoryLimits::new(
        DIRECT_MLX_TEST_ACTIVE_MEMORY_LIMIT_BYTES,
        DIRECT_MLX_TEST_MLX_BUFFER_CACHE_LIMIT_BYTES,
    )
    .expect("the test memory limits should be valid");
    MlxRuntime::initialize(memory_limits).expect("the pinned MLX runtime should initialize")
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

pub(super) mod hex {
    pub fn encode(block_hash_bytes: [u8; 32]) -> String {
        lowercase_hex::encode_lowercase_hex(&block_hash_bytes)
    }
}
