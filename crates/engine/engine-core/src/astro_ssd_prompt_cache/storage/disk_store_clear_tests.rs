use std::fs;
use std::path::Path;

use ipc_protocol::AstroSsdPromptCacheClearScope;
use tempfile::tempdir;

use super::{AstroSsdPromptCacheClearOutcome, clear_astro_ssd_prompt_cache_directory_with_scope};
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::AstroSsdPromptCacheFileKind;
use crate::astro_ssd_prompt_cache::disk_store_index::{
    AstroSsdPromptCacheDiskStoreIndex, TrackedAstroSsdPromptCacheBlock,
    TrackedAstroSsdPromptCacheFile,
};

fn write_test_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create test parent directory");
    }
    fs::write(path, bytes).expect("write test fixture file");
}

#[test]
fn should_preserve_visual_embeddings_when_clearing_language_blocks_only() {
    let astro_ssd_prompt_cache_root = tempdir().expect("create astro_ssd_prompt_cache root");
    let revision_dir = astro_ssd_prompt_cache_root
        .path()
        .join("org/custom-model/rev-1");
    let block_file_a = revision_dir.join("blocks/aaaa/sequence.safetensors");
    let block_file_b = revision_dir.join("blocks/bbbb/boundary.safetensors");
    let visual_file = revision_dir.join("visual_embeddings/img01.safetensors");
    write_test_file(&block_file_a, &[1_u8; 64]);
    write_test_file(&block_file_b, &[2_u8; 32]);
    write_test_file(&visual_file, &[3_u8; 128]);

    let outcome = clear_astro_ssd_prompt_cache_directory_with_scope(
        astro_ssd_prompt_cache_root.path(),
        Some("org/custom-model"),
        AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
    )
    .expect("language-only clear should succeed");

    assert_eq!(
        outcome,
        AstroSsdPromptCacheClearOutcome {
            model_id: Some("org/custom-model".to_owned()),
            blocks_removed: 2,
            bytes_freed: 96,
        }
    );
    assert!(!revision_dir.join("blocks").exists());
    assert!(
        visual_file.is_file(),
        "visual embeddings must survive language-only invalidation"
    );
    assert_eq!(fs::read(&visual_file).expect("read visual file").len(), 128);
}

#[test]
fn should_remove_both_blocks_and_visual_embeddings_when_clearing_all() {
    let astro_ssd_prompt_cache_root = tempdir().expect("create astro_ssd_prompt_cache root");
    let revision_dir = astro_ssd_prompt_cache_root
        .path()
        .join("custom-model/rev-1");
    write_test_file(
        &revision_dir.join("blocks/aaaa/sequence.safetensors"),
        &[1_u8; 40],
    );
    write_test_file(
        &revision_dir.join("visual_embeddings/img01.safetensors"),
        &[2_u8; 80],
    );

    let outcome = clear_astro_ssd_prompt_cache_directory_with_scope(
        astro_ssd_prompt_cache_root.path(),
        Some("custom-model"),
        AstroSsdPromptCacheClearScope::All,
    )
    .expect("full clear should succeed");

    assert_eq!(outcome.blocks_removed, 1);
    assert_eq!(outcome.bytes_freed, 120);
    assert!(
        !astro_ssd_prompt_cache_root
            .path()
            .join("custom-model")
            .exists()
    );
}

#[test]
fn should_return_zero_and_preserve_visual_embeddings_when_blocks_directory_is_absent() {
    let astro_ssd_prompt_cache_root = tempdir().expect("create astro_ssd_prompt_cache root");
    let visual_file = astro_ssd_prompt_cache_root
        .path()
        .join("custom-model/rev-1/visual_embeddings/img01.safetensors");
    write_test_file(&visual_file, &[7_u8; 55]);

    let outcome = clear_astro_ssd_prompt_cache_directory_with_scope(
        astro_ssd_prompt_cache_root.path(),
        Some("custom-model"),
        AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
    )
    .expect("visual-only astro_ssd_prompt_cache clear should succeed with zero removals");

    assert_eq!(outcome.blocks_removed, 0);
    assert_eq!(outcome.bytes_freed, 0);
    assert!(visual_file.is_file());
}

#[test]
fn should_reject_unsafe_model_id_or_symlinked_blocks_directory_on_language_only_clear() {
    let astro_ssd_prompt_cache_root = tempdir().expect("create astro_ssd_prompt_cache root");
    let unsafe_path_result = clear_astro_ssd_prompt_cache_directory_with_scope(
        astro_ssd_prompt_cache_root.path(),
        Some("../outside"),
        AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
    );
    assert!(matches!(
        unsafe_path_result,
        Err(AstroSsdPromptCacheDiskStoreError::UnsafeAstroSsdPromptCacheDirectory { .. })
    ));

    #[cfg(unix)]
    {
        let external_target = tempdir().expect("create external target");
        let revision_dir = astro_ssd_prompt_cache_root
            .path()
            .join("symlink-model/rev-1");
        fs::create_dir_all(&revision_dir).expect("create revision dir");
        std::os::unix::fs::symlink(external_target.path(), revision_dir.join("blocks"))
            .expect("create symlinked blocks dir");

        let symlink_result = clear_astro_ssd_prompt_cache_directory_with_scope(
            astro_ssd_prompt_cache_root.path(),
            Some("symlink-model"),
            AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
        );
        assert!(matches!(
            symlink_result,
            Err(AstroSsdPromptCacheDiskStoreError::UnsafeAstroSsdPromptCacheDirectory { .. })
        ));
    }
}

#[test]
fn should_clear_indexed_blocks_while_retaining_indexed_visual_embeddings() {
    let mut index = AstroSsdPromptCacheDiskStoreIndex::default();
    let block_hash = [1_u8; 32];
    let visual_hash = [2_u8; 32];
    index.insert_block(
        block_hash,
        TrackedAstroSsdPromptCacheBlock {
            block_directory_path: "/astro_ssd_prompt_cache/blocks/1".into(),
            block_index: 0,
            parent_block_hash: None,
            token_count: 2_048,
            is_partial_tail: true,
            lineage_anchor_digest: None,
            is_pinned: false,
            sequence_state_file: Some(TrackedAstroSsdPromptCacheFile {
                file_path: "/astro_ssd_prompt_cache/blocks/1/seq.safetensors".into(),
                file_size_bytes: 1_024,
            }),
            boundary_state_file: None,
        },
    );
    index.insert_file(
        AstroSsdPromptCacheFileKind::VisualEmbedding,
        visual_hash,
        TrackedAstroSsdPromptCacheFile {
            file_path: "/astro_ssd_prompt_cache/visual_embeddings/2.safetensors".into(),
            file_size_bytes: 2_048,
        },
    );

    index.clear_blocks_preserving_visual_embeddings();

    assert!(index.block(&block_hash).is_none());
    assert!(
        index
            .candidate_partial_tail_token_counts(None, 0, 4_096)
            .is_empty()
    );
    assert!(
        index
            .file(AstroSsdPromptCacheFileKind::VisualEmbedding, &visual_hash)
            .is_some()
    );
}
