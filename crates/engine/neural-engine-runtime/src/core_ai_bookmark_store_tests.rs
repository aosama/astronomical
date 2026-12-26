use std::fs;

use super::{CoreAiBookmarkStamp, CoreAiBookmarkStore, compute_aimodel_content_sha256};

fn sample_stamp(sha: &str, arch: &str, build: &str) -> CoreAiBookmarkStamp {
    CoreAiBookmarkStamp {
        source_content_sha256: sha.to_owned(),
        device_architecture: arch.to_owned(),
        macos_build_version: build.to_owned(),
        prefer_neural_engine: true,
    }
}

#[test]
fn should_persist_lookup_and_evict_stale_core_ai_bookmarks_across_stamp_changes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cache_dir = temp.path().join("astro_neural_engine_program_cache");
    let aimodel_dir = temp.path().join("chunk_00.aimodel");
    fs::create_dir_all(aimodel_dir.join("weights")).expect("create aimodel dir");
    fs::write(aimodel_dir.join("model.mil"), b"mil-v1").expect("write mil");
    fs::write(aimodel_dir.join("weights/weight.bin"), b"weights-v1").expect("write weights");

    let sha_v1 = compute_aimodel_content_sha256(&aimodel_dir).expect("hash dir");
    let stamp_v1 = sample_stamp(&sha_v1, "h17s", "26A434");
    let store = CoreAiBookmarkStore::new(&cache_dir);

    store
        .record_bookmark(&aimodel_dir, stamp_v1.clone(), &[0xde, 0xad, 0xbe, 0xef])
        .expect("record bookmark");

    // Matching stamp returns the exact bookmark without calling eviction.
    let mut evicted: Vec<Vec<u8>> = Vec::new();
    let hit = store.lookup_valid_bookmark(&aimodel_dir, &stamp_v1, |bytes| {
        evicted.push(bytes.to_vec());
    });
    assert_eq!(hit, Some(vec![0xde, 0xad, 0xbe, 0xef]));
    assert!(evicted.is_empty());

    // Updating the `.aimodel` weights changes `source_content_sha256`, evicting the stale bookmark.
    fs::write(aimodel_dir.join("weights/weight.bin"), b"weights-v2").expect("update weights");
    let sha_v2 = compute_aimodel_content_sha256(&aimodel_dir).expect("hash v2");
    assert_ne!(sha_v1, sha_v2);
    let stamp_v2 = sample_stamp(&sha_v2, "h17s", "26A434");

    let miss = store.lookup_valid_bookmark(&aimodel_dir, &stamp_v2, |bytes| {
        evicted.push(bytes.to_vec());
    });
    assert_eq!(miss, None);
    assert_eq!(evicted, vec![vec![0xde, 0xad, 0xbe, 0xef]]);

    // Subsequent lookup does not re-evict an already-pruned entry.
    let second_miss = store.lookup_valid_bookmark(&aimodel_dir, &stamp_v2, |bytes| {
        evicted.push(bytes.to_vec());
    });
    assert_eq!(second_miss, None);
    assert_eq!(evicted.len(), 1);
}

#[test]
fn should_reject_empty_bookmarks_missing_sources_and_recover_from_corrupt_ledger() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = CoreAiBookmarkStore::new(temp.path());
    let model_file = temp.path().join("head.aimodel");
    fs::write(&model_file, b"head-bytes").expect("write file");
    let sha = compute_aimodel_content_sha256(&model_file).expect("hash file");
    let stamp = sample_stamp(&sha, "h17s", "26A434");

    assert!(
        store
            .record_bookmark(&model_file, stamp.clone(), &[])
            .is_err()
    );
    assert!(compute_aimodel_content_sha256(&temp.path().join("missing.aimodel")).is_err());

    // Corrupt JSON on disk degrades gracefully to a cache miss and heals on next write.
    fs::write(store.ledger_path(), b"{corrupt json").expect("write corrupt ledger");
    assert_eq!(
        store.lookup_valid_bookmark(&model_file, &stamp, |_| {}),
        None
    );
    store
        .record_bookmark(&model_file, stamp.clone(), &[0x01, 0x02])
        .expect("heals corrupt ledger");
    assert_eq!(
        store.lookup_valid_bookmark(&model_file, &stamp, |_| {}),
        Some(vec![0x01, 0x02])
    );
    assert_eq!(
        store.remove_bookmark(&model_file).expect("remove"),
        Some(vec![0x01, 0x02])
    );
    assert_eq!(
        store.lookup_valid_bookmark(&model_file, &stamp, |_| {}),
        None
    );
}
