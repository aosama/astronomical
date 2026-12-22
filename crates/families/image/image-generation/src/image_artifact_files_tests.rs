use std::collections::BTreeMap;

use super::{
    ShardMapValidationError, collect_unique_safe_shard_names, open_named_image_files,
    read_named_image_document, transfer_retained_image_documents,
};

#[test]
fn should_open_read_and_transfer_named_documents_and_report_missing_or_oversized_files() {
    let sandbox = tempfile::tempdir().expect("tempdir should create");
    std::fs::create_dir_all(sandbox.path().join("scheduler")).unwrap();
    std::fs::write(sandbox.path().join("model_index.json"), br#"{"ok":true}"#).unwrap();
    std::fs::write(
        sandbox.path().join("scheduler/scheduler_config.json"),
        b"0123456789",
    )
    .unwrap();

    let missing_error =
        open_named_image_files(sandbox.path(), ["model_index.json", "missing/config.json"])
            .expect_err("missing file must fail");
    assert_eq!(missing_error, "missing/config.json");

    let opened = open_named_image_files(
        sandbox.path(),
        ["model_index.json", "scheduler/scheduler_config.json"],
    )
    .expect("present files should open");
    assert_eq!(
        read_named_image_document(&opened, "model_index.json", 64).unwrap(),
        br#"{"ok":true}"#
    );
    assert_eq!(
        read_named_image_document(&opened, "scheduler/scheduler_config.json", 4)
            .expect_err("oversized document must fail"),
        "scheduler/scheduler_config.json"
    );
    assert_eq!(
        read_named_image_document(&opened, "absent.json", 64)
            .expect_err("unopened document must fail"),
        "absent.json"
    );

    let retained = transfer_retained_image_documents(opened).expect("transfer should succeed");
    assert_eq!(retained.len(), 2);
}

#[test]
fn should_collect_sorted_unique_safe_shards_and_reject_empty_or_escaping_maps() {
    assert_eq!(
        collect_unique_safe_shard_names(&BTreeMap::new()),
        Err(ShardMapValidationError::EmptyWeightMap)
    );

    let escaping_weight_map =
        BTreeMap::from([("w".to_owned(), "../escape.safetensors".to_owned())]);
    assert_eq!(
        collect_unique_safe_shard_names(&escaping_weight_map),
        Err(ShardMapValidationError::UnsafeShardPath(
            "../escape.safetensors".to_owned()
        ))
    );

    let valid_weight_map = BTreeMap::from([
        ("b".to_owned(), "part-02.safetensors".to_owned()),
        ("a".to_owned(), "part-01.safetensors".to_owned()),
        ("c".to_owned(), "part-01.safetensors".to_owned()),
    ]);
    assert_eq!(
        collect_unique_safe_shard_names(&valid_weight_map),
        Ok(vec![
            "part-01.safetensors".to_owned(),
            "part-02.safetensors".to_owned(),
        ])
    );
}
