use std::collections::BTreeMap;
use std::fs;

use super::super::manifest::{
    BonsaiAneManifest, BonsaiAneManifestError, sample_manifest_for_tests,
};
use super::{
    BonsaiAneCoreAiComponentFiles, BonsaiAneCoreAiManifest, ResolvedBonsaiAneArtifactKind,
};

fn component_with_h17s_and_portable(stem: &str) -> BonsaiAneCoreAiComponentFiles {
    let mut architecture_files = BTreeMap::new();
    architecture_files.insert("h17s".to_owned(), format!("{stem}.h17s.aimodelc"));
    BonsaiAneCoreAiComponentFiles {
        portable_file: Some(format!("{stem}.aimodel")),
        architecture_files,
    }
}

#[test]
fn should_resolve_soc_precompiled_then_portable_then_coreml_fallback() {
    let bundle_dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = sample_manifest_for_tests();
    manifest.core_ai = Some(BonsaiAneCoreAiManifest {
        output_head: Some(component_with_h17s_and_portable("output_head")),
        chunks: vec![component_with_h17s_and_portable("chunk_00")],
        drafter: None,
        vision_tower: None,
    });
    manifest
        .write_to_directory(bundle_dir.path())
        .expect("manifest with core_ai validates and writes");
    let reloaded =
        BonsaiAneManifest::read_from_directory(bundle_dir.path()).expect("reloads cleanly");
    assert_eq!(reloaded, manifest);

    // 1. Before CoreAI files exist on disk, falls back safely to `.mlmodelc`.
    let fallback = manifest
        .resolve_chunk_artifact(bundle_dir.path(), 0, true, Some("h17s"))
        .unwrap();
    assert_eq!(fallback.kind, ResolvedBonsaiAneArtifactKind::CoreMlCompiled);
    assert_eq!(fallback.file_name, "chunk_00.mlmodelc");

    // 2. When portable `.aimodel` is present and host SoC is `h16g` (no AOT match), selects PortableCoreAi.
    fs::create_dir_all(bundle_dir.path().join("chunk_00.aimodel")).expect("portable dir");
    let portable = manifest
        .resolve_chunk_artifact(bundle_dir.path(), 0, true, Some("h16g"))
        .unwrap();
    assert_eq!(portable.kind, ResolvedBonsaiAneArtifactKind::PortableCoreAi);
    assert_eq!(portable.file_name, "chunk_00.aimodel");

    // 3. When AOT `h17s` `.aimodelc` is present and host is `h17s`, prefers zero-compile PrecompiledCoreAi.
    fs::create_dir_all(bundle_dir.path().join("chunk_00.h17s.aimodelc")).expect("aot dir");
    let precompiled = manifest
        .resolve_chunk_artifact(bundle_dir.path(), 0, true, Some("h17s"))
        .unwrap();
    assert_eq!(
        precompiled.kind,
        ResolvedBonsaiAneArtifactKind::PrecompiledCoreAi {
            architecture: "h17s".to_owned(),
        }
    );
    assert_eq!(precompiled.file_name, "chunk_00.h17s.aimodelc");

    // 4. On macOS 14-26 (`core_ai_available == false`), always selects `.mlmodelc` even if `.aimodelc` exists.
    let older_macos = manifest
        .resolve_chunk_artifact(bundle_dir.path(), 0, false, None)
        .unwrap();
    assert_eq!(
        older_macos.kind,
        ResolvedBonsaiAneArtifactKind::CoreMlCompiled
    );
    assert_eq!(older_macos.file_name, "chunk_00.mlmodelc");
}

#[test]
fn should_reject_unsafe_paths_invalid_arch_keys_and_mismatched_chunk_counts_in_core_ai_manifest() {
    let mut bad_chunks = sample_manifest_for_tests();
    bad_chunks.core_ai = Some(BonsaiAneCoreAiManifest {
        output_head: None,
        chunks: vec![
            BonsaiAneCoreAiComponentFiles::default(),
            BonsaiAneCoreAiComponentFiles::default(),
        ],
        drafter: None,
        vision_tower: None,
    });
    assert!(matches!(
        bad_chunks.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));

    let mut bad_traversal = sample_manifest_for_tests();
    bad_traversal.core_ai = Some(BonsaiAneCoreAiManifest {
        output_head: Some(BonsaiAneCoreAiComponentFiles {
            portable_file: Some("../escape.aimodel".to_owned()),
            architecture_files: BTreeMap::new(),
        }),
        ..BonsaiAneCoreAiManifest::default()
    });
    assert!(matches!(
        bad_traversal.validate(),
        Err(BonsaiAneManifestError::UnsafeFileName { .. })
    ));

    let mut bad_arch = sample_manifest_for_tests();
    let mut arch_map = BTreeMap::new();
    arch_map.insert("h17s/../../bad".to_owned(), "head.aimodelc".to_owned());
    bad_arch.core_ai = Some(BonsaiAneCoreAiManifest {
        output_head: Some(BonsaiAneCoreAiComponentFiles {
            portable_file: None,
            architecture_files: arch_map,
        }),
        ..BonsaiAneCoreAiManifest::default()
    });
    assert!(matches!(
        bad_arch.validate(),
        Err(BonsaiAneManifestError::InvalidField { .. })
    ));
}
