use std::path::Path;

use crate::core_ai::{
    CoreAiCachePolicy, CoreAiError, CoreAiFp16Input, CoreAiModel, CoreAiSpecializationConfig,
    delete_cached_bookmark, device_architecture_name, has_core_ai_neural_engine,
    is_core_ai_available,
};

#[test]
fn should_report_consistent_core_ai_availability_and_architecture_contract() {
    let available = is_core_ai_available();
    let arch = device_architecture_name();
    if available {
        let arch_name = arch.expect("macOS 27+ CoreAI must report a non-empty SoC architecture");
        assert!(!arch_name.is_empty());
        assert!(
            arch_name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        );
        if crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
            assert!(
                has_core_ai_neural_engine(),
                "Apple Silicon Mac with ANE should report .neuralEngine in CoreAI ComputeUnitKind"
            );
        }
    } else {
        assert!(arch.is_none());
        assert!(!has_core_ai_neural_engine());
    }
}

#[test]
fn should_reject_missing_paths_interior_nuls_and_corrupt_bookmarks_cleanly() {
    let missing_load = CoreAiModel::load_from_path(Path::new("/nonexistent/model.aimodelc"), true);
    assert!(matches!(missing_load, Err(CoreAiError::Load(_))));

    let nul_load = CoreAiModel::load_from_path(Path::new("bad\0path.aimodelc"), true);
    assert_eq!(nul_load.err(), Some(CoreAiError::InteriorNul));

    let missing_specialize = CoreAiModel::specialize_persistent(
        Path::new("/nonexistent/model.aimodel"),
        &CoreAiSpecializationConfig {
            cache_policy: CoreAiCachePolicy::Persistent,
            prefer_neural_engine: true,
            app_group_identifier: None,
        },
    );
    assert!(matches!(
        missing_specialize,
        Err(CoreAiError::Specialize(_))
    ));

    assert!(matches!(
        CoreAiModel::from_bookmark(&[]),
        Err(CoreAiError::Bookmark(_))
    ));
    assert!(matches!(
        CoreAiModel::from_bookmark(b"not-a-valid-coreai-bookmark"),
        Err(CoreAiError::Bookmark(_))
    ));
    assert!(matches!(
        delete_cached_bookmark(&[]),
        Err(CoreAiError::Bookmark(_))
    ));
}

#[test]
fn should_validate_fp16_input_tensor_shapes_before_crossing_ffi() {
    use super::super::function::prepare_fp16_inputs;

    let valid = prepare_fp16_inputs(&[CoreAiFp16Input {
        name: "x",
        shape: &[1, 4, 1, 2],
        fp16_elements: &[0_u16; 8],
    }])
    .expect("matching element count prepares cleanly");
    assert_eq!(valid.ranks, vec![4]);
    assert_eq!(valid.element_counts, vec![8]);

    let mismatched = prepare_fp16_inputs(&[CoreAiFp16Input {
        name: "x",
        shape: &[1, 4, 1, 2],
        fp16_elements: &[0_u16; 7],
    }]);
    assert_eq!(
        mismatched.err(),
        Some(CoreAiError::TensorElementCount {
            name: "x".into(),
            expected: 8,
            actual: 7,
        })
    );

    let zero_rank = prepare_fp16_inputs(&[CoreAiFp16Input {
        name: "scalar",
        shape: &[],
        fp16_elements: &[0_u16; 1],
    }]);
    assert!(matches!(
        zero_rank,
        Err(CoreAiError::TensorElementCount { .. })
    ));
}
