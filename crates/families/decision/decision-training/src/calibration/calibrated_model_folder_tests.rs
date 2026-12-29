//! Unit tests for the proven copy of a model folder.

use decision_contract::DecisionQuestionKind;
use decision_contract::calibration_file::{KindCalibration, parse_calibration_document};
use decision_contract::decision_adapters_file::LinearAdapter;
use decision_contract::head_tuning_file::TunedTensor;

use super::*;
use crate::test_support::ROMEO_AND_JULIET_LINES;

#[derive(Default)]
struct RecordedProgress {
    reports: Vec<(u64, u64)>,
}

impl FolderCopyProgress for RecordedProgress {
    fn report(&mut self, processed_bytes: u64, total_bytes: u64) {
        self.reports.push((processed_bytes, total_bytes));
    }
}

fn noul_calibration() -> CalibrationOverride {
    CalibrationOverride {
        noul: Some(KindCalibration {
            temperature: 3.5,
            range_temperatures: Vec::new(),
            fitted_question_count: 100,
        }),
        ..CalibrationOverride::default()
    }
}

/// A small model folder: weights, a config, a nested folder, and a weights
/// file reached through a symbolic link, as in a Hugging Face snapshot.
fn source_model_folder(parent_directory: &Path) -> PathBuf {
    let source_directory = parent_directory.join("laya-source");
    fs::create_dir_all(source_directory.join("multilingual")).unwrap();
    fs::write(
        source_directory.join("config.json"),
        br#"{"model_type": "laya"}"#,
    )
    .unwrap();
    let weight_bytes: Vec<u8> = (0..3 * COMPARISON_READ_BYTES + 17)
        .map(|byte_position| (byte_position % 251) as u8)
        .collect();
    fs::write(source_directory.join("model.safetensors"), &weight_bytes).unwrap();
    fs::write(
        source_directory.join("multilingual").join("tokenizer.json"),
        ROMEO_AND_JULIET_LINES[0],
    )
    .unwrap();
    let blob_path = parent_directory.join("blob-tokenizer-config");
    fs::write(&blob_path, ROMEO_AND_JULIET_LINES[1]).unwrap();
    std::os::unix::fs::symlink(&blob_path, source_directory.join("tokenizer_config.json")).unwrap();
    source_directory
}

fn whole_folder(model_directory: &Path) -> SourceModelFolder<'_> {
    SourceModelFolder {
        model_directory,
        other_model_subdirectories: &[],
    }
}

fn copy_whole_folder(
    source_directory: &Path,
    output_directory: &Path,
    additions: FolderAdditions<'_>,
) -> Result<(), CalibratedFolderError> {
    write_calibrated_model_folder(
        &whole_folder(source_directory),
        output_directory,
        additions,
        &mut RecordedProgress::default(),
    )
}

fn calibration_only(calibration_override: &CalibrationOverride) -> FolderAdditions<'_> {
    FolderAdditions {
        calibration_override: Some(calibration_override),
        head_tuning: None,
        decision_adapters: None,
        training_record: None,
    }
}

fn scorer_bias_tuning(bias_value: f32) -> HeadTuning {
    HeadTuning {
        tensors: vec![TunedTensor {
            name: "scorer.layers.3.bias".to_owned(),
            shape: vec![1],
            values: vec![bias_value],
        }],
    }
}

/// Two add-ons, given out of name order, as a caller might build them.
fn two_layer_adapters() -> DecisionAdapters {
    DecisionAdapters {
        adapters: vec![
            LinearAdapter {
                target: "head.layers.0.linear1".to_owned(),
                rank: 1,
                input_width: 2,
                output_width: 2,
                down_values: vec![0.5, -0.5],
                up_values: vec![1.0e-3, -2.0e-3],
            },
            LinearAdapter {
                target: "encoder.layers.0.attn.Wo".to_owned(),
                rank: 1,
                input_width: 2,
                output_width: 1,
                down_values: vec![0.25, 0.75],
                up_values: vec![0.0],
            },
        ],
    }
}

fn not_judged_record() -> TrainingRecord {
    TrainingRecord {
        verdict: decision_contract::training_record::RecordedVerdict::NotJudged,
        labelled_question_count: 1,
        distinct_state_count: 1,
        warnings: vec!["compared only on the examples it learned from".to_owned()],
    }
}

fn snapshot_of(directory: &Path, other_models: &[PathBuf]) -> Vec<(PathBuf, Vec<u8>)> {
    let mut found_files = Vec::new();
    for source_file in
        source_files(directory, other_models, &[DECISION_CALIBRATION_FILE_NAME]).unwrap()
    {
        let file_bytes = fs::read(directory.join(&source_file.relative_path)).unwrap();
        found_files.push((source_file.relative_path, file_bytes));
    }
    found_files
}

#[test]
fn should_copy_model_files_resolve_symlinks_and_report_progress() {
    let work_directory = tempfile::tempdir().unwrap();
    let source_directory = source_model_folder(work_directory.path());
    let source_before = snapshot_of(&source_directory, &[]);
    let output_directory = work_directory
        .path()
        .join("calibrated")
        .join("verona")
        .join("kev");
    let mut recorded_progress = RecordedProgress::default();
    write_calibrated_model_folder(
        &whole_folder(&source_directory),
        &output_directory,
        calibration_only(&noul_calibration()),
        &mut recorded_progress,
    )
    .unwrap();

    assert_eq!(snapshot_of(&source_directory, &[]), source_before);
    assert_eq!(snapshot_of(&output_directory, &[]), source_before);
    assert!(
        !fs::symlink_metadata(output_directory.join("tokenizer_config.json"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let written_calibration = parse_calibration_document(
        &fs::read(output_directory.join(DECISION_CALIBRATION_FILE_NAME)).unwrap(),
    )
    .unwrap();
    assert_eq!(
        written_calibration.temperature_for(DecisionQuestionKind::Noul, 2),
        Some(3.5)
    );
    let expected_bytes: u64 =
        source_files(&source_directory, &[], &[DECISION_CALIBRATION_FILE_NAME])
            .unwrap()
            .iter()
            .map(|source_file| source_file.byte_count)
            .sum();
    assert_eq!(
        recorded_progress.reports.last().copied(),
        Some((expected_bytes, expected_bytes))
    );
}

#[test]
fn should_omit_library_bookkeeping_and_other_bundled_models() {
    let work_directory = tempfile::tempdir().unwrap();
    let source_directory = source_model_folder(work_directory.path());
    fs::write(
        source_directory.join(".astronomical-library-provenance.json"),
        br#"{"provider_model_id":"cavi-ai/laya-MLX-8bit"}"#,
    )
    .unwrap();
    fs::create_dir_all(source_directory.join(".cache").join("huggingface")).unwrap();
    fs::write(
        source_directory
            .join(".cache")
            .join("huggingface")
            .join("meta"),
        ROMEO_AND_JULIET_LINES[2],
    )
    .unwrap();
    let bundled_checkpoint = source_directory.join("multilingual-checkpoint");
    fs::create_dir(&bundled_checkpoint).unwrap();
    fs::write(
        bundled_checkpoint.join("config.json"),
        br#"{"model_type": "laya"}"#,
    )
    .unwrap();

    let other_models = [PathBuf::from("multilingual-checkpoint")];
    let output_directory = work_directory.path().join("laya-calibrated");
    write_calibrated_model_folder(
        &SourceModelFolder {
            model_directory: &source_directory,
            other_model_subdirectories: &other_models,
        },
        &output_directory,
        calibration_only(&noul_calibration()),
        &mut RecordedProgress::default(),
    )
    .unwrap();

    assert!(
        !output_directory
            .join(".astronomical-library-provenance.json")
            .exists()
    );
    assert!(!output_directory.join(".cache").exists());
    assert!(!output_directory.join("multilingual-checkpoint").exists());
    assert!(
        output_directory
            .join("multilingual")
            .join("tokenizer.json")
            .exists()
    );
    assert!(bundled_checkpoint.join("config.json").exists());
}

#[test]
fn should_compare_identical_empty_and_diverging_files_across_chunk_boundaries() {
    let work_directory = tempfile::tempdir().unwrap();
    let first_empty = work_directory.path().join("first-empty");
    let second_empty = work_directory.path().join("second-empty");
    fs::write(&first_empty, b"").unwrap();
    fs::write(&second_empty, b"").unwrap();
    assert!(files_are_identical(&first_empty, &second_empty).unwrap());

    let original_path = work_directory.path().join("original");
    let same_path = work_directory.path().join("same");
    let one_byte_off_path = work_directory.path().join("one-byte-off");
    let longer_path = work_directory.path().join("longer");
    let original_bytes = vec![7_u8; COMPARISON_READ_BYTES + 5];
    let mut one_byte_off = original_bytes.clone();
    *one_byte_off.last_mut().unwrap() = 8;
    let mut longer = original_bytes.clone();
    longer.push(7);
    fs::write(&original_path, &original_bytes).unwrap();
    fs::write(&same_path, &original_bytes).unwrap();
    fs::write(&one_byte_off_path, &one_byte_off).unwrap();
    fs::write(&longer_path, &longer).unwrap();
    assert!(files_are_identical(&original_path, &same_path).unwrap());
    assert!(!files_are_identical(&original_path, &one_byte_off_path).unwrap());
    assert!(!files_are_identical(&original_path, &longer_path).unwrap());
}

#[test]
fn should_write_trained_head_and_sorted_adapters_without_empty_calibration() {
    let work_directory = tempfile::tempdir().unwrap();
    let source_directory = source_model_folder(work_directory.path());
    let output_directory = work_directory.path().join("laya-whole");

    copy_whole_folder(
        &source_directory,
        &output_directory,
        FolderAdditions {
            calibration_override: None,
            head_tuning: Some((&scorer_bias_tuning(0.75), TunableHeadFamily::Laya)),
            decision_adapters: Some(&two_layer_adapters()),
            training_record: None,
        },
    )
    .unwrap();

    // Without a calibration override, none is written because an empty one would not load.
    assert!(
        !output_directory
            .join(DECISION_CALIBRATION_FILE_NAME)
            .exists()
    );
    let tuning_bytes = fs::read(output_directory.join(DECISION_HEAD_TUNING_FILE_NAME)).unwrap();
    assert_eq!(
        parse_head_tuning(&tuning_bytes, TunableHeadFamily::Laya).unwrap(),
        scorer_bias_tuning(0.75)
    );
    let parsed_adapters = parse_decision_adapters(
        &fs::read(output_directory.join(DECISION_ADAPTERS_FILE_NAME)).unwrap(),
    )
    .unwrap();
    assert_eq!(parsed_adapters.adapters.len(), 2);
    assert_eq!(
        parsed_adapters.adapters[0].target,
        "encoder.layers.0.attn.Wo"
    );
    assert_eq!(parsed_adapters.adapters[1].up_values, vec![1.0e-3, -2.0e-3]);
}

#[test]
fn should_preserve_or_replace_existing_additions_when_recalibrating_or_retraining() {
    let work_directory = tempfile::tempdir().unwrap();
    let source_directory = source_model_folder(work_directory.path());
    let earlier_tuning = head_tuning_bytes(&scorer_bias_tuning(0.5)).unwrap();
    let earlier_adapters = decision_adapters_bytes(&two_layer_adapters()).unwrap();
    fs::write(
        source_directory.join(DECISION_CALIBRATION_FILE_NAME),
        b"stale",
    )
    .unwrap();
    fs::write(
        source_directory.join(DECISION_HEAD_TUNING_FILE_NAME),
        &earlier_tuning,
    )
    .unwrap();
    fs::write(
        source_directory.join(DECISION_ADAPTERS_FILE_NAME),
        &earlier_adapters,
    )
    .unwrap();
    fs::write(
        source_directory.join(DECISION_TRAINING_RECORD_FILE_NAME),
        b"earlier",
    )
    .unwrap();

    let recalibrated = work_directory.path().join("laya-recalibrated");
    let fresh_record = not_judged_record();
    let baseline_calibration = noul_calibration();
    let recalibrate_additions = FolderAdditions {
        training_record: Some(&fresh_record),
        ..calibration_only(&baseline_calibration)
    };
    copy_whole_folder(&source_directory, &recalibrated, recalibrate_additions).unwrap();
    let calibration_bytes = fs::read(recalibrated.join(DECISION_CALIBRATION_FILE_NAME)).unwrap();
    assert!(parse_calibration_document(&calibration_bytes).is_ok());
    assert_eq!(
        fs::read(recalibrated.join(DECISION_HEAD_TUNING_FILE_NAME)).unwrap(),
        earlier_tuning
    );
    assert_eq!(
        fs::read(recalibrated.join(DECISION_ADAPTERS_FILE_NAME)).unwrap(),
        earlier_adapters
    );
    let record_bytes = fs::read(recalibrated.join(DECISION_TRAINING_RECORD_FILE_NAME)).unwrap();
    assert_eq!(
        decision_contract::training_record::parse_training_record(&record_bytes).unwrap(),
        fresh_record
    );

    let mut single_adapter = two_layer_adapters();
    single_adapter.adapters.truncate(1);
    let retrained = work_directory.path().join("laya-retrained");
    let retrain_additions = FolderAdditions {
        calibration_override: None,
        head_tuning: Some((&scorer_bias_tuning(2.0), TunableHeadFamily::Laya)),
        decision_adapters: Some(&single_adapter),
        training_record: None,
    };
    copy_whole_folder(&source_directory, &retrained, retrain_additions).unwrap();
    let retrained_tuning = fs::read(retrained.join(DECISION_HEAD_TUNING_FILE_NAME)).unwrap();
    assert_eq!(
        parse_head_tuning(&retrained_tuning, TunableHeadFamily::Laya).unwrap(),
        scorer_bias_tuning(2.0)
    );
    let retrained_adapters = fs::read(retrained.join(DECISION_ADAPTERS_FILE_NAME)).unwrap();
    assert_eq!(
        parse_decision_adapters(&retrained_adapters).unwrap(),
        single_adapter
    );
}

#[test]
fn should_refuse_existing_or_overlapping_outputs_missing_sources_and_unwritable_tunings() {
    let work_directory = tempfile::tempdir().unwrap();
    let source_directory = source_model_folder(work_directory.path());
    let baseline_calibration = noul_calibration();
    let calibration_additions = calibration_only(&baseline_calibration);

    let taken_output = work_directory.path().join("taken");
    fs::create_dir(&taken_output).unwrap();
    assert!(matches!(
        copy_whole_folder(&source_directory, &taken_output, calibration_additions),
        Err(CalibratedFolderError::OutputExists { .. })
    ));

    for overlapping in [
        source_directory.join("calibrated"),
        source_directory.join("later").join("calibrated"),
    ] {
        assert!(matches!(
            copy_whole_folder(
                &source_directory,
                &overlapping,
                calibration_only(&noul_calibration())
            ),
            Err(CalibratedFolderError::OutputOverlapsSource)
        ));
    }
    assert!(!source_directory.join("calibrated").exists());
    assert!(!source_directory.join("later").exists());

    let missing_source = work_directory.path().join("no-such-model");
    let missing_output = work_directory.path().join("from-missing");
    assert!(matches!(
        copy_whole_folder(
            &missing_source,
            &missing_output,
            calibration_only(&noul_calibration())
        ),
        Err(CalibratedFolderError::Io { .. })
    ));
    assert!(!missing_output.exists());
    assert!(!partial_directory_for(&missing_output).exists());

    let broken_output = work_directory.path().join("laya-broken");
    let short_tensor = HeadTuning {
        tensors: vec![TunedTensor {
            name: "scorer.layers.1.weight".to_owned(),
            shape: vec![2, 2],
            values: vec![1.0],
        }],
    };
    let broken_additions = FolderAdditions {
        calibration_override: None,
        head_tuning: Some((&short_tensor, TunableHeadFamily::Laya)),
        decision_adapters: None,
        training_record: None,
    };
    assert!(matches!(
        copy_whole_folder(&source_directory, &broken_output, broken_additions),
        Err(CalibratedFolderError::TuningUnwritable(_))
    ));
    assert!(!broken_output.exists());
    assert!(!partial_directory_for(&broken_output).exists());
}
