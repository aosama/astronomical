use std::fs;
use std::path::{Path, PathBuf};

use config::{NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME, PathTrash, PathTrashError};
use ipc_protocol::NeuralEnginePrefillStatus;

use super::{
    ProgramSettlement, program_settlement_of, reclaim_settled_not_worthwhile_sets,
    status_after_verdict,
};
use crate::qwen3_5_core::neural_engine::neural_engine_chunk_comparison::{
    ChunkComparisonVerdict, not_worthwhile_reason,
};
use crate::qwen3_5_core::neural_engine::neural_engine_program_speed_record::ProgramSpeedRecord;

fn active_status() -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Active {
        layer_program_count: 32,
        neural_engine_tokens_per_chunk: 960,
        chunk_token_count: 2_048,
        measured_memory_bytes: 3_000,
        measured_speed_percent: None,
    }
}

#[test]
fn should_add_the_gain_to_an_active_status_when_worthwhile() {
    let settled_status = status_after_verdict(
        ChunkComparisonVerdict::Worthwhile { gain: 1.18 },
        &active_status(),
    );
    let NeuralEnginePrefillStatus::Active {
        layer_program_count,
        measured_memory_bytes,
        measured_speed_percent,
        ..
    } = settled_status
    else {
        panic!("the programs stay active: {settled_status:?}");
    };
    assert_eq!(layer_program_count, 32);
    assert_eq!(measured_memory_bytes, 3_000);
    assert_eq!(measured_speed_percent, Some(118));
}

#[test]
fn should_report_unavailable_with_the_gain_when_slower() {
    let settled_status = status_after_verdict(
        ChunkComparisonVerdict::NotWorthwhile { gain: 0.91 },
        &active_status(),
    );
    assert_eq!(
        settled_status,
        NeuralEnginePrefillStatus::Unavailable {
            reason: not_worthwhile_reason(0.91)
        }
    );
    assert!(not_worthwhile_reason(0.91).contains("0.91 times"));
}

#[test]
fn should_leave_another_status_alone_when_worthwhile() {
    assert_eq!(
        status_after_verdict(
            ChunkComparisonVerdict::Worthwhile { gain: 1.1 },
            &NeuralEnginePrefillStatus::Off
        ),
        NeuralEnginePrefillStatus::Off
    );
}

#[test]
fn should_release_failed_programs_ahead_of_any_verdict() {
    let verdict = ChunkComparisonVerdict::Worthwhile { gain: 1.2 };
    assert_eq!(
        program_settlement_of(true, false, Some(verdict)),
        Some(ProgramSettlement::ReleaseAfterFailure)
    );
    assert_eq!(
        program_settlement_of(true, true, None),
        Some(ProgramSettlement::ReleaseAfterFailure)
    );
}

#[test]
fn should_report_a_verdict_once() {
    let verdict = ChunkComparisonVerdict::NotWorthwhile { gain: 0.9 };
    assert_eq!(
        program_settlement_of(false, false, Some(verdict)),
        Some(ProgramSettlement::ReportVerdict(verdict))
    );
    assert_eq!(program_settlement_of(false, true, Some(verdict)), None);
}

#[test]
fn should_have_nothing_to_do_before_a_verdict() {
    assert_eq!(program_settlement_of(false, false, None), None);
}

struct StubTrash {
    trash_destination: PathBuf,
}

impl PathTrash for StubTrash {
    fn is_available(&self) -> bool {
        true
    }

    fn move_to_trash(&self, target_path: &Path) -> Result<(), PathTrashError> {
        let item_name = target_path
            .file_name()
            .expect("path has a leaf name")
            .to_string_lossy();
        fs::rename(
            target_path,
            self.trash_destination.join(format!("trashed-{item_name}")),
        )
        .map_err(|_| PathTrashError::Failed)
    }
}

#[test]
fn should_reclaim_mlmodelc_bundles_to_trash_on_not_worthwhile_and_keep_speed_verdict_readable() {
    let fixture = tempfile::tempdir().expect("tempdir");
    let mlp_set_dir = fixture.path().join("mlp-v1-960-of-2048");
    let gate_set_dir = fixture.path().join("output-gate-v2-2048");
    let trash_dir = fixture.path().join("trash");
    fs::create_dir_all(mlp_set_dir.join("layer-0.mlmodelc")).expect("mlp layer dir");
    fs::write(mlp_set_dir.join("layer-0.mlmodelc/weight.bin"), [1_u8; 512]).expect("mlp weights");
    fs::write(mlp_set_dir.join("layer-0.placement-verified"), "macOS 26.0").expect("placement");
    fs::write(
        mlp_set_dir.join(NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME),
        "{}",
    )
    .expect("manifest");
    fs::create_dir_all(gate_set_dir.join("layer-0.mlmodelc")).expect("gate layer dir");
    fs::create_dir_all(&trash_dir).expect("trash dir");

    let speed_record = ProgramSpeedRecord::new(&mlp_set_dir, "macOS 26.0; M5 Pro".to_owned());
    speed_record.record_gain(0.89);

    reclaim_settled_not_worthwhile_sets(
        Some(&mlp_set_dir),
        Some(&gate_set_dir),
        &StubTrash {
            trash_destination: trash_dir,
        },
    );

    assert!(!mlp_set_dir.join("layer-0.mlmodelc").exists());
    assert!(!mlp_set_dir.join("layer-0.placement-verified").exists());
    assert!(!gate_set_dir.exists());
    assert_eq!(
        speed_record.recorded_verdict(),
        Some(ChunkComparisonVerdict::NotWorthwhile { gain: 0.89 })
    );
}
