use std::path::Path;
use std::rc::Rc;

use decision_contract::calibration_file::DECISION_CALIBRATION_FILE_NAME;
use decision_contract::decision_training_job::TrainingExample;
use decision_contract::head_tuning_file::{HeadTuning, TunableHeadFamily};
use decision_contract::{
    DecisionFailure, DecisionQuestion, HeadInputRequest, OrderedJsonValue, QuestionOutcome,
    parse_system_one_questions,
};
use mlx_bridge::{MlxArray, MlxCError};
use runtime_integration::MlxMemoryLimits;

use super::{QwenDecisionFamilyAdapter, QwenDecisionFamilySpec, require_loaded_qwen_state};
use crate::adapter_training::whole_model_scorer::{
    MicroBatchLogitInputs, PlannedGradientUnit, QwenWholeModelSpec,
};
use crate::decision_models::decision_engine_shell::{
    DecisionEngineShell, DecisionFamily, LoadedDecisionModel,
};
use crate::decision_models::training::question_selection::RowSource;
use crate::qwen_backbone::{HoldsDecisionBackbone, QwenDecisionBackbone};

struct StubLoadedState {
    backbone: QwenDecisionBackbone,
}

impl HoldsDecisionBackbone for StubLoadedState {
    fn decision_backbone(&self) -> &QwenDecisionBackbone {
        &self.backbone
    }

    fn decision_backbone_mut(&mut self) -> &mut QwenDecisionBackbone {
        &mut self.backbone
    }
}

struct StubWholeModelSpec;

impl QwenWholeModelSpec for StubWholeModelSpec {
    type LoadedState = StubLoadedState;
    type TokenizedExample = ();
    type TunedHead = ();
    type PassUnit = ();
    const TRAINING_BYTES_PER_PADDED_TOKEN: usize = 1_024;

    fn tokenize_example(
        _loaded_state: &StubLoadedState,
        _example: &TrainingExample,
    ) -> Result<(), DecisionFailure> {
        Ok(())
    }

    fn build_tuned_head(
        _loaded_state: &StubLoadedState,
        _head_tuning: &HeadTuning,
    ) -> Result<(), DecisionFailure> {
        Ok(())
    }

    fn served_example_question_logits(
        _loaded_state: &StubLoadedState,
        _example: &(),
        _tuned_head: &(),
        _question_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>, DecisionFailure> {
        Ok(Vec::new())
    }

    fn plan_gradient_units(
        _examples: &[()],
        _row_sources: &[RowSource],
        _row_numbers: &[usize],
    ) -> Vec<PlannedGradientUnit<()>> {
        Vec::new()
    }

    fn padded_micro_batch_logits(
        _loaded_state: &StubLoadedState,
        _examples: &[()],
        _pass_units: &[()],
        _logit_inputs: &MicroBatchLogitInputs<'_>,
    ) -> Result<MlxArray, MlxCError> {
        Err(MlxCError {
            operation: "stub",
            description: "unused".to_owned(),
        })
    }
}

struct StubFamilySpec;

impl QwenDecisionFamilySpec for StubFamilySpec {
    type LoadedState = StubLoadedState;
    type WholeModel = StubWholeModelSpec;
    const FAMILY_NAME: &'static str = "StubQwen";
    const TUNABLE_FAMILY: TunableHeadFamily = TunableHeadFamily::Kev;

    fn validate_folder_settings(model_directory: &Path) -> Result<(), DecisionFailure> {
        if model_directory.join("settings.ok").is_file() {
            Ok(())
        } else {
            Err(DecisionFailure::fatal_execution("missing settings.ok"))
        }
    }

    fn load_qwen_state(
        _model_directory: &Path,
        _memory_limits: MlxMemoryLimits,
    ) -> Result<LoadedDecisionModel<StubLoadedState>, DecisionFailure> {
        Err(DecisionFailure::fatal_execution("load not exercised"))
    }

    fn answer_every_question(
        _loaded_state: &Rc<StubLoadedState>,
        _state: &OrderedJsonValue,
        _questions: &[DecisionQuestion],
        _head_input_request: HeadInputRequest,
    ) -> Result<(Vec<QuestionOutcome>, u32), DecisionFailure> {
        Ok((Vec::new(), 0))
    }
}

type StubFamily = QwenDecisionFamilyAdapter<StubFamilySpec>;

#[test]
fn should_prepare_valid_folder_and_count_safetensors_weight_bytes() {
    let model_directory = tempfile::tempdir().expect("tempdir should create");
    std::fs::write(model_directory.path().join("settings.ok"), b"ok").unwrap();
    std::fs::write(
        model_directory.path().join("weights.safetensors"),
        [0_u8; 128],
    )
    .unwrap();
    std::fs::write(model_directory.path().join("notes.txt"), [0_u8; 64]).unwrap();

    let prepared = StubFamily::prepare(model_directory.path()).expect("valid folder prepares");
    assert_eq!(prepared.resident_weight_bytes, 128);

    let engine =
        DecisionEngineShell::<StubFamily>::new("stub-id", model_directory.path(), 1_048_576, 0)
            .expect("shell constructs");
    let unloaded_error = require_loaded_qwen_state(&engine)
        .err()
        .expect("unloaded engine must fail");
    assert!(
        unloaded_error
            .to_string()
            .contains("the StubQwen engine was asked to decide before load")
    );
}

#[test]
fn should_refuse_invalid_folder_settings_calibration_and_unloaded_requests() {
    let missing_settings_directory = tempfile::tempdir().expect("tempdir should create");
    assert!(StubFamily::prepare(missing_settings_directory.path()).is_err());

    let broken_calibration_directory = tempfile::tempdir().expect("tempdir should create");
    std::fs::write(
        broken_calibration_directory.path().join("settings.ok"),
        b"ok",
    )
    .unwrap();
    std::fs::write(
        broken_calibration_directory
            .path()
            .join(DECISION_CALIBRATION_FILE_NAME),
        b"{broken",
    )
    .unwrap();
    assert!(StubFamily::prepare(broken_calibration_directory.path()).is_err());

    let empty_state: OrderedJsonValue = serde_json::from_str("{}").unwrap();
    let empty_questions_error = StubFamily::admit_decision(None, &empty_state, &[])
        .err()
        .expect("empty questions must fail");
    assert!(
        empty_questions_error
            .to_string()
            .contains("at least one question")
    );

    let one_question_doc: OrderedJsonValue =
        serde_json::from_str(r#"{"ready": {"type": "noul"}}"#).unwrap();
    let questions = parse_system_one_questions(&one_question_doc).unwrap();
    let unloaded_admit_error = StubFamily::admit_decision(None, &empty_state, &questions)
        .err()
        .expect("unloaded admit must fail");
    assert!(
        unloaded_admit_error
            .to_string()
            .contains("the StubQwen engine was asked to decide before load")
    );
}
