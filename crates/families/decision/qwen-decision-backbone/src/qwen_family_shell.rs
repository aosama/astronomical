//! Shared [`DecisionFamily`] adapter for Qwen3.5-backed decision families
//! (`Kev` and `Clef`, issue #3377).
//!
//! Both families validate their folder settings, calibration overrides, and
//! head-tuning files up front, share `QwenDecisionBackbone` runtime access and
//! non-empty question admission, and construct their whole-model training
//! scorer through [`QwenWholeModelScorer`].

use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;

use decision_contract::decision_training_job::TrainingExample;
use decision_contract::head_tuning_file::TunableHeadFamily;
use decision_contract::{
    DecisionFailure, DecisionQuestion, HeadInputRequest, OrderedJsonValue, QuestionOutcome,
};
use decision_training::head_parameters::ParameterLayout;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::adapter_training::whole_model_scorer::{QwenWholeModelScorer, QwenWholeModelSpec};
use crate::decision_models::calibration_override::read_calibration_override;
use crate::decision_models::decision_engine_shell::{
    AdmittedDecision, DecisionEngineShell, DecisionFamily, LoadedDecisionModel, PreparedFolder,
    admit_questions_then_load, safetensors_bytes_in,
};
use crate::decision_models::head_tuning::read_head_tuning;
use crate::decision_models::training::question_selection::RowSource;
use crate::decision_models::training::training_session::WholeModelScorer;
use crate::qwen_backbone::HoldsDecisionBackbone;

/// Family-specific hooks for a decision model built on [`QwenDecisionBackbone`].
pub trait QwenDecisionFamilySpec: 'static {
    type LoadedState: HoldsDecisionBackbone + 'static;
    type WholeModel: QwenWholeModelSpec<LoadedState = Self::LoadedState>;

    const FAMILY_NAME: &'static str;
    const TUNABLE_FAMILY: TunableHeadFamily;

    fn validate_folder_settings(model_directory: &Path) -> Result<(), DecisionFailure>;

    fn load_qwen_state(
        model_directory: &Path,
        memory_limits: MlxMemoryLimits,
    ) -> Result<LoadedDecisionModel<Self::LoadedState>, DecisionFailure>;

    fn answer_every_question(
        loaded_state: &Rc<Self::LoadedState>,
        state: &OrderedJsonValue,
        questions: &[DecisionQuestion],
        head_input_request: HeadInputRequest,
    ) -> Result<(Vec<QuestionOutcome>, u32), DecisionFailure>;
}

/// Adapts a [`QwenDecisionFamilySpec`] into a [`DecisionFamily`] for
/// [`DecisionEngineShell`].
pub struct QwenDecisionFamilyAdapter<Spec: QwenDecisionFamilySpec>(PhantomData<Spec>);

impl<Spec: QwenDecisionFamilySpec> DecisionFamily for QwenDecisionFamilyAdapter<Spec> {
    type Prepared = ();
    type LoadedState = Spec::LoadedState;
    type RequestPlan = ();
    const TUNABLE_FAMILY: TunableHeadFamily = Spec::TUNABLE_FAMILY;

    fn prepare(model_directory: &Path) -> Result<PreparedFolder<()>, DecisionFailure> {
        Spec::validate_folder_settings(model_directory)?;
        // Validate calibration and head tuning before any backbone weights load
        // so an unusable folder fails fast at construction.
        read_calibration_override(model_directory)?;
        read_head_tuning(model_directory, Spec::TUNABLE_FAMILY)?;
        Ok(PreparedFolder {
            prepared: (),
            resident_weight_bytes: safetensors_bytes_in(model_directory),
        })
    }

    fn load_state(
        model_directory: &Path,
        _prepared: &mut Option<()>,
        memory_limits: MlxMemoryLimits,
    ) -> Result<LoadedDecisionModel<Spec::LoadedState>, DecisionFailure> {
        Spec::load_qwen_state(model_directory, memory_limits)
    }

    fn runtime(loaded_state: &Spec::LoadedState) -> &MlxRuntime {
        loaded_state.decision_backbone().model.runtime()
    }

    fn runtime_mut(loaded_state: &mut Spec::LoadedState) -> &mut MlxRuntime {
        &mut loaded_state.decision_backbone_mut().model.base.runtime
    }

    fn admit_decision<'loaded>(
        loaded_state: Option<&'loaded Rc<Spec::LoadedState>>,
        _state: &OrderedJsonValue,
        questions: &[DecisionQuestion],
    ) -> Result<AdmittedDecision<'loaded, Spec::LoadedState, ()>, DecisionFailure> {
        admit_questions_then_load(Spec::FAMILY_NAME, loaded_state, questions)
    }

    fn answer_questions(
        loaded_state: &Rc<Spec::LoadedState>,
        _request_plan: (),
        state: &OrderedJsonValue,
        questions: &[DecisionQuestion],
        head_input_request: HeadInputRequest,
    ) -> Result<(Vec<QuestionOutcome>, u32), DecisionFailure> {
        Spec::answer_every_question(loaded_state, state, questions, head_input_request)
    }

    fn whole_model_scorer(
        loaded_state: &Rc<Spec::LoadedState>,
        examples: &[TrainingExample],
        row_sources: &[RowSource],
        scorer_layout: &ParameterLayout,
    ) -> Result<WholeModelScorer, DecisionFailure> {
        QwenWholeModelScorer::<Spec::WholeModel>::for_rows(
            loaded_state,
            examples,
            row_sources,
            scorer_layout,
        )
    }
}

/// Returns the loaded family state or the standard pre-load fatal execution
/// failure used by family layout inspection helpers.
pub fn require_loaded_qwen_state<Spec: QwenDecisionFamilySpec>(
    decision_engine: &DecisionEngineShell<QwenDecisionFamilyAdapter<Spec>>,
) -> Result<&Rc<Spec::LoadedState>, DecisionFailure> {
    decision_engine.loaded_state().ok_or_else(|| {
        DecisionFailure::fatal_execution(&format!(
            "the {} engine was asked to decide before load",
            Spec::FAMILY_NAME
        ))
    })
}

/// Re-exports used by [`crate::define_qwen_decision_family!`] so family crates
/// do not need matching crate-level imports just to expand the macro.
#[doc(hidden)]
pub mod macro_support {
    pub use std::path::Path;
    pub use std::rc::Rc;

    pub use decision_contract::head_tuning_file::TunableHeadFamily;
    pub use decision_contract::{
        DecisionFailure, DecisionQuestion, HeadInputRequest, OrderedJsonValue, QuestionOutcome,
    };
    pub use runtime_integration::MlxMemoryLimits;

    pub use crate::decision_models::decision_engine_shell::{
        DecisionEngineShell, LoadedDecisionModel,
    };
    pub use crate::qwen_family_shell::{QwenDecisionFamilyAdapter, QwenDecisionFamilySpec};
}

/// Declares the family spec, adapter/engine type aliases,
/// `HoldsDecisionBackbone` implementation, and `QwenDecisionFamilySpec`
/// wiring shared by Qwen3.5-backed decision families (`Kev`, `Clef`).
#[macro_export]
macro_rules! define_qwen_decision_family {
    (
        spec: $spec:ident,
        family: $family:ident,
        engine: $engine:ident,
        loaded_state: $loaded_state:ty,
        backbone_field: $backbone_field:ident,
        whole_model: $whole_model:ty,
        family_name: $family_name:expr,
        tunable_family: $tunable_family:expr,
        validate_folder_settings: $validate_folder_settings:path,
        load_qwen_state: $load_qwen_state:path,
        answer_every_question: $answer_every_question:path $(,)?
    ) => {
        pub struct $spec;

        pub type $family =
            $crate::qwen_family_shell::macro_support::QwenDecisionFamilyAdapter<$spec>;

        pub type $engine = $crate::qwen_family_shell::macro_support::DecisionEngineShell<$family>;

        $crate::impl_holds_decision_backbone!($loaded_state, $backbone_field);

        impl $crate::qwen_family_shell::macro_support::QwenDecisionFamilySpec for $spec {
            type LoadedState = $loaded_state;
            type WholeModel = $whole_model;

            const FAMILY_NAME: &'static str = $family_name;
            const TUNABLE_FAMILY: $crate::qwen_family_shell::macro_support::TunableHeadFamily =
                $tunable_family;

            fn validate_folder_settings(
                model_directory: &$crate::qwen_family_shell::macro_support::Path,
            ) -> Result<(), $crate::qwen_family_shell::macro_support::DecisionFailure> {
                $validate_folder_settings(model_directory)
            }

            fn load_qwen_state(
                model_directory: &$crate::qwen_family_shell::macro_support::Path,
                memory_limits: $crate::qwen_family_shell::macro_support::MlxMemoryLimits,
            ) -> Result<
                $crate::qwen_family_shell::macro_support::LoadedDecisionModel<$loaded_state>,
                $crate::qwen_family_shell::macro_support::DecisionFailure,
            > {
                $load_qwen_state(model_directory, memory_limits)
            }

            fn answer_every_question(
                loaded_state: &$crate::qwen_family_shell::macro_support::Rc<$loaded_state>,
                state: &$crate::qwen_family_shell::macro_support::OrderedJsonValue,
                questions: &[$crate::qwen_family_shell::macro_support::DecisionQuestion],
                head_input_request: $crate::qwen_family_shell::macro_support::HeadInputRequest,
            ) -> Result<
                (
                    Vec<$crate::qwen_family_shell::macro_support::QuestionOutcome>,
                    u32,
                ),
                $crate::qwen_family_shell::macro_support::DecisionFailure,
            > {
                $answer_every_question(loaded_state, state, questions, head_input_request)
            }
        }
    };
}

#[cfg(test)]
#[path = "qwen_family_shell_tests.rs"]
mod tests;
