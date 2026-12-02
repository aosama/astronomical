//! A long prompt whose reply is code: the one workload the speed journeys
//! measure.

use super::romeo_and_juliet::InstructedSource;

/// The repository's coding fixture (AGENTS.md), cut where the prompt is long
/// enough, for the model to continue; pass it to `prepare_instructed_source_prompt`.
pub(crate) const SOURCE_CODE_CONTINUATION: InstructedSource = InstructedSource {
    instruction: "Continue this Python source from exactly where it stops. Write only code, with no explanation before or after it.\n\n",
    source_text: include_str!(
        "../../../../../../verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt"
    ),
};
