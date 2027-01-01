//! The steps of the integration lane that test impact selection may leave
//! out, split from the lane-split contract so that file stays within the
//! source-size limit.

use crate::contract_support::find_step_by_name;
use serde_yaml::Value;

/// The REST contracts and end-to-end journeys run as steps of the integration
/// lane, each only when test impact selection holds its package; a missing
/// flag (a failed classification) keeps it running, and `!cancelled()` lets
/// it report after an earlier group of tests failed.
const SELECTED_INTEGRATION_STEPS: [(&str, &str); 3] = [
    (
        "Run Integration tests from the build archive",
        "${{ !cancelled() && needs.detect-changes.outputs.integration_contracts_required != 'false' }}",
    ),
    (
        "Run REST contracts from the build archive",
        "${{ !cancelled() && needs.detect-changes.outputs.rest_contracts_required != 'false' }}",
    ),
    (
        "Run End-to-end journeys from the build archive",
        "${{ !cancelled() && needs.detect-changes.outputs.e2e_journeys_required != 'false' }}",
    ),
];

pub(crate) fn assert_selected_integration_steps_follow_their_flags(integration_steps: &[&Value]) {
    for (step_name, expected_condition) in SELECTED_INTEGRATION_STEPS {
        let selected_step = find_step_by_name(integration_steps, step_name);
        assert_eq!(
            selected_step.get("if").and_then(Value::as_str),
            Some(expected_condition),
            "{step_name} must run only when its package is selected"
        );
    }
}
