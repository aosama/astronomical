//! The one way the classifier's path-list tests ask for a verdict, so each
//! test file states only its paths and its expectations.

use super::{ChangeScopeVerdict, CiEvent, classify_change_scope};

/// The verdict for a run on `event` that changes `changed_paths`, with no
/// verified tree to reuse and the default branch's history known.
pub(super) fn verdict_for(event: CiEvent, changed_paths: &[&str]) -> ChangeScopeVerdict {
    let mut owned_paths = Vec::new();
    for changed_path in changed_paths {
        owned_paths.push((*changed_path).to_owned());
    }
    classify_change_scope(event, &owned_paths, false, false)
}
