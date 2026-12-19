//! The Discord release announcement workflow contract, as typed Rust: parses
//! `.github/workflows/discord-release.yml` and pins that announcements only
//! run when explicitly dispatched after the live Sparkle appcast already
//! advertises the release's disk image, never prematurely on GitHub Release
//! publication.

mod contract_support;

use contract_support::{
    discord_release_workflow_contract, find_step_by_name, is_pinned_action_reference,
    required_bool, required_field, required_job, required_text, run_text_of, steps_of, triggers_of,
};
use serde_yaml::Value;

const ANNOUNCE_JOB_ID: &str = "announce";
const APPCAST_CHECK_STEP_NAME: &str = "Verify live appcast serves the release";
const READ_RELEASE_STEP_NAME: &str = "Read the release";
const POST_RELEASE_STEP_NAME: &str = "Post the release";

fn announce_steps(workflow: &Value) -> Vec<&Value> {
    steps_of(required_job(workflow, ANNOUNCE_JOB_ID), ANNOUNCE_JOB_ID)
}

fn step_position(job_steps: &[&Value], step_name: &str) -> usize {
    job_steps
        .iter()
        .position(|job_step| job_step.get("name").and_then(Value::as_str) == Some(step_name))
        .unwrap_or_else(|| panic!("the announce job lost the step {step_name:?}"))
}

#[test]
fn should_trigger_only_by_workflow_dispatch_with_required_tag() {
    let workflow = discord_release_workflow_contract();
    let triggers = triggers_of(&workflow)
        .as_mapping()
        .expect("the triggers must be a mapping");
    assert_eq!(
        triggers.len(),
        1,
        "only explicit workflow_dispatch may announce a release on Discord"
    );
    assert!(
        triggers_of(&workflow).get("release").is_none(),
        "Discord announcements must not fire automatically on release publication"
    );
    let dispatch = required_field(triggers_of(&workflow), "workflow_dispatch", "on");
    let tag_input = required_field(
        required_field(dispatch, "inputs", "on.workflow_dispatch"),
        "tag",
        "on.workflow_dispatch.inputs",
    );
    assert!(required_bool(tag_input, "required", "tag input"));
    assert_eq!(required_text(tag_input, "type", "tag input"), "string");
}

#[test]
fn should_verify_live_appcast_and_pin_discord_action_before_posting() {
    let workflow = discord_release_workflow_contract();
    let permissions = required_field(&workflow, "permissions", "workflow")
        .as_mapping()
        .expect("permissions must be a mapping");
    assert_eq!(permissions.len(), 1);
    assert_eq!(
        required_text(
            required_field(&workflow, "permissions", "workflow"),
            "contents",
            "permissions"
        ),
        "read"
    );

    let job_steps = announce_steps(&workflow);
    let appcast_step = find_step_by_name(&job_steps, APPCAST_CHECK_STEP_NAME);
    let appcast_script = run_text_of(appcast_step, "verify-appcast");
    assert!(appcast_script.contains("https://getastronomical.com/appcast.xml"));
    assert!(appcast_script.contains("Astronomical-${RELEASE_VERSION}-macOS-arm64.dmg"));

    let read_step = find_step_by_name(&job_steps, READ_RELEASE_STEP_NAME);
    let read_script = run_text_of(read_step, "read-release");
    assert!(read_script.contains("isDraft"));
    assert!(read_script.contains("openssl rand -hex 16"));

    let post_step = find_step_by_name(&job_steps, POST_RELEASE_STEP_NAME);
    let post_action = required_text(post_step, "uses", POST_RELEASE_STEP_NAME);
    assert!(
        is_pinned_action_reference(post_action, "sarisia/actions-status-discord"),
        "Discord action reference must stay SHA-pinned, found {post_action:?}"
    );

    let post_position = step_position(&job_steps, POST_RELEASE_STEP_NAME);
    assert!(step_position(&job_steps, APPCAST_CHECK_STEP_NAME) < post_position);
    assert!(step_position(&job_steps, READ_RELEASE_STEP_NAME) < post_position);
}
