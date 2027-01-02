//! How the unit lane gets the MLX metallib: inside its test archive, not as
//! an artifact of its own. Split from the lane-split contract so that file
//! stays within the source-size limit.

use serde_yaml::Value;

/// The metallib entry both archive profiles of `.config/nextest.toml` carry.
const ARCHIVED_METALLIB_INCLUDE: &str = r#"{ path = "debug/Resources/share/mlx/mlx.metallib", relative-to = "target", on-missing = "error" }"#;
/// Where that entry lands once nextest has extracted the unit lane's archive.
const EXTRACTED_METALLIB_OVERRIDE: &str = r#"export ASTRONOMICAL_MLX_METALLIB_PATH="$RUNNER_TEMP/nextest-extract/target/debug/Resources/share/mlx/mlx.metallib""#;
const UNIT_EXTRACT_ARGUMENT: &str = r#"--extract-to "$RUNNER_TEMP/nextest-extract""#;
const RETIRED_METALLIB_ARTIFACT_NAME: &str = "native-metallib";
/// The full archive profile and the one without the daemon's executables.
const ARCHIVE_PROFILE_COUNT: usize = 2;

fn names_the_retired_metallib_artifact(job_steps: &[&Value]) -> bool {
    let mut names_retired_artifact = false;
    for job_step in job_steps {
        let artifact_name = job_step
            .get("with")
            .and_then(|step_inputs| step_inputs.get("name"))
            .and_then(Value::as_str);
        names_retired_artifact |= artifact_name == Some(RETIRED_METALLIB_ARTIFACT_NAME);
    }
    names_retired_artifact
}

/// The direct-MLX runtime tests need the metallib: the archive layout shifts
/// the beside-the-executable lookup, so every archive profile carries the
/// builder's metallib and the unit lane points the environment override at
/// the extracted copy. As an artifact of its own it cost an upload and two
/// downloads a run, and one of those downloads once held a runner for three
/// minutes after the file had arrived.
pub(crate) fn assert_unit_lane_reads_the_metallib_from_its_archive(
    unit_steps: &[&Value],
    unit_text: &str,
    build_steps: &[&Value],
    unit_build_steps: &[&Value],
    nextest_configuration: &str,
) {
    assert_eq!(
        nextest_configuration
            .matches(ARCHIVED_METALLIB_INCLUDE)
            .count(),
        ARCHIVE_PROFILE_COUNT,
        "an archive profile does not carry the metallib, or stopped failing when it is missing"
    );
    assert!(
        unit_text.contains(EXTRACTED_METALLIB_OVERRIDE),
        "the unit lane's metallib override does not name the archive's extracted copy"
    );
    assert!(
        unit_text.contains(UNIT_EXTRACT_ARGUMENT),
        "the unit lane extracts its archive somewhere the override does not name"
    );
    assert!(
        !names_the_retired_metallib_artifact(unit_steps)
            && !names_the_retired_metallib_artifact(build_steps)
            && !names_the_retired_metallib_artifact(unit_build_steps),
        "the metallib is an artifact of its own again"
    );
}

#[test]
fn should_tell_a_step_that_names_the_retired_metallib_artifact() {
    let artifact_step: Value = serde_yaml::from_str(
        "uses: actions/download-artifact@v8\nwith:\n  name: native-metallib\n",
    )
    .expect("the sample step parses");
    let other_artifact_step: Value = serde_yaml::from_str(
        "uses: actions/download-artifact@v8\nwith:\n  name: nextest-archive-e2e\n",
    )
    .expect("the sample step parses");
    let run_step: Value = serde_yaml::from_str("run: echo native-metallib\n").expect("parses");
    assert!(names_the_retired_metallib_artifact(&[
        &run_step,
        &artifact_step
    ]));
    assert!(!names_the_retired_metallib_artifact(&[
        &run_step,
        &other_artifact_step
    ]));
    assert!(!names_the_retired_metallib_artifact(&[]));
}
