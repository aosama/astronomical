use super::parse_worker_signing_identity;

#[test]
fn should_parse_developer_id_and_ad_hoc_signing_identities() {
    let developer_id_output = "\
Executable=/Applications/Astronomical.app/Contents/MacOS/astronomical-inference-worker
Identifier=astronomical-inference-worker
Format=Mach-O thin (arm64)
TeamIdentifier=ABCDE12345
";
    assert_eq!(
        parse_worker_signing_identity(developer_id_output),
        Some("astronomical-inference-worker|ABCDE12345".to_owned())
    );

    let ad_hoc_output = "\
Executable=/workspace/Astronomical Development.app/Contents/MacOS/astronomical-inference-worker
Identifier=dev.astronomical.app.development.astronomical-inference-worker
Signature=adhoc
TeamIdentifier=not set
";
    assert_eq!(
        parse_worker_signing_identity(ad_hoc_output),
        Some("dev.astronomical.app.development.astronomical-inference-worker|not set".to_owned())
    );
}

#[test]
fn should_default_missing_team_identifier_and_trim_surrounding_whitespace() {
    let output_without_team = "Identifier=  dev.astronomical.app.development.worker  \n";
    assert_eq!(
        parse_worker_signing_identity(output_without_team),
        Some("dev.astronomical.app.development.worker|not set".to_owned())
    );
}

#[test]
fn should_reject_missing_empty_control_or_oversized_identifiers() {
    assert_eq!(parse_worker_signing_identity(""), None);
    assert_eq!(
        parse_worker_signing_identity("TeamIdentifier=ABCDE12345\n"),
        None
    );
    assert_eq!(parse_worker_signing_identity("Identifier=   \n"), None);
    assert_eq!(
        parse_worker_signing_identity("Identifier=bad|pipe\nTeamIdentifier=ABCDE12345\n"),
        None
    );
    assert_eq!(
        parse_worker_signing_identity("Identifier=bad\x07bell\n"),
        None
    );
    assert_eq!(
        parse_worker_signing_identity("Identifier=worker\nTeamIdentifier=bad|team\n"),
        None
    );
    assert_eq!(
        parse_worker_signing_identity("Identifier=worker\nTeamIdentifier=   \n"),
        None
    );
    let oversized_identifier = "a".repeat(257);
    assert_eq!(
        parse_worker_signing_identity(&format!("Identifier={oversized_identifier}\n")),
        None
    );
    let boundary_identifier = "a".repeat(256);
    assert_eq!(
        parse_worker_signing_identity(&format!("Identifier={boundary_identifier}\n")),
        Some(format!("{boundary_identifier}|not set"))
    );
}
