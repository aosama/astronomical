use super::parse_os_build_version;

#[test]
fn should_parse_trimmed_single_line_macos_build_version() {
    assert_eq!(
        parse_os_build_version("26B131\n"),
        Some("26B131".to_owned())
    );
    assert_eq!(
        parse_os_build_version("  25A5349a  \r\n"),
        Some("25A5349a".to_owned())
    );
}

#[test]
fn should_reject_empty_multiline_whitespace_or_oversized_build_versions() {
    assert_eq!(parse_os_build_version(""), None);
    assert_eq!(parse_os_build_version("   \n\t "), None);
    assert_eq!(parse_os_build_version("26B131\n26B132"), None);
    assert_eq!(parse_os_build_version("26B 131"), None);
    assert_eq!(parse_os_build_version(&"A".repeat(65)), None);
}
