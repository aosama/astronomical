use super::{
    apple_silicon_generation, mac_hardware_model, macos_build_version, macos_product_version,
    parse_apple_silicon_generation, system_tool_answer,
};

#[test]
fn should_parse_apple_silicon_generation_from_cpu_brand_string() {
    assert_eq!(parse_apple_silicon_generation("Apple M1"), Some(1));
    assert_eq!(parse_apple_silicon_generation("Apple M2 Max"), Some(2));
    assert_eq!(parse_apple_silicon_generation("Apple M3 Ultra"), Some(3));
    assert_eq!(parse_apple_silicon_generation("Apple M4 Pro"), Some(4));
    assert_eq!(parse_apple_silicon_generation("Apple M5 Pro"), Some(5));
    assert_eq!(parse_apple_silicon_generation("Apple M10"), Some(10));
    assert_eq!(parse_apple_silicon_generation("Apple M0"), None);
    assert_eq!(parse_apple_silicon_generation("Apple Virtual"), None);
    assert_eq!(
        parse_apple_silicon_generation("Intel(R) Core(TM) i9-9980HK"),
        None
    );
}

#[test]
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    ignore = "needs Apple Silicon macOS"
)]
fn should_detect_positive_apple_silicon_generation_on_this_mac() {
    assert!(apple_silicon_generation().is_some_and(|generation| generation >= 1));
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the macOS system tools")]
fn should_read_a_dotted_macos_product_version() {
    let product_version = macos_product_version().expect("sw_vers answers on macOS");

    assert!(product_version.contains('.'));
    assert!(!product_version.contains(char::is_whitespace));
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the macOS system tools")]
fn should_read_a_macos_build_version_without_whitespace() {
    let build_version = macos_build_version().expect("sw_vers answers on macOS");

    assert!(!build_version.is_empty());
    assert!(!build_version.contains(char::is_whitespace));
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the macOS system tools")]
fn should_read_a_mac_hardware_model() {
    let hardware_model = mac_hardware_model().expect("sysctl answers on macOS");

    assert!(!hardware_model.is_empty());
    assert!(!hardware_model.contains('\n'));
}

#[test]
fn should_return_the_same_answer_every_time() {
    assert_eq!(macos_build_version(), macos_build_version());
}

#[test]
fn should_report_no_answer_for_a_tool_that_does_not_exist() {
    assert_eq!(
        system_tool_answer("/usr/bin/no-such-astronomical-tool", &[]),
        None
    );
}

#[test]
fn should_report_no_answer_for_a_tool_that_fails() {
    assert_eq!(system_tool_answer("/usr/bin/false", &[]), None);
}

#[test]
fn should_report_no_answer_for_a_tool_that_prints_nothing() {
    assert_eq!(system_tool_answer("/usr/bin/true", &[]), None);
}
