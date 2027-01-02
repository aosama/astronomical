use crate::check_mod_wiring::{
    find_mod_wiring_violations, function_declarations_in_rust_source, run,
};
use crate::workspace_root_from_manifest_directory;

#[test]
fn should_detect_every_kind_of_function_declaration_and_report_its_line() {
    let source = "\
mod child;
pub fn public_helper() {}
pub(crate) async fn async_helper() {}
const unsafe extern fn ffi_entry() {}
impl Thing {
    fn method(&self) {}
    fn r#match(&self) {}
}
";
    let found = function_declarations_in_rust_source(source);
    assert_eq!(
        found,
        vec![
            (2, "public_helper".to_owned()),
            (3, "async_helper".to_owned()),
            (4, "ffi_entry".to_owned()),
            (6, "method".to_owned()),
            (7, "r#match".to_owned()),
        ]
    );
}

#[test]
fn should_ignore_comments_strings_char_literals_and_function_pointer_types() {
    let wiring_only_source = r###"
//! Module map: `fn ignored_in_doc_comment()`
// fn ignored_in_line_comment()
/* Outer /* nested fn ignored_in_nested_block_comment() */ still comment */
pub mod child;
pub use child::Helper;
pub const SAMPLE_TEXT: &str = "fn ignored_in_string() \" fn still_string()";
pub const BYTE_TEXT: &[u8] = b"fn ignored_in_byte_string()";
pub const C_TEXT: &core::ffi::CStr = c"fn ignored_in_c_string()";
pub const RAW_SAMPLE: &str = r#"fn ignored_in_raw_string()"#;
pub const BYTE_RAW_SAMPLE: &[u8] = br##"fn ignored_in_byte_raw()"##;
pub const QUOTE_CHAR: char = '\'';
pub const DOUBLE_QUOTE_BYTE: u8 = b'"';
pub const UNICODE_LOWER_BLOCK: char = '▁';
pub const UNICODE_ROCKET: char = '🚀';
pub type Predicate<'lifetime> = fn(&'lifetime str) -> bool;
"###;
    assert!(function_declarations_in_rust_source(wiring_only_source).is_empty());
}

#[test]
fn should_pass_across_all_live_workspace_mod_rs_files_and_fail_on_fixture_violations() {
    let repository_root = workspace_root_from_manifest_directory();
    let (live_violations, scanned_count) =
        find_mod_wiring_violations(&repository_root).expect("workspace scan should succeed");
    assert!(
        scanned_count > 100,
        "expected over 100 mod.rs files in workspace, got {scanned_count}"
    );
    assert!(
        live_violations.is_empty(),
        "expected zero fn definitions in mod.rs across workspace, found: {live_violations:?}"
    );

    let sandbox = tempfile::tempdir().expect("tempdir should create");
    std::fs::create_dir_all(sandbox.path().join("crates/sample/src/sub")).unwrap();
    std::fs::write(
        sandbox.path().join("crates/sample/src/sub/mod.rs"),
        "pub mod leaf;\npub fn forbidden_in_mod_rs() {}\n",
    )
    .unwrap();
    assert!(run(sandbox.path(), &["--unexpected".to_owned()]).is_err());
    let failure = run(sandbox.path(), &[]).expect_err("mod.rs with fn must fail");
    assert!(failure.contains("violations=1"), "{failure}");
}
