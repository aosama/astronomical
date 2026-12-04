use std::path::{Path, PathBuf};

use super::{configured_loader_folders, unregistered_folder_warnings};

fn configuration_texts(texts: &[&str]) -> Vec<String> {
    texts.iter().map(ToString::to_string).collect()
}

#[test]
fn should_read_one_folder_a_line_across_every_configuration_file() {
    let loader_folders = configured_loader_folders(&configuration_texts(&[
        "/usr/local/lib\n",
        "# OpenBLAS\n/opt/openblas/lib\n",
    ]));
    assert_eq!(
        loader_folders,
        [Path::new("/usr/local/lib"), Path::new("/opt/openblas/lib")]
    );
}

#[test]
fn should_skip_comments_blank_lines_and_include_lines() {
    let loader_folders = configured_loader_folders(&configuration_texts(&[
        "include /etc/ld.so.conf.d/*.conf\n\n   \n# /not/a/folder\n/opt/blas/lib # trailing note\n",
    ]));
    assert_eq!(loader_folders, [Path::new("/opt/blas/lib")]);
}

#[test]
fn should_read_a_folder_written_with_a_trailing_slash_as_the_same_folder() {
    let loader_folders = configured_loader_folders(&configuration_texts(&["/opt/blas/lib/\n"]));
    assert_eq!(loader_folders, [Path::new("/opt/blas/lib")]);
}

#[test]
fn should_read_no_folders_when_there_is_no_configuration() {
    assert!(configured_loader_folders(&[]).is_empty());
}

#[test]
fn should_name_the_folder_and_the_one_time_step_for_an_unregistered_folder() {
    let folder_warnings = unregistered_folder_warnings(&[PathBuf::from("/opt/openblas/lib")], &[]);
    assert_eq!(folder_warnings.len(), 1);
    let folder_warning = &folder_warnings[0];
    assert!(
        folder_warning.contains("echo /opt/openblas/lib | sudo tee -a /etc/ld.so.conf.d/"),
        "{folder_warning}"
    );
    assert!(folder_warning.contains("sudo ldconfig"), "{folder_warning}");
}

#[test]
fn should_not_warn_about_a_folder_the_loader_configuration_lists() {
    let folder_warnings = unregistered_folder_warnings(
        &[PathBuf::from("/opt/openblas/lib")],
        &[PathBuf::from("/opt/openblas/lib")],
    );
    assert!(folder_warnings.is_empty(), "{folder_warnings:?}");
}

#[test]
fn should_warn_only_about_the_unregistered_folder_of_two() {
    let folder_warnings = unregistered_folder_warnings(
        &[
            PathBuf::from("/opt/cuda/lib64"),
            PathBuf::from("/opt/openblas/lib"),
        ],
        &[PathBuf::from("/opt/cuda/lib64")],
    );
    assert_eq!(folder_warnings.len(), 1);
    assert!(folder_warnings[0].contains("/opt/openblas/lib"));
}

#[test]
fn should_not_warn_when_no_library_needed_a_run_path() {
    assert!(unregistered_folder_warnings(&[], &[]).is_empty());
}
