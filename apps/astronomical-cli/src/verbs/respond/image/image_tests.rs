//! Unit tests for `crate::verbs::respond::image`: extension-to-mime mapping and the
//! `--image` file reading rules, including the shared decoded-byte budget.

use std::path::Path;

use crate::verbs::respond::RespondError;
use crate::verbs::respond::image::{self as respond_image, MAX_TOTAL_IMAGE_DECODED_BYTES};

fn write_image_file(test_directory: &Path, name: &str, contents: &[u8]) -> std::path::PathBuf {
    let path = test_directory.join(name);
    std::fs::write(&path, contents).expect("the fixture image should be writable");
    path
}

#[test]
fn should_advertise_exactly_the_formats_the_decode_stack_honors() {
    // The vision image processor in crates/serving/model-serving decodes every format
    // listed here; its `should_decode_every_format_the_cli_advertises` test
    // pins the same set from the decode side. Change both together.
    assert_eq!(
        respond_image::supported_image_extensions(),
        "png, jpg, jpeg, webp"
    );
    let advertised_help_extensions = format!("({})", respond_image::supported_image_extensions());
    assert!(
        crate::arguments::help_text().contains(&advertised_help_extensions),
        "the --image help line should advertise {advertised_help_extensions}"
    );

    for (file_name, expected_mime) in [
        ("snapshot.png", Some("image/png")),
        ("scan.JPG", Some("image/jpeg")),
        ("document.jpeg", Some("image/jpeg")),
        ("snapshot.webp", Some("image/webp")),
        ("memo.txt", None),
        ("notes.md", None),
        ("image", None),
    ] {
        assert_eq!(
            respond_image::mime_for_extension(Path::new(file_name)),
            expected_mime,
            "{file_name}"
        );
    }
}

#[test]
fn should_read_supported_images_and_reject_missing_or_unsupported_files() {
    assert!(
        respond_image::read_image_inputs(&[])
            .expect("no images should read cleanly")
            .is_empty()
    );

    let scratch_directory = tempfile::tempdir().expect("the test directory should be creatable");
    let png_path = write_image_file(
        scratch_directory.path(),
        "picture.png",
        b"\x89PNG\r\n\x1a\nfake",
    );
    let decoded_input =
        respond_image::read_image_input(&png_path).expect("a supported image should read");
    assert_eq!(decoded_input.mime_type, "image/png");
    assert_eq!(decoded_input.decoded_bytes, b"\x89PNG\r\n\x1a\nfake");

    let missing_path = scratch_directory.path().join("nope.png");
    assert!(matches!(
        respond_image::read_image_input(&missing_path),
        Err(RespondError::ImageReadFailed { .. })
    ));

    let text_path = write_image_file(scratch_directory.path(), "memo.txt", b"hello");
    assert!(matches!(
        respond_image::read_image_input(&text_path),
        Err(RespondError::UnsupportedImage { .. })
    ));
}

#[test]
fn should_enforce_the_shared_decoded_byte_budget_across_images() {
    const HALF_BUDGET_BYTES: usize = MAX_TOTAL_IMAGE_DECODED_BYTES / 2;
    let scratch_directory = tempfile::tempdir().expect("the test directory should be creatable");

    let exact_first = write_image_file(
        scratch_directory.path(),
        "exact_a.png",
        &[0_u8; HALF_BUDGET_BYTES],
    );
    let exact_second = write_image_file(
        scratch_directory.path(),
        "exact_b.png",
        &[0_u8; HALF_BUDGET_BYTES],
    );
    assert_eq!(
        respond_image::read_image_inputs(&[exact_first.clone(), exact_second])
            .expect("summing exactly to the budget should read")
            .len(),
        2
    );

    let over_budget_second = write_image_file(
        scratch_directory.path(),
        "over_b.png",
        &[0_u8; HALF_BUDGET_BYTES + 1],
    );
    assert!(matches!(
        respond_image::read_image_inputs(&[exact_first, over_budget_second]),
        Err(RespondError::ImageTooLarge { .. })
    ));
}
