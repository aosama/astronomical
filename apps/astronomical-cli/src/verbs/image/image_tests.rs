//! Unit tests for the `image` verb's pure parts: its grammar, the output-file
//! rules, and how failures are classified and worded. The journeys that cross
//! the real socket live in `tests/integration/image.rs`.

use std::ffi::OsString;
use std::path::PathBuf;

use ipc_protocol::ImageGenerationFailureReason;

use super::image_arguments::{DEFAULT_IMAGE_SIDE_PIXELS, parse_image_arguments, parse_image_size};
use super::image_output::{discard_reserved_output, reserve_output_file, write_png};
use super::{ImageArguments, ImageError, image_failure_reason_text};
use crate::arguments::{CliCommand, UsageError, help_text, parse_command};

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn parsed(arguments: &[&str]) -> Result<ImageArguments, UsageError> {
    let os_arguments: Vec<OsString> = arguments.iter().map(OsString::from).collect();
    parse_image_arguments(&os_arguments)
}

#[test]
fn should_parse_image_prompts_flags_boundaries_and_cli_routing() {
    let bare_arguments = parsed(&["a lighthouse at dusk"]).expect("a bare prompt parses");
    assert_eq!(bare_arguments.prompt, "a lighthouse at dusk");
    assert_eq!(
        (bare_arguments.width_pixels, bare_arguments.height_pixels),
        (DEFAULT_IMAGE_SIDE_PIXELS, DEFAULT_IMAGE_SIDE_PIXELS)
    );
    assert_eq!(
        (
            bare_arguments.model_id,
            bare_arguments.seed,
            bare_arguments.output_path
        ),
        (None, None, None)
    );

    let full_arguments = parsed(&[
        "--output",
        "out.png",
        "--seed",
        "7",
        "a lighthouse",
        "--size",
        "1024x576",
        "--model",
        "m",
    ])
    .expect("every flag parses around the prompt");
    assert_eq!(full_arguments.prompt, "a lighthouse");
    assert_eq!(
        (full_arguments.width_pixels, full_arguments.height_pixels),
        (1_024, 576)
    );
    assert_eq!(full_arguments.model_id.as_deref(), Some("m"));
    assert_eq!(full_arguments.seed, Some(7));
    assert_eq!(full_arguments.output_path, Some(PathBuf::from("out.png")));

    assert_eq!(parse_image_size("1024X576"), Ok((1_024, 576)));
    assert_eq!(parsed(&["a", "--seed", "0"]).expect("zero").seed, Some(0));
    assert_eq!(
        parsed(&["a", "--seed", "18446744073709551615"])
            .expect("u64::MAX")
            .seed,
        Some(u64::MAX)
    );

    assert!(matches!(
        parse_command(["astronomical", "image", "a lighthouse"].map(OsString::from)),
        Ok(CliCommand::Image(_))
    ));
    assert_eq!(
        parse_command(["astronomical", "image"].map(OsString::from)),
        Err(UsageError::ImagePromptRequired)
    );

    let rendered_help = help_text();
    for snippet in [
        "astronomical image PROMPT",
        "--size WIDTHxHEIGHT",
        "--seed N",
        "--output PATH",
    ] {
        assert!(rendered_help.contains(snippet), "{snippet}");
    }
}

#[test]
fn should_reject_missing_prompts_unknown_or_repeated_flags_and_missing_values() {
    for empty_prompt_arguments in [&[][..], &["--size", "512x512"], &["   "], &[""]] {
        assert_eq!(
            parsed(empty_prompt_arguments),
            Err(UsageError::ImagePromptRequired)
        );
    }

    assert_eq!(
        parsed(&["a", "lighthouse"]),
        Err(UsageError::UnknownArgument("lighthouse".to_owned()))
    );
    assert_eq!(
        parsed(&["p", "--steps", "50"]),
        Err(UsageError::UnknownArgument("--steps".to_owned()))
    );

    for (flag_name, sample_argument) in [
        ("--model", "m"),
        ("--size", "64x64"),
        ("--seed", "1"),
        ("--output", "a.png"),
    ] {
        assert_eq!(
            parsed(&["p", flag_name, sample_argument, flag_name, sample_argument]),
            Err(UsageError::RepeatedArgument(flag_name))
        );
        assert_eq!(
            parsed(&["p", flag_name]),
            Err(UsageError::MissingValue(flag_name))
        );
    }
}

#[test]
fn should_reject_malformed_image_sizes_and_seeds() {
    for malformed_size in [
        "1024",
        "x512",
        "1024x",
        "axb",
        "0x512",
        "512x0",
        "1024x576x2",
        "1.5x2",
        "4294967296x1",
    ] {
        assert_eq!(
            parse_image_size(malformed_size),
            Err(UsageError::InvalidImageSize(malformed_size.to_owned())),
            "{malformed_size}"
        );
    }

    for malformed_seed in ["abc", "1.5", "18446744073709551616"] {
        assert_eq!(
            parsed(&["p", "--seed", malformed_seed]),
            Err(UsageError::InvalidSeed(malformed_seed.to_owned())),
            "{malformed_seed}"
        );
    }
}

#[test]
fn should_reserve_write_and_discard_png_output_files() {
    let output_directory = tempfile::tempdir().expect("a scratch directory");

    let default_reserved =
        reserve_output_file(None, output_directory.path()).expect("the default name is free");
    let default_saved_path =
        write_png(default_reserved, &PNG_SIGNATURE).expect("a bare signature is a PNG for the CLI");
    let default_file_name = default_saved_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .expect("a file name");
    assert!(
        default_file_name.starts_with("astronomical-image-") && default_file_name.ends_with(".png"),
        "{default_file_name}"
    );

    // Distinct stems: the default macOS filesystem is case-insensitive, so
    // `a.png` and `a.PNG` would be the same file and the claim would refuse.
    for accepted_name in ["one.png", "two.PNG", "three.PnG", "dir.v2.png"] {
        let reserved_output = reserve_output_file(
            Some(&output_directory.path().join(accepted_name)),
            output_directory.path(),
        );
        assert!(reserved_output.is_ok(), "{accepted_name}");
    }

    let explicit_path = output_directory.path().join("saved.png");
    let mut png_bytes = PNG_SIGNATURE.to_vec();
    png_bytes.extend_from_slice(b"payload");
    let explicit_reserved =
        reserve_output_file(Some(&explicit_path), output_directory.path()).expect("free");
    write_png(explicit_reserved, &png_bytes).expect("a PNG is written");
    assert_eq!(std::fs::read(&explicit_path).expect("saved"), png_bytes);

    let discarded_path = output_directory.path().join("discarded.png");
    let discarded_reserved =
        reserve_output_file(Some(&discarded_path), output_directory.path()).expect("free");
    discard_reserved_output(discarded_reserved);
    assert!(!discarded_path.exists());
    assert!(reserve_output_file(Some(&discarded_path), output_directory.path()).is_ok());
}

#[test]
fn should_refuse_invalid_output_paths_and_non_png_payloads() {
    let output_directory = tempfile::tempdir().expect("a scratch directory");

    for refused_name in ["a.jpg", "a.png.txt", "a", "a."] {
        let reservation_outcome = reserve_output_file(
            Some(&output_directory.path().join(refused_name)),
            output_directory.path(),
        );
        assert!(
            matches!(reservation_outcome, Err(ImageError::OutputMustBePng { .. })),
            "{refused_name}"
        );
    }

    let taken_path = output_directory.path().join("taken.png");
    std::fs::write(&taken_path, b"keep me").expect("the file should be writable");
    assert!(matches!(
        reserve_output_file(Some(&taken_path), output_directory.path()),
        Err(ImageError::OutputExists { .. })
    ));
    assert_eq!(std::fs::read(&taken_path).expect("still there"), b"keep me");

    let orphan_path = output_directory.path().join("missing").join("a.png");
    assert!(matches!(
        reserve_output_file(Some(&orphan_path), output_directory.path()),
        Err(ImageError::OutputUnwritable { .. })
    ));

    for invalid_png_bytes in [&b""[..], &b"GIF89a"[..], &PNG_SIGNATURE[..7]] {
        let candidate_path = output_directory.path().join("invalid.png");
        let reserved_output =
            reserve_output_file(Some(&candidate_path), output_directory.path()).expect("free");
        let write_outcome = write_png(reserved_output, invalid_png_bytes);
        assert!(matches!(
            write_outcome,
            Err(ImageError::ReturnedImageInvalid)
        ));
        assert!(!candidate_path.exists(), "the empty claim must be removed");
    }
}

#[test]
fn should_classify_usage_errors_versus_runtime_failures() {
    let sample_path = PathBuf::from("a.png");
    for (image_error, expected_is_usage) in [
        (
            ImageError::ModelUnavailable {
                reason: "x".to_owned(),
            },
            true,
        ),
        (
            ImageError::OutputExists {
                path: sample_path.clone(),
            },
            true,
        ),
        (
            ImageError::OutputMustBePng {
                path: sample_path.clone(),
            },
            true,
        ),
        (ImageError::WorkerNotReady, false),
        (ImageError::DaemonStoppedResponding, false),
        (
            ImageError::ImageRejected {
                reason: "x".to_owned(),
            },
            false,
        ),
        (ImageError::GenerationTimedOut { seconds: 1 }, false),
        (ImageError::ReturnedImageInvalid, false),
        (
            ImageError::OutputUnwritable {
                path: sample_path,
                cause: "x".to_owned(),
            },
            false,
        ),
    ] {
        assert_eq!(
            image_error.is_usage_error(),
            expected_is_usage,
            "{image_error:?}"
        );
    }

    let output_exists_error = ImageError::OutputExists {
        path: PathBuf::from("a.png"),
    };
    assert_eq!(
        format!("{output_exists_error:?}"),
        output_exists_error.to_string()
    );
    assert!(
        output_exists_error
            .to_string()
            .contains("nothing is overwritten")
    );
}

#[test]
fn should_format_human_readable_image_generation_failure_messages() {
    for (failure_reason, expected_phrase) in [
        (ImageGenerationFailureReason::EngineBusy, "busy"),
        (ImageGenerationFailureReason::Cancelled, "cancelled"),
        (
            ImageGenerationFailureReason::ModelDoesNotSupportImageGeneration,
            "--model",
        ),
        (
            ImageGenerationFailureReason::invalid_request("bad size"),
            "bad size",
        ),
        (
            ImageGenerationFailureReason::EncodingFailed {
                reason: "disk".to_owned(),
            },
            "PNG",
        ),
        (
            ImageGenerationFailureReason::FatalExecution {
                reason: "oom".to_owned(),
            },
            "oom",
        ),
    ] {
        let rendered_reason = image_failure_reason_text(&failure_reason);
        assert!(
            rendered_reason.contains(expected_phrase),
            "{rendered_reason}"
        );
    }
}
