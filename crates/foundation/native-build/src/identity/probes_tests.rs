use std::path::Path;

use super::digest_bytes;
use super::probes::{
    ProbeValue, ToolchainOverrides, coarsened_cmake_version_line_for_tests,
    toolchain_manifest_lines, toolchain_probe_values,
};
use super::{FingerprintRequest, IdentityScope, NativeBuildProfile, NativeIdentityError};

fn overridden_macos_request() -> FingerprintRequest<'static> {
    let mut overrides = super::lib_tests::sample_darwin_overrides();
    overrides.xcode = Some("Xcode 26.0 Build 17A1".to_owned());
    overrides.build_type = Some("Release".to_owned());
    FingerprintRequest {
        repository_root: Path::new("/"),
        profile: NativeBuildProfile::Core,
        scope: IdentityScope::Full,
        overrides,
    }
}

fn overridden_linux_request() -> FingerprintRequest<'static> {
    FingerprintRequest {
        repository_root: Path::new("/"),
        profile: NativeBuildProfile::Core,
        scope: IdentityScope::Full,
        overrides: ToolchainOverrides {
            c_compiler: Some("cc (GCC) 16.2.1".to_owned()),
            cxx_compiler: Some("c++ (GCC) 16.2.1".to_owned()),
            blas_search: Some("CMAKE_PREFIX_PATH=".to_owned()),
            has_cuda_build_target: Some(false),
            cmake: Some("cmake version 4.2.1".to_owned()),
            rustc: Some("rustc 1.97.1".to_owned()),
            target_triple: Some("x86_64-unknown-linux-gnu".to_owned()),
            ..ToolchainOverrides::none()
        },
    }
}

fn overridden_linux_cuda_request() -> FingerprintRequest<'static> {
    let mut request = overridden_linux_request();
    request.overrides.has_cuda_build_target = Some(true);
    request.overrides.cuda_compiler = Some("Cuda compilation tools, release 13.4".to_owned());
    request.overrides.cuda_architectures = Some("86".to_owned());
    request.overrides.cuda_search = Some("CUDA_PATH=/toolkit".to_owned());
    request.overrides.cudnn_version = Some("9.27.0".to_owned());
    request
}

#[test]
fn should_capture_and_digest_macos_probe_values_and_preserve_fixture_manifest() {
    let macos_request = overridden_macos_request();
    let probe_values: Vec<ProbeValue> = toolchain_probe_values(&macos_request).unwrap();
    let probe_names: Vec<&str> = probe_values.iter().map(|entry| entry.name).collect();
    assert_eq!(
        probe_names,
        [
            "target",
            "build-type",
            "xcode",
            "sdk",
            "clang",
            "cmake",
            "rustc"
        ]
    );
    assert!(probe_values.iter().all(|entry| entry.from_override));
    assert!(probe_values.iter().all(|entry| !entry.value.contains('\r')));
    assert_eq!(probe_values[0].value, "aarch64-apple-darwin");
    assert_eq!(probe_values[2].value, "Xcode 26.0 Build 17A1\n");
    assert_eq!(probe_values[3].value, "version=15.4\nbuild=24A123\n");

    let manifest_lines = toolchain_manifest_lines(&macos_request).unwrap();
    let expected_lines: Vec<String> = probe_values
        .iter()
        .map(|entry| {
            format!(
                "compatibility\t{}\t{}",
                entry.name,
                digest_bytes(entry.value.as_bytes())
            )
        })
        .collect();
    assert_eq!(manifest_lines.lines().collect::<Vec<_>>(), expected_lines);
    assert_eq!(
        digest_bytes(manifest_lines.as_bytes()),
        "f3b25d32c578687fb846237918af6acd32bb31af451a1bd7a9a5dcebc7f0e966"
    );

    let mut default_build_type_request = overridden_macos_request();
    default_build_type_request.overrides.build_type = None;
    assert_eq!(
        toolchain_manifest_lines(&default_build_type_request).unwrap(),
        manifest_lines
    );

    let mut x86_macos_request = overridden_macos_request();
    x86_macos_request.overrides.target_triple = Some("x86_64-apple-darwin".to_owned());
    assert_ne!(
        toolchain_manifest_lines(&x86_macos_request).unwrap(),
        manifest_lines
    );
}

#[test]
fn should_coarsen_cmake_versions_to_major_minor_and_reject_unrecognized_banners() {
    // Patch releases roll on CI runner images without changing codegen, so only major.minor hashes.
    let cmake_4_4_3 =
        coarsened_cmake_version_line_for_tests("cmake version 4.4.3\nCMake suite by Kitware.\n")
            .expect("4.4.3 banner should coarsen");
    let cmake_4_4_4 = coarsened_cmake_version_line_for_tests("cmake version 4.4.4")
        .expect("4.4.4 line should coarsen");
    let cmake_4_5_0 = coarsened_cmake_version_line_for_tests("cmake version 4.5.0")
        .expect("4.5.0 line should coarsen");

    assert_eq!(cmake_4_4_3, "version=4.4");
    assert_eq!(cmake_4_4_3, cmake_4_4_4);
    assert_eq!(cmake_4_5_0, "version=4.5");
    assert_ne!(cmake_4_4_3, cmake_4_5_0);

    for unrecognized_output in [
        "",
        "some other tool 1.2.3",
        "cmake version",
        "cmake version 4",
    ] {
        assert!(coarsened_cmake_version_line_for_tests(unrecognized_output).is_err());
    }
}

#[test]
fn should_probe_linux_cpu_toolchains_ignore_macos_overrides_and_preserve_digest() {
    let linux_request = overridden_linux_request();
    let probe_values = toolchain_probe_values(&linux_request).unwrap();
    let probe_names: Vec<&str> = probe_values.iter().map(|entry| entry.name).collect();
    assert_eq!(
        probe_names,
        [
            "target",
            "build-type",
            "c-compiler",
            "cxx-compiler",
            "blas-search",
            "cmake",
            "rustc"
        ]
    );
    assert_eq!(probe_values[2].value, "cc (GCC) 16.2.1\n");
    assert!(
        !probe_values
            .iter()
            .any(|entry| entry.name.starts_with("cuda") || entry.name.starts_with("cudnn"))
    );

    let linux_manifest = toolchain_manifest_lines(&linux_request).unwrap();
    assert_eq!(
        digest_bytes(linux_manifest.as_bytes()),
        "1cb40686b7ff9aaaca4de483ba7a46efc46551fb33eb338d6fbda1460d7f55b6"
    );

    let mut with_macos_overrides = overridden_linux_request();
    with_macos_overrides.overrides.xcode = Some("Xcode 26.0".to_owned());
    with_macos_overrides.overrides.sdk = Some("version=15.4".to_owned());
    assert_eq!(
        toolchain_manifest_lines(&with_macos_overrides).unwrap(),
        linux_manifest
    );

    let mut upgraded_cxx = overridden_linux_request();
    upgraded_cxx.overrides.cxx_compiler = Some("c++ (GCC) 16.3.0".to_owned());
    assert_ne!(
        toolchain_manifest_lines(&upgraded_cxx).unwrap(),
        linux_manifest
    );

    let mut custom_blas = overridden_linux_request();
    custom_blas.overrides.blas_search = Some("CMAKE_PREFIX_PATH=/opt/openblas".to_owned());
    assert_ne!(
        toolchain_manifest_lines(&custom_blas).unwrap(),
        linux_manifest
    );
}

#[test]
fn should_include_cuda_probes_and_rotate_identity_across_gpu_architectures_and_cudnn() {
    let cuda_request = overridden_linux_cuda_request();
    let probe_values = toolchain_probe_values(&cuda_request).unwrap();
    let probe_names: Vec<&str> = probe_values.iter().map(|entry| entry.name).collect();
    for expected_probe in [
        "c-compiler",
        "blas-search",
        "cuda-compiler",
        "cuda-architectures",
        "cuda-search",
        "cudnn-version",
    ] {
        assert!(probe_names.contains(&expected_probe));
    }

    let ampere_manifest = toolchain_manifest_lines(&cuda_request).unwrap();
    assert_ne!(
        ampere_manifest,
        toolchain_manifest_lines(&overridden_linux_request()).unwrap()
    );

    let mut hopper_request = overridden_linux_cuda_request();
    hopper_request.overrides.cuda_architectures = Some("90a".to_owned());
    assert_ne!(
        toolchain_manifest_lines(&hopper_request).unwrap(),
        ampere_manifest
    );

    let mut upgraded_cudnn_request = overridden_linux_cuda_request();
    upgraded_cudnn_request.overrides.cudnn_version = Some("10.0.0".to_owned());
    assert_ne!(
        toolchain_manifest_lines(&upgraded_cudnn_request).unwrap(),
        ampere_manifest
    );
}

#[test]
fn should_reject_invalid_build_types_missing_targets_and_unsupported_platforms() {
    for unsupported_build_type in ["", "Debug", "release", "RelWithDebInfo"] {
        let mut request = overridden_macos_request();
        request.overrides.build_type = Some(unsupported_build_type.to_owned());
        assert_eq!(
            toolchain_probe_values(&request),
            Err(NativeIdentityError::UnsupportedBuildType(
                unsupported_build_type.to_owned()
            ))
        );
    }

    for missing_target in [None, Some(""), Some(" \t")] {
        let mut request = overridden_macos_request();
        request.overrides = ToolchainOverrides {
            target_triple: missing_target.map(str::to_owned),
            ..ToolchainOverrides::none()
        };
        assert_eq!(
            toolchain_probe_values(&request),
            Err(NativeIdentityError::MissingTargetTriple)
        );
    }

    let mut windows_request = overridden_linux_request();
    windows_request.overrides.target_triple = Some("x86_64-pc-windows-msvc".to_owned());
    assert_eq!(
        toolchain_probe_values(&windows_request),
        Err(NativeIdentityError::Probe(
            "the native runtime builds only for macOS or Linux targets, got \"x86_64-pc-windows-msvc\""
                .to_owned()
        ))
    );
}
