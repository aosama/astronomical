use std::path::Path;

use super::{
    NativeLinkDirectives, linux_cuda_link_directives, linux_link_directives,
    macos_link_directive_lines, mlx_exported_link_libraries,
};

const NATIVE_LIBRARY_DIRECTORY: &str = "/store/entries/identity/lib";

/// The `mlx` target block of the `MLXTargets.cmake` MLX v0.32.4 installs on a
/// Linux host with OpenBLAS outside the system library directories, exactly as
/// CMake's export writes it, escapes included.
const OPENBLAS_MLX_TARGETS: &str = r#"# Create imported target mlx
add_library(mlx STATIC IMPORTED)

set_target_properties(mlx PROPERTIES
  INTERFACE_COMPILE_DEFINITIONS "MLX_STATIC"
  INTERFACE_COMPILE_FEATURES "cxx_std_20"
  INTERFACE_INCLUDE_DIRECTORIES "${_IMPORT_PREFIX}/include;${_IMPORT_PREFIX}/include"
  INTERFACE_LINK_LIBRARIES "\$<LINK_ONLY:dl>;\$<LINK_ONLY:pthread>;/opt/openblas/lib/libopenblas.so;\$<LINK_ONLY:-lm>;\$<LINK_ONLY:-ldl>;/opt/openblas/lib/libopenblas.so;\$<LINK_ONLY:>;\$<LINK_ONLY:>;\$<LINK_ONLY:>"
)
"#;

/// The resolved CUDA list a Linux CUDA build writes
/// (`native/cuda_runtime_facts.cmake`): toolkit libraries by path, cuDNN by
/// path, and the driver by name.
const CUDA_LINK_LIBRARIES: &str =
    "/opt/cuda/lib64/libcublasLt.so\n/opt/cuda/lib64/libcudart.so\n/usr/lib/libcudnn.so\n-lcuda\n";

fn mlx_targets_linking(link_library_entries: &[&str]) -> String {
    let escaped_entries = link_library_entries.join(";").replace('$', "\\$");
    format!(
        "add_library(mlx STATIC IMPORTED)\n\nset_target_properties(mlx PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"{escaped_entries}\"\n)\n"
    )
}

fn linux_directives(link_library_entries: &[&str]) -> NativeLinkDirectives {
    linux_link_directives(
        Path::new(NATIVE_LIBRARY_DIRECTORY),
        &mlx_targets_linking(link_library_entries),
    )
}

fn linux_cuda_directives(
    link_library_entries: &[&str],
    cuda_link_libraries: &str,
) -> NativeLinkDirectives {
    linux_cuda_link_directives(
        Path::new(NATIVE_LIBRARY_DIRECTORY),
        &mlx_targets_linking(link_library_entries),
        cuda_link_libraries,
    )
}

#[test]
fn should_compose_macos_and_linux_openblas_link_directive_lines() {
    let macos_directives = macos_link_directive_lines(
        Path::new(NATIVE_LIBRARY_DIRECTORY),
        Path::new("/toolchain/clang/lib/darwin"),
    );
    assert_eq!(
        macos_directives,
        [
            "cargo:rustc-link-search=native=/store/entries/identity/lib",
            "cargo:rustc-link-lib=static=mlxc",
            "cargo:rustc-link-lib=static=mlx",
            "cargo:rustc-link-lib=dylib=c++",
            "cargo:rustc-link-lib=framework=Metal",
            "cargo:rustc-link-lib=framework=Foundation",
            "cargo:rustc-link-lib=framework=IOKit",
            "cargo:rustc-link-lib=framework=CoreFoundation",
            "cargo:rustc-link-lib=framework=QuartzCore",
            "cargo:rustc-link-lib=framework=Accelerate",
            "cargo:rustc-link-search=native=/toolchain/clang/lib/darwin",
            "cargo:rustc-link-lib=static=clang_rt.osx",
        ]
    );

    let linux_openblas =
        linux_link_directives(Path::new(NATIVE_LIBRARY_DIRECTORY), OPENBLAS_MLX_TARGETS);
    assert_eq!(
        linux_openblas.cargo_directive_lines,
        [
            "cargo:rustc-link-search=native=/store/entries/identity/lib",
            "cargo:rustc-link-lib=static:+whole-archive=mlxc",
            "cargo:rustc-link-lib=static:+whole-archive=mlx",
            "cargo:rustc-link-lib=dylib=dl",
            "cargo:rustc-link-lib=dylib=pthread",
            "cargo:rustc-link-search=native=/opt/openblas/lib",
            "cargo:rustc-link-lib=dylib:+verbatim=libopenblas.so",
            "cargo:rustc-link-arg=-Wl,-rpath,/opt/openblas/lib",
            "cargo:rustc-link-lib=dylib=m",
            "cargo:rustc-link-lib=dylib=stdc++",
        ]
    );
    assert!(linux_openblas.warning_messages.is_empty());
    assert_eq!(
        linux_openblas.linked_library_files,
        [Path::new("/opt/openblas/lib/libopenblas.so")]
    );
}

#[test]
fn should_resolve_linux_shared_named_and_static_library_run_path_boundaries() {
    let deduplicated_non_system = linux_directives(&[
        "/opt/openblas/lib/libopenblas.so",
        "/opt/openblas/lib/liblapack.so.3",
        "/opt/solver/lib/libfoo.solver.so.3.27",
        "-l:libopenblas.so.0",
        "-l:libblas.a",
    ]);
    assert_eq!(
        deduplicated_non_system.run_path_directories,
        [Path::new("/opt/openblas/lib"), Path::new("/opt/solver/lib")]
    );
    for expected_directive in [
        "cargo:rustc-link-lib=dylib:+verbatim=liblapack.so.3",
        "cargo:rustc-link-lib=dylib:+verbatim=libfoo.solver.so.3.27",
        "cargo:rustc-link-lib=dylib:+verbatim=libopenblas.so.0",
        "cargo:rustc-link-lib=static:+verbatim=libblas.a",
    ] {
        assert!(
            deduplicated_non_system
                .cargo_directive_lines
                .contains(&expected_directive.to_owned())
        );
    }
    assert!(deduplicated_non_system.warning_messages.is_empty());

    for system_library_path in [
        "/usr/lib/libopenblas.so",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
    ] {
        let system_directives = linux_directives(&[system_library_path]);
        assert!(system_directives.run_path_directories.is_empty());
        assert!(
            !system_directives
                .cargo_directive_lines
                .iter()
                .any(|directive_line| directive_line.contains("rpath"))
        );
    }

    let static_blas_directives = linux_directives(&["/opt/blas/lib/libopenblas.a"]);
    assert!(static_blas_directives.run_path_directories.is_empty());
    assert!(
        static_blas_directives
            .cargo_directive_lines
            .contains(&"cargo:rustc-link-lib=static:+verbatim=libopenblas.a".to_owned())
    );
    assert!(static_blas_directives.warning_messages[0].contains("static library"));

    let empty_directives = linux_directives(&[]);
    assert_eq!(empty_directives.cargo_directive_lines.len(), 4);
}

#[test]
fn should_parse_mlx_targets_link_libraries_across_escapes_nesting_and_missing_targets() {
    let openblas_entries = mlx_exported_link_libraries(OPENBLAS_MLX_TARGETS).unwrap();
    assert_eq!(openblas_entries.len(), 9);
    assert_eq!(openblas_entries[0], "$<LINK_ONLY:dl>");
    assert_eq!(openblas_entries[2], "/opt/openblas/lib/libopenblas.so");

    // A semicolon inside a nested generator expression belongs to it rather than splitting entries.
    let nested_expression = "set_target_properties(mlx PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"dl;\\$<\\$<CONFIG:Debug>:a;b>;pthread\"\n)\n";
    assert_eq!(
        mlx_exported_link_libraries(nested_expression).unwrap(),
        ["dl", "$<$<CONFIG:Debug>:a;b>", "pthread"]
    );

    let adjacent_semicolons =
        "set_target_properties(mlx PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"dl;;pthread\"\n)\n";
    assert_eq!(
        mlx_exported_link_libraries(adjacent_semicolons).unwrap(),
        ["dl", "", "pthread"]
    );

    let without_link_property = "add_library(mlx STATIC IMPORTED)\n\nset_target_properties(mlx PROPERTIES\n  INTERFACE_COMPILE_FEATURES \"cxx_std_20\"\n)\n";
    assert_eq!(
        mlx_exported_link_libraries(without_link_property),
        Some(Vec::new())
    );

    let with_sibling_target = "set_target_properties(gguflib PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"/opt/other/libother.so\"\n)\nset_target_properties(mlx PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"dl\"\n)\n";
    assert_eq!(
        mlx_exported_link_libraries(with_sibling_target).unwrap(),
        ["dl"]
    );

    let namespaced_export =
        "set_target_properties(mlx::mlx PROPERTIES\n  INTERFACE_LINK_LIBRARIES \"dl\"\n)\n";
    assert_eq!(mlx_exported_link_libraries(namespaced_export), None);
    assert_eq!(mlx_exported_link_libraries(""), None);
    let missing_mlx_directives =
        linux_link_directives(Path::new(NATIVE_LIBRARY_DIRECTORY), namespaced_export);
    assert_eq!(missing_mlx_directives.warning_messages.len(), 1);
    assert_eq!(
        missing_mlx_directives
            .cargo_directive_lines
            .last()
            .map(String::as_str),
        Some("cargo:rustc-link-lib=dylib=stdc++")
    );
}

#[test]
fn should_warn_without_linking_unexpressible_or_conditional_linux_entries() {
    for unexpressible_entry in [
        "$<LINK_ONLY:-pthread>",
        "-l:",
        "$<LINK_ONLY:$<$<PLATFORM_ID:Linux>:atomic>>",
        "MLX::OpenBLAS",
        "CUDA::cublasLt",
        "${_IMPORT_PREFIX}/lib/libmlxextra.a",
        "/opt/blas/lib/openblas.dll",
        "/opt/blas/lib/lib.so",
        "/opt/solver/lib/libfoo.solver",
    ] {
        let link_directives = linux_directives(&[unexpressible_entry]);
        assert_eq!(
            link_directives.cargo_directive_lines.len(),
            4,
            "{unexpressible_entry:?} must add no link directive"
        );
        assert_eq!(
            link_directives.warning_messages.len(),
            1,
            "{unexpressible_entry:?} must be reported"
        );
    }

    let conditional_directives = linux_directives(&["$<LINK_ONLY:$<$<PLATFORM_ID:Linux>:atomic>>"]);
    assert!(conditional_directives.warning_messages[0].contains("conditional"));
}

#[test]
fn should_link_resolved_linux_cuda_libraries_and_reject_relative_entries() {
    let resolved_cuda = linux_cuda_directives(
        &[
            "$<LINK_ONLY:dl>",
            "$<LINK_ONLY:CUDA::cublasLt>",
            "$<LINK_ONLY:CUDNN::cudnn_all>",
            "CUDA::cuda_driver",
        ],
        CUDA_LINK_LIBRARIES,
    );
    for expected_directive in [
        "cargo:rustc-link-lib=dylib:+verbatim=libcublasLt.so",
        "cargo:rustc-link-lib=dylib:+verbatim=libcudnn.so",
        "cargo:rustc-link-lib=dylib=cuda",
        "cargo:rustc-link-arg=-Wl,-rpath,/opt/cuda/lib64",
    ] {
        assert!(
            resolved_cuda
                .cargo_directive_lines
                .contains(&expected_directive.to_owned())
        );
    }
    assert!(
        !resolved_cuda
            .cargo_directive_lines
            .contains(&"cargo:rustc-link-arg=-Wl,-rpath,/usr/lib".to_owned())
    );
    assert_eq!(
        resolved_cuda
            .cargo_directive_lines
            .last()
            .map(String::as_str),
        Some("cargo:rustc-link-lib=dylib=stdc++")
    );
    assert!(resolved_cuda.warning_messages.is_empty());

    let driver_with_blanks = linux_cuda_directives(&[], "\n  \n-lcuda\n\n");
    assert!(driver_with_blanks.warning_messages.is_empty());
    assert!(driver_with_blanks.linked_library_files.is_empty());
    assert!(
        driver_with_blanks
            .cargo_directive_lines
            .contains(&"cargo:rustc-link-lib=dylib=cuda".to_owned())
    );

    let relative_cuda = linux_cuda_directives(&[], "libcublas.so\n");
    assert_eq!(relative_cuda.warning_messages.len(), 1);
    assert!(
        !relative_cuda
            .cargo_directive_lines
            .contains(&"cargo:rustc-link-lib=dylib:+verbatim=libcublas.so".to_owned())
    );
}
