use std::path::PathBuf;

use crate::identity::linux_gpu_backend::CudaBuildTarget;
use crate::identity::probes::{BLAS_SEARCH_VARIABLES, CUDA_SEARCH_VARIABLES};

use super::{
    CUDA_JIT_HEADERS_RELATIVE_DIRECTORY, CUDA_LINK_LIBRARIES_RELATIVE_PATH,
    CUDA_TOOLKIT_INCLUDE_DIRECTORY_RELATIVE_PATH, MLX_PACKAGE_INSTALL_RELATIVE_DIRECTORY,
    MLX_TARGETS_RELATIVE_PATH, NativeProductKind, NativeTargetPlatform,
    identity_environment_variables, installs_mlx_package, linux_compiler_configure_arguments,
    linux_cuda_compiler_configure_arguments, native_build_platform_for_host,
    platform_native_products,
};

#[test]
fn should_select_supported_host_build_platforms_and_refuse_cross_os_or_foreign_linux_triples() {
    assert_eq!(
        native_build_platform_for_host(
            "x86_64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
            Some(NativeTargetPlatform::Linux),
        )
        .expect("Linux host builds for matching Linux triple"),
        NativeTargetPlatform::Linux
    );
    for macos_target in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
        let macos_platform = native_build_platform_for_host(
            macos_target,
            "aarch64-apple-darwin",
            Some(NativeTargetPlatform::MacOs),
        )
        .expect("macOS host accepts supported Darwin triples");
        assert_eq!(macos_platform, NativeTargetPlatform::MacOs);
        assert_eq!(
            macos_platform.with_gpu_backend(true),
            NativeTargetPlatform::MacOs
        );
    }

    assert!(
        native_build_platform_for_host("x86_64-unknown-linux-gnu", "x86_64-unknown-freebsd", None)
            .is_err()
    );
    for (target_triple, expected_message_fragment) in [
        ("aarch64-apple-darwin", "host's operating system"),
        ("x86_64-pc-windows-msvc", "macOS or Linux"),
        ("aarch64-unknown-linux-gnu", "host's own triple"),
        ("x86_64-unknown-linux-musl", "host's own triple"),
    ] {
        let refusal = native_build_platform_for_host(
            target_triple,
            "x86_64-unknown-linux-gnu",
            Some(NativeTargetPlatform::Linux),
        )
        .expect_err("foreign or unsupported target must be refused");
        assert!(refusal.to_string().contains(expected_message_fragment));
    }
}

#[test]
fn should_configure_and_publish_macos_and_linux_cpu_products_and_rerun_inputs() {
    let macos_products = platform_native_products(NativeTargetPlatform::MacOs);
    let macos_entry_paths: Vec<&str> = macos_products
        .iter()
        .map(|product| product.entry_relative_path)
        .collect();
    assert_eq!(macos_entry_paths, ["share/mlx/mlx.metallib"]);
    assert!(!installs_mlx_package(NativeTargetPlatform::MacOs));
    assert!(identity_environment_variables(NativeTargetPlatform::MacOs).is_empty());

    assert_eq!(
        linux_compiler_configure_arguments(),
        ["-DCMAKE_C_COMPILER=cc", "-DCMAKE_CXX_COMPILER=c++"]
    );
    assert!(installs_mlx_package(NativeTargetPlatform::Linux));
    let linux_products = platform_native_products(NativeTargetPlatform::Linux);
    assert_eq!(linux_products.len(), 1);
    assert_eq!(
        linux_products[0].entry_relative_path,
        MLX_TARGETS_RELATIVE_PATH
    );
    assert_eq!(
        linux_products[0].build_relative_path,
        format!("{MLX_PACKAGE_INSTALL_RELATIVE_DIRECTORY}/{MLX_TARGETS_RELATIVE_PATH}")
    );

    let linux_variables = identity_environment_variables(NativeTargetPlatform::Linux);
    assert_eq!(linux_variables, BLAS_SEARCH_VARIABLES);
    for process_varying_variable in ["PATH", "LD_LIBRARY_PATH"] {
        assert!(!linux_variables.contains(&process_varying_variable));
    }
}

#[test]
fn should_configure_and_publish_linux_cuda_products_and_combined_search_variables() {
    let cuda_target = CudaBuildTarget {
        cuda_compiler_path: PathBuf::from("/toolkit/bin/nvcc"),
        cuda_architectures: "86".to_owned(),
    };
    assert_eq!(
        linux_cuda_compiler_configure_arguments(&cuda_target),
        [
            "-DCMAKE_C_COMPILER=cc",
            "-DCMAKE_CXX_COMPILER=c++",
            "-DASTRONOMICAL_MLX_BUILD_CUDA=ON",
            "-DCMAKE_CUDA_COMPILER=/toolkit/bin/nvcc",
            "-DCMAKE_CUDA_HOST_COMPILER=c++",
            "-DMLX_CUDA_ARCHITECTURES=86",
        ]
    );
    assert!(installs_mlx_package(NativeTargetPlatform::LinuxCuda));

    let cuda_products = platform_native_products(NativeTargetPlatform::LinuxCuda);
    let entry_paths: Vec<&str> = cuda_products
        .iter()
        .map(|product| product.entry_relative_path)
        .collect();
    for expected_path in [
        MLX_TARGETS_RELATIVE_PATH,
        CUDA_LINK_LIBRARIES_RELATIVE_PATH,
        CUDA_TOOLKIT_INCLUDE_DIRECTORY_RELATIVE_PATH,
    ] {
        assert!(entry_paths.contains(&expected_path));
    }
    for header_folder in ["cute", "cutlass", "cccl"] {
        let header_product = cuda_products
            .iter()
            .find(|product| product.entry_relative_path.ends_with(header_folder))
            .expect("CUDA JIT header directory product must be published");
        assert_eq!(header_product.kind, NativeProductKind::Directory);
        assert!(
            header_product
                .entry_relative_path
                .starts_with(CUDA_JIT_HEADERS_RELATIVE_DIRECTORY)
        );
    }

    let cuda_variables = identity_environment_variables(NativeTargetPlatform::LinuxCuda);
    assert_eq!(
        cuda_variables.len(),
        BLAS_SEARCH_VARIABLES.len() + CUDA_SEARCH_VARIABLES.len()
    );
    for expected_variable in BLAS_SEARCH_VARIABLES
        .iter()
        .chain(CUDA_SEARCH_VARIABLES.iter())
    {
        assert!(cuda_variables.contains(expected_variable));
    }
}
