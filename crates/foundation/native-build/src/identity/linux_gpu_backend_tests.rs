use std::fs;

use super::linux_gpu_backend::{
    cuda_architectures_from_compute_capabilities, cuda_compiler_major_version_from_version_output,
    cudnn_version_from_version_header, find_executable_in,
};

const CUDNN_9_VERSION_HEADER: &str = "#ifndef CUDNN_VERSION_H_\n\
#define CUDNN_MAJOR 9\n\
#define CUDNN_MINOR 27\n\
#define CUDNN_PATCHLEVEL 0\n\
#define CUDNN_VERSION (CUDNN_MAJOR * 10000 + CUDNN_MINOR * 100 + CUDNN_PATCHLEVEL)\n";

const CUDA_13_COMPILER_VERSION_OUTPUT: &str = "nvcc: NVIDIA (R) Cuda compiler driver\n\
Copyright (c) 2005-2026 NVIDIA Corporation\n\
Cuda compilation tools, release 13.0, V13.0.88\n\
Build cuda_13.0.r13.0/compiler.36424714_0\n";

#[test]
fn should_map_compute_capabilities_to_deduplicated_mlx_cuda_architectures() {
    for (driver_output, expected_architectures) in [
        ("7.5\n", Some("75")),
        ("\n  7.5  \n\n", Some("75")),
        ("8.6\n", Some("86")),
        ("9.0\n", Some("90a")),
        ("10.0\n", Some("100a")),
        ("12.0\n", Some("120a")),
        ("8.6\n9.0\n8.6\n", Some("86;90a")),
        ("6.1\n8.6\n[N/A]\n", Some("86")),
        ("7.2\n", None),
        ("6.1\n7.0\n", None),
        ("", None),
        ("[N/A]\nNo devices were found\n", None),
        ("8\n", None),
        ("8.x\n", None),
        ("x.6\n", None),
    ] {
        assert_eq!(
            cuda_architectures_from_compute_capabilities(driver_output).as_deref(),
            expected_architectures,
            "input: {driver_output:?}"
        );
    }
}

#[test]
fn should_extract_cuda_compiler_major_versions_and_cudnn_header_versions() {
    assert_eq!(
        cuda_compiler_major_version_from_version_output(CUDA_13_COMPILER_VERSION_OUTPUT),
        Some(13)
    );
    assert_eq!(
        cuda_compiler_major_version_from_version_output(
            "Cuda compilation tools, release 11.8, V11.8.89\n"
        ),
        Some(11)
    );
    for unparseable_compiler_output in [
        "",
        "nvcc: NVIDIA (R) Cuda compiler driver\n",
        "Cuda compilation tools, release thirteen\n",
    ] {
        assert_eq!(
            cuda_compiler_major_version_from_version_output(unparseable_compiler_output),
            None
        );
    }

    assert_eq!(
        cudnn_version_from_version_header(CUDNN_9_VERSION_HEADER).as_deref(),
        Some("9.27.0")
    );
    let suffixed_macro_header = "#define CUDNN_MAJOR_SUFFIX 1\n#define CUDNN_MAJOR 9\n\
#define CUDNN_MINOR 0\n#define CUDNN_PATCHLEVEL 3\n";
    assert_eq!(
        cudnn_version_from_version_header(suffixed_macro_header).as_deref(),
        Some("9.0.3")
    );
    for invalid_cudnn_header in [
        "",
        "#define CUDNN_MAJOR 9\n#define CUDNN_MINOR 27\n",
        "#define CUDNN_MAJOR nine\n#define CUDNN_MINOR 27\n#define CUDNN_PATCHLEVEL 0\n",
    ] {
        assert_eq!(
            cudnn_version_from_version_header(invalid_cudnn_header),
            None
        );
    }
}

#[test]
fn should_locate_executables_in_first_matching_directory_or_return_none() {
    let search_root =
        std::env::temp_dir().join(format!("linux_gpu_backend_tests_{}", std::process::id()));
    let empty_directory = search_root.join("empty");
    let first_holding_directory = search_root.join("first");
    let second_holding_directory = search_root.join("second");
    for search_directory in [
        &empty_directory,
        &first_holding_directory,
        &second_holding_directory,
    ] {
        fs::create_dir_all(search_directory).unwrap();
    }
    fs::write(first_holding_directory.join("nvcc"), b"").unwrap();
    fs::write(second_holding_directory.join("nvcc"), b"").unwrap();

    assert_eq!(find_executable_in([empty_directory.clone()], "nvcc"), None);
    assert_eq!(
        find_executable_in(
            [
                empty_directory,
                first_holding_directory.clone(),
                second_holding_directory,
            ],
            "nvcc",
        ),
        Some(first_holding_directory.join("nvcc"))
    );
    fs::remove_dir_all(&search_root).unwrap();
}
