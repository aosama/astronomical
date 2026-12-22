//! The CUDA runtime library's folder, read from the recorded list of CUDA
//! link libraries, which the MLX performance profiler takes CUPTI from.

use std::path::PathBuf;

use super::cuda_runtime_library_directory;

const RECORDED_LINK_LIBRARIES: &str = "/opt/cuda/targets/x86_64-linux/lib/libcublasLt.so
/opt/cuda/targets/x86_64-linux/lib/libcudart.so
/usr/lib/libcudnn.so
-lcuda
";

#[test]
fn should_find_the_folder_the_cuda_runtime_library_is_in() {
    let library_directory = cuda_runtime_library_directory(RECORDED_LINK_LIBRARIES)
        .expect("the list names the CUDA runtime library");
    assert_eq!(
        library_directory,
        PathBuf::from("/opt/cuda/targets/x86_64-linux/lib")
    );
}

#[test]
fn should_accept_the_runtime_library_line_with_surrounding_whitespace() {
    let padded_list = "   /usr/local/cuda/lib64/libcudart.so   \n";
    let library_directory = cuda_runtime_library_directory(padded_list)
        .expect("a padded line still names the runtime library");
    assert_eq!(library_directory, PathBuf::from("/usr/local/cuda/lib64"));
}

#[test]
fn should_not_take_a_library_whose_name_only_starts_like_the_runtime() {
    let similar_names = "/opt/cuda/lib/libcudart_static.a\n/opt/cuda/lib/libcudart.so.12\n";
    let refusal =
        cuda_runtime_library_directory(similar_names).expect_err("neither line is libcudart.so");
    assert!(refusal.to_string().contains("libcudart.so"));
}

#[test]
fn should_refuse_a_link_list_without_the_cuda_runtime_library() {
    let without_runtime = "/usr/lib/libcudnn.so\n-lcuda\n";
    let refusal = cuda_runtime_library_directory(without_runtime)
        .expect_err("the list has no CUDA runtime library");
    assert!(refusal.to_string().contains("libcudart.so"));
}

#[test]
fn should_refuse_an_empty_link_list() {
    let refusal =
        cuda_runtime_library_directory("").expect_err("an empty list names no runtime library");
    assert!(refusal.to_string().contains("libcudart.so"));
}
