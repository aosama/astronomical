//! The Rust link line for each platform, composed as pure functions.
//!
//! [`crate::native_linking`] prints these lines from a build script; keeping
//! their composition free of the filesystem and of `xcrun` lets each
//! platform's line be tested on any machine without a native build. The
//! macOS line is the one every Mac build links with today, and a contract
//! test pins it.

use std::path::{Path, PathBuf};

/// The Apple frameworks the pinned MLX Metal backend links against. MLX
/// pulls each of these directly; omitting one fails only at final binary
/// link time, far from its cause, so the set stays explicit here.
const MACOS_FRAMEWORK_NAMES: [&str; 6] = [
    "Metal",
    "Foundation",
    "IOKit",
    "CoreFoundation",
    "QuartzCore",
    "Accelerate",
];

/// Library directories the dynamic loader searches by default. A run path
/// pointing at one of them changes nothing, so none is emitted.
const SYSTEM_LIBRARY_DIRECTORIES: [&str; 9] = [
    "/lib",
    "/lib64",
    "/usr/lib",
    "/usr/lib64",
    "/usr/local/lib",
    // Debian and Ubuntu's multiarch folders, where their BLAS packages live.
    "/lib/x86_64-linux-gnu",
    "/lib/aarch64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
];

/// The cargo directives and warnings for one link line.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct NativeLinkDirectives {
    /// Complete `cargo:` lines, in link order.
    pub cargo_directive_lines: Vec<String>,
    /// Entries that could not be linked faithfully, reported as cargo
    /// warnings rather than silently linked wrong.
    pub warning_messages: Vec<String>,
    /// The library files the line links by path, which must still exist.
    pub linked_library_files: Vec<PathBuf>,
    /// Folders of shared libraries outside the loader's default folders,
    /// which only this crate's own binaries reach, through a run path.
    pub run_path_directories: Vec<PathBuf>,
}

/// The macOS line: the two static archives, `libc++`, the Metal backend's
/// frameworks, then Clang's compiler-rt archive, which MLX's C++ sources
/// reference (for example memory intrinsics).
pub fn macos_link_directive_lines(
    native_library_directory: &Path,
    clang_runtime_directory: &Path,
) -> Vec<String> {
    let mut cargo_directive_lines = vec![
        format!(
            "cargo:rustc-link-search=native={}",
            native_library_directory.display()
        ),
        "cargo:rustc-link-lib=static=mlxc".to_owned(),
        "cargo:rustc-link-lib=static=mlx".to_owned(),
        "cargo:rustc-link-lib=dylib=c++".to_owned(),
    ];
    for framework_name in MACOS_FRAMEWORK_NAMES {
        cargo_directive_lines.push(format!("cargo:rustc-link-lib=framework={framework_name}"));
    }
    cargo_directive_lines.push(format!(
        "cargo:rustc-link-search=native={}",
        clang_runtime_directory.display()
    ));
    cargo_directive_lines.push("cargo:rustc-link-lib=static=clang_rt.osx".to_owned());
    cargo_directive_lines
}

/// The Linux line: the two static archives as whole archives, so a
/// single-pass linker still resolves the symbols the Rust rlibs reference,
/// then the libraries MLX's configure chose (as its installed
/// `MLXTargets.cmake` records them), then the GNU C++ runtime, which must
/// come last because the archives reference it.
pub fn linux_link_directives(
    native_library_directory: &Path,
    mlx_targets_text: &str,
) -> NativeLinkDirectives {
    linux_link_directives_with_cuda(native_library_directory, mlx_targets_text, None)
}

/// The Linux CUDA line: the Linux line, with the CUDA and cuDNN libraries the
/// native build resolved (`cuda_link_libraries_text`, one linker input per
/// line: a library file, or `-lname`) linked before the C++ runtime. MLX's
/// package names those libraries only as CMake targets (`CUDA::cublasLt`,
/// `CUDNN::cudnn_all`), which the resolved list stands in for, so those
/// target entries are dropped without a warning.
pub fn linux_cuda_link_directives(
    native_library_directory: &Path,
    mlx_targets_text: &str,
    cuda_link_libraries_text: &str,
) -> NativeLinkDirectives {
    linux_link_directives_with_cuda(
        native_library_directory,
        mlx_targets_text,
        Some(cuda_link_libraries_text),
    )
}

fn linux_link_directives_with_cuda(
    native_library_directory: &Path,
    mlx_targets_text: &str,
    cuda_link_libraries_text: Option<&str>,
) -> NativeLinkDirectives {
    let mut link_directives = NativeLinkDirectives {
        cargo_directive_lines: vec![
            format!(
                "cargo:rustc-link-search=native={}",
                native_library_directory.display()
            ),
            // whole-archive: GNU ld on aarch64 scans a static archive once.
            // The Rust rlibs that reference MLX can be later on the link line,
            // and a single pass then leaves every mlx_* symbol undefined.
            "cargo:rustc-link-lib=static:+whole-archive=mlxc".to_owned(),
            "cargo:rustc-link-lib=static:+whole-archive=mlx".to_owned(),
        ],
        warning_messages: Vec::new(),
        linked_library_files: Vec::new(),
        run_path_directories: Vec::new(),
    };
    if let Some(exported_link_libraries) = mlx_exported_link_libraries(mlx_targets_text) {
        for link_library_entry in exported_link_libraries {
            let is_resolved_cuda_target =
                cuda_link_libraries_text.is_some() && is_cuda_library_target(&link_library_entry);
            if !is_resolved_cuda_target {
                push_link_library_entry(&mut link_directives, &link_library_entry);
            }
        }
    } else {
        link_directives.warning_messages.push(
            "MLXTargets.cmake defines no `mlx` target properties, so none of the libraries MLX links (BLAS, LAPACK, dl, pthread) were linked; the final link will name the missing symbols".to_owned(),
        );
    }
    if let Some(cuda_link_libraries) = cuda_link_libraries_text {
        push_cuda_link_libraries(&mut link_directives, cuda_link_libraries);
    }
    push_unique_line(
        &mut link_directives.cargo_directive_lines,
        "cargo:rustc-link-lib=dylib=stdc++".to_owned(),
    );
    link_directives
}

/// `CUDA::cublasLt` and `$<LINK_ONLY:CUDNN::cudnn_all>`: the CMake targets of
/// the CUDA toolkit and cuDNN that MLX's CUDA backend links.
fn is_cuda_library_target(link_library_entry: &str) -> bool {
    let linkable_entry = linkable_entry_text(link_library_entry).unwrap_or_default();
    linkable_entry.starts_with("CUDA::") || linkable_entry.starts_with("CUDNN::")
}

/// Links each resolved CUDA input: a library file by path (with a run path
/// outside the loader's default folders), or `-lname` by name, as the driver
/// library is, so the toolkit's link stub never becomes a run path.
fn push_cuda_link_libraries(link_directives: &mut NativeLinkDirectives, cuda_link_libraries: &str) {
    for cuda_link_line in cuda_link_libraries.lines() {
        let linker_input = cuda_link_line.trim();
        if linker_input.is_empty() {
            continue;
        }
        if let Some(library_name) = linker_input.strip_prefix("-l") {
            push_named_library(link_directives, linker_input, library_name);
        } else if Path::new(linker_input).is_absolute() {
            push_library_file(link_directives, Path::new(linker_input));
        } else {
            link_directives.warning_messages.push(format!(
                "the CUDA link list names {linker_input:?}, which is neither a library file nor -lname; it was not linked"
            ));
        }
    }
}

/// The `INTERFACE_LINK_LIBRARIES` MLX's installed CMake package records for
/// its `mlx` target, one entry per element, with the export's `\$` escapes
/// undone. MLX's own package is the published record of what it links, so it
/// is read rather than reconstructed from build-tree properties. `None` means
/// the file defines no `mlx` target properties at all, which a changed export
/// format would cause; a block without the property links nothing.
pub fn mlx_exported_link_libraries(mlx_targets_text: &str) -> Option<Vec<String>> {
    let mut is_inside_mlx_properties = false;
    for targets_line in mlx_targets_text.lines() {
        let trimmed_line = targets_line.trim();
        if trimmed_line.starts_with("set_target_properties(mlx PROPERTIES") {
            is_inside_mlx_properties = true;
            continue;
        }
        if !is_inside_mlx_properties {
            continue;
        }
        if trimmed_line.starts_with(')') {
            break;
        }
        if let Some(quoted_libraries) = trimmed_line.strip_prefix("INTERFACE_LINK_LIBRARIES \"") {
            let link_libraries_text = quoted_libraries.trim_end_matches('"').replace("\\$", "$");
            return Some(split_cmake_list_outside_generator_expressions(
                &link_libraries_text,
            ));
        }
    }
    is_inside_mlx_properties.then(Vec::new)
}

/// Splits a CMake list at the semicolons that separate its entries. A
/// semicolon inside a generator expression (`$<$<CONFIG:Debug>:a;b>`) belongs
/// to that expression, so it is kept, and the whole expression stays one
/// entry that the caller reports instead of linking half of it.
fn split_cmake_list_outside_generator_expressions(cmake_list_text: &str) -> Vec<String> {
    let mut list_entries = Vec::new();
    let mut current_entry = String::new();
    let mut generator_expression_depth = 0_usize;
    let mut previous_character = '\0';
    for list_character in cmake_list_text.chars() {
        match list_character {
            '<' if previous_character == '$' => generator_expression_depth += 1,
            '>' if generator_expression_depth > 0 => generator_expression_depth -= 1,
            ';' if generator_expression_depth == 0 => {
                list_entries.push(std::mem::take(&mut current_entry));
                previous_character = list_character;
                continue;
            }
            _ => {}
        }
        current_entry.push(list_character);
        previous_character = list_character;
    }
    list_entries.push(current_entry);
    list_entries
}

/// Adds one recorded `INTERFACE_LINK_LIBRARIES` entry to the line.
fn push_link_library_entry(link_directives: &mut NativeLinkDirectives, link_library_entry: &str) {
    let Some(linkable_entry) = linkable_entry_text(link_library_entry) else {
        return;
    };
    if let Some(library_file_name) = linkable_entry.strip_prefix("-l:") {
        push_verbatim_library_name(link_directives, linkable_entry, library_file_name);
    } else if let Some(library_name) = linkable_entry.strip_prefix("-l") {
        push_named_library(link_directives, linkable_entry, library_name);
    } else if linkable_entry.starts_with("$<") {
        link_directives.warning_messages.push(format!(
            "MLX links the conditional entry {linkable_entry:?}, which a build script cannot evaluate; it was not linked"
        ));
    } else if linkable_entry.starts_with('-') {
        link_directives.warning_messages.push(format!(
            "MLX links with the linker flag {linkable_entry:?}, which a build script cannot pass to dependents; it was not linked"
        ));
    } else if linkable_entry.contains("${") {
        link_directives.warning_messages.push(format!(
            "MLX links {linkable_entry:?}, which names a path relative to its install prefix; it was not linked"
        ));
    } else if linkable_entry.contains("::") {
        link_directives.warning_messages.push(format!(
            "MLX links the CMake target {linkable_entry:?}, which has no file to link; it was not linked"
        ));
    } else if Path::new(linkable_entry).is_absolute() {
        push_library_file(link_directives, Path::new(linkable_entry));
    } else {
        push_dynamic_library(link_directives, linkable_entry);
    }
}

/// Strips `$<LINK_ONLY:…>` and drops what never reaches a consumer's link:
/// blank entries, build-tree-only targets (`$<BUILD_INTERFACE:…>`), and
/// CMake's internal `::@` directory markers.
fn linkable_entry_text(link_library_entry: &str) -> Option<&str> {
    let mut entry_text = link_library_entry.trim();
    while let Some(wrapped_text) = link_only_contents(entry_text) {
        entry_text = wrapped_text.trim();
    }
    // Build-tree-only targets are compiled into `libmlx.a` already; any other
    // generator expression is reported by the caller instead of dropped.
    let is_unlinkable = entry_text.is_empty()
        || entry_text.starts_with("$<BUILD_INTERFACE:")
        || entry_text.starts_with("::@");
    if is_unlinkable {
        None
    } else {
        Some(entry_text)
    }
}

fn link_only_contents(entry_text: &str) -> Option<&str> {
    entry_text.strip_prefix("$<LINK_ONLY:")?.strip_suffix('>')
}

/// Links the library file name CMake recorded. `+verbatim` passes the file
/// name to the linker unchanged (`-l:libopenblas.so.0`), so the linker takes
/// that exact name rather than whichever `libopenblas` variant it prefers, and
/// a versioned file without an unversioned link still links. The linker still
/// searches its folders in order for that name, so when two recorded folders
/// hold a file of the same name, the first folder searched supplies it. A shared
/// library also gets a run path, so this crate's own test binaries find it at
/// run time when it lives outside the loader's default directories.
fn push_library_file(link_directives: &mut NativeLinkDirectives, library_file_path: &Path) {
    let Some((library_file_name, is_shared_library)) = library_file_kind(library_file_path) else {
        link_directives.warning_messages.push(format!(
            "MLX links {}, which is neither a shared nor a static library; it was not linked",
            library_file_path.display()
        ));
        return;
    };
    if !link_directives
        .linked_library_files
        .contains(&library_file_path.to_path_buf())
    {
        link_directives
            .linked_library_files
            .push(library_file_path.to_path_buf());
    }
    let library_directory = library_file_path.parent().unwrap_or(Path::new("/"));
    push_unique_line(
        &mut link_directives.cargo_directive_lines,
        format!(
            "cargo:rustc-link-search=native={}",
            library_directory.display()
        ),
    );
    if is_shared_library {
        push_unique_line(
            &mut link_directives.cargo_directive_lines,
            format!("cargo:rustc-link-lib=dylib:+verbatim={library_file_name}"),
        );
        push_run_path(link_directives, library_directory);
    } else {
        push_unique_line(
            &mut link_directives.cargo_directive_lines,
            format!("cargo:rustc-link-lib=static:+verbatim={library_file_name}"),
        );
        link_directives.warning_messages.push(format!(
            "MLX links the static library {}; the libraries it depends on are not recorded and may need linking by hand",
            library_file_path.display()
        ));
    }
}

/// A run path reaches only the binaries of the crate whose build script
/// prints it (`cargo:rustc-link-arg` does not propagate to dependents), so
/// the folder is also recorded for [`crate::loader_folder_guidance`], which
/// tells the person how every other program can find it.
fn push_run_path(link_directives: &mut NativeLinkDirectives, library_directory: &Path) {
    let is_system_directory = SYSTEM_LIBRARY_DIRECTORIES
        .map(Path::new)
        .contains(&library_directory);
    if is_system_directory {
        return;
    }
    push_unique_line(
        &mut link_directives.cargo_directive_lines,
        format!(
            "cargo:rustc-link-arg=-Wl,-rpath,{}",
            library_directory.display()
        ),
    );
    if !link_directives
        .run_path_directories
        .contains(&library_directory.to_path_buf())
    {
        link_directives
            .run_path_directories
            .push(library_directory.to_path_buf());
    }
}

/// `libopenblas.so` and `libopenblas.so.0` are shared libraries,
/// `libopenblas.a` is static. The `.so` must be the suffix or be followed by
/// a version, so `libfoo.solver.so` is shared and `libfoo.solver` is neither.
fn library_file_kind(library_file_path: &Path) -> Option<(&str, bool)> {
    let library_file_name = library_file_path.file_name()?.to_str()?;
    let mut file_name_segments = library_file_name.split('.');
    let library_stem = file_name_segments.next().unwrap_or_default();
    if !library_stem.starts_with("lib") || library_stem.len() == "lib".len() {
        return None;
    }
    let extension_segments: Vec<&str> = file_name_segments.collect();
    // Walk back over trailing version numbers (`.0`, `.3.27`); a shared
    // library's last other segment is `so`.
    let mut last_unversioned_segment = None;
    for extension_segment in extension_segments.iter().rev() {
        if extension_segment.parse::<u32>().is_err() {
            last_unversioned_segment = Some(*extension_segment);
            break;
        }
    }
    let is_shared_library = last_unversioned_segment == Some("so");
    let is_static_library = extension_segments.last() == Some(&"a");
    if is_shared_library || is_static_library {
        Some((library_file_name, is_shared_library))
    } else {
        None
    }
}

/// `-l:libopenblas.so.0` names an exact file, which `+verbatim` passes to the
/// linker unchanged.
fn push_verbatim_library_name(
    link_directives: &mut NativeLinkDirectives,
    linkable_entry: &str,
    library_file_name: &str,
) {
    if library_file_name.is_empty() {
        link_directives.warning_messages.push(format!(
            "MLX links {linkable_entry:?}, which names no file; it was not linked"
        ));
        return;
    }
    let link_kind = if library_file_name.ends_with(".a") {
        "static"
    } else {
        "dylib"
    };
    push_unique_line(
        &mut link_directives.cargo_directive_lines,
        format!("cargo:rustc-link-lib={link_kind}:+verbatim={library_file_name}"),
    );
}

/// `-lm` names a library the linker finds by its short name.
fn push_named_library(
    link_directives: &mut NativeLinkDirectives,
    linkable_entry: &str,
    library_name: &str,
) {
    if library_name.is_empty() {
        link_directives.warning_messages.push(format!(
            "MLX links {linkable_entry:?}, which names no library; it was not linked"
        ));
        return;
    }
    push_dynamic_library(link_directives, library_name);
}

fn push_dynamic_library(link_directives: &mut NativeLinkDirectives, library_name: &str) {
    push_unique_line(
        &mut link_directives.cargo_directive_lines,
        format!("cargo:rustc-link-lib=dylib={library_name}"),
    );
}

/// MLX records a library once per CMake package that found it (BLAS and
/// LAPACK are often the same file), so repeats are dropped; a dynamic
/// library only needs naming once.
fn push_unique_line(cargo_directive_lines: &mut Vec<String>, cargo_directive_line: String) {
    if !cargo_directive_lines.contains(&cargo_directive_line) {
        cargo_directive_lines.push(cargo_directive_line);
    }
}

#[cfg(test)]
mod tests;
