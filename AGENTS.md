# Instructions for the Astronomical Project

## General Instructions

- Methods and functions must not exceed 80 lines of code. The pre-commit hook enforces it through `cargo xtask function-length-budget` (clippy's `too_many_lines` at 80 code lines, set in `clippy.toml`): split a long function into named steps, and never put `#[allow]` or `#[expect]` of `clippy::too_many_lines` on any function, production or test, which the same check refuses.

## Never Hardwire Local Developer Environment Into the Codebase

- Never hardwire a developer home directory, workstation path, local model path, local endpoint, or machine-specific hardware assumption into production code, tests, fixtures, acceptance artifacts, documentation, GitHub content, or agent instructions.

## There are No RESTAPI/IPC/Unix Socket Downstream Consumers

- There are no downstream consumers or other dependent applications — hence no need for deprecation or compatibility shims or any other techniques. There is no requirement for backward compatibility for the REST API surface. 

## Prohibited Terminology: "qualification" and "hermetic"

- Never use "qualification" or any variant ("qualify", "qualified", etc.) in code, comments, tests, scripts, documentation, commit messages, GitHub content, or replies.
- "hermetic" is equally banned and being decommissioned (issue #1208). Remove existing occurrences and replace with the most specific term below.

## Testing Instructions For Astronomical

- To give Development a model, symlink a copy already on this Mac into `~/.astronomical-dev/models/<publisher>/<model>`, looking in Stable's `~/.astronomical/models` first. When no copy exists, download it into `~/.astronomical/models/<publisher>/<model>` and symlink that. Never download into the Hugging Face cache or through the Development app.

- When your work is done, move the contents of Development's `astro_ssd_prompt_cache` folder, `~/.astronomical-dev/cache`, to the Trash.

- Tests that use real full sized models and loads them in memory for further use by the GPU must use the Rust `serial_test` `#[serial]` annotation; 

- Under `crates/` and `apps/`, a test that uses the GPU takes `serial_test`'s `#[file_serial]` instead of `#[serial]`: nextest runs every test in a process of its own, and only `#[file_serial]` locks across processes (issue #2539).

- A test or measurement that gives a model text to read uses the one coding fixture, `verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt`: an invented Python codebase of about 7,000 tokens written for this repository. Never random text or tokens, and no other prompt text for anything new. A long prompt is its first 5,000 tokens.

## Performance Instructions

- Code is the only work measured: a measured reply is code written at temperature 0.7, after a short prompt or a long one cut from the coding fixture. No essay, story, chat or temperature 1.0 speed or kept-token figure is measured, recorded or published. A greedy run is a labelled diagnostic, never a figure.
- A minimal warmup run should be performed before the actual test.
- A measurement that is run again whenever the code under it changes is an entry of `verification/measurements.yaml`: `cargo measure --list` prints them and `cargo measure NAME` runs one. Never add a cargo alias for a measurement. An experiment that settled its question is deleted with its test once its finding is written where it was used.
- The astro SSD prompt cache must be disabled during performance throughput tests and measurements FOR PROMPT-PREFILL measurements only .. for DECODE having SSD cache saves time and is desired.
- The skill declaration (`skill.declare_to_models`) must be disabled during performance throughput tests and measurements, because it adds tokens to every prompt.

## Metal Kernels Are First-Class Files

- Every Metal kernel Astronomical hands MLX lives in a `.metal` file in a `metal/` folder beside the Rust that launches it, never as text in a Rust file (issue #2712).
- No Rust string may hold C, C++ or Metal program text, kernels or not: test kernels, expected outputs and sample headers go in fixture files read with `include_str!`. `cargo xtask check-metal-kernels` refuses it in the pre-commit hook and on CI; the only exception is the port of MLX's signature writer (`metal_kernel_declarations::mlx_wrapper`). Helpers several crates share live in `crates/engine/model-primitives/src/metal_common/`.
- Names follow `astro_<scope>_[<owner>_]<operation>[_<variant>]`, and the scope and owner come from the owning crate: `astro_primitive_` in model-primitives, `astro_family_<family>_` in a family crate, `astro_format_<format>_` in a weight-format crate. A registered kernel's file stem is its registered name, which the profiler shows as `custom_kernel_<name>…`. `<name>_body.metal` is a body several kernels share and `<name>.h` is helper code.
- A registered kernel's file opens with its signature block, one `// @key value` line a fact: `@header`, `@prologue`, `@body`, `@input NAME DTYPE [may-be-small|always-small|scalar]`, `@output`, `@template`, `@define`, `@compile-with`, `@atomic-outputs`, `@contract` and `@probe`. A dtype may name a `typename` template parameter. Launchers declare kernels only through `model_primitives::metal_kernel_declaration::declare_metal_kernel` with the constant the crate's build script generates from the file, so names and buffer order cannot drift.
- `cargo xtask check-metal-kernels` (pre-commit hook and CI) checks the names, refuses a kernel declared from Rust text, and compiles every kernel offline exactly as MLX wraps it, for every `@compile-with` line and every way MLX may pass each input. The contract `metal_kernel_wrapper_parity` compares that wrapper with the one MLX prints. A kernel still needs its GPU exactness contract and, where serving depends on it, a capability probe.

## Release Automation Folder

- All **Release-related automations** must live under "<repo-root>/scripts/release", they will help you through the release process. This doesn't mean you have to create shell scripts at all, if you can do what you need in xtask then go ahead.

## Repository Tooling Lives In xtask

- `<repo-root>/xtask` exists so that repository tooling is typed, unit-tested Rust invoked as `cargo xtask <command>` instead of untested shell, with each subcommand keeping the output lines and exit codes of the shell tool it replaced so hooks and CI steps survive unchanged. Whenever you add or change such tooling, put it in xtask as a new or extended subcommand with its tests and document the invocation in the command's own module and in the usage `cargo xtask` prints, never in `.cargo/config.toml`, which holds one short comment a group of aliases;
- This repo prefers <repo-root>/xtask convention versus shell scripts, shell scripts are highly discouraged and the repo is moving off of shell scripts and reducing their usage.

## One Gigabyte Everywhere

- A gigabyte in Astronomical is 1,073,741,824 bytes (2^30), labelled "GB", the one Apple uses when it describes a Mac's memory. Every screen, message, log summary, test printout and reply to the user divides bytes by 1,073,741,824, never by 1,000,000,000, so a figure always matches what the menu bar and Observatory show.

## The Memory Areas Have Formal Names

- You MUST read `<repo-root>/docs/glossary.md` before you read, write, review or discuss anything about memory, MLX, caching or streaming. It defines every memory area and every cache by one formal name. 
- Never write the bare word "cache": every mention says which cache it means, by its formal name. Use those names in code, comments, tests, logs, documentation, GitHub content and replies. Screens keep their plain words; the glossary lists which is which.
- When you find a cache or memory area under another name, or a bare "cache", rename it to the formal name as part of your work.

## Hints About This Repo

- Pins and patches are under "<repo-root>/third-party".
- Supported models are under "<repo-root>/registry".
- Performance measurements tests are under "<repo-root>/verification".
- Release speed is recorded in one ledger file a release under "<repo-root>/registry/release_speed", written only by `cargo xtask measure-speed --reference-set --write-ledger`. Which models are measured, and under which memory limits, is decided only by `registry/release_speed/reference_set.json`: print it with `cargo xtask release-speed-table --reference-set` and never answer that question from memory or add a case by hand.
- There is no requirements for phone browsing for the web user interface, this is a macos desktop only codebase.
