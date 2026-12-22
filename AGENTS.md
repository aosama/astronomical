# Instructions for the Astronomical Project

## Keep Paths and Machine Settings Portable

- Resolve every path, model location, endpoint and hardware assumption from the repository root, a configuration file, or runtime discovery, so the same code runs unchanged on any developer's operating system. This applies to production code, tests, fixtures, acceptance artifacts, documentation, GitHub content and agent instructions.
- Reuse models already on this computer through configuration: list the folders that hold them in each Astronomical instance's `model_directories`, so the engine reads every model where it already lives and each model stays in one place on disk.

## Evolve Internal Interfaces Directly

- Update the REST API, IPC, and Unix socket contracts in place alongside their callers in this repository, keeping a single clean surface without deprecation layers or compatibility shims.

## Testing Conventions

- Leave Development's `astro_ssd_prompt_cache` clean when you finish by moving the contents of `~/.astronomical-dev/cache` to the Trash.
- Serialize GPU tests with `serial_test`: use `#[file_serial]` under `crates/` and `apps/` so `nextest` locks across processes (issue #2539), and `#[serial]` for tests outside those trees that load full-sized models onto the GPU.
- Source all new model-input text in tests and measurements from `verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt` (an invented ~7,000-token Python codebase written for this repository), taking its first 5,000 tokens for a long prompt.

## Performance Measurement Conventions

- Run a minimal warmup pass before every performance test or measurement.
- Register repeatable measurements in `verification/measurements.yaml` so they are discoverable via `cargo measure --list` and runnable via `cargo measure NAME` (rather than as cargo aliases). Once a one-off experiment settles its question and its finding is recorded where it applies, remove the experiment and its test.
- Configure `astro_ssd_prompt_cache` by measurement type: keep it off for prompt-prefill throughput measurements, and keep it on for decode throughput measurements to save prefill time.
- Keep `skill.declare_to_models` off during performance throughput tests and measurements so extra skill tokens do not skew prompt length.
- Never benchmark decode throughput at `temperature = 0` (greedy): no user runs a model at temperature 0, and greedy decoding overstates speculative drafting acceptance. Measure at the model's real sampling temperature (`cargo xtask measure-speed` enforces `temperature > 0`).
- Record release speed in one ledger file per release under `registry/release_speed` using `cargo xtask measure-speed --reference-set --write-ledger`. Treat `registry/release_speed/reference_set.json` as the sole source of truth for which models and memory limits are measured—inspect it with `cargo xtask release-speed-table --reference-set` rather than answering from memory or adding cases by hand.

## Metal Kernels Are First-Class Files

- Store every Metal kernel Astronomical hands MLX as a `.metal` file in a `metal/` folder beside the Rust that launches it, place shared cross-crate helpers in `crates/engine/model-primitives/src/metal_common/`, and keep all other C, C++, and Metal program text in fixture files loaded with `include_str!` (the sole exception is `metal_kernel_declarations::mlx_wrapper`).
- Follow the `astro_<scope>_[<owner>_]<operation>[_<variant>]` naming convention and `// @key value` signature block format, declare kernels via `model_primitives::metal_kernel_declaration::declare_metal_kernel`, and verify them with `cargo xtask check-metal-kernels`, `metal_kernel_wrapper_parity`, a GPU exactness contract, and a capability probe where serving depends on it. See `.claude/skills/developing-and-optimizing-gpu-kernels-and-operations/SKILL.md` for the full signature reference.

## Build Repository Tooling in xtask

- Implement repository tooling as typed, unit-tested Rust subcommands of `cargo xtask <command>`, and keep each subcommand's output lines and exit codes identical to the shell tool it replaced so hooks and CI steps run unchanged.
- Add or change tooling by extending `xtask` with its tests, and document each invocation in the command's own module and in the usage text `cargo xtask` prints. Keep `.cargo/config.toml` limited to one short comment per group of aliases.
- Write new tooling in xtask rather than shell scripts, since the repo is steadily reducing its shell script footprint.

## Use Binary Gigabytes (2^30) Everywhere

- Define one gigabyte (`GB`) as 1,073,741,824 bytes (2^30) across every screen, message, log summary, test printout, and reply to the user, dividing byte counts by 1,073,741,824 so every figure matches what the menu bar and Observatory show.

## Name Every GPU Memory Area and Cache Formally

- Read `docs/glossary.md` before working on GPU memory, MLX, caching, or streaming. It gives every GPU memory area and cache a formal name.
- Refer to each cache and memory area by its formal name in code, comments, tests, logs, documentation, GitHub content, and replies. Screens keep their plain words, and the glossary maps each screen label to its formal name.
- Rename any cache or memory area you find under another name, or any bare "cache," to its formal name as part of your work.

## Design the Web UI for Desktop

- Build and style the web user interface for desktop browsers only; mobile/phone layouts are out of scope.

## Repository Layout

- `third-party/`: pins and patches.
- `registry/`: supported models and release speed ledgers.
- `verification/`: acceptance tests and performance measurements.
- `scripts/release/`: release assets and non-Rust helpers.
