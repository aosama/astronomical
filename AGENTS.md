# Instructions for the Astronomical Project

## Keep Paths and Machine Settings Portable

- Resolve every path, model location, endpoint and hardware assumption from the repository root, a configuration file, or runtime discovery, so the same code runs unchanged on any developer's operating system. This applies to production code, tests, fixtures, acceptance artifacts, documentation, GitHub content and agent instructions.
- Reuse models already on this computer through local runtime configuration (never committed machine-specific paths).

## Evolve Internal Interfaces Directly

- Update Astronomical-internal IPC, Unix socket, and private control/Observatory contracts in place alongside their callers in this repository, keeping a single clean surface without deprecation layers or compatibility shims.
- Preserve wire compatibility on external REST surfaces.

## Testing Conventions

- Use `verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt` for coding prompt tests and measurements—preferring a shared helper in `verification/test-harness` over cross-crate relative `include_str!` paths—and use dedicated prose, structured-output, or multilingual/non-ASCII fixtures when testing tokenizer, template, routing, or drafting behavior beyond ASCII Python.

## Performance Measurement Conventions

- Run a minimal warmup pass before every performance test or measurement.
- Register repeatable measurements in `verification/measurements.yaml` so they are discoverable via `cargo measure --list` and runnable via `cargo measure NAME` (rather than as cargo aliases). Once a one-off experiment settles its question and its finding is recorded where it applies, remove the experiment and its test.
- Configure `astro_ssd_prompt_cache` by measurement type: keep it off for prompt-prefill throughput measurements, and keep it on for decode throughput measurements to save prefill time.
- Never benchmark decode throughput at `temperature = 0` (greedy): no user runs a model at temperature 0, and greedy decoding overstates speculative drafting acceptance. Measure at the model's real sampling temperature (`cargo xtask measure-speed` enforces `temperature > 0`).
- Record release speed in one ledger file per release under `registry/release_speed` using `cargo xtask measure-speed --reference-set --write-ledger`. Treat `registry/release_speed/reference_set.json` as the sole source of truth for which models and memory limits are measured—inspect it with `cargo xtask release-speed-table --reference-set` rather than answering from memory or adding cases by hand.

## Metal Kernels Are First-Class Files

- Store every Metal kernel Astronomical hands MLX as a `.metal` file.
- Follow the `astro_<scope>_[<owner>_]<operation>[_<variant>]` naming convention and `// @key value` signature block format, declare kernels via `model_primitives::metal_kernel_declaration::declare_metal_kernel`, and verify them with `cargo xtask check-metal-kernels`, `metal_kernel_wrapper_parity`, a GPU exactness contract, and a capability probe where serving depends on it. See `.agents/skills/developing-and-optimizing-gpu-kernels-and-operations/SKILL.md` for the full signature reference.

## Build Repository Tooling in Modular Crates and Tested Scripts

- Workflows and actions under `.github/` must not invoke `.sh` files. Place Rust repository tooling in the focused workspace crates under `tools/` (`xtask-support`, `xtask-ci`, `xtask-checks`, `xtask-app`, `xtask-bench`) wired through the thin `xtask/` facade (`cargo xtask <command>`), offline model/ANE tools in `crates/tooling/offline-model-tools`, and web/site/palette/skill/plugin checks in zero-dependency unit-tested Node.js under `scripts/site/` (`node --test`).
- Keep `tools/xtask-ci` lean and isolated (zero `syn`, `proc-macro2`, `serde_yaml`, `libc`, or `test-harness` dependencies), keep tooling crates out of root `Cargo.toml` `default-members` (`cargo verify-tooling` checks them explicitly), and document each subcommand in its domain module and grouped `--help` output.
- Keep `.cargo/config.toml` focused on build settings, CI lanes, daily workflows, and catalog entry points (`cargo xtask`, `cargo contract`, `cargo measure`, `cargo verify-tooling`) with a short comment explaining each entry or group—avoid accumulating ad-hoc single-test aliases.

## Be Explicit About Byte Units

- Use exact byte counts or IEC binary units (`MiB`, `GiB`) in Rust code, logs, and tests to avoid `10^9` vs. `2^30` ambiguity.
- On end-user screens (menu bar, Observatory, user-facing summaries), format RAM and unified-memory figures in binary gigabytes (`2^30` bytes) labeled `GB`, and account for macOS decimal `GB` (`10^9` bytes) when reporting disk space or download sizes so figures stay consistent with Finder and System Settings.

## Name Every GPU Memory Area and Cache Formally

- Read `docs/glossary.md` before working on GPU memory, MLX, caching, or streaming. It gives every GPU memory area and cache a formal name.
