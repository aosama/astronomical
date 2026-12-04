The scheduled standalone build failed: the daemon built alone, or a crate checked alone.

Pull requests build every package together, so Cargo gives each the features of all of them. A release builds the daemon alone, and anyone working on one crate builds it alone. This check does both once a night:

- `cargo build --locked --bins -p astronomical-daemon` builds the daemon alone.
- `cargo xtask check-crates-alone` checks every crate under `crates/` alone, with its default features and with `direct-mlx` where it declares it. Its log names each failing crate, its features and the first error.

A failure means a crate now relies on a feature that only another package switches on.

To reproduce: run the failing command in a clean checkout, or `gh workflow run standalone-daemon-build.yml --ref <branch>`.

Close this issue when a night passes again.
