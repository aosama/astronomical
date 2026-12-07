# Stable Release Operations

The full release procedure is the `sparkle-release` skill at `.claude/skills/sparkle-release/SKILL.md`; a Mac App Store release is the `macos-appstore-release` skill at `.claude/skills/macos-appstore-release/SKILL.md`. This page lists the commands it uses.

Every release step is a typed `cargo xtask release <step>` command; ordinary development builds, commits, pushes, and pull requests must not invoke them. CI exercises their planning and checking functions through `cargo test -p xtask`, the typed packaging contracts through `cargo test-app-builder`, and the icon renderer through `swift scripts/internal/render-macos-app-icon-contract.swift`.

- Build Development with `cargo xtask app dev`.
- Verify ordinary changes with `cargo fmt --all -- --check` and `cargo test-integration-and-rest`.
- Build a Stable candidate with `cargo xtask app package --channel stable`.
- Run the packaging contracts explicitly with `cargo test -p xtask` (which includes the `cargo test-app-builder` subset) and `swift scripts/internal/render-macos-app-icon-contract.swift`.
- Decide whether a release needs the installed-model round trip or the Mac App Store bundle check with `cargo xtask model-loading-changed PREVIOUS_TAG` and `cargo xtask app-store-packaging-changed PREVIOUS_TAG` (both ignore version-only bumps in `Cargo.toml` / `Cargo.lock`).
- Prepare or publish a signed release only through `cargo xtask release prepare-signed --tag vX.Y.Z [--notes-file PATH] [--output-directory PATH] [--publish]`. It resolves exactly one Developer ID identity, that identity's Team ID, and the Astronomical Notarization profile, then runs `prepare-and-publish` in the same process. Do not invoke `prepare-and-publish` directly: that command takes the signing identity, team ID, and notary profile as explicit flags.
- The individual steps are `cargo xtask release create-dmg`, `validate-dmg`, `validate-distribution-app`, `notarize-dmg [--timeout-seconds N]`, `install-stable`, `build-and-install-stable`, `app-store-pkg`, and `accept-sparkle-update` (the end-to-end Sparkle update acceptance, using the fixtures in `fixtures/`).
- Release speed has one method, in code: `cargo xtask release-speed-table --reference-set` prints which models are measured under which memory limits (from `registry/release_speed/reference_set.json` and the catalog), `cargo xtask measure-speed --reference-set --write-ledger` measures them into the release's ledger, and `cargo xtask release-speed-table` prints the notes' "Speed" section from two ledgers. No figure, limit or table is produced by hand.
- `social-memory-ladder.html` is the source of the website's share image, `site/assets/social-memory-ladder.png`: the 35B's figures from the release speed ledger, rendered at 1200 by 675 (the `sparkle-release` skill, step 2a.7).

The OpenCode plugin is released apart from the app, to npm, from a tag of its own: see [opencode-plugin.md](opencode-plugin.md).

Release commands may open Finder, mount disk images, access signing identities, submit notarization requests, or mutate GitHub release state. Review their arguments and prerequisites before execution.

Release preparation automatically keeps macOS `caffeinate` active for the preparation process so an idle screen lock cannot make a valid Data Protection Keychain notarization profile appear missing. A deliberate manual lock can still deny profile access; unlock the Mac and retry if the command reports that the profile is inaccessible.
