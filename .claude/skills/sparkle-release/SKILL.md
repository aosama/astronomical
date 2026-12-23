---
name: sparkle-release
description: Prepare, sign, notarize, publish and activate one Astronomical Stable release on the direct download and the Sparkle update feed. Use when asked to make, cut or ship a release, a Sparkle release, or a new version of Astronomical, and read it before tagging or running any `cargo xtask release` step. Never uploads to or submits to the Mac App Store, which is the macos-appstore-release skill. Not for ordinary builds, commits or pull requests.
---

# Release Astronomical Stable through Sparkle

Default to incrementing the patch number of the latest semantic release tag (`MAJOR.MINOR.(PATCH + 1)`) unless the user explicitly names a different numeric `MAJOR.MINOR.PATCH` version. Use that value as `VERSION` and `TAG="v${VERSION}"`, and require it to be newer than the latest semantic release tag. Asking for a release authorizes the full release through publication and feed activation without a separate human approval pause; section 4's local artifact validation still runs in full before pushing the tag, blocks publication on any failure, and its results still go in your report.

## Non-negotiable rules

- Work from the repository root and follow `AGENTS.md`.
- Never use chat history, local memory notes, or guesswork for credential names.
- Never commit or place credential values, local paths, Keychain output, or machine logs in GitHub content or the final report. Do not suppress authoritative release-command output merely because it contains local operator paths.
- Use only `cargo xtask release prepare-signed` to prepare or publish distribution artifacts. It is the credential-resolving front door of `cargo xtask release prepare-and-publish`, which takes the signing identity, team ID, and notary profile as explicit flags instead.
- Never manually edit `site/appcast.xml`; it is a signed generated artifact.
- Never move or replace a pushed release tag. Fix forward with a new patch version.
- Read this whole procedure before the first step. Do not push the tag before section 4 passes: a pushed tag can never move, so anything section 3 or 4 finds afterwards costs a patch version.
- The app bundle holds two applications: the main app (`Contents/MacOS/astronomical-app`, the chat window, which owns Sparkle) and the menu-bar agent nested at `Contents/Library/LoginItems/Astronomical Agent.app` (which owns the engine). Both are signed, checked and notarized as one bundle by the commands below; never sign, staple or ship either on its own.
- Do not promote the real release into `~/Applications` or launch it. Temporary mounting and copying by the DMG validation inside `cargo xtask release prepare-signed`, and installation and launch of the fictional fixture under `target/` by `cargo xtask release accept-sparkle-update`, are required isolated validation—not installation of the release. The developer must later receive the real app through the same public download or Sparkle update journey as every user.
- Every test must use its built-in timeout of at most 120 seconds. The Sparkle acceptance's 120-second budget covers the acceptance itself; resolving its Swift and Xcode tools beforehand reports its own progress. The notarization operation is not a test and uses `cargo xtask release notarize-dmg`'s 180-second default, overridable with `--timeout-seconds N`.
- Every speed figure in the release notes and the release issue comes from the release speed ledger (`registry/release_speed/`) through `cargo xtask release-speed-table`. Never type, round, estimate or carry forward a figure, and never drop a row that became slower.
- Release speed is measured, recorded and laid out by three commands and by nothing else: `cargo xtask release-speed-table --reference-set` says what is measured, `cargo xtask measure-speed --reference-set --write-ledger` measures it and writes the ledger, and `cargo xtask release-speed-table` prints the notes' section from the ledger. Never time a reply by hand, call the engine's API yourself for a figure, edit a ledger file, choose a memory limit, or build or reword a speed table yourself. When the commands cannot give what a release needs, change the commands or the reference set through a pull request first.
- Code is the only work measured and published: every ledger row is code written at temperature 0.7 after a short prompt or a long one cut from the coding fixture (`AGENTS.md`, Performance Instructions). No essay, story, chat or temperature 1.0 figure goes into the ledger, the notes, the release issue or the website.
- Keep commands live and unfiltered. Never pipe long-running commands through `head`, `tail`, or another buffering filter.

## Credential map

Use these sources exactly; no other credential discovery is allowed:

- **Developer ID identity:** the single Keychain code-signing identity whose quoted name starts with `Developer ID Application:`.
- **Team ID:** the 10-character value in the final parentheses of that identity.
- **Notarization profile:** `Astronomical Notarization`.
- **Sparkle private key:** the Keychain key automatically selected by Sparkle's `generate_appcast`. `cargo xtask release accept-sparkle-update` proves that it matches Astronomical's embedded public key.

`cargo xtask release prepare-signed` resolves this map itself, failing closed unless exactly one Developer ID Application identity and a 10-character Team ID are found, and it checks the notarization profile is readable before any build starts, so no separate profile preflight is needed. Use it instead of resolving the values by hand.

If any credential check fails, stop and read the message: the notarization check quotes notarytool's own reply. A reply about a missing or expired agreement means the account holder must accept an updated agreement on the Apple Developer account page, which shows it only as a banner there; Apple's services can then take a few minutes to recognise it, during which the check can pass and fail by turns. Any other failure: ask the user to unlock the Mac or repair the Keychain. Do not search chats for alternatives.

## 1. Establish scope and issue

1. Fetch remote state; require clean synchronized `main`, successful latest `main` CI, no existing `$TAG`, and no existing GitHub release for `$TAG`.
2. Set `PREVIOUS_TAG` to the highest existing semantic release tag and review `git log` and `git diff` from it to `main`. The previous release's speed-ledger commit and its update-feed commit usually land on `main` after that tag, so they appear in this range. They already shipped with that release. Leave them out of the new notes.
3. Create one public issue titled `Release Astronomical ${VERSION}`. State all changes COMPLETELY and TRANSPARENTLY, enhancements, bug fixes, compatibility, signing requirements, digest-bound publication, signed-feed activation, and public verification. Do not include private environment details. Also in the release notes acknowledge contributors who opened GitHub issues that this release addressed.
4. Save the returned issue number as `ISSUE_NUMBER`. Every pull request this procedure opens links only that issue, in its `## Linked issue` section, with `Refs`: the skill update when step 7 requires one, the version bump, the speed ledger, and the appcast activation.
5. Compare `site/schemas/config/v1/astronomical-config.schema.json` at `PREVIOUS_TAG` with `main`, and require every removed property to be in `strip_retired_config_fields` (`RETIRED_CHUNKING_FIELD_NAMES` for chunking fields).
6. Merge any fix the release needs on its own branch and pull request before starting section 2, so the bump stays version-only. A fix mixed into the bump branch fails the version-only classifier, and the bump then pays for the full macOS lanes.
7. Review the Astronomical skill against this release. Read `skill/README.md`, then compare `git diff "$PREVIOUS_TAG"..main` with `skill/astronomical`. The skill needs an update when the release:
   - adds, renames or removes a command, flag or output of the command-line interface;
   - changes how Astronomical connects to a coding tool or editor (Zed, OpenCode, Pi Coding Agent, Visual Studio Code, Claude Code, Codex or another harness);
   - adds or withdraws a kind of model or an ability;
   - changes a setting, a default or the local API a person or an agent relies on;
   - changes what a person should do when something fails.

   When any of these applies, update the skill through its own pull request before section 2: edit `skill/astronomical`, raise `skill_version` in `skill/release.json`, set its `minimum_app_version` to `$VERSION` when the skill now relies on something this release adds, and run `cargo xtask skill-site`. Installed apps download a skill update only when `skill_version` is higher than the copy they have. If the prose is already on `main` and `skill_version` did not rise with it, the pull request raises that number and reruns `cargo xtask skill-site`, and leaves `minimum_app_version` as it is when the skill does not rely on something this release adds. Then add one line to the release issue: either what changed in the skill, or `Skill reviewed: no update needed`. Do not start section 2 without that line.

## 2. Merge the version bump

1. Create branch `release/v${VERSION}`.
2. Change only `[workspace.package].version` in `Cargo.toml` to `$VERSION`.
3. Run `cargo update --workspace`; verify `Cargo.lock` changes only Astronomical workspace package versions. The notices check honors text equality, so a version bump whose license output is unchanged passes with a behind digest memo (`digest_memo=behind` in the log); optionally run `cargo xtask notices` in the bump branch to keep later checks on the fast path instead of paying the cargo-about harvest.
4. Create `RELEASE_NOTES_FILE` with `mktemp "${TMPDIR:-/tmp}/astronomical-${TAG}-notes.md"`, record the resulting path, and write concise public release notes there. Repeat that literal path in later tool calls because shell variables may not persist between calls. Include only changes proven by `PREVIOUS_TAG..HEAD`, compatibility, preserved user state, and the signed/notarized distribution statement. Keep this path out of public content.
5. Run, in order:

```sh
swift scripts/internal/render-macos-app-icon-contract.swift
cargo test -p xtask
cargo fmt --all -- --check
cargo test-rest-api
cargo xtask lint-acceptance-features
```

`main` CI already passed the full unit, integration, REST, and end-to-end suite on the exact commit immediately before this version-only bump (section 1 step 1), so this step checks the version-sensitive surfaces without recompiling every crate's integration tests: `cargo test -p xtask` already includes all `app_package` contracts (`cargo test-app-builder` is a strict subset of it), `cargo test-rest-api` verifies the daemon and REST contracts that embed `CARGO_PKG_VERSION`, and `cargo xtask lint-acceptance-features` lints the acceptance tests with every feature on, which type-checks the code of the release round trip in section 3 and the other feature-gated journeys. No continuous-integration lane compiles it, on purpose: adding it to GitHub Actions would lengthen every Rust pull request and split the sccache store the lanes share. The pre-commit hook runs the same lint, but a change that never passed through a local commit (a Dependabot pull request, an edit made on GitHub) can still break that code unseen, as happened on 0.2.100's release day (issue #2052). This step finds such a break before the bump merges, while a fix can still go in its own pull request. It takes about half a minute.

The packaging contracts are covered by the Swift app icon renderer contract and `cargo test -p xtask` (which runs both the release step decisions and the typed `cargo xtask app package` contracts).

6. Inspect `git status`, `git diff`, and `git log --oneline -10`; commit only `Cargo.toml`, `Cargo.lock`, and the regenerated `third-party/RUST_DEPENDENCY_NOTICES.digest` with `chore: bump version to ${VERSION}`.
7. Push and open a PR whose `## Linked issue` section contains exactly `Refs #${ISSUE_NUMBER}`. Wait for required checks (the change classifier proves from the file contents that this diff is only a version bump, so the macOS build and test lanes report `skipping` and the PR finishes in a few minutes; see the gotchas), merge it, then synchronize the release commit: in a primary checkout, switch to `main` and pull with `--ff-only`; in a linked worktree whose primary checkout owns `main`, fetch and check out the merge commit directly (`git checkout --detach origin/main`). Either way, verify local `HEAD`, `refs/remotes/origin/main`, and GitHub `main` resolve to the same commit. Hold other pull requests (and their auto-merge) from the bump's merge until the tag is pushed: anything that lands in between becomes part of the release commit without having been in the bump's local suite.

## 2a. Measure the release's speed

The notes open with what changed in speed since `PREVIOUS_TAG`, measured on this release's own build. The figures come from the reference set in `registry/release_speed/reference_set.json` and are kept in one ledger file per release, `registry/release_speed/${VERSION}.json`: the only durable record of release speed. The notes' table is derived from it. The catalog does not copy the figures. The reference set is the one place that says which models are measured and under which memory limits; nothing in this procedure, in the notes or in a pull request decides that. Print it with `cargo xtask release-speed-table --reference-set` whenever the question comes up, and never answer it from memory. It holds two facts. `memory_ladder_gb` is the only set of limits anything is measured under: 8, 16, 24 and 32 GB, whole Mac-sized steps, never an odd one such as 12 or 14 GB, and never this Mac's own memory, which would be a different figure on every Mac. Each model's `smallest_memory_limit_gb` is the smallest rung it is worth using under, with `why_not_under_less` when that is not 8 GB: the 122B, the dense 27B and Flash-Next start at 24 GB because under less they are too slow to be worth using. A model is measured at each rung from its smallest up, and it stops at the first rung the engine reports the whole model in memory under, because more memory changes nothing after that: `measure-speed` prints `skipped ... reason=the whole model was in memory under N GB` for the larger rungs and does not measure them. Never add a rung, a model or a case to fill a column of the grid or because a measurement looks interesting: a change to the set is the maintainer's decision, made in that file through its own pull request, and the file's loader refuses a limit off the ladder or a left-out smaller limit with no reason. Every reply is 500 tokens of code at temperature 0.7, and a case under a memory limit runs with the model's files kept out of the `macos_file_cache` (the ledger row says `"macos_file_cache": "cold"`): the limit caps MLX's memory, not macOS's, so on a Mac with memory to spare a warm `macos_file_cache` serves SSD reads from memory and overstates a small Mac about twofold.

1. On the synchronized release commit, build and start Development from it: `cargo xtask app dev --background`. Check first that the user is not using Development, and that Stable is idle. Development reports `$VERSION` and the release commit, and the tool refuses a build with uncommitted changes.
2. Development's configuration must list, in `model_directories`, the folders that hold every reference model this release measures, so the engine reads each one where it lives (`AGENTS.md`, Keep Paths and Machine Settings Portable). Turn the `astro_ssd_prompt_cache` off for the measurement: in `config.json` the section is `ssd_prompt_cache` (the file drops the `astro_` prefix), set to `{"enabled": false}`, and set `"skill": {"declare_to_models": false}`. Restart it after editing.
3. Measure only what this release can have made faster or slower: wall clock is the user's time. From `git diff "$PREVIOUS_TAG"..HEAD`, name the reference models whose code paths changed (a family's loader or forward, its drafter or head, the streaming engine for the limited cases) and every model new to the reference set, and run `cargo xtask measure-speed --reference-set --write-ledger MODEL...` in the background. A named model is measured under every one of its limits, from its smallest up to the first that holds it whole: never one limit of a model on its own. It prints progress and time left every five seconds: two code replies a case (after a short and after a long prompt), one reply a task, never repeated. Run the whole set, by naming no model, only when a change reaches every model (MLX, the native build, the engine's shared reply loop) or when the user asks. A case it reports as `not-measured` (a model missing, a memory limit this Mac refuses) is left out of the ledger: fix the cause and run again with that model named, which adds the case to the same file. When the cause cannot be fixed for this release, take that model's other cases out of the run as well, by measuring without it, and say in the notes that the model was not measured: a model is in a release's ledger under all of its limits or not at all.
4. Run `cargo xtask release-speed-table --previous "${PREVIOUS_TAG#v}" --current "$VERSION"`. It opens with a grid, one row a model and one column a memory limit. Every column header names the unit as `(tok/s)`, and every cell repeats `tok/s` after the figure (for example `57 tok/s ↑`), so a casual reader sees that the numbers are tokens per second without reading the legend. The full table follows, folded. If the previous release has no ledger, say in the notes that this release starts the record and give no comparison.
   - **The grid shows exactly what the reference set declares and the engine reported.** Its columns are the memory limits present in the ledger. A cell without a figure says one of three things, and a line under the grid explains the first two to the reader:
     - `not reported`: the limit is below the model's smallest in the reference set. Leave it.
     - `same as N GB`: the engine held the whole model in memory under N GB, so the larger limit was not measured. Leave it.
     - `not measured`: a model this release measured is missing one of its limits in the ledger. The command names each one on standard error as `[release-speed-table] not-measured case=...`. Never publish `not measured`: measure the missing case into the ledger (step 3, with that model named) and print the table again. A model this release did not measure has no row in the grid and is not named.
   - Rows compare only when the reply size and the `macos_file_cache` state match. 0.2.143 is the first ledger with 500-token replies and cold limited cases, so that release's notes say the record starts again there and state no change against 0.2.142. Later releases do not repeat that sentence.
5. Put the printed section first in `RELEASE_NOTES_FILE` and in the release issue, under its own `## Speed` heading, with its figures unchanged. Lead with what became faster and name the pull request from `PREVIOUS_TAG..HEAD` behind it; a row whose cause is unclear says so. Models this release did not touch were not measured: say in one line that their speed is unchanged since the release that last measured them, and leave out the line the tool prints under the full table that begins `Not measured in this release:`.
6. Bring every row that became slower to the user before section 4, and keep it in the notes.
   - One short reply moves by a fifth or more between runs of the same build, so a row that moved inside that band is not yet a slowdown: measure that one model again before bringing it up.
   - The 0.2.143 ledger is the first whose long prompts come from the coding fixture. 0.2.142 and earlier read another source file. That sentence belongs in the 0.2.143 notes only. Later releases compare long-prompt rows normally.
7. Keep the website's figures true. The home page (`site/index.html`), its share image (`site/assets/social-memory-ladder.png`) and field note R-002 (`site/reports/memory-ceiling-throughput/index.html`) state how fast the 35B model writes code under 8, 16 and 24 GB. Those figures are this ledger's `code_long_prompt` reply medians for the 35B's three cases, rounded to whole tokens a second, never a separate measurement: one number everywhere. Check `cargo xtask release-speed-table --previous SITE_VERSION --current "$VERSION"` against the release currently quoted on `site/index.html` (not only the immediately preceding ledger, so multi-release gains cannot drift out of sync). When any of the three moved outside its spread against that quoted release, copy the new medians into the three places in the same pull request as the ledger (step 8), render the share image again from `scripts/release/social-memory-ladder.html` with a hidden browser at 1200 by 675 (served over HTTP; a `file://` page renders blank), and retake the three Observatory screenshots during single replies kept cold with `cargo xtask keep-model-cold` if their shown figures no longer match. Otherwise leave them.
8. Commit the new ledger on a branch `release-speed/v${VERSION}`, push it, open a pull request whose `## Linked issue` contains exactly `Refs #${ISSUE_NUMBER}`, and do not merge it yet: like any other pull request it waits until the tag is pushed (section 2, step 7). Switch back to the release commit so the worktree is clean for section 3, and quit Development.

## 3. Preflight and prepare locally

1. Prove the Sparkle signing key matches the app's embedded public key. This is the only run of the acceptance in a release, because section 6 activates the appcast this key signed without changing it:

```sh
cargo xtask release accept-sparkle-update; echo EXIT=$?
```

Its transcript is long, so the explicit exit code keeps the result in reach. Near the end of a passing run it prints `Error: Update has failed due to error 4005 (SUSparkleErrorDomain)…`: that is the deliberate corrupted-update probe being rejected. The run passed when it ends with `Sparkle acceptance passed: …` and `EXIT=0`.

2. Run the release round trip only when the release changes how models load. It is the one gate that loads real installed models through the production worker and daemon: the smallest installed chat model and the smallest installed image model, not the whole inventory (the family-specific journeys cover each family's loader). It can only catch a model-loading regression and it costs stopping Development and a release build, so a release that touches no model-loading code skips it. Decide from the diff:

```sh
cargo xtask model-loading-changed "$PREVIOUS_TAG"
```

It lists the folders it watches, derived from `cargo metadata` (every local crate the inference worker reaches outside tests, plus `Cargo.toml` ignoring version-only bumps, the quantizer, the vision tower, the native build tool, the third-party pins and patches, and `registry/draft_vocabulary`), so a split or renamed crate cannot fall out of the gate while catalog and release-speed edits stay out of it. `MODEL_LOADING_UNCHANGED=0` means none of those inputs changed: skip the round trip and say so in the section 4 report. `1` means run it. A dependency update in `Cargo.lock` that moves MLX or a model-format crate also counts as a change. To run it, first read `cargo xtask app instance status`: if the Development instance holds a model, ask the user before stopping it with `cargo xtask app instance stop`, because the round trip loads two models onto the same graphics processor. The test launches the real worker and daemon binaries from `target/release`, so build them first:

```sh
cargo build --release --locked -p astronomical-inference-worker -p astronomical-daemon --bins
cargo test --release -p astronomical-acceptance --features serving-acceptance --test chat_serving should_round_trip_one_installed -- --ignored --nocapture --test-threads=1
```

The filter runs two journeys. `should_round_trip_one_installed_chat_model` loads the smallest chat model the Development daemon would serve (its own Library models folder plus the configured model directories) and requires a non-empty sampled reply (roughly one hundred tokens in at temperature 1.0, one-hundred-token budget). `should_round_trip_one_installed_image_model` loads the smallest image model and requires one 256-pixel PNG; with no image model installed it prints `status=skipped kind=image` and passes, which you then name in the section 4 report. Each has a 120-second budget, and each prints the model it chose. A model that fails to load, replies empty or returns no picture blocks the release; fix forward before tagging. These journeys need a real graphics processor and installed models, so they never run in continuous integration. The Development instance is the single source of the inventory; a model installed only in the Stable instance's Library is outside it. When the round trip passes, start Development again with `cargo xtask app instance start`. A stop also quits Development's chat app and its menu-bar agent; open the Development app bundle to bring both back (opening it shows the chat window and starts the agent), or leave it headless.

3. Run the cold-start window check when the release changes either app. Decide from the diff:

```sh
git diff --quiet "$PREVIOUS_TAG"..HEAD -- apps/astronomical-menu apps/thin-talk; echo APPS_UNCHANGED=$?
```

`APPS_UNCHANGED=0` skips it; say so in the section 4 report. `1` means run it, on the Development build only. Read `cargo xtask app instance status` first and ask before stopping an instance that holds a model, then:

```sh
cargo xtask app instance stop
cargo xtask app dev
```

`cargo xtask app dev` starts the chat app, the menu-bar agent and the engine in the same second, which is how every person's launch after an update goes. Take a screenshot of the Development chat window within a few seconds: the composer must show the chat model selector, the sidebar must list earlier conversations, and the window must show no failure text. Then open the app menu and confirm it lists "Check for Updates…". A window that fails this check blocks the release. Every automated test starts with an engine already running, so this is the only gate that sees a window that opened before its engine; 0.2.97 and 0.2.98 shipped with an empty model list for exactly that reason.

4. Require a clean worktree, workspace version `$VERSION`, and release notes that are nonempty and public-safe.
5. Check whether the release changed any Mac App Store packaging input (apps, daemon, config, bundler, icon renderer, native pins/patches, or non-version manifest/lockfile edits):

```sh
cargo xtask app-store-packaging-changed "$PREVIOUS_TAG"
```

`APP_STORE_PACKAGING_UNCHANGED=0` skips the separate store bundle build and records that outcome in the section 4 report; `1` builds the Mac App Store bundle from this same commit so a direct release never goes out while the store channel is broken:

```sh
cargo xtask app package --channel app-store --signing-identity "$DISTRIBUTION_IDENTITY"; echo EXIT=$?
```

`DISTRIBUTION_IDENTITY` is the Keychain identity whose quoted name starts with `Apple Distribution:` (the `macos-appstore-release` skill lists the store credentials). The build uploads nothing and changes nothing in the worktree. It ends with the store bundle check: both applications sandboxed, the engine and worker inheriting, no Sparkle, no terminal command, the privacy manifest, the export declaration, and an engine that belongs to this commit. A nonzero exit stops the release here, before any tag exists; fix the cause through its own pull request and start this section again. If this Mac has no distribution identity, stop and tell the user: do not skip the step. A store release, when the user asks for one, builds the bundle again from the tag through the `macos-appstore-release` skill; this run only proves the channel still builds and is not a store release.

6. Create a local lightweight tag with `git tag "$TAG"`. Do not push it until section 4's local artifact validation passes.
7. Prepare the release:

```sh
cargo xtask release prepare-signed \
  --tag "$TAG" \
  --notes-file "$RELEASE_NOTES_FILE"
```

This authoritative command resolves the credential map, then signs inside-out (nested Sparkle code, the menu-bar agent's executable and its bundle, then the main bundle's executables), signs the app with Hardened Runtime and timestamps, creates and signs the DMG, submits it to Apple, staples and validates the ticket, validates the mounted installation layout, Sparkle-signs the final stapled bytes, signs the feed, and writes `target/releases/${TAG}/release-manifest.json`. Because it waits for Apple's `Accepted` verdict and validates the mounted DMG itself, section 4 does not repeat those checks. This output is long and carries the notarization submission ID that section 4 requires; if you background the run, keep its log so that ID and the final `Prepared signed release` line stay retrievable.

## 4. Mandatory local artifact validation

Validate `target/releases/${TAG}` without changing it:

- Manifest tag, version, and commit equal `$TAG`, `$VERSION`, and `HEAD`. The manifest's top-level keys are `tag`, `version`, `commit`, and `dmg`, `notes`, `appcast`, each of the last three an object with `name`, `sha256`, and `size`.
- DMG, notes, and appcast sizes and SHA-256 digests equal the manifest.
- The DMG name is `Astronomical-${VERSION}-macOS-arm64.dmg`.
- The notarization log for the submission ID from preparation reports zero issues: `xcrun notarytool log SUBMISSION_ID --keychain-profile "Astronomical Notarization"`. Preparation already required `Accepted`, so parse only the issue count (the log is JSON; count its `issues` array, which is null or empty when there are none); do not publish the complete log.
- Appcast XML is valid and contains `$VERSION`, a build number greater than the previous release, macOS `14.0` and above, `arm64`, the exact GitHub release URL, an enclosure Ed25519 signature, and a signed-feed envelope.
- The prepared directory contains exactly the DMG, copied Markdown notes, `appcast.xml`, and `release-manifest.json`.

Record the version, commit, artifact names, sizes, digests, and validation outcomes (including whether section 3's installed-model round trip, cold-start window check, and store bundle build ran or were skipped by their change gates) for your report. Once every check above passes, proceed directly to section 5. If any check fails, stop immediately without pushing the tag or mutating GitHub release state.

## 5. Publish the reviewed bytes

Once section 4 passes, push the already-reviewed immutable tag first; the publish preflight requires that the remote tag already resolves to the prepared commit:

```sh
git push origin "refs/tags/${TAG}"
cargo xtask release prepare-signed \
  --tag "$TAG" \
  --output-directory "target/releases/${TAG}" \
  --publish
```

Use the exact option name `--output-directory`; `--output-dir` is not accepted. If publication is interrupted after a matching draft release exists, rerun this same command so it resumes the draft rather than creating a second release. Require the remote tag to resolve to the manifest commit. Verify the public GitHub release is Stable, not draft or prerelease, has the exact title and notes, and contains exactly the manifest-named DMG with matching size and SHA-256 digest. Download the public DMG to a temporary directory, verify its digest against the manifest, then delete the temporary download. Do not mount, install, or launch it.

Comparing the published notes to `$RELEASE_NOTES_FILE` can show one spurious trailing blank line, because `gh release view --json body --jq .body` appends a newline to what it prints; treat only that trailing blank line as equal. A HEAD probe of the enclosure URL likewise returns an empty body by design, so use the HTTP status for reachability and the full download for the digest.

Publication intentionally leaves the old public appcast active and writes the new signed `site/appcast.xml` as an unstaged worktree modification.

## 6. Activate the signed appcast

1. Create branch `release/v${VERSION}-appcast` without discarding the appcast worktree modification.
2. Require `cmp site/appcast.xml target/releases/${TAG}/appcast.xml` to succeed. Do not format or edit the XML. No tests rerun here: the only changes are this prepared file and the README link of step 3, the code it ships was tested in section 2, and its signing key was proven in section 3.
3. Point the `README.md` download button at this release's disk image: in the link around `site/assets/download-for-mac.svg`, replace the previous tag and version so the address reads `https://github.com/OWNER/REPO/releases/download/${TAG}/Astronomical-${VERSION}-macOS-arm64.dmg`. The DMG name carries the version, so no fixed address reaches the newest file and this one link is edited by hand each release. The Pages home page needs no edit: `site/assets/release-feed.js` reads the address from the appcast activated here. Both files are published content, so the pull request still skips the macOS lanes.
4. Inspect status, diff, and recent log; commit only `site/appcast.xml` and `README.md` with `release: activate v${VERSION} update feed`.
5. Push and open a PR whose `## Linked issue` section contains exactly `Refs #${ISSUE_NUMBER}` (see the gotchas for the validator's rules). Wait for required checks and merge it. The macOS build job and the tier lanes it feeds report `skipping`, which the CI verdict accepts for a signed site artifact; every other lane must still be terminal.
6. Synchronize local `main` with the squash-merged remote commit without rebasing. A clean local branch can diverge by one commit after the remote squash merge; fetch `origin/main`, then use a fast-forward or clean reset to the remote branch. Wait for the Pages workflow for the merge commit, and require success.
7. Download the public `appcast.xml` to a temporary file. Require it to be byte-identical to `target/releases/${TAG}/appcast.xml` and to match the manifest digest. Verify its enclosure URL answers with a success HTTP status; section 5 already proved the public DMG's digest. Delete temporary files.

## 7. Finish

Require all of the following before reporting success:

- GitHub release `$TAG` is public and is the latest Stable release.
- Public Pages appcast is the exact prepared signed appcast.
- Every public "Download for Mac" button passes the download button checklist below.
- The Discord invite linked from the README and the website still works. Read the invite code from the README's Discord link and look it up: `curl -s "https://discord.com/api/v10/invites/CODE?with_expiration=true"` must name the server and show `"expires_at": null`. An invite made with Discord's defaults expires after 30 days, and an expired one fails silently for every newcomer; if it has expired, the server owner creates one set to never expire and the links are updated through a pull request.
- The `release-speed/v${VERSION}` pull request from section 2a is merged after the tag was pushed, so `main` holds this release's ledger before the next release compares against it.
- **Final announcement (only after every check above has passed):** dispatch the `Announce release on Discord` workflow for `$TAG` and wait for it to succeed (`gh workflow run discord-release.yml -f tag="$TAG"`, then `gh run watch --exit-status`). The workflow no longer triggers automatically on `release: [published]`, and it checks that live `https://getastronomical.com/appcast.xml` already advertises `$TAG`'s disk image before posting, so nobody clicking "Download for Mac" or "Check for Updates…" from Discord lands on the previous release. It posts the notes under the project's name and logo (replacing the `## Speed` table with a pointer to the release page because Discord does not render Markdown tables); never paste a release link into Discord by hand.
- Release issue is explicitly closed after the appcast PR merge, Pages deployment, public-byte verification, speed-ledger merge, and successful Discord announcement. A `Refs #N` maintenance PR does not close it automatically.
- Local `main` equals remote `main` and the tracked worktree is clean.
- After every check above passes, move the ignored `target/releases/${TAG}` working folder to the Trash. It held only the bytes that were published, and the record is on GitHub: the tag, the release with its disk image and notes, the signed appcast merged on `main`, and the Pages feed that serves it. A local copy would duplicate that record, could go stale, and is lost with the next `target` cleanup anyway.
- The real Astronomical release was not installed or launched locally; isolated temporary validation fixtures are allowed as described above.

### Download button checklist

A person who clicks "Download for Mac" must receive this release's disk image, not a page that lists it. Check the public copies, after the Pages deployment, never the working tree:

- [ ] **`README.md` on `main`:** the link around `site/assets/download-for-mac.svg` points at this release's DMG.
- [ ] **The Pages home page (`site/index.html`, served at the repository's GitHub Pages address):** both "Download for Mac" buttons (the hero and the closing call to action) point at this release's DMG. `site/assets/release-feed.js` sets these links from the appcast after the page loads, so read them from the page as rendered in a browser; the page source alone shows only the releases page, which is the address for a visitor whose feed did not load.
- [ ] **A click downloads the file:** each of those links, followed through its redirects, ends in the DMG itself.

Read the README link from GitHub and the two button links from the browser (`document.querySelectorAll('a[data-latest-disk-image]')`), then probe each without downloading the body:

```sh
gh api "repos/{owner}/{repo}/readme" -H "Accept: application/vnd.github.raw" | grep -o '<a href="[^"]*"><img src="site/assets/download-for-mac.svg"'
curl -sIL -o /dev/null -w '%{http_code} %{content_type} %header{content-length} %header{content-disposition}\n' "$BUTTON_URL"
```

A link passes only when the probe prints status `200`, type `application/octet-stream`, the manifest's DMG size, and a `content-disposition` naming `Astronomical-${VERSION}-macOS-arm64.dmg`. A `text/html` answer means the link opens a web page, such as `releases/latest`, and fails the check even though the page lists the DMG. A link naming an older version also fails. The DMG name carries the version, so the passing address is `https://github.com/OWNER/REPO/releases/download/${TAG}/Astronomical-${VERSION}-macOS-arm64.dmg`.

Section 6 step 3 is where the README link is set. Repair a failing link through its own pull request with `Refs #${ISSUE_NUMBER}`, wait for the Pages deployment when `site/` changed, and probe again before closing the release issue.

Tell the user that Astronomical `$VERSION` is available through the normal public release and Sparkle channels. Do not acquire it for them; they will receive it through the ordinary user journey.

## 8. The Mac App Store is a separate release

This procedure ends at section 7. Shipping the same version to the Mac App Store is its own release, done only when the user asks for it in their own words, and never as part of a Sparkle release: follow the `macos-appstore-release` skill (`.claude/skills/macos-appstore-release/SKILL.md`). Section 3's store bundle build is a check that the store channel still builds; it uploads nothing and is not a store release.

## Failure rules

- Before tag push: fix the cause, move only an invalid `target/releases/${TAG}` to the Trash, recreate the local tag only if its commit is wrong, and prepare again.
- After tag push: never move the tag; withhold appcast activation and fix forward with a new patch release.
- Interrupted matching draft publication: rerun the same `--publish` command; it safely resumes the draft.
- A GitHub HTTP 404 from `verify-remote-release-tag` means the reviewed tag has not been pushed yet; push that exact local tag, never recreate or move it.
- Conflicting remote release, asset, notes, digest, or tag: stop without clobbering anything.
- Failed Pages deployment or public-byte comparison: keep the prior feed active when possible, do not declare success, and repair through a pull request.

## Known gotchas

- The Sparkle acceptance in section 3 uses a single-process fixture app, so it proves the signing key and the update mechanics but not the hand-off between the main app and its agent. During a real update the main app tells the agent to quit (which stops the engine) before Sparkle relaunches it, and the relaunched app starts the new agent; an agent left running from an older build quits itself when the new main app sends its build check. When a release changes that hand-off (`stopAgentBeforeUpdate` in `apps/astronomical-menu/Sources/AstronomicalAppCore/AstronomicalApplication.swift`, `ProcessCommand` in `Sources/AstronomicalShared`, or `SparkleApplicationUpdateController`), say so in the section 4 report as not covered by any automated gate, and exercise it on a Development build first: `cargo xtask app dev`, then check the app menu's Quit and Stop Engine leaves no `astronomical-menu` or `astronomicald` process.
- `validate-distribution-app` (run inside `prepare-signed`) requires the agent's executable and bundle by their Stable names, and the bundle check refuses a main app marked `LSUIElement`, an agent that is not, or an agent whose channel, port, version or commit differ from the main app's. A failure naming the agent means the Swift build produced only one of the two products; rebuild rather than editing the bundle.
- Launch at Login registers the agent, not the app. The Development channel hides the control, so it cannot be tried on a Development build; the first launch of a release moves a registration made by a release before the agent existed onto the agent.

- The PR issue compliance validator searches only the `## Linked issue` section once the heading exists: the section must carry at least one canonical reference (`Fixes|Closes|Resolves|Refs #N`; grouped forms like `Refs #N and #M` are accepted), and every `#N` inside it must use a canonical keyword, so a bare `#N` in that section fails. The pull-request template puts that heading first; the other sections are not scanned. Keep prose out of the `## Linked issue` section. Release maintenance pull requests (skill update, version bump, speed ledger, appcast activation) use `Refs #N`. `Fixes` is reserved for implementation work.
- The version bump PR runs only the static, configuration-contract, and notices lanes. The change classifier (`xtask/src/version_only_bump.rs`) recognises a bump only when `Cargo.toml` differs solely in the `[workspace.package]` version, `Cargo.lock` solely in workspace packages' versions, and no file changes beyond those two and the notices digest; anything else, or any read failure, runs the full matrix. The macOS lanes therefore show `skipping` on the bump PR and on its merge to `main`, and the CI verdict accepts that. Section 2 step 5's local check (`cargo test -p xtask`, `cargo test-rest-api`, and `cargo xtask lint-acceptance-features`) is the only run on the bumped commit, so never skip it: it proves every version-sensitive contract (`CARGO_PKG_VERSION`) and feature-gated acceptance journey while relying on section 1's green `main` CI for unchanged crate suites.
- `.githooks/pre-push` calls `cargo xtask pre-push-plan` after `commit-identity --pre-push`, so pushing a release tag pointing at `origin/main` or pushing static-only release maintenance branches (`site/appcast.xml` + `README.md`, `registry/release_speed/`) automatically skips CRAP, duplication, and `cargo verify` without needing `ASTRONOMICAL_SKIP_PRE_PUSH=1`.
- Adding or updating a model in `registry/download_catalog.json` alongside catalog test-only files (`crates/tooling/download-catalog/src/*_tests.rs` or `crates/tooling/download-catalog/tests/*.rs`) stays in CI's fast Linux `catalog_only` lane; avoid editing `crates/tooling/download-catalog/src/lib.rs` when adding tests (put new test files under `tests/` or extend an existing `*_tests.rs`) so the PR skips the macOS lanes.
- The section 2 checks and the section 3 release build take the longest local wall time. Running them once on a tree identical to the coming release commit, while the last fix pull request's CI runs, warms the `astro_native_build_cache` and `sccache` so the required runs on the bumped commit finish in a fraction of the time; it never replaces those required runs.
- A merge to `main` also shows the macOS lanes as `skipping` when its exact tree already passed them on its pull request and no `github_actions_cache` input changed since `main` last ran them within five days (`xtask/src/verified_tree.rs`). Its CI verdict still counts as the successful latest `main` CI.
- Integration verification PRs take roughly 5-8 minutes with a `github_actions_cache` hit on the native build; do not treat a pending job at the 2-3 minute mark as stuck. A GitHub runner-image rollout re-fingerprints the native identity, so the next PR can miss the `github_actions_cache` and take about 11 minutes. Before suspecting the release change, look for `Cache not found for input keys: astronomical-v2-native-build-…` in the job log and compare the logged `[native-build-identity] … identity=…` with `gh cache list --key astronomical-v2-native-build`; a changed identity with an unchanged `crates/foundation/native-identity/src` tree means GitHub rolled the image (toolchain pinning is tracked in #1261).
- A `Cargo.lock` change that adds or removes a crate, or moves one to another license, leaves `third-party/RUST_DEPENDENCY_NOTICES` stale (a version bump alone does not: the notices list crates by name); the nightly notices-freshness workflow then turns `main` red and blocks section 1's CI precondition. Before the version bump, run `cargo xtask notices --check`; it lists the lines that moved. Regenerate with `cargo xtask notices` on a branch and merge that first.
- `cargo xtask notices` refuses to run when the local `cargo-about` differs from the pin in `third-party/tool-pins/Cargo.toml`. Install the pinned tools without touching the machine-wide copies with `cargo xtask install-verification-tools --prefix DIR`, then run the notices commands with `DIR` first on `PATH`.
- The release-notes path in section 2 step 4 is fixed per tag, so an aborted earlier run leaves the file behind and `mktemp` refuses to overwrite it; remove the stale file and rerun.
- If `cargo xtask release accept-sparkle-update` fails at `resolve-sparkle-tools` after a checkout refresh, Xcode's SDK minimum has likely passed the deployment-target override used for the fixture-only `sparkle-cli` build; bump it in `resolve_sparkle_tools` (`xtask/src/release/sparkle_acceptance.rs`). Release bytes are unaffected.
- Do not wait on the macOS packaging workflow before a release: `prepare-signed` packages the release for real and fails before any tag is pushed, and the workflow runs weekly on its own. A fresh Mac must run `cargo xtask bootstrap-native-dependencies` before packaging (the missing-archive error names that command). If a release build fails at a step the last weekly packaging run passed, compare the local Xcode and Swift versions with the pin before suspecting the release change.
- Section 1 step 5's schema comparison exists because a config field removed from the Rust structs but missing from `strip_retired_config_fields` (`crates/foundation/config/src/config_file.rs`) makes upgraded installs fail strict parsing, and the daemon exits before readiness. A removal adds the field there and drops any dangling reference from `site/schemas/config/v1/astronomical-config.schema.json` in the same change.
