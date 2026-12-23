---
name: macos-appstore-release
description: Build, test, validate, upload and submit the Mac App Store version of Astronomical, and look after its App Store Connect record. Use when asked about the store build, the sandbox, App Store Connect, App Review, a rejection, screenshots or listing text, or when a release has to go to the store. Read all of it before building or touching the record. Only when the user asks for a store release in their own words. Not for the direct download and Sparkle update, which is the sparkle-release skill.
---

# Astronomical in the Mac App Store

The store version is the same product built as a sandboxed channel, listed as **Astronomical: Local AI**. The direct download stays the primary way to get the app; the store is a second door for people who prefer it.

Two companion templates sit beside this guide:

- [listing.md](listing.md): reusable store listing copy and screenshot checklist.
- [review-notes.md](review-notes.md): template notes for App Review covering architecture, entitlements, and privacy.

## Steps of a store release

The Astronomical skill (`skill/astronomical`) is reviewed in the Sparkle release of the same version (section 1 of the `sparkle-release` skill). A store release of a version that never had a Sparkle release does that review first.

Start only when the user asks for a store release in their own words; a Sparkle release never implies one. Build from the tag of a version the `sparkle-release` skill has already published, so both channels carry one version number. A store release never changes the direct release.

Three steps need the account holder's explicit approval each time: uploading a build, submitting for review, and releasing to the public. Ask in the chat; approval for a Sparkle release does not cover them.

Store credentials, besides the Developer ID map in the `sparkle-release` skill:

- **Distribution identity:** the Keychain identity whose quoted name starts with `Apple Distribution:`.
- **Installer identity:** the one whose quoted name starts with `3rd Party Mac Developer Installer:`.
- **App Store Connect API key:** private key stored locally in `~/.appstoreconnect/private_keys/AuthKey_<KEY ID>.p8`. Never copy, print, or commit the private key, Key ID, Issuer ID, or Team ID.

Steps:

1. Build the store bundle from the clean release tag: `cargo xtask app package --channel app-store --signing-identity "$DISTRIBUTION_IDENTITY"`. The bundle check refuses a bundle with an unsandboxed executable, a terminal command, a missing privacy manifest, missing entitlements, or a missing export declaration.
2. Prove it runs sandboxed. Stop the installed direct app first (check it is idle; the two share a port), copy the bundle into `/Applications` under a temporary test name with `ditto`, and run `cargo xtask app smoke-test --app-bundle "/Applications/<test name>.app"`. A sandboxed agent started from a build directory cannot reach its engine, so the smoke test must run on the `/Applications` copy. Exercise each promise in the on-screen checklist below (the automated smoke test does not open file dialogs). Move the test copy to the Trash and reopen the direct app afterwards.
3. Package it: `cargo xtask release app-store-pkg --app-bundle PATH --installer-identity "$INSTALLER_IDENTITY"`.
4. Validate it with Apple: `cargo xtask release app-store-upload --package PATH --api-key KEY_ID --api-issuer ISSUER_ID`. Validation uploads nothing permanently. Fix every error before proceeding. Warning `90889` (missing provisioning profile) applies only to TestFlight.
5. **Ask the account holder, then upload:** run the same command with `--upload`. An uploaded build cannot be withdrawn and spends its build number for that version. Processing usually takes 10–30 minutes.
6. On the App Store Connect record, create or update the version with the release's version number, write plain-language "What's New" notes (for versions after the first), verify review notes match current entitlements and behavior, and attach the uploaded build. Replace screenshots only when the UI meaningfully changed.
7. **Ask the account holder, then submit for review.** Keep release set to manual.
8. When Apple answers:
   - **Approved:** install the store-delivered build on a fresh Mac account and verify first run through a first reply before asking whether to release.
   - **Rejected / feedback:** keep App Review correspondence, submission IDs, and account details **private** — never post Apple review messages or account state on public GitHub issues, PRs, or repository files. Open portable, engineering-only issues only for concrete code or packaging fixes. Reply in Resolution Center only with the account holder's approval.

## Rules for the App Store Connect record

- **Read current account declarations before editing anything:** check the record's existing availability, regional exclusions, trader status, export answers, and age ratings so no form default accidentally overrides an existing declaration.
- **Listing text and screenshots** must promise only what works in the sandboxed build. Verify every promise on screen before adding it.
- **Avoid Apple product names in the subtitle** (use "your computer" rather than "Mac" / "macOS" / "Apple silicon") and **avoid third-party AI brand names** (such as "OpenAI" or "ChatGPT") in store metadata.
- **Privacy label:** keep "Data Not Collected" aligned with the privacy page and `PrivacyInfo.xcprivacy`. Any feature that transmits data off-device must update all three in the same release.
- **Entitlements:** every entitlement on the store bundle needs a plain-English justification in the review notes.
- **Export compliance:** `xtask/src/app_bundle/info_plist.rs` writes `ITSAppUsesNonExemptEncryption = false` (required by the bundle check) for standard HTTPS/hashing only. Reconfirm with the account holder if cryptography or regional availability changes.

## What needs the account holder, every time

Ask in the chat and wait for a clear yes before each of these. Approval for one step or for a direct release does not cover another.

| Step | Why it requires explicit approval |
| --- | --- |
| Uploading a build | An uploaded build cannot be withdrawn and spends a build number |
| Submitting or resubmitting for review | It is an official submission in the account holder's name |
| Removing a version from review | It drops the current queue position |
| Releasing to the public | Release stays manual until verified |
| Any legal or compliance declaration | Export, content rights, age rating, privacy, availability, trader status, agreements |
| Credentials and sign-in | Apple ID sign-in, API keys, two-factor codes |
| Pricing or paid agreements | Account-level commercial commitment |

Everything else (local building, sandbox testing, dry-run validation, drafting copy, preparing screenshots) can be done without pausing.

## How the store build differs from direct download

| | Direct download | Store build |
| --- | --- | --- |
| Channel | `stable` | `app-store` |
| Sandbox | Off | On for both applications; engine and worker inherit it |
| Updates | Sparkle | Mac App Store; no Sparkle in the bundle |
| Terminal command | Bundled | Omitted (cannot run sandboxed) |
| Settings, logs, models | `~/.astronomical` | App group container: `~/Library/Group Containers/<team>.astronomical/Astronomical` |
| Chat sessions | Same folder | Chat app container: `~/Library/Containers/app.astronomical.appstore/Data/.astronomical` |
| Folder settings | Shown | Hidden (sandbox cannot honor arbitrary typed paths) |

Both channels run the `stable` engine on port `6732` and register `astronomical://`, so they cannot run simultaneously.

Bundle identifiers: `app.astronomical.appstore` (chat app) and `app.astronomical.appstore.agent` (menu-bar helper). Never commit the Team ID to the repository or GitHub content.

Entitlements live in `scripts/internal/entitlements/`:

- `app-store-application.entitlements` (main app and menu-bar helper): App Sandbox, outgoing/incoming network connections, user-selected files (read/write), and audio input; the app group (`<team>.astronomical`) is injected during signing by `xtask/src/app_bundle/application_group.rs`.
- `app-store-inherited.entitlements` (engine and worker): `com.apple.security.app-sandbox` and `com.apple.security.inherit` only.

## Local sandbox testing

1. **Build** from a clean tree (uncommitted work is refused):
   `cargo xtask app package --channel app-store --signing-identity "$DISTRIBUTION_IDENTITY"`
2. **Stop the installed direct app** if running (verify it is idle first).
3. **Copy into `/Applications`** under a temporary name with `ditto` (a sandboxed helper cannot reach its engine from `target/`).
4. **Run automated smoke test:** `cargo xtask app smoke-test --app-bundle "/Applications/<test name>.app"`.
5. **Exercise promises on screen** (table below).
6. **Clean up:** move the temporary copy to the Trash and reopen the direct app.

To simulate a fresh store install (with the store app stopped), move `Astronomical` inside the app group container and `.astronomical` inside the chat app container's `Data` folder to the Trash.

### On-screen verification checklist

Automated unit tests do not exercise macOS App Sandbox prompts or Open/Save panels. Verify these on screen in the `/Applications` copy before submitting:

| Promise | What to try | Passing check |
| --- | --- | --- |
| First run | Fresh install → Get started → Download | First reply arrives without reading docs |
| Alternate first model | Fresh install → Choose a different model → download → return | Chat window detects the model and continues |
| Chat | Send a question | Reply streams normally |
| Attach a photo | Attach an image and ask about it | Open panel works; reply describes image |
| Attach a file | Attach a text/PDF file | Open panel works; reply uses file content |
| Make & save a picture | Generate an image, then Save | Picture renders and saves via Save panel |
| Export conversation | Export as PDF / booklet | File saves cleanly via Save panel |
| Speech / voice | Press Speak; test microphone input if enabled | Audio plays aloud; microphone prompt works |
| Models page | Download and remove a model | List and free space update |
| Local API | Connect page, then query local endpoint | Chat models list and answer on `127.0.0.1` |
| Settings | Open Settings | No external folder-location controls shown |
| Launch at Login | Toggle on and off | Matches System Settings |
| Two installs | Launch while another engine holds port `6732` | Clear notice shown; recovers once other exits |
| Model link | `open -g -a "/Applications/<test copy>.app" "astronomical://models/huggingface/OWNER/NAME"` | Opens Models page on that model |
| Neural Engine | Enable experimental Neural Engine prefill, send long prompt | Prepares programs cleanly and replies |

### Sandbox testing tips

- Open test windows in the background (`open -g`) so they do not steal focus.
- In zsh, `log` is a shell builtin; run `/usr/bin/log` to inspect macOS sandbox denial messages (which name missing entitlements explicitly).
- Do not launch the store engine binary directly from a terminal: binaries signed with `com.apple.security.inherit` are terminated by macOS during sandbox setup when spawned outside their host app (exit code 133). Always test through the app bundle in `/Applications`.

## Validation, upload, and App Store Connect tips

- **Common Apple validation findings:**
  - Error `90296`: inherited-sandbox helpers must declare both `com.apple.security.app-sandbox` and `com.apple.security.inherit`.
  - Warning `90889`: missing provisioning profile (expected without TestFlight profiles; does not block App Review).
  - Missing `LSApplicationCategoryType` or `ITSAppUsesNonExemptEncryption`: both are enforced by `xtask` bundle validation.
- **Replacing a build already Waiting for Review:** upload and wait for the new build to finish processing *first*, then remove the version from review (`PATCH reviewSubmissions/{id}` with `canceled: true`), select the new build (`PATCH appStoreVersions/{id}/relationships/build`), update review notes if needed (`PATCH appStoreReviewDetails/{id}`), and resubmit (`POST reviewSubmissions`, `POST reviewSubmissionItems`, `PATCH reviewSubmissions/{id}` with `submitted: true`). Keep release manual.
- **App Store Connect API JWT:** generate short-lived tokens with `xcrun altool --generate-jwt --apiKey KEY_ID --apiIssuer ISSUER_ID`. Note that App Review Resolution Center messages are not exposed by the API and must be read on the submission page.
- **App Store Connect UI quirks:**
  - Reloading discards unsaved edits; save each section separately (Subtitle lives under **General → App Information**, while Description/Promotional Text/Keywords live on the version page).
  - **Resubmit to App Review** stays disabled whenever the version page has an unmet requirement; check **Edit → Update Review** on the version page to see blocking items or compliance banners.
  - Review notes cannot be saved unless App Review contact info is populated.
  - Availability dialog checkboxes may report stale accessibility state; always verify real `checked` state and the confirmation summary before saving.
  - Upload and reorder screenshots through the App Store Connect API rather than browser file inputs; store working captures outside version control in ignored `private/store-screenshots/`.

## Pre-submission guardrails

- Verify any new listing promise on screen in the sandboxed build first.
- Add a justification sentence in [review-notes.md](review-notes.md) for any new entitlement.
- Keep `PrivacyInfo.xcprivacy`, the website privacy page, and App Store Connect's privacy label in sync if any feature ever sends data off-device.
- Confirm every catalog model's license permits redistribution before adding it.
