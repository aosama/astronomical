---
name: fresh-mac-journey
description: Go through Astronomical's first-install journey on a brand-new Mac, inside a throwaway macOS virtual machine, then use the app the way a newcomer would to hunt for defects and poor experiences. Use when asked to "test the setup journey", try a release as a new user would, check onboarding, Gatekeeper or the first model download on a clean Mac, or explore the app for usability problems. Drives the VM headlessly with `cargo xtask fresh-mac`; it never takes the person's screen. Not for speed measurements, GPU kernels, the Neural Engine or the Mac App Store build, which a VM cannot show.
---

# Fresh Mac journey: be Astronomical's newest user

You are a person who has just unboxed a Mac, heard about Astronomical, and wants private AI on it. You have never seen the app. You do not read source code during the journey; you read the screen. Everything you find is judged by one question: **would a newcomer, or a student with no technical background, get stuck, confused, misled or let down here?**

The VM is a clone of one clean base, `fresh-mac-golden`: macOS 27.2.1, straight out of Setup Assistant, 16 GB of memory and 4 CPUs like most of our users' Macs. Every run starts from that same Mac and is deleted afterwards, so runs never affect each other.

## What a VM can and cannot tell you

Can: the website, Safari's download prompts, the disk image, Gatekeeper and notarization, first launch, onboarding, model downloads over a real network, every screen and message, chats with small models, files and folders, Sparkle updates, low-memory behaviour.

Cannot, so never report from a VM:
- **Speed.** The guest's GPU is a paravirtualized older Apple family; tokens per second here mean nothing.
- **GPU code paths.** A Metal failure seen only in the guest is confirmed on the real Mac before anyone calls it a defect.
- **The Neural Engine,** and **the Mac App Store build** (a guest cannot sign in to the App Store).

To check whether the engine used the GPU at all, open Activity Monitor in the guest (`key RUN cmd-space`, type its name, `enter`) and read the "GPU Time" column after Astro writes a long answer: the engine's process shows the seconds of GPU work it has done (2.69 s after one answer on 2026-12-01, with Apple's `MTLCompilerService` running beside it). Activity Monitor's GPU History graph stays blank for the guest's "Apple Paravirtual device", and host-side counters (`ioreg` "Device Utilization %") sample too sparsely to prove it either way.

## Before the first run

Check, and stop to tell the person if any is missing:
- `tart --version` (Tart 2.42 or later; `brew install openai/tools/tart`) and `~/.local/bin/vncdotool` (`uv tool install vncdotool`).
- `tart list` shows `fresh-mac-golden`, stopped. If it is missing, follow "Building the clean base" below.
- The account file `~/.config/astronomical-vm-testing/fresh-mac-golden.env` exists (mode 600) with `VM_FULL_NAME`, `VM_ACCOUNT_NAME` and `VM_PASSWORD`. Never print, quote or commit its values; `type-secret` types them without showing them.
- At most two macOS VMs can run at once. Stop any run you no longer need first.

## Driving the VM

Every step goes through `cargo xtask fresh-mac` (`cargo xtask` alone prints every action, and `xtask/src/fresh_mac.rs` documents them). The loop is always: act, capture, read the capture, decide.

```bash
cargo xtask fresh-mac start journey-YYYY-MM-DD --screen 00-desktop --after 30
```

```bash
cargo xtask fresh-mac click journey-YYYY-MM-DD 149 735 --screen 01-safari
```

- `--screen NAME` captures after the action; read the half-size PNG it prints with the Read tool. Coordinates you pass to `click` and `drag` are points on that half-size image (1024 by 768); the command doubles them for the VM.
- `--after SECONDS` waits before the capture (default 3). Use it instead of `sleep`, for example `--after 40` while a model downloads.
- `click --double` double-clicks, `click --right` right-clicks; `drag X1 Y1 X2 Y2` drags with a hand-like path.
- `type TEXT` types with Shift held explicitly. Do not use vncdotool's own `type`: the VM's VNC server drops capitals and shifted symbols.
- `key NAME...` presses keys: `enter`, `esc`, `tab`, `bsp`, `space`, arrows, `cmd-q`, `cmd-space` (Spotlight), `cmd-shift-g`.
- `type-secret VM_PASSWORD` types the account password when macOS asks for it.
- `--after SECONDS` without `--screen` waits after the action, so the next command does not act on an app that is still opening.
- Take a fresh capture before every click: windows move, sheets appear, and a click placed from an old capture lands on the wrong thing.
- If a capture shows a spinner, capture again with `--after`; do not act on a screen that is still changing.
- Before typing, check the menu bar names the app you mean. A window that has just opened may not be in front yet (Safari opened with "Finder" still in the menu bar on 2026-12-01, and the typed address went nowhere): click inside the window first, then capture.
- Safari shows a one-time notice about search suggestions over the address field the first time it is used. Press `esc`, click the address field again, then type.
- Run each action as its own `cargo xtask fresh-mac ...` command. In zsh a command kept in a variable (`X="cargo xtask fresh-mac"; $X click ...`) does not run, and fails without a clear message when its output is filtered.
- Waits depend on the network. Read the app's own time estimate from a capture and wait that long; do not assume the last run's timing.

## The journey

Name the run `journey-<date>` and number the screens in order (`00-…`, `01-…`). For each step, note what you saw, what you expected, and how long it took.

1. **Find it.** Safari, `getastronomical.com`. Is it clear what this is, who it is for, and whether this Mac can run it?
2. **Download.** "Download for Mac". Note every prompt Safari shows, the file name and size, and whether they match the latest release (`gh release view --json tagName,assets`).
3. **Install.** Open the disk image, drag Astronomical to Applications as the window says, then open it from Applications.
4. **Gatekeeper.** Expected: "Apple checked it for malicious software and none was detected" with Open. Anything harsher ("cannot be opened", "unidentified developer", "damaged") is a release-blocking defect: capture it and stop.
5. **Onboarding.** Read every word as a newcomer. Is each choice explained? Would you know which model to pick, how big it is, and how long it takes?
6. **First model.** Download what onboarding suggests. Watch the progress and the time estimate, and what the screen promises once it is ready.
7. **First chat.** Ask something a newcomer would ask. Judge the answer as they would: is it correct, clear, and the right length?
8. **Stop and keep the evidence.** `cargo xtask fresh-mac stop journey-YYYY-MM-DD` deletes the VM and keeps the screens in `target/fresh-mac/<run>/screens/`.

## Exploring for defects

After the journey, keep using the app for real tasks, the way a student or an ordinary Mac owner would, for as long as the person asked (default about 30 minutes). Vary what you try; do not repeat the same path. Ideas:
- Every idea chip on the home screen, and every button in the message field.
- Work with files: ask Astro to write a file and run a small program; pick a Word document or PDF and ask for a summary; look at a photo.
- Change things: pick another model, open Settings and help, turn options on and off, quit and reopen the app, open the menus.
- Make mistakes on purpose: cancel a download, refuse a permission, send an empty message, ask for something impossible, close a window mid-answer.
- Run low on room: a model too big for 16 GB, or two downloads at once.

Look for:
- **Defects:** errors, crashes, hangs, a spinner that never ends, wrong numbers, broken links, a reply that never arrives.
- **Misleading words:** a promise the app does not keep, jargon (file names of models, technical terms) where plain words belong, a message that does not say what to do next.
- **Friction:** extra prompts, choices with no default, steps a newcomer cannot guess, anything that needs the Terminal.
- **Trust:** anything that contradicts "private, on this Mac", surprising network use, or permission requests without a reason given.

Every finding needs evidence: the screen names, the exact words on screen, the steps to repeat it, and whether it repeats. One wrong model answer is a lead, not a measured fact; say so.

## Reporting

Give the person, in plain words: what worked end to end, then each finding ranked by how much it would hurt a newcomer, with its screens and steps. Point them at the screens folder. File GitHub issues only when the person asks; then one issue per finding, with no local paths, account details or machine-specific logs.

## Rules

- Never run, change or delete `fresh-mac-golden` during a journey: `start` and `stop` refuse its name, and `boot-base` exists only to rebuild it.
- Install nothing of ours in the guest: no Tart Guest Agent, no SSH, no scripts, no profiles. The guest must stay a customer's Mac.
- Never type the account values with `type`, and never put them in captures you share: password fields show dots, so captures are safe to show.
- Accepting Apple's macOS license in Setup Assistant needs the person's yes when rebuilding the base.
- Stop every run you start, even after a failure. Check `tart list` at the end.
- Report progress to the person in plain text as you go.

## Building the clean base

Only when `fresh-mac-golden` is missing or the person asks for a newer macOS. It takes about 20 minutes plus the download.

1. Get Apple's restore image (about 25 GB) from the catalog `https://mesu.apple.com/assets/macos/com_apple_macOSIPSW/com_apple_macOSIPSW.xml` into `~/.tart/manual-ipsw/` with `curl -C -` (it resumes; `tart create --from-ipsw=latest` cannot), reporting progress and time left every five seconds. Check its size against the catalog and run `unzip -tq` on it.
2. `tart create fresh-mac-golden --from-ipsw=<file> --disk-size 80 --disk-format asif` (about two minutes; Tart prints its percentage), then `tart set fresh-mac-golden --memory 16384 --cpu 4`.
3. Boot it once with `cargo xtask fresh-mac boot-base fresh-mac-golden --screen base-00`, then drive it with the same `click`, `type` and `type-secret` actions, naming `fresh-mac-golden` as the run. Walk Setup Assistant as a customer would: language and region; "Set up as new"; accessibility "Not Now"; the Mac account from the account file (macOS fills the account name from the full name: clear it before typing); Apple Account "Other Sign-In Options" > "Sign in Later in Settings" > Skip; the license, with the person's yes; age "Adult"; Location Services off; analytics both off; Screen Time and Siri "Set Up Later"; FileVault "Not Now" (it prevents automatic login); updates "Only Download Automatically".
4. In System Settings > Users & Groups, set "Automatically log in as" to the account.
5. Shut down from the Apple menu with "Reopen windows when logging in" unticked, so every clone starts on a clean desktop.
