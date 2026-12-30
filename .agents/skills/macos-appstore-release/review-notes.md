# Notes for App Review

Template for the "Notes" field on the App Store Connect version page. Keep it accurate to the build being submitted: any new entitlement, helper process, or download type needs a plain-English explanation here before submission.

The field cannot be saved unless the account holder's review contact details are populated in App Store Connect (keep contact details on the record only; never write them into the repository).

## Template text

**What the app is.** Astronomical runs open AI models on the Mac itself. The person picks a model on the first screen; it downloads once and then chat works offline. No account or sign-in exists, so there are no demo credentials.

**To review quickly.** Open the app, press Get started, then Download. When it finishes, type a question. To try a smaller model first (under 1 GB), press "Choose a different model", which opens the Models page.

**Model files are data, not code.** Models are weight files in the safetensors format, which holds numbers only, read by the app's own bundled engine. Nothing downloaded is a script or executable, and nothing downloaded can change the app's features. One optional experimental setting lets the app compile Core ML packages locally from weights it already has; macOS itself compiles and runs them through Apple's Core ML. They are built locally and never downloaded.

**Two processes.** The window is the chat app. A small menu-bar helper inside the bundle manages the local engine so chats keep working when the window is closed. Both are sandboxed and share one app group container for settings, logs, and downloaded models. The engine and its worker live inside the bundle and inherit the helper's sandbox.

**Entitlements.**

- App Sandbox: enabled for both applications; the engine and worker inherit it.
- Outgoing network connections: downloads user-selected open model files over HTTPS from public repositories.
- Incoming network connections: the local engine listens on loopback (`127.0.0.1`) only so the chat window and local developer tools on the same Mac can reach it. Nothing outside the Mac can connect.
- App group: shared storage container for the chat app and its menu-bar helper.
- User-selected files (read and write): lets the person attach photos or documents via the standard Open dialog and save generated images or exported conversations via the standard Save dialog.
- Audio input: lets the person dictate prompts or use voice chat locally on the Mac when they choose microphone input; audio is transcribed on-device and never leaves the Mac.

**Privacy.** Prompts, files, pictures, audio, and replies never leave the Mac. The app has no analytics and no advertising.

**Generated content.** Replies and pictures come from third-party open models chosen by the person.
