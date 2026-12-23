<div align="center">

<img src="site/assets/mark.svg" alt="Astronomical" width="76" height="76">

# Astronomical

### Run Qwen 4 35B-A3B privately on your Mac — even inside an 8 GB memory limit.

Free, open-source AI studio for Apple silicon Macs. Tell Astronomical how much memory it may use, pick a model, and start working—in a side-by-side Document Canvas, Print & PDF Studio, voice dictation, local image studio, or your favorite coding agent. Nothing you type ever leaves your Mac.

<p>
<a href="https://github.com/aosama/astronomical/releases/download/v0.2.176/Astronomical-0.2.176-macOS-arm64.dmg"><img src="site/assets/download-for-mac.svg" alt="Download for Mac" width="170" height="34" style="vertical-align:middle"></a> <a href="https://discord.gg/E8a5qmhRhr"><img src="site/assets/discord.svg" alt="Discord" width="162" height="34" style="vertical-align:middle"></a>
</p>

<sub>Apple silicon (M-series) · macOS 14 Sonoma or later · Apple Signed &amp; Notarized · <a href="https://getastronomical.com/">getastronomical.com</a> · <a href="LICENSE">Apache 2.0</a></sub>

</div>

<br>

<p align="center">
  <img src="site/assets/home/canvas-daylight.jpg" alt="Astronomical Daylight Studio showing chat alongside a multi-tab Document Canvas with embedded FLUX.2 artwork" width="100%">
</p>

<p align="center">
  <em>Chat side by side with a multi-tab Document Canvas, live FLUX.2 image generation, and instant A5/Letter export—all running locally on your Mac.</em>
</p>

---

## Measured speed: Qwen 4 35B-A3B under every memory limit

A mixture-of-experts model activates only a small subset of experts for each token. When a model is larger than the memory limit you choose, Astronomical keeps the hottest experts in its `astro_expert_cache` and streams the remaining experts directly from your SSD—without ever lowering model precision.

Measured in **Astronomical 0.2.166** ([full ledger](registry/release_speed/0.2.166.json)) running `Qwen4-35B-A3B-oQ4e-vision-DFLASH2` (**33.2 GB** on disk, 4-bit, DFlash2 drafter) on an M5 Pro with 48 GB unified memory, writing 500 tokens of Python at temperature 0.7:

| Memory limit | Placement | Prompt reading (5,000 tokens) | Writing code (after 5,000-token prompt) | Writing code (short prompt) | Peak memory |
|---|---|---:|---:|---:|---:|
| **8 GB** *(fits on a 16 GB Mac)* | Streamed from SSD (`macos_file_cache` cold) | 1,195 tok/s | **34 tok/s** | 44 tok/s | 7.8 GB |
| **16 GB** *(fits on a 32 GB Mac)* | Streamed from SSD (`macos_file_cache` cold) | 1,470 tok/s | **65 tok/s** | 83 tok/s | 15.6 GB |
| **24 GB** *(fits on a 48 GB Mac)* | 100% resident in unified memory | **1,904 tok/s** | **98 tok/s** | **116 tok/s** | 21.3 GB |

<sub>GB = 1,073,741,824 bytes (2³⁰). Under 8 GB and 16 GB limits the model's files are evicted from the <code>macos_file_cache</code> before measurement so the SSD really is read. See the <a href="https://getastronomical.com/reports/memory-ceiling-throughput/">memory-ceiling throughput report</a> for full methodology.</sub>

---

## Inside Astronomical

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Print &amp; PDF Studio</h3>
      <p>Turn any canvas document or reply into a paginated <strong>PDF</strong>, editable <strong>Word</strong> document, or standalone <strong>Web page</strong>. Pick Letter, A5, Statement (Half Letter), or Legal paper, tune typeface, text size, and line spacing with a live multi-page preview, or print straight from macOS.</p>
      <img src="site/assets/home/export-daylight.jpg" alt="Astronomical Print and PDF Studio showing a live A5 booklet preview with typography, text size, and line spacing controls" width="100%">
    </td>
    <td width="50%" valign="top">
      <h3>Pictures, Voice &amp; Private Dictation</h3>
      <p>Paint directly in chat with local <strong>FLUX.2 Klein</strong> and <strong>Qwen-Image</strong> models, listen to replies or selections read aloud with <strong>Kokoro</strong> and <strong>Phonon</strong> (with voice and speed controls), and dictate into the composer with on-device <strong>Whisper</strong> speech-to-text.</p>
      <img src="site/assets/home/pictures-daylight.jpg" alt="Astronomical generating an Amalfi terrace watercolor locally with FLUX.2-klein-4B inside chat" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>YouTube &amp; Full-Document Research</h3>
      <p>Drop a YouTube URL or attach PDFs, Word files, and code right in the composer. Astronomical pulls complete transcripts with zero external CLIs and reads whole attached files so models summarize and draft structured briefings without missing chapters.</p>
      <img src="site/assets/home/youtube-daylight.jpg" alt="Astronomical extracting a complete 48-minute YouTube transcript locally and drafting a structured briefing in the Document Canvas" width="100%">
    </td>
    <td width="50%" valign="top">
      <h3>Observatory: See Every Gigabyte</h3>
      <p>Open <strong>Observatory</strong> from the menu bar to monitor live token speed, macOS memory pressure, and exactly how your memory limit is divided between model core, experts, conversation context, and runtime buffers.</p>
      <img src="site/assets/home/observatory-home-8gb.jpg" alt="Astronomical Observatory running a 33.2 GB Qwen 4 model inside an 8 GB memory limit at 36 tokens per second" width="100%">
    </td>
  </tr>
</table>

### Under the hood: live per-layer RAM vs. SSD expert map

Observatory's **Under the hood** view shows every layer of a sparse mixture-of-experts model split between unified memory (`astro_expert_cache`) and your SSD in real time—here comparing the same **33.2 GB** `Qwen4-35B-A3B-oQ4e-vision-DFLASH2` model at **8 GB** vs. **16 GB**:

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="site/assets/home/observatory-under-the-hood-8gb.jpg" alt="Observatory Under the Hood showing 40 layers of Qwen4-35B-A3B split across an 8 GB memory limit and SSD" width="100%">
      <p align="center"><sub><strong>8 GB limit</strong> — 4.6 GB of experts pinned in RAM, 12.32 GB streamed on demand from SSD.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="site/assets/home/observatory-under-the-hood-16gb.jpg" alt="Observatory Under the Hood showing 23 of 40 layers of Qwen4-35B-A3B fully in RAM under a 16 GB memory limit" width="100%">
      <p align="center"><sub><strong>16 GB limit</strong> — 23 of 40 layers completely in RAM (12.4 GB pinned), only 4.48 GB left on SSD.</sub></p>
    </td>
  </tr>
</table>

<details>
<summary>Watch a 25-second captured video of RAM + SSD expert streaming in action</summary>
<br>

[![Astronomical running a mixture-of-experts model with RAM plus SSD streaming](https://getastronomical.com/assets/astronomical-ram-ssd-streaming.jpeg)](https://getastronomical.com/assets/astronomical-ram-ssd-streaming.mp4)

*Click the preview above to watch the 25-second captured run. Speed varies by model, prompt length, storage, and Mac.*

</details>

---

## Get started in 2 minutes

### What you need
- A Mac with Apple silicon (any M-series chip)
- macOS 14 (Sonoma) or later
- Free disk space for the models you choose (from under 1 GB to ~38 GB+ each)

### Quick start
1. **Install the app.** Click **Download for Mac** above (or grab the [latest release](https://github.com/aosama/astronomical/releases/latest)), open the disk image, and drag **Astronomical** into **Applications**. Every Stable release is signed and notarized by Apple.
2. **Open Astronomical.** A chat window opens alongside a menu-bar item that keeps your local engine ready even after you close the window.
3. **Download a model.** Click **Get started** to download the model Astronomical recommends for your Mac, or browse the full catalog in **Observatory → Models**. Every download is verified before use.
4. **Chat, dictate, or draft.** Type, attach files/photos, click the mic to dictate locally with Whisper, or open the side-by-side Document Canvas.
5. **Tune your memory limit (optional).** Choose **Astronomical → Open Observatory → Settings** and set **Maximum model RAM** (for example, 16 GB on a 32 GB Mac) so macOS and your other apps stay fast.

---

## Use it with your coding tools

Astronomical serves both the **OpenAI** and **Anthropic** local APIs at `http://127.0.0.1:6732/`—including chat with streaming, tools, vision, structured output, embeddings, images, speech, and `/v1/audio/transcriptions`.

Install the `astronomical` CLI from the menu bar (**⋯ → Install “astronomical” command in terminal…**), then launch any supported coding agent directly against your local model:

```sh
astronomical launch claude
astronomical launch codex
astronomical launch opencode
astronomical launch copilot
astronomical launch pi
```

To keep your local Astronomical models inside OpenCode's model picker permanently, add the plugin:

```sh
opencode plugin add opencode-astronomical
```

See [integrations/opencode/README.md](integrations/opencode/README.md) and the [Local API guide](https://getastronomical.com/local-api.html) for client setup details.

---

## Use it from Terminal

```sh
astronomical respond "Explain what a mutex is in two sentences"
astronomical models list
astronomical models supported
astronomical models download MODEL_ID
astronomical image "A sunlit conservatory with orchids"
astronomical speak "Hello from my Mac"
astronomical status
```

Run `astronomical --help` for the complete command reference.

---

## Supported model families & good to know

- **Chat, vision & coding:** Qwen 4 (`Qwen4-35B-A3B` with DFlash2 speculative drafting), Qwen 3.8, Ternary Bonsai, Tiel Coder, Ornith, and Qwen 3.5 / 3.6.
- **Images:** FLUX.2 Klein and Qwen-Image.
- **Voice & audio:** Kokoro and Phonon (text-to-speech), plus direct-MLX Whisper (`whisper-base`, `whisper-large-v3-turbo`) for local dictation and `/v1/audio/transcriptions`.
- **Embeddings & decisions:** ModernBERT embeddings and lightweight local decision models (Laya, Kev, Clef).
- **Private by design:** Prompts, files, audio, and generated artwork never leave your Mac; the server binds strictly to loopback (`127.0.0.1`).
- **Full model quality:** Streaming experts from SSD never lowers quantization precision—you get the exact weights you downloaded.
- **Models are downloaded on demand, not bundled:** Each model carries its own upstream license.

---

## Learn more

- [How Astronomical works](docs/how-it-works.md) — memory limits, SSD expert streaming, precision, and current scope
- [One request, start to finish](docs/memory-walkthrough.md) — how memory is budgeted during a request
- [Configuration](docs/configuration.md) — every setting in `config.json`
- [Neural Engine prefill](docs/neural-engine-prefill.md) — experimental Apple Neural Engine acceleration
- [Building and developing](docs/development.md) — build from source and run the test suite
- [Product story & engineering field notes](https://getastronomical.com/) on the website
- [Measured memory-ceiling throughput report](https://getastronomical.com/reports/memory-ceiling-throughput/) and [0.2.166 release speed ledger](registry/release_speed/0.2.166.json)
- [Discord community](https://discord.gg/E8a5qmhRhr) and [Support page](https://getastronomical.com/support.html)

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes and [SECURITY.md](SECURITY.md) before reporting a vulnerability.

## License

Astronomical is licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES](third-party/THIRD_PARTY_NOTICES) and [RUST_DEPENDENCY_NOTICES](third-party/RUST_DEPENDENCY_NOTICES) for complete distribution terms.
