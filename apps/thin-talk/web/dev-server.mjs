#!/usr/bin/env node
/**
 * Browser preview server for the Thin Talk web client.
 *
 * The production client runs inside a WKWebView with two native supplies this
 * server reproduces in the browser, so the real bundle can be exercised
 * visually without building or launching the app:
 *
 * - The app's strict Content-Security-Policy forbids inline scripts, so the two
 *   native supplies are served as external same-origin scripts. The config is
 *   `window.__thintalkConfig` (read by `boot.ts`) and the session-bridge double
 *   is the prebuilt `preview/preview-shim.js` (the compiled `installPreviewShim`
 *   glue). Both load as `<script src=...>` and pass the CSP.
 * - The daemon endpoints (`/v1/status`, `/v1/skill`, `/v1/models`, `/v1/chat/completions`,
 *   and the Library catalog's image entries) are served by this same
 *   process, with the chat completion streamed over real SSE so token
 *   rendering is visible in the browser.
 * - The port is taken from an environment variable and, if busy, falls back to a
 *   free ephemeral port instead of crashing; a source edit is picked up on the
 *   next request because every asset is read from disk per request.
 *
 * Usage: THINTALK_PREVIEW_PORT=6790 node dev-server.mjs [--port 6790]
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = path.dirname(fileURLToPath(import.meta.url));
const resourcesWebRoot = path.join(webRoot, "..", "Sources", "ThinTalkCanvas", "Resources", "web");
// The repository's own skill folder, so Ground Control in the preview reads
// the same guide the engine would serve.
const skillGuideRoot = path.join(webRoot, "..", "..", "..", "skill", "astronomical");

function previewSkillGuideFiles() {
  const referenceNames = fs.readdirSync(path.join(skillGuideRoot, "references")).filter((fileName) => fileName.endsWith(".md")).sort();
  const guidePaths = ["SKILL.md", ...referenceNames.map((fileName) => `references/${fileName}`)];
  return guidePaths.map((guidePath) => ({ path: guidePath, text: fs.readFileSync(path.join(skillGuideRoot, guidePath), "utf8") }));
}

const indexHTMLPath = path.join(resourcesWebRoot, "index.html");
const previewShimPath = path.join(resourcesWebRoot, "preview", "preview-shim.js");
const DEFAULT_PORT = 6790;

const expectedChannel = process.env.THINTALK_PREVIEW_CHANNEL || "development";
const expectedStateDirectory = process.env.THINTALK_PREVIEW_STATE_DIR || "preview-state";

const preferredPortArg =
  process.argv.includes("--port") && Number.isInteger(Number(process.argv[process.argv.indexOf("--port") + 1]))
    ? Number(process.argv[process.argv.indexOf("--port") + 1])
    : 0;
const preferredPort = preferredPortArg || Number(process.env.THINTALK_PREVIEW_PORT) || DEFAULT_PORT;

let daemonBaseURL = `http://127.0.0.1:${preferredPort}`;
let actualPort = preferredPort;
const previewConfig = {
  daemonBaseURL,
  expectedChannel,
  expectedStateDirectory,
};

/**
 * The app's Content-Security-Policy forbids inline scripts, so the two native
 * supplies are injected as external same-origin `<script src=...>` tags. Order
 * matters: `preview-config.js` then `preview/preview-shim.js` load in the head
 * before the bundle, so `__thintalkConfig` exists and the bridge is installed
 * before `boot.ts` runs.
 */
const injectedScripts =
  `<script src="/preview-config.js"></script>` +
  `<script src="/preview/preview-shim.js"></script>`;

function readIndexHTML() {
  return fs.readFileSync(indexHTMLPath, "utf8")
    .replaceAll("thintalk-asset://shell/", "/")
    .replace("<head>", `<head>${injectedScripts}`);
}

const chatModel = {
  id: "preview-chat-model",
  input_modalities: ["text"],
  supported_endpoints: ["/v1/chat/completions"],
  // Tools on, so the model panel shows its Pictures section as in the app.
  supports_tool_calls: true,
  context_window: 32768,
};

const visionChatModel = {
  id: "preview-vision-model",
  input_modalities: ["text", "image"],
  supported_endpoints: ["/v1/chat/completions"],
  supports_tool_calls: true,
  context_window: 32768,
  reasoning_efforts: ["off", "low", "high", "xhigh"],
  default_reasoning_effort: "high",
};

const PREVIEW_SAMPLE_DOCUMENT = {
  title: "Q1 Launch Plan",
  content: [
    "# Q1 Launch Plan",
    "",
    "A concise guide for shipping the new **Document Canvas** alongside the conversation view.",
    "",
    "## Goals",
    "",
    "- Keep long-form drafts out of the chat transcript.",
    "- Support instant switching between formatted **Preview** and raw **Edit** modes.",
    "- Reuse the existing PDF, Word, and HTML export flow.",
    "",
    "## Milestones",
    "",
    "| Phase | Scope | Status |",
    "| --- | --- | --- |",
    "| Phase 1 | Document canvas pane | In review |",
    "| Phase 2 | Isolated browser pane | Planned |",
    "",
    "## Example tool call",
    "",
    "```json",
    '{ "title": "Q1 Launch Plan", "content": "# Q1 Launch Plan..." }',
    "```",
  ].join("\n"),
};

function streamWords(words, response, delayMs = 70, usage = null) {
  let wordIndex = 0;
  const streamTimer = setInterval(() => {
    if (wordIndex < words.length) {
      response.write(`data: ${JSON.stringify({ choices: [{ delta: { content: words[wordIndex] } }] })}\n\n`);
      wordIndex += 1;
      return;
    }
    clearInterval(streamTimer);
    // The daemon closes every streamed choice with a finish reason before
    // [DONE], and AssistantEventAssembler treats a stream without one as cut
    // off, so the preview must send it too or every answer shows as failed.
    const completionTokens = Math.max(1, words.length * 2);
    const finalUsage = usage ?? { prompt_tokens: 420, completion_tokens: completionTokens, total_tokens: 420 + completionTokens };
    response.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], usage: finalUsage })}\n\n`);
    response.write("data: [DONE]\n\n");
    response.end();
  }, delayMs);
}

/**
 * Streams scripted deltas: each entry is the `delta` object of one chunk, so a
 * script can mix `reasoning_content` and `content` the way a thinking model
 * does. The stream ends with `finishReason`, as the daemon always does, and
 * with `toolCalls` in that last chunk when the round asks for tools.
 */
function streamScriptedDeltas(deltas, response, delayMs, finishReason, toolCalls = null) {
  let deltaIndex = 0;
  const streamTimer = setInterval(() => {
    if (deltaIndex < deltas.length) {
      response.write(`data: ${JSON.stringify({ choices: [{ delta: deltas[deltaIndex] }] })}\n\n`);
      deltaIndex += 1;
      return;
    }
    clearInterval(streamTimer);
    const finalDelta = toolCalls !== null ? { tool_calls: toolCalls } : {};
    const completionTokens = Math.max(1, deltas.length * 2);
    const usage = { prompt_tokens: 680, completion_tokens: completionTokens, total_tokens: 680 + completionTokens };
    response.write(`data: ${JSON.stringify({ choices: [{ delta: finalDelta, finish_reason: finishReason }], usage })}\n\n`);
    response.write("data: [DONE]\n\n");
    response.end();
  }, delayMs);
}

/** Splits text into word-sized deltas of one field. */
function wordDeltas(fieldName, text) {
  return text.split(/(?<=\s)/).map((word) => ({ [fieldName]: word }));
}

/** The name of the last tool the conversation called, from the request. */
function lastCalledToolName(turns) {
  const lastToolCallingTurn = [...turns].reverse().find((turn) => turn?.role === "assistant" && Array.isArray(turn.tool_calls));
  return lastToolCallingTurn?.tool_calls?.[0]?.function?.name ?? "";
}

/**
 * A turn that thinks, says something, calls the clock tool, then thinks and
 * answers again: the sequence whose order the transcript must keep. Asked for
 * with a prompt asking "what time" it is. Each round finishes with the clock call or
 * the answer, so the agent loop drives it exactly as it drives a real model.
 */
function streamThinkingClockRound(isAfterToolResult, response) {
  if (isAfterToolResult) {
    streamScriptedDeltas(
      [
        ...wordDeltas("reasoning_content", "The clock answered. I'll give the time plainly and add a short line about Verona, since the user likes the prologue."),
        ...wordDeltas("content", "It is the time the clock tool reported above. In fair Verona the hour would be the same, give or take a sundial."),
      ],
      response,
      40,
      "stop",
    );
    return;
  }
  const thinkingAndNote = [
    ...wordDeltas("reasoning_content", "The user wants the current time. I can't know it from memory, so I should ask the clock tool first."),
    ...wordDeltas("content", "Let me check the clock."),
  ];
  const clockCall = { index: 0, id: `preview-clock-call-${Date.now()}`, type: "function", function: { name: "get_current_time", arguments: "{}" } };
  streamScriptedDeltas(thinkingAndNote, response, 40, "tool_calls", [clockCall]);
}

/**
 * Streams a scripted reply that quotes the user's message, or invokes
 * `create_document` when the prompt asks for a document so the side canvas can
 * be inspected end to end without a running model, or thinks around a clock
 * tool call when the prompt asks what time it is.
 */
function streamChatCompletion(requestBody, response) {
  const turns = Array.isArray(requestBody?.messages) ? requestBody.messages : [];
  const lastTurn = turns[turns.length - 1];
  const lastUserTurn = [...turns].reverse().find((turn) => turn?.role === "user");
  let userText = "";
  let imageCount = 0;
  if (typeof lastUserTurn?.content === "string") {
    userText = lastUserTurn.content.trim();
  } else if (Array.isArray(lastUserTurn?.content)) {
    userText = lastUserTurn.content
      .filter((part) => part?.type === "text" && typeof part.text === "string")
      .map((part) => part.text.trim())
      .join(" ")
      .trim();
    imageCount = lastUserTurn.content.filter((part) => part?.type === "image_url").length;
  }
  response.writeHead(200, {
    "content-type": "text/event-stream",
    "cache-control": "no-store",
    connection: "keep-alive",
  });
  if (/\bwhat time\b/i.test(userText)) {
    streamThinkingClockRound(lastTurn?.role === "tool" && lastCalledToolName(turns) === "get_current_time", response);
    return;
  }
  if (lastTurn?.role === "tool") {
    const summaryWords = "I drafted **Q1 Launch Plan** in the side document pane. You can edit the Markdown directly or export it as PDF, Word, or HTML.".split(/(?<=\s)/);
    streamWords(summaryWords, response, 25);
    return;
  }
  if (/\bdocument\b/i.test(userText)) {
    response.write(`data: ${JSON.stringify({
      choices: [{
        delta: {
          tool_calls: [{
            index: 0,
            id: "preview-doc-call-1",
            type: "function",
            function: { name: "create_document", arguments: JSON.stringify(PREVIEW_SAMPLE_DOCUMENT) },
          }],
        },
        finish_reason: "tool_calls",
      }],
    })}\n\n`);
    response.write("data: [DONE]\n\n");
    response.end();
    return;
  }
  const attachmentSummary = imageCount > 0 ? ` (with ${imageCount} attached image${imageCount === 1 ? "" : "s"})` : "";
  const tuningParts = [];
  if (typeof requestBody?.reasoning_effort === "string") {
    tuningParts.push(`reasoning=${requestBody.reasoning_effort}`);
  }
  if (typeof requestBody?.temperature === "number") {
    tuningParts.push(`temp=${requestBody.temperature.toFixed(2)}`);
  }
  const tuningSummary = tuningParts.length > 0 ? ` [${tuningParts.join(", ")}]` : "";
  const replyWords = (
    `You asked${attachmentSummary}${tuningSummary}: "${userText}". Here is the prologue's answer, streamed word by word: ` +
    "Two households, both alike in dignity, in fair Verona, where we lay our scene. " +
    "The stream you are watching arrived over server-sent events, one token at a time."
  ).split(/(?<=\s)/);
  const highContextUsage = /\bfill context\b/i.test(userText)
    ? { prompt_tokens: 27400, completion_tokens: 180, total_tokens: 27580 }
    : null;
  streamWords(replyWords, response, 40, highContextUsage);
}

const contentTypes = {
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".json": "application/json",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
};

/** One small chat-bubble icon so the browser's automatic favicon request has
 * something real to load. */
const previewFaviconSVG =
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">` +
  `<rect x="1" y="2" width="14" height="10" rx="3" fill="#7aa2f7"/>` +
  `<path d="M5 12l-2 3 0-3z" fill="#7aa2f7"/>` +
  `</svg>`;

/** Two image models, so the composer's picture pill appears, and the Library
 * entries that name them and mark the Image Generation pick. */
const previewImageModels = [
  { id: "FLUX.2-klein-4B", object: "model", input_modalities: ["text"], supported_endpoints: ["/v1/images/generations"] },
  { id: "flux2-klein-4b-4bit", object: "model", input_modalities: ["text"], supported_endpoints: ["/v1/images/generations"] },
];
/** Two voice models so Settings -> Voice displays both the model picker and
 * the disabled-speed reason when switching to the fixed-pace voice. */
const previewVoiceModels = [
  {
    id: "Kokoro-82M-bf16",
    object: "model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/audio/speech"],
    voices: ["af_heart", "am_michael", "bf_emma"],
    default_voice: "af_heart",
    supports_speed: true,
    response_formats: ["wav", "pcm"],
    sample_rate_hertz: 24000,
  },
  {
    id: "phonon-31m-en",
    object: "model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/audio/speech"],
    voices: ["default"],
    default_voice: "default",
    supports_speed: false,
    response_formats: ["wav", "pcm"],
    sample_rate_hertz: 24000,
  },
];

const previewTranscriptionModels = [
  {
    id: "whisper-base",
    object: "model",
    input_modalities: ["audio"],
    supported_endpoints: ["/v1/audio/transcriptions"],
    multilingual: true,
    response_formats: ["json", "text"],
  },
];
let previewTranscriptionInstalled = true;
let previewActiveDownload = null;
/** Builds a short valid 24 kHz 16-bit mono WAV so Preview plays cleanly in the
 * browser without a running speech model. */
function makePreviewWavBytes(durationSeconds = 0.6) {
  const sampleRate = 24000;
  const sampleCount = Math.floor(sampleRate * durationSeconds);
  const dataByteLength = sampleCount * 2;
  const wavBuffer = Buffer.alloc(44 + dataByteLength);
  wavBuffer.write("RIFF", 0);
  wavBuffer.writeUInt32LE(36 + dataByteLength, 4);
  wavBuffer.write("WAVE", 8);
  wavBuffer.write("fmt ", 12);
  wavBuffer.writeUInt32LE(16, 16);
  wavBuffer.writeUInt16LE(1, 20);
  wavBuffer.writeUInt16LE(1, 22);
  wavBuffer.writeUInt32LE(sampleRate, 24);
  wavBuffer.writeUInt32LE(sampleRate * 2, 28);
  wavBuffer.writeUInt16LE(2, 32);
  wavBuffer.writeUInt16LE(16, 34);
  wavBuffer.write("data", 36);
  wavBuffer.writeUInt32LE(dataByteLength, 40);
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex += 1) {
    const fade = Math.min(1, sampleIndex / 1200, (sampleCount - sampleIndex) / 1200);
    const sample = Math.sin((2 * Math.PI * 440 * sampleIndex) / sampleRate) * 0.08 * fade;
    wavBuffer.writeInt16LE(Math.round(sample * 32767), 44 + sampleIndex * 2);
  }
  return wavBuffer;
}
/** The Library's plain names and details, so the preview's model control and
 * panel read the way the app does instead of showing folder names. */
const previewLibraryEntries = [
  { approximate_size_bytes: 8208531833, capabilities: { supports_vision: true }, role: "chat", requestable_model_id: "preview-chat-model" },
  { approximate_size_bytes: 16000000000, role: "image_generation", get_started: false, requestable_model_id: "FLUX.2-klein-4B" },
  { approximate_size_bytes: 4500000000, role: "image_generation", get_started: true, requestable_model_id: "flux2-klein-4b-4bit" },
  { huggingface_id: "openai/whisper-base", display_name: "Whisper Base", approximate_size_bytes: 292890192, capabilities: { supports_transcription: true }, role: "transcription", requestable_model_id: "whisper-base" },
];

/* Problem reports, as the engine serves them. Started with
 * `--waiting-problem-report`, the preview opens with one report already
 * waiting, so the card under the failure banner can be seen without making a
 * model fail; "Report a problem" in Settings works either way. */
const previewPersonReportLines = [
  "App: Astronomical 0.2.141",
  "Mac: Apple M5 Pro, 48 GB, macOS 27.2",
  "Model: preview-chat-model",
  "Problem: reported by you",
];
let nextPreviewReportNumber = 2;
let previewWaitingReports = process.argv.includes("--waiting-problem-report")
  ? [{
      report_number: 1,
      readable_lines: [
        "App: Astronomical 0.2.141",
        "Mac: Apple M5 Pro, 48 GB, macOS 27.2",
        "Model: preview-chat-model",
        "Problem: the model could not be loaded",
        "While: reading the model's weights",
        "Code: weights_unreadable",
        "Before this:",
        "  41 s before: memory limit set to 24 GB",
        "  3 s before: model load started",
        "  0 s before: model load failed",
      ],
    }]
  : [];

const server = http.createServer((request, response) => {
  const requestTarget = request.url != null ? request.url : "/";
  const url = new URL(requestTarget, daemonBaseURL);
  const requestStartedAtMs = performance.now();
  response.on("finish", () => {
    const durationMs = (performance.now() - requestStartedAtMs).toFixed(1);
    console.log(`[dev-server] ${request.method} ${url.pathname} -> ${response.statusCode} in ${durationMs}ms`);
  });

  if (url.pathname === "/v1/status") {
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({
      status: "ready",
      application: { channel: expectedChannel, state_directory: expectedStateDirectory },
    }));
    return;
  }
  if (url.pathname === "/v1/models") {
    const models = [
      chatModel,
      visionChatModel,
      ...previewImageModels,
      ...previewVoiceModels,
      ...(previewTranscriptionInstalled ? previewTranscriptionModels : []),
    ];
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ data: models }));
    return;
  }
  if (url.pathname === "/v1/preview/transcription-installed" && request.method === "POST") {
    let rawBody = "";
    request.on("data", (segment) => { rawBody += segment; });
    request.on("end", () => {
      try {
        const parsed = JSON.parse(rawBody || "{}");
        previewTranscriptionInstalled = parsed.installed !== false;
      } catch {
        previewTranscriptionInstalled = true;
      }
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ installed: previewTranscriptionInstalled }));
    });
    return;
  }
  if (url.pathname === "/v1/audio/transcriptions" && request.method === "POST") {
    request.resume();
    request.on("end", () => {
      if (!previewTranscriptionInstalled) {
        response.writeHead(404, { "content-type": "application/json" });
        response.end(JSON.stringify({
          error: {
            message: "no speech recognition model is installed; install a dictation model from Models",
            type: "invalid_request_error",
            param: "model",
            code: "transcription_model_not_installed",
          },
        }));
        return;
      }
      response.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
      response.end(JSON.stringify({ text: "Summarize the key architecture trade-offs before we ship." }));
    });
    return;
  }
  if (url.pathname === "/v1/library/download" && request.method === "GET") {
    if (previewActiveDownload !== null && Date.now() >= previewActiveDownload.readyAtMs) {
      if (previewActiveDownload.huggingface_id === "openai/whisper-base") {
        previewTranscriptionInstalled = true;
      }
      previewActiveDownload = null;
    }
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify(
      previewActiveDownload !== null
        ? {
            state: "downloading",
            huggingface_id: previewActiveDownload.huggingface_id,
            bytes_completed: 150000000,
            bytes_total: 292890192,
          }
        : { state: "idle", huggingface_id: null, bytes_completed: 0, bytes_total: 0 },
    ));
    return;
  }
  if (url.pathname === "/v1/library/download" && request.method === "POST") {
    let rawBody = "";
    request.on("data", (segment) => { rawBody += segment; });
    request.on("end", () => {
      let huggingfaceId = "openai/whisper-base";
      try {
        const parsed = JSON.parse(rawBody || "{}");
        if (typeof parsed.huggingface_id === "string") {
          huggingfaceId = parsed.huggingface_id;
        }
      } catch {
        // Keep default model id.
      }
      previewActiveDownload = { huggingface_id: huggingfaceId, readyAtMs: Date.now() + 300 };
      response.writeHead(202, { "content-type": "application/json" });
      response.end(JSON.stringify({
        state: "downloading",
        huggingface_id: huggingfaceId,
        bytes_completed: 60000000,
        bytes_total: 292890192,
      }));
    });
    return;
  }
  if (url.pathname === "/v1/audio/speech" && request.method === "POST") {
    request.resume();
    request.on("end", () => {
      const wavBytes = makePreviewWavBytes();
      response.writeHead(200, { "content-type": "audio/wav", "content-length": String(wavBytes.byteLength), "cache-control": "no-store" });
      response.end(wavBytes);
    });
    return;
  }
  if (url.pathname === "/v1/skill") {
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ files: previewSkillGuideFiles() }));
    return;
  }
  if (url.pathname === "/v1/library/catalog") {
    const entries = previewLibraryEntries.map((entry) =>
      entry.huggingface_id === "openai/whisper-base"
        ? { ...entry, ready_on_this_mac: previewTranscriptionInstalled }
        : entry,
    );
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ entries }));
    return;
  }
  if (url.pathname === "/v1/problem-reports" && request.method === "GET") {
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ waiting: previewWaitingReports }));
    return;
  }
  if (url.pathname === "/v1/problem-reports" && request.method === "POST") {
    const personReport = { report_number: nextPreviewReportNumber++, readable_lines: previewPersonReportLines };
    previewWaitingReports.push(personReport);
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify(personReport));
    return;
  }
  const dismissedReport = /^\/v1\/problem-reports\/(\d+)\/dismiss$/.exec(url.pathname);
  if (dismissedReport !== null && request.method === "POST") {
    const dismissedNumber = Number(dismissedReport[1]);
    previewWaitingReports = previewWaitingReports.filter((waitingReport) => waitingReport.report_number !== dismissedNumber);
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ status: "dismissed" }));
    return;
  }
  if (url.pathname === "/v1/chat/completions" && request.method === "POST") {
    let rawBody = "";
    request.on("data", (segment) => { rawBody += segment; });
    request.on("end", () => {
      try {
        streamChatCompletion(JSON.parse(rawBody), response);
      } catch {
        response.writeHead(400, { "content-type": "application/json" });
        response.end(JSON.stringify({ error: { message: "the request body was not valid JSON" } }));
      }
    });
    return;
  }
  if (url.pathname === "/preview-config.js") {
    // The API base must match the browsing origin exactly, or the boot fetches
    // become cross-origin and CORS blocks them ("Load failed" in WebKit).
    // Browsing via http://localhost:6791 and http://127.0.0.1:6791 are
    // different origins, so the config is derived per request from the Host
    // header rather than fixed at startup.
    const requestHost = request.headers.host != null
      ? request.headers.host
      : `127.0.0.1:${actualPort}`;
    const requestConfig = { ...previewConfig, daemonBaseURL: `http://${requestHost}` };
    response.writeHead(200, { "content-type": contentTypes[".js"], "cache-control": "no-store" });
    response.end(`window.__thintalkConfig = ${JSON.stringify(requestConfig)};`);
    return;
  }
  if (url.pathname === "/preview/preview-shim.js") {
    if (!fs.existsSync(previewShimPath)) {
      response.writeHead(500, { "content-type": "text/plain" });
      response.end("preview-shim.js is missing; run `node build-web.mjs` to build it");
      return;
    }
    response.writeHead(200, { "content-type": contentTypes[".js"], "cache-control": "no-store" });
    fs.createReadStream(previewShimPath).pipe(response);
    return;
  }
  if (url.pathname === "/" || url.pathname === "/index.html") {
    previewTranscriptionInstalled = url.searchParams.get("dictation") !== "no-model";
    response.writeHead(200, { "content-type": contentTypes[".html"], "cache-control": "no-store" });
    response.end(readIndexHTML());
    return;
  }
  if (url.pathname === "/favicon.ico") {
    // Browsers request /favicon.ico unprompted; without a route every preview
    // session logged a 404 that read as a broken page. An inline SVG keeps the
    // server single-file, and modern WebKit and Chromium render SVG favicons
    // regardless of the .ico name.
    response.writeHead(200, { "content-type": contentTypes[".svg"], "cache-control": "no-store" });
    response.end(previewFaviconSVG);
    return;
  }
  const relativeAsset = path.normalize(url.pathname).replace(/^[/\\]+/, "");
  const assetPath = path.join(resourcesWebRoot, relativeAsset);
  if (!assetPath.startsWith(resourcesWebRoot) || !fs.existsSync(assetPath) || !fs.statSync(assetPath).isFile()) {
    response.writeHead(404, { "content-type": "text/plain" });
    response.end("no such asset on the preview server");
    return;
  }
  const assetContentType = contentTypes[path.extname(assetPath)] != null
    ? contentTypes[path.extname(assetPath)]
    : "application/octet-stream";
  response.writeHead(200, { "content-type": assetContentType, "cache-control": "no-store" });
  fs.createReadStream(assetPath).pipe(response);
});

function listenOnce(target) {
  return new Promise((resolve, reject) => {
    const onError = (error) => reject(error);
    server.once("error", onError);
    server.listen(target, "127.0.0.1", () => {
      server.removeListener("error", onError);
      resolve();
    });
  });
}

/**
 * Start on the preferred port, but if it is taken, fall back to a free ephemeral
 * port so the server never dies because a previous instance left the port bound
 * (the earlier crash was this server exiting on EADDRINUSE with no fallback).
 */
async function start() {
  try {
    await listenOnce(preferredPort);
  } catch (error) {
    if (error.code !== "EADDRINUSE") {
      console.error("[dev-server] failed to start:", error.message);
      process.exitCode = 1;
      return;
    }
    console.warn(`[dev-server] preferred port ${preferredPort} is busy; using a free ephemeral port`);
    await listenOnce(0);
  }

  const boundPort = server.address().port;
  actualPort = boundPort;
  daemonBaseURL = `http://127.0.0.1:${boundPort}`;
  console.log(`[dev-server] Thin Talk preview running at ${daemonBaseURL}`);
  console.log("[dev-server] Sessions persist in localStorage; clear site data for a fresh start.");
}

server.on("error", (error) => {
  console.error("[dev-server] server error:", error.message);
});

start();
