import assert from "node:assert/strict";
import { test } from "node:test";
import { ModelDownloadPhase } from "../src/astro/ModelDownload";
import type { ModelDownloadProgress } from "../src/astro/ModelDownload";
import type { DictationStartResult, DictationStopResult } from "../src/bridge/SessionBridge";
import {
  ComposerDictationControl,
  HOLD_TO_TALK_THRESHOLD_MS,
} from "../src/speech/ComposerDictationControl";
import {
  TranscriptionClient,
  TranscriptionFetchFailure,
} from "../src/speech/TranscriptionClient";
import { installDom, waitFor } from "./support/dom";

function makeControlFixture(overrides?: {
  startDictation?: () => Promise<DictationStartResult>;
  stopDictation?: () => Promise<DictationStopResult>;
  cancelDictation?: () => Promise<void>;
  transcribeWavBase64?: (audioBase64: string) => Promise<string>;
  followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
  openModelsPage?: () => void;
  openMicrophoneSettings?: () => void;
  now?: () => number;
}) {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const field = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  let cancelCount = 0;
  let modelsOpened = 0;
  let micSettingsOpened = 0;
  let inputEvents = 0;
  field.addEventListener("input", () => {
    inputEvents += 1;
  });

  const control = new ComposerDictationControl({
    composerElement,
    field,
    startDictation: overrides?.startDictation ?? (async () => ({ outcome: "started" })),
    stopDictation:
      overrides?.stopDictation ??
      (async () => ({
        outcome: "recorded",
        audioBase64: btoa("RIFF"),
        mimeType: "audio/wav",
        durationMs: 600,
      })),
    cancelDictation:
      overrides?.cancelDictation ??
      (async () => {
        cancelCount += 1;
      }),
    transcribeWavBase64:
      overrides?.transcribeWavBase64 ?? (async () => "How does expert streaming stay fast?"),
    followDownload: overrides?.followDownload,
    openModelsPage:
      overrides?.openModelsPage ??
      (() => {
        modelsOpened += 1;
      }),
    openMicrophoneSettings:
      overrides && "openMicrophoneSettings" in overrides
        ? overrides.openMicrophoneSettings
        : () => {
            micSettingsOpened += 1;
          },
    now: overrides?.now,
  });

  return {
    control,
    field,
    dictateButton: document.querySelector<HTMLButtonElement>("#composer-dictate")!,
    cancelButton: document.querySelector<HTMLButtonElement>("#composer-dictate-cancel")!,
    noticeBar: document.querySelector<HTMLElement>("#composer-dictation-notice")!,
    noticeText: document.querySelector<HTMLElement>('[data-testid="composer-dictation-notice-text"]')!,
    getCancelCount: () => cancelCount,
    getModelsOpened: () => modelsOpened,
    getMicSettingsOpened: () => micSettingsOpened,
    getInputEvents: () => inputEvents,
  };
}

test("should_record_on_click_and_insert_transcribed_text_into_composer_without_sending", async () => {
  const { control, field, dictateButton, cancelButton, getInputEvents } = makeControlFixture();
  const sendButton = document.querySelector<HTMLButtonElement>("#composer-send")!;
  let sendClicks = 0;
  sendButton.addEventListener("click", () => {
    sendClicks += 1;
  });

  assert.equal(dictateButton.getAttribute("aria-label"), "Dictate message");
  assert.equal(dictateButton.getAttribute("aria-pressed"), "false");
  assert.equal(cancelButton.hidden, true);

  // First click starts recording.
  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "recording started");
  assert.equal(dictateButton.getAttribute("aria-pressed"), "true");
  assert.equal(cancelButton.hidden, false);

  // Second click stops recording and fills #composer-input for review without auto-sending.
  dictateButton.click();
  await waitFor(() => control.currentPhase === "idle", "transcription finished");
  assert.equal(field.value, "How does expert streaming stay fast?");
  assert.equal(getInputEvents(), 1);
  assert.equal(sendClicks, 0);
  assert.equal(cancelButton.hidden, true);
});

test("should_append_dictated_text_cleanly_with_space_to_an_existing_composer_draft", async () => {
  const { control, field, dictateButton } = makeControlFixture({
    transcribeWavBase64: async () => "with a 16 GB ceiling",
  });
  field.value = "Explain Qwen4 prefill";
  field.setSelectionRange(field.value.length, field.value.length);

  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "recording started");
  dictateButton.click();
  await waitFor(() => control.currentPhase === "idle", "transcription finished");

  assert.equal(field.value, "Explain Qwen4 prefill with a 16 GB ceiling");
});

test("should_stop_and_transcribe_on_pointer_release_after_hold_to_talk_threshold", async () => {
  let clockMs = 1_000;
  const { control, field, dictateButton } = makeControlFixture({
    now: () => clockMs,
    transcribeWavBase64: async () => "Dictated by holding the mic button.",
  });

  dictateButton.dispatchEvent(
    new window.MouseEvent("pointerdown", { button: 0, bubbles: true }),
  );
  await waitFor(() => control.currentPhase === "recording", "hold recording started");

  clockMs += HOLD_TO_TALK_THRESHOLD_MS + 100;
  window.dispatchEvent(new window.MouseEvent("pointerup", { button: 0, bubbles: true }));
  await waitFor(() => control.currentPhase === "idle", "hold release transcribed");

  assert.equal(field.value, "Dictated by holding the mic button.");
});

test("should_keep_toggle_recording_active_after_permission_blur_or_pointer_drag_off_and_stop_on_first_next_click", async () => {
  let clockMs = 5_000;
  const { control, field, dictateButton } = makeControlFixture({
    now: () => clockMs,
    transcribeWavBase64: async () => "First stop click after drag-off works.",
  });

  // Press pointer down on #composer-dictate, then simulate macOS TCC dialog stealing focus
  // and pointer releasing off-target (no synthesized click on the button).
  dictateButton.dispatchEvent(
    new window.MouseEvent("pointerdown", { button: 0, bubbles: true }),
  );
  window.dispatchEvent(new window.Event("blur"));
  await waitFor(() => control.currentPhase === "recording", "recording started after permission prompt");

  clockMs += HOLD_TO_TALK_THRESHOLD_MS + 2_000;
  window.dispatchEvent(new window.MouseEvent("pointerup", { button: 0, bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(control.currentPhase, "recording");

  // The very first stop click must stop recording and transcribe without being swallowed.
  dictateButton.click();
  await waitFor(() => control.currentPhase === "idle", "stopped on first click");
  assert.equal(field.value, "First stop click after drag-off works.");
});

test("should_show_brief_no_speech_notice_and_preserve_draft_when_recording_is_empty_or_blank", async () => {
  const { control, field, dictateButton, noticeBar, noticeText } = makeControlFixture({
    stopDictation: async () => ({ outcome: "empty" }),
  });
  field.value = "Existing draft";

  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "recording started");
  dictateButton.click();
  await waitFor(() => control.currentPhase === "idle", "empty recording handled");

  assert.equal(field.value, "Existing draft");
  assert.equal(noticeBar.hidden, false);
  assert.equal(noticeText.textContent, "No speech heard.");
});

test("should_cancel_active_recording_via_cancel_button_or_escape_without_altering_draft", async () => {
  const { control, field, dictateButton, cancelButton, getCancelCount } = makeControlFixture();
  field.value = "Keep my draft";

  // Cancel button stops recording without transcribing.
  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "recording started");
  cancelButton.click();
  await waitFor(() => control.currentPhase === "idle" && getCancelCount() === 1, "cancelled via button");
  assert.equal(field.value, "Keep my draft");

  // Escape key cancels active recording without transcribing.
  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "second recording started");
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  await waitFor(() => control.currentPhase === "idle" && getCancelCount() === 2, "cancelled via Escape");
  assert.equal(field.value, "Keep my draft");
});

test("should_show_open_microphone_settings_button_when_microphone_permission_is_denied", async () => {
  const { control, dictateButton, noticeBar, noticeText, getMicSettingsOpened } = makeControlFixture({
    startDictation: async () => ({ outcome: "permissionDenied" }),
  });

  dictateButton.click();
  await waitFor(() => !noticeBar.hidden && control.currentPhase === "idle", "permission denied notice");
  assert.match(noticeText.textContent ?? "", /Microphone access is turned off/);

  const openSettingsButton = document.querySelector<HTMLButtonElement>("#composer-dictation-open-settings");
  assert.ok(openSettingsButton, "Open Microphone Settings button must be rendered");
  assert.equal(openSettingsButton.textContent, "Open Microphone Settings");
  openSettingsButton.click();
  assert.equal(getMicSettingsOpened(), 1);
});

test("should_omit_open_microphone_settings_button_when_host_callback_is_absent", async () => {
  const { control, dictateButton, noticeBar } = makeControlFixture({
    startDictation: async () => ({ outcome: "permissionDenied" }),
    openMicrophoneSettings: undefined,
  });

  dictateButton.click();
  await waitFor(() => !noticeBar.hidden && control.currentPhase === "idle", "permission denied notice");
  assert.equal(document.querySelector("#composer-dictation-open-settings"), null);
});

test("should_offer_one_click_whisper_install_and_transcribe_recorded_clip_once_ready", async () => {
  let installed = false;
  let progressCallback: ((progress: ModelDownloadProgress) => void) | null = null;
  let requestedHuggingfaceID = "";

  const { control, field, dictateButton, noticeBar } = makeControlFixture({
    transcribeWavBase64: async () => {
      if (!installed) {
        throw new TranscriptionFetchFailure("no_model", "Install a speech recognition model.");
      }
      return "Transcribed right after installing Whisper Base!";
    },
    followDownload: (huggingfaceID, onProgress) => {
      requestedHuggingfaceID = huggingfaceID;
      progressCallback = onProgress;
      return () => undefined;
    },
  });

  dictateButton.click();
  await waitFor(() => control.currentPhase === "recording", "recording started");
  dictateButton.click();
  await waitFor(() => !noticeBar.hidden && control.currentPhase === "idle", "missing model notice");

  const installButton = document.querySelector<HTMLButtonElement>("#composer-dictation-install")!;
  assert.ok(installButton);
  installButton.click();
  assert.equal(requestedHuggingfaceID, "openai/whisper-base");
  assert.ok(progressCallback);

  (progressCallback as (progress: ModelDownloadProgress) => void)({
    phase: ModelDownloadPhase.DOWNLOADING,
    bytesCompleted: 145_000_000,
    bytesTotal: 290_000_000,
    secondsLeft: 4,
    placeInLine: null,
  });
  installed = true;
  (progressCallback as (progress: ModelDownloadProgress) => void)({
    phase: ModelDownloadPhase.READY,
    bytesCompleted: 290_000_000,
    bytesTotal: 290_000_000,
    secondsLeft: null,
    placeInLine: null,
  });

  await waitFor(
    () => field.value === "Transcribed right after installing Whisper Base!",
    "deferred clip transcribed after model install",
  );
  assert.equal(noticeBar.hidden, true);
});

test("should_detect_installed_transcription_model_and_post_multipart_wav_to_transcriptions_endpoint", async () => {
  const originalFetch = globalThis.fetch;
  let postedUrl = "";
  let postedBody: unknown = null;
  let returnMissingModel = false;

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = String(input);
    if (url.endsWith("/v1/models")) {
      return new Response(
        JSON.stringify({
          data: returnMissingModel
            ? [{ id: "qwen4", supported_endpoints: ["/v1/chat/completions"] }]
            : [{ id: "whisper-base", supported_endpoints: ["/v1/audio/transcriptions"] }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    postedUrl = url;
    postedBody = init?.body ?? null;
    if (returnMissingModel) {
      return new Response(
        JSON.stringify({
          error: { code: "transcription_model_not_installed", message: "no model installed" },
        }),
        { status: 404, headers: { "content-type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ text: "  Hello from Whisper  " }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  try {
    const client = new TranscriptionClient("http://127.0.0.1:6733");
    assert.equal(await client.hasInstalledTranscriptionModel(), true);
    const text = await client.transcribeWavBase64(btoa("RIFFWAVE"));
    assert.equal(text, "Hello from Whisper");
    assert.equal(postedUrl, "http://127.0.0.1:6733/v1/audio/transcriptions");
    assert.ok(postedBody instanceof FormData);

    returnMissingModel = true;
    assert.equal(await client.hasInstalledTranscriptionModel(), false);
    await assert.rejects(
      () => client.transcribeWavBase64(btoa("RIFFWAVE")),
      (error: unknown) => error instanceof TranscriptionFetchFailure && error.kind === "no_model",
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("should_keep_pulse_dot_dom_node_intact_on_timer_ticks_and_cancel_late_mic_start", async () => {
  installDom();
  const composerElement = document.getElementById("composer")!;
  const field = document.getElementById("composer-input") as HTMLTextAreaElement;
  let resolveStart: ((result: { outcome: "started" }) => void) | null = null;
  let cancelCount = 0;
  let currentTimeMs = 1_000;

  const control = new ComposerDictationControl({
    composerElement,
    field,
    startDictation: () =>
      new Promise((resolve) => {
        resolveStart = resolve;
      }),
    stopDictation: async () => ({ outcome: "empty" }),
    cancelDictation: async () => {
      cancelCount += 1;
    },
    transcribeWavBase64: async () => "",
    openModelsPage: () => undefined,
    now: () => currentTimeMs,
  });

  const dictateButton = document.getElementById("composer-dictate") as HTMLButtonElement;
  // Cancel while starting: late `started` resolution must immediately cancel host mic capture.
  dictateButton.click();
  assert.equal(control.currentPhase, "starting");
  await control.cancelRecording();
  assert.equal(control.currentPhase, "idle");
  assert.equal(cancelCount, 1);
  resolveStart?.({ outcome: "started" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(cancelCount, 2, "late startDictation resolution after cancel triggers host cancelDictation");

  // Recording timer ticks must update textContent without replacing the pulse dot DOM node.
  resolveStart = null;
  dictateButton.click();
  resolveStart?.({ outcome: "started" });
  await waitFor(() => control.currentPhase === "recording", "entered recording phase");
  const initialPulseDot = dictateButton.querySelector(".composer__dictate-dot");
  assert.ok(initialPulseDot, "pulse dot mounted");
  currentTimeMs = 3_200;
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.equal(dictateButton.querySelector(".composer__dictate-dot"), initialPulseDot, "pulse dot node stays stable across timer ticks");
  assert.equal(dictateButton.querySelector('[data-testid="composer-dictate-timer"]')?.textContent, "0:02");

  control.dispose();
});
