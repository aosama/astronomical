import assert from "node:assert/strict";
import { test } from "node:test";
import { ModelDownloadPhase } from "../src/astro/ModelDownload";
import type { ModelDownloadProgress } from "../src/astro/ModelDownload";
import { assembleSystemInstructions } from "../src/chat/ConversationTuning";
import type { DictationStartResult, VoiceSessionEvent } from "../src/bridge/SessionBridge";
import type {
  SpeechAudioBuffer,
  SpeechAudioContext,
  SpeechAudioSource,
} from "../src/speech/SpeechAudioOutput";
import type { SpeechClient, SpeechPieceRequest } from "../src/speech/SpeechClient";
import {
  splitCompletedMarkdownUnits,
  StreamingSentenceSpeaker,
} from "../src/speech/StreamingSentenceSpeaker";
import { VoiceConversationController } from "../src/speech/VoiceConversationController";
import {
  DEFAULT_VOICE_HUGGINGFACE_ID,
  VOICE_TURN_GUIDANCE,
  VoiceTurnHookState,
} from "../src/speech/VoiceTurnGuidance";
import type { VoiceTurnCallbacks } from "../src/speech/VoiceTurnGuidance";
import { DEFAULT_DICTATION_HUGGINGFACE_ID } from "../src/speech/TranscriptionClient";
import { installDom, waitFor } from "./support/dom";

interface FakeAudioController {
  readonly context: SpeechAudioContext;
  readonly startedSources: SpeechAudioSource[];
  readonly stoppedCount: () => number;
  readonly resumeCount: () => number;
  finishAllPlaying: () => void;
}

function makeFakeAudioContext(autoFinish = false): FakeAudioController {
  const startedSources: SpeechAudioSource[] = [];
  let stoppedSourceCount = 0;
  let resumeCallCount = 0;
  let state = "suspended";

  const context: SpeechAudioContext = {
    currentTime: 0,
    get state() {
      return state;
    },
    destination: {},
    async resume() {
      resumeCallCount += 1;
      state = "running";
    },
    async suspend() {
      state = "suspended";
    },
    async decodeAudioData(): Promise<SpeechAudioBuffer> {
      return { duration: 0.25 };
    },
    createBufferSource(): SpeechAudioSource {
      const source: SpeechAudioSource = {
        buffer: null,
        onended: null,
        connect() {
          return {};
        },
        start() {
          startedSources.push(source);
          if (autoFinish) {
            queueMicrotask(() => {
              source.onended?.();
            });
          }
        },
        stop() {
          stoppedSourceCount += 1;
        },
      };
      return source;
    },
  };

  return {
    context,
    startedSources,
    stoppedCount: () => stoppedSourceCount,
    resumeCount: () => resumeCallCount,
    finishAllPlaying: () => {
      for (const source of [...startedSources]) {
        const callback = source.onended;
        source.onended = null;
        callback?.();
      }
    },
  };
}

function makeFakeSpeechClient(
  handler?: (request: SpeechPieceRequest) => Promise<ArrayBuffer>,
): { readonly client: SpeechClient; readonly requests: SpeechPieceRequest[] } {
  const requests: SpeechPieceRequest[] = [];
  const client = {
    async fetchSpokenPiece(request: SpeechPieceRequest): Promise<ArrayBuffer> {
      requests.push(request);
      if (handler !== undefined) {
        return handler(request);
      }
      return new ArrayBuffer(16);
    },
  } as unknown as SpeechClient;
  return { client, requests };
}

function makeVoiceFixture(overrides?: {
  hasInstalledTranscriptionModel?: () => Promise<boolean>;
  hasInstalledVoiceModel?: () => Promise<boolean>;
  transcribeWavBase64?: (audioBase64: string, signal?: AbortSignal) => Promise<string>;
  voiceSessionStart?: () => Promise<DictationStartResult>;
  speechHandler?: (request: SpeechPieceRequest) => Promise<ArrayBuffer>;
  autoFinishAudio?: boolean;
  followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
}) {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const voiceListeners = new Set<(event: VoiceSessionEvent) => void>();
  const { client: speechClient, requests: speechRequests } = makeFakeSpeechClient(
    overrides?.speechHandler,
  );
  const fakeAudio = makeFakeAudioContext(overrides?.autoFinishAudio ?? false);

  let stopSessionCount = 0;
  let stopChatCount = 0;
  let commitCount = 0;
  let micSettingsOpened = 0;
  let modelsOpened = 0;
  const mutedCalls: boolean[] = [];
  const speakingCalls: boolean[] = [];
  const sentTurns: Array<{ spokenText: string; callbacks: VoiceTurnCallbacks }> = [];

  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: overrides?.hasInstalledTranscriptionModel ?? (async () => true),
    hasInstalledVoiceModel: overrides?.hasInstalledVoiceModel ?? (async () => true),
    transcribeWavBase64: overrides?.transcribeWavBase64 ?? (async () => "Tell me a quick fact."),
    voiceSessionStart: overrides?.voiceSessionStart ?? (async () => ({ outcome: "started" })),
    voiceSessionStop: async () => {
      stopSessionCount += 1;
    },
    voiceSessionSetMuted: async (muted) => {
      mutedCalls.push(muted);
    },
    voiceSessionSetAssistantSpeaking: async (speaking) => {
      speakingCalls.push(speaking);
    },
    voiceSessionCommitUtterance: async () => {
      commitCount += 1;
    },
    subscribeVoiceEvents: (listener) => {
      voiceListeners.add(listener);
      return () => voiceListeners.delete(listener);
    },
    sendVoiceTurn: (spokenText, callbacks) => {
      sentTurns.push({ spokenText, callbacks });
      return true;
    },
    stopChatStream: async () => {
      stopChatCount += 1;
    },
    openMicrophoneSettings: () => {
      micSettingsOpened += 1;
    },
    followDownload: overrides?.followDownload,
    openModelsPage: () => {
      modelsOpened += 1;
    },
    createAudioContext: () => fakeAudio.context,
  });

  const emitVoiceEvent = (event: VoiceSessionEvent): void => {
    for (const listener of voiceListeners) {
      listener(event);
    }
  };

  return {
    controller,
    fakeAudio,
    speechRequests,
    sentTurns,
    mutedCalls,
    speakingCalls,
    emitVoiceEvent,
    triggerButton: document.querySelector<HTMLButtonElement>("#composer-voice-mode")!,
    toolbar: document.querySelector<HTMLElement>("#voice-conversation-bar")!,
    statusBadge: document.querySelector<HTMLElement>("#voice-bar-status")!,
    muteButton: document.querySelector<HTMLButtonElement>("#voice-bar-mute")!,
    sendNowButton: document.querySelector<HTMLButtonElement>("#voice-bar-send-now")!,
    endButton: document.querySelector<HTMLButtonElement>("#voice-bar-end")!,
    noticeBar: document.querySelector<HTMLElement>("#voice-mode-notice")!,
    noticeText: document.querySelector<HTMLElement>('[data-testid="voice-mode-notice-text"]')!,
    getStopSessionCount: () => stopSessionCount,
    getStopChatCount: () => stopChatCount,
    getCommitCount: () => commitCount,
    getMicSettingsOpened: () => micSettingsOpened,
    getModelsOpened: () => modelsOpened,
  };
}

test("should_stream_completed_sentences_in_order_and_hold_unclosed_code_fences_without_speaking_code", () => {
  const firstSplit = splitCompletedMarkdownUnits(
    "Here is a quick explanation of the function.\n```ts\nconst secret = 42;\nconsole.log(secret);",
    false,
  );
  assert.deepEqual(firstSplit.units, ["Here is a quick explanation of the function."]);
  assert.match(firstSplit.remainder, /^```ts/);

  const closedSplit = splitCompletedMarkdownUnits(
    `${firstSplit.remainder}\n\`\`\`\nThat finishes the setup cleanly. `,
    false,
  );
  assert.deepEqual(closedSplit.units, ["That finishes the setup cleanly."]);
  assert.equal(closedSplit.remainder.trim(), "");
});

test("should_strip_tables_math_and_urls_and_coalesce_short_opening_fragments", async () => {
  const { client, requests } = makeFakeSpeechClient();
  const fakeAudio = makeFakeAudioContext(true);
  const speakingTransitions: boolean[] = [];
  const speaker = new StreamingSentenceSpeaker({
    speechClient: client,
    getVoiceChoice: () => null,
    createAudioContext: () => fakeAudio.context,
    onSpeakingChanged: (speaking) => speakingTransitions.push(speaking),
  });

  speaker.wakeFromUserGesture();
  speaker.beginTurn();
  speaker.pushMarkdownDelta("Sure. ");
  assert.equal(requests.length, 0, "short opening fragment waits to merge with the next sentence");

  speaker.pushMarkdownDelta(
    "Here is the answer with $$E = mc^2$$ omitted cleanly.\n| Col A | Col B |\n|---|---|\n| 1 | 2 |\nCheck https://example.com/docs/path for reference. ",
  );
  await speaker.finishTurn();

  assert.equal(requests.length, 2);
  assert.match(requests[0]!.text, /^Sure\. Here is the answer/);
  assert.doesNotMatch(requests[0]!.text, /mc\^2|Col A/);
  assert.doesNotMatch(requests[1]!.text, /https:\/\//);
  assert.equal(requests[0]!.seed, requests[1]!.seed, "every piece in one turn shares one voice seed");
  assert.deepEqual(speakingTransitions, [true, false]);
});

test("should_resolve_finish_turn_immediately_when_reply_has_only_code_blocks", async () => {
  const { client, requests } = makeFakeSpeechClient();
  const fakeAudio = makeFakeAudioContext(true);
  const speaker = new StreamingSentenceSpeaker({
    speechClient: client,
    getVoiceChoice: () => null,
    createAudioContext: () => fakeAudio.context,
    onSpeakingChanged: () => undefined,
  });

  speaker.beginTurn();
  speaker.pushMarkdownDelta("```python\nprint('hello')\n```");
  await speaker.finishTurn();
  assert.equal(requests.length, 0);
});

test("should_abort_in_flight_tts_fetch_and_silence_audio_on_interrupt", async () => {
  let observedAbort = false;
  const { client } = makeFakeSpeechClient(
    (request) =>
      new Promise<ArrayBuffer>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          observedAbort = true;
          reject(new DOMException("Aborted", "AbortError"));
        });
      }),
  );
  const fakeAudio = makeFakeAudioContext(false);
  const speaker = new StreamingSentenceSpeaker({
    speechClient: client,
    getVoiceChoice: () => null,
    createAudioContext: () => fakeAudio.context,
    onSpeakingChanged: () => undefined,
  });

  speaker.wakeFromUserGesture();
  speaker.beginTurn();
  speaker.pushMarkdownDelta("This sentence is long enough to trigger an immediate speech fetch. ");
  await waitFor(() => true, "microtask");
  speaker.interrupt();

  assert.equal(observedAbort, true);
  await speaker.finishTurn();
});

test("should_run_full_voice_loop_from_utterance_through_stt_llm_with_voice_guidance_to_tts_and_return_to_listening", async () => {
  const fixture = makeVoiceFixture({ autoFinishAudio: false });

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening phase");
  assert.equal(fixture.toolbar.hidden, false);
  assert.equal(fixture.statusBadge.textContent, "Listening");
  assert.equal(fixture.fakeAudio.resumeCount() >= 1, true);

  fixture.emitVoiceEvent({
    type: "utterance",
    audioBase64: btoa("RIFF"),
    mimeType: "audio/wav",
    durationMilliseconds: 850,
  });
  await waitFor(() => fixture.sentTurns.length === 1, "voice turn sent");
  assert.equal(fixture.controller.currentPhase, "thinking");
  assert.equal(fixture.statusBadge.textContent, "Thinking…");
  assert.equal(
    fixture.speakingCalls.at(-1),
    true,
    "barge-in threshold protects active Thinking phase while reasoning models think",
  );
  assert.equal(fixture.sentTurns[0]!.spokenText, "Tell me a quick fact.");
  assert.equal(fixture.sentTurns[0]!.callbacks.turnInstructions, VOICE_TURN_GUIDANCE);

  fixture.sentTurns[0]!.callbacks.onAssistantTextDelta(
    "Octopuses have three hearts and blue copper-based blood. ",
  );
  await waitFor(() => fixture.controller.currentPhase === "speaking", "speaking phase");
  assert.equal(fixture.statusBadge.textContent, "Speaking");
  assert.equal(fixture.speakingCalls.at(-1), true);

  fixture.sentTurns[0]!.callbacks.onTurnSettled(true);
  fixture.fakeAudio.finishAllPlaying();
  await waitFor(() => fixture.controller.currentPhase === "listening", "returned to listening");
  assert.equal(fixture.speakingCalls.at(-1), false);
  assert.equal(fixture.statusBadge.textContent, "Listening");

  fixture.controller.dispose();
});

test("should_show_permission_denied_notice_with_open_microphone_settings_action", async () => {
  const fixture = makeVoiceFixture({
    voiceSessionStart: async () => ({ outcome: "permissionDenied" }),
  });

  fixture.triggerButton.click();
  await waitFor(() => fixture.noticeBar.hidden === false, "permission denied notice");
  assert.equal(fixture.controller.currentPhase, "idle");
  assert.equal(fixture.toolbar.hidden, true);
  assert.match(fixture.noticeText.textContent ?? "", /Microphone access is turned off/i);

  const openSettingsButton = document.querySelector<HTMLButtonElement>("#voice-mode-open-settings");
  assert.ok(openSettingsButton);
  openSettingsButton.click();
  assert.equal(fixture.getMicSettingsOpened(), 1);
  fixture.controller.dispose();
});

test("should_show_install_whisper_notice_when_transcription_model_is_missing_and_track_download", async () => {
  let requestedDownloadID = "";
  let emitProgress: ((progress: ModelDownloadProgress) => void) | null = null;
  const fixture = makeVoiceFixture({
    hasInstalledTranscriptionModel: async () => false,
    followDownload: (huggingfaceID, onProgress) => {
      requestedDownloadID = huggingfaceID;
      emitProgress = onProgress;
      return () => undefined;
    },
  });

  fixture.triggerButton.click();
  await waitFor(() => fixture.noticeBar.hidden === false, "missing STT notice");
  assert.equal(fixture.controller.currentPhase, "idle");
  assert.match(fixture.noticeText.textContent ?? "", /speech recognition model/i);

  const installButton = document.querySelector<HTMLButtonElement>("#voice-mode-install-model")!;
  assert.ok(installButton);
  installButton.click();
  assert.equal(requestedDownloadID, DEFAULT_DICTATION_HUGGINGFACE_ID);
  assert.equal(installButton.disabled, true);

  emitProgress!({
    huggingfaceID: DEFAULT_DICTATION_HUGGINGFACE_ID,
    phase: ModelDownloadPhase.DOWNLOADING,
    bytesCompleted: 50,
    bytesTotal: 100,
    error: "",
  });
  assert.match(fixture.noticeText.textContent ?? "", /50%/);

  emitProgress!({
    huggingfaceID: DEFAULT_DICTATION_HUGGINGFACE_ID,
    phase: ModelDownloadPhase.READY,
    bytesCompleted: 100,
    bytesTotal: 100,
    error: "",
  });
  assert.match(fixture.noticeText.textContent ?? "", /is ready/i);
  fixture.controller.dispose();
});

test("should_show_install_kokoro_notice_when_voice_model_is_missing", async () => {
  let requestedDownloadID = "";
  const fixture = makeVoiceFixture({
    hasInstalledVoiceModel: async () => false,
    followDownload: (huggingfaceID) => {
      requestedDownloadID = huggingfaceID;
      return () => undefined;
    },
  });

  fixture.triggerButton.click();
  await waitFor(() => fixture.noticeBar.hidden === false, "missing TTS notice");
  assert.equal(fixture.controller.currentPhase, "idle");
  assert.match(fixture.noticeText.textContent ?? "", /voice model/i);

  document.querySelector<HTMLButtonElement>("#voice-mode-install-model")!.click();
  assert.equal(requestedDownloadID, DEFAULT_VOICE_HUGGINGFACE_ID);
  fixture.controller.dispose();
});

test("should_ignore_empty_transcription_and_return_to_listening_without_sending_to_llm", async () => {
  const fixture = makeVoiceFixture({
    transcribeWavBase64: async () => "   ",
  });

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening");

  fixture.emitVoiceEvent({
    type: "utterance",
    audioBase64: btoa("RIFF"),
    mimeType: "audio/wav",
    durationMilliseconds: 300,
  });
  await waitFor(() => fixture.controller.currentPhase === "listening", "returned to listening");
  assert.equal(fixture.sentTurns.length, 0);
  assert.equal(fixture.noticeBar.hidden, true);
  assert.deepEqual(fixture.speakingCalls, [true, false]);
  fixture.controller.dispose();
});

test("should_interrupt_tts_and_llm_immediately_on_barge_in_and_notify_host_assistant_not_speaking", async () => {
  const fixture = makeVoiceFixture({ autoFinishAudio: false });

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening");

  fixture.emitVoiceEvent({
    type: "utterance",
    audioBase64: btoa("RIFF"),
    mimeType: "audio/wav",
    durationMilliseconds: 700,
  });
  await waitFor(() => fixture.sentTurns.length === 1, "turn sent");
  fixture.sentTurns[0]!.callbacks.onAssistantTextDelta(
    "This is a longer spoken reply that the user will interrupt mid sentence. ",
  );
  await waitFor(() => fixture.controller.currentPhase === "speaking", "speaking");

  fixture.emitVoiceEvent({ type: "bargeIn" });
  assert.equal(fixture.controller.currentPhase, "listening");
  assert.equal(fixture.getStopChatCount() >= 1, true);
  assert.equal(fixture.fakeAudio.stoppedCount() >= 1, true);
  assert.equal(fixture.speakingCalls.at(-1), false);
  fixture.controller.dispose();
});

test("should_toggle_mute_with_stable_aria_label_and_aria_pressed_and_commit_utterance_on_send_now", async () => {
  const fixture = makeVoiceFixture();

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening");

  // One-shot buttons must not carry aria-pressed; Mute carries stable aria-label + aria-pressed.
  assert.equal(fixture.muteButton.getAttribute("aria-label"), "Mute microphone");
  assert.equal(fixture.muteButton.getAttribute("aria-pressed"), "false");
  assert.equal(fixture.sendNowButton.hasAttribute("aria-pressed"), false);
  assert.equal(fixture.endButton.hasAttribute("aria-pressed"), false);

  fixture.sendNowButton.click();
  assert.equal(fixture.getCommitCount(), 1);

  fixture.muteButton.click();
  assert.equal(fixture.controller.currentPhase, "muted");
  assert.equal(fixture.muteButton.getAttribute("aria-label"), "Mute microphone");
  assert.equal(fixture.muteButton.getAttribute("aria-pressed"), "true");
  assert.equal(fixture.sendNowButton.disabled, true);
  assert.deepEqual(fixture.mutedCalls, [true]);

  fixture.muteButton.click();
  assert.equal(fixture.controller.currentPhase, "listening");
  assert.equal(fixture.muteButton.getAttribute("aria-pressed"), "false");
  assert.deepEqual(fixture.mutedCalls, [true, false]);
  fixture.controller.dispose();
});

test("should_stop_voice_mode_on_escape_key_and_when_switching_existing_conversation_but_not_on_first_turn_session_creation", async () => {
  const fixture = makeVoiceFixture();

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening");

  // First turn in a new chat transitions activeSessionID from null -> id; Voice Mode stays active.
  fixture.controller.syncActiveSessionID("session-1");
  assert.equal(fixture.controller.currentPhase, "listening");

  // Switching to a different existing conversation cleanly stops Voice Mode.
  fixture.controller.syncActiveSessionID("session-2");
  await waitFor(() => fixture.controller.currentPhase === "idle", "stopped on session switch");
  assert.equal(fixture.getStopSessionCount(), 1);

  // Restart and verify Escape stops Voice Mode cleanly.
  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "restarted");
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  await waitFor(() => fixture.controller.currentPhase === "idle", "stopped on Escape");
  assert.equal(fixture.getStopSessionCount(), 2);
  fixture.controller.dispose();
});

test("should_keep_typed_send_turns_free_of_voice_turn_guidance", () => {
  const typedInstructions = assembleSystemInstructions("Base system prompt.", "Be helpful.", "");
  assert.doesNotMatch(typedInstructions, /live Voice Mode/);

  const voiceInstructions = assembleSystemInstructions(
    "Base system prompt.",
    "Be helpful.",
    "",
    VOICE_TURN_GUIDANCE,
  );
  assert.match(voiceInstructions, /live Voice Mode/);

  const hook = new VoiceTurnHookState();
  const receivedTextDeltas: string[] = [];
  let settledCount = 0;
  hook.armForNextTurn({
    turnInstructions: VOICE_TURN_GUIDANCE,
    onAssistantTextDelta: (delta) => receivedTextDeltas.push(delta),
    onTurnSettled: () => {
      settledCount += 1;
    },
  });
  const firstActive = hook.activatePending();
  assert.equal(firstActive?.turnInstructions, VOICE_TURN_GUIDANCE);
  hook.forwardAssistantText("Hello");
  hook.settleActive(true);
  // A subsequent typed turn activates null and forwards nothing to the prior voice hook.
  const nextTyped = hook.activatePending();
  assert.equal(nextTyped, null);
  hook.forwardAssistantText("Typed turn text");
  assert.deepEqual(receivedTextDeltas, ["Hello"]);
  assert.equal(settledCount, 1);
});

test("should_hold_barge_in_guard_without_false_dip_on_interrupting_utterance_and_revert_speaking_to_thinking_on_mid_stream_tts_error", async () => {
  let callIndex = 0;
  const fixture = makeVoiceFixture({
    autoFinishAudio: false,
    speechHandler: async () => {
      callIndex += 1;
      if (callIndex === 2) {
        throw new Error("synthesis failed mid-stream");
      }
      return new ArrayBuffer(16);
    },
  });

  fixture.triggerButton.click();
  await waitFor(() => fixture.controller.currentPhase === "listening", "listening");

  fixture.emitVoiceEvent({
    type: "utterance",
    audioBase64: btoa("RIFF"),
    mimeType: "audio/wav",
    durationMilliseconds: 600,
  });
  await waitFor(() => fixture.sentTurns.length === 1, "turn 1 sent");
  fixture.sentTurns[0]!.callbacks.onAssistantTextDelta(
    "Sentence one starts playback while the reasoning model is still generating. ",
  );
  await waitFor(() => fixture.controller.currentPhase === "speaking", "turn 1 speaking");

  // Interrupting utterance during "speaking" must keep the host guard true without a false -> true dip.
  fixture.emitVoiceEvent({
    type: "utterance",
    audioBase64: btoa("RIFF"),
    mimeType: "audio/wav",
    durationMilliseconds: 600,
  });
  await waitFor(() => fixture.sentTurns.length === 2, "turn 2 sent");
  assert.deepEqual(fixture.speakingCalls, [true]);

  // Turn 2 Sentence 1 fails TTS mid-stream (callIndex === 2) before onTurnSettled: phase stays "thinking" and guard stays armed.
  fixture.sentTurns[1]!.callbacks.onAssistantTextDelta(
    "Second turn sentence fails synthesis while LLM stream is still active. ",
  );
  await new Promise((resolve) => setTimeout(resolve, 15));
  assert.equal(fixture.controller.currentPhase, "thinking");
  assert.deepEqual(fixture.speakingCalls, [true]);

  // Turn settlement releases the barge-in guard cleanly back to [true, false].
  fixture.sentTurns[1]!.callbacks.onTurnSettled(false);
  assert.equal(fixture.controller.currentPhase, "listening");
  assert.deepEqual(fixture.speakingCalls, [true, false]);
  fixture.controller.dispose();
});
