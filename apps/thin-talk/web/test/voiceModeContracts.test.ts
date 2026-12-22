import assert from "node:assert/strict";
import { test } from "node:test";
import { AppConfig } from "../src/boot/AppConfig";
import { ChatController } from "../src/chat/ChatController";
import type { ChatStreamRequest, ChatStreamer } from "../src/chat/ChatStreamer";
import { DaemonClient } from "../src/daemon/DaemonClient";
import { HostChannel } from "../src/bridge/HostChannel";
import { ImageModelDirectory } from "../src/models/ImageModelDirectory";
import { ImageModelSelection } from "../src/models/ImageModelSelection";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import { stopPreviewVoiceSession } from "../src/preview/previewVoiceSession";
import { SessionBridge } from "../src/bridge/SessionBridge";
import type { DictationStartResult, VoiceSessionEvent } from "../src/bridge/SessionBridge";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";
import { SessionStore } from "../src/chat/SessionStore";
import type {
  SpeechAudioBuffer,
  SpeechAudioContext,
  SpeechAudioSource,
} from "../src/speech/SpeechAudioOutput";
import type { SpeechClient, SpeechPieceRequest } from "../src/speech/SpeechClient";
import { SpeechFetchFailure } from "../src/speech/SpeechFetchFailure";
import { SpeechFetchFailureKind } from "../src/speech/SpeechFetchFailureKind";
import { splitCompletedMarkdownUnits } from "../src/speech/StreamingMarkdownSentences";
import { StreamingSentenceSpeaker } from "../src/speech/StreamingSentenceSpeaker";
import { VoiceChoice } from "../src/speech/VoiceChoice";
import { VoiceConversationController } from "../src/speech/VoiceConversationController";
import { VOICE_TURN_GUIDANCE } from "../src/speech/VoiceTurnGuidance";
import { assertFocusOn, installDom, waitFor } from "./support/dom";
import { FakeDaemon } from "./support/fakeDaemon";
import { FakeSessionHost } from "./support/fakeHost";
import { DAEMON_BASE_URL } from "./support/journey";

function makeAudioContextSpy(): {
  readonly context: SpeechAudioContext;
  readonly stoppedCount: () => number;
  readonly suspendCount: () => number;
} {
  let stopped = 0;
  let suspended = 0;
  const context: SpeechAudioContext = {
    currentTime: 0,
    state: "running",
    destination: {},
    async resume() {
      return;
    },
    async suspend() {
      suspended += 1;
    },
    async decodeAudioData(): Promise<SpeechAudioBuffer> {
      return { duration: 1.0 };
    },
    createBufferSource(): SpeechAudioSource {
      return {
        buffer: null,
        onended: null,
        connect() {
          return {};
        },
        start() {
          return;
        },
        stop() {
          stopped += 1;
        },
      };
    },
  };
  return {
    context,
    stoppedCount: () => stopped,
    suspendCount: () => suspended,
  };
}

test("should_resolve_finish_turn_without_hanging_when_audio_context_creation_fails", async () => {
  let fetchCalls = 0;
  const unavailableReasons: string[] = [];
  const speechClient = {
    async fetchSpokenPiece(): Promise<ArrayBuffer> {
      fetchCalls += 1;
      return new ArrayBuffer(16);
    },
    async listVoiceModels(): Promise<string[]> {
      return [];
    },
  } as unknown as SpeechClient;

  const speaker = new StreamingSentenceSpeaker({
    speechClient,
    getVoiceChoice: () => null,
    createAudioContext: () => {
      throw new Error("this page has no Web Audio");
    },
    onSpeakingChanged: () => undefined,
    onVoiceUnavailable: (reason) => unavailableReasons.push(reason),
  });

  speaker.beginTurn();
  speaker.pushMarkdownDelta("This sentence would otherwise queue into a null audio context. ");
  await speaker.finishTurn();

  assert.equal(fetchCalls, 0);
  assert.deepEqual(unavailableReasons, ["failed"]);
});

test("should_resolve_ambiguous_voice_model_preferring_kokoro_and_stick_to_default_after_chosen_voice_refusal", async () => {
  const seenModels: Array<string | null> = [];
  let fetchCount = 0;
  const audio = makeAudioContextSpy();
  const speechClient = {
    async fetchSpokenPiece(request: SpeechPieceRequest): Promise<ArrayBuffer> {
      fetchCount += 1;
      seenModels.push(request.model);
      if (request.model === "removed-model") {
        throw new SpeechFetchFailure(SpeechFetchFailureKind.CHOSEN_VOICE_UNAVAILABLE, "removed");
      }
      if (request.model === null) {
        throw new SpeechFetchFailure(SpeechFetchFailureKind.AMBIGUOUS_VOICE, "multiple voice models");
      }
      return new ArrayBuffer(8);
    },
    async listVoiceModels(): Promise<string[]> {
      return ["mlx-community/phonon-v1", "mlx-community/Kokoro-82M-bf16"];
    },
  } as unknown as SpeechClient;

  const speaker = new StreamingSentenceSpeaker({
    speechClient,
    getVoiceChoice: () => new VoiceChoice({ voiceModelID: "removed-model", voiceName: "af_heart" }),
    createAudioContext: () => audio.context,
    onSpeakingChanged: () => undefined,
  });

  speaker.beginTurn();
  speaker.pushMarkdownDelta("First complete sentence long enough to synthesize immediately. ");
  speaker.pushMarkdownDelta("Second complete sentence reuses resolved Kokoro directly. ");
  await waitFor(() => fetchCount >= 4, "both sentences fetched with fallback resolution");
  speaker.interrupt();

  assert.deepEqual(seenModels, [
    "removed-model",
    null,
    "mlx-community/Kokoro-82M-bf16",
    "mlx-community/Kokoro-82M-bf16",
  ]);
});

test("should_silence_playing_audio_and_halt_subsequent_fetches_on_mid_turn_tts_error", async () => {
  let fetchCount = 0;
  const speakingChanges: boolean[] = [];
  const unavailableEvents: string[] = [];
  const audio = makeAudioContextSpy();
  const speechClient = {
    async fetchSpokenPiece(): Promise<ArrayBuffer> {
      fetchCount += 1;
      if (fetchCount === 1) {
        return new ArrayBuffer(16);
      }
      throw new SpeechFetchFailure(SpeechFetchFailureKind.FAILED, "engine error");
    },
    async listVoiceModels(): Promise<string[]> {
      return [];
    },
  } as unknown as SpeechClient;

  const speaker = new StreamingSentenceSpeaker({
    speechClient,
    getVoiceChoice: () => null,
    createAudioContext: () => audio.context,
    onSpeakingChanged: (speaking) => speakingChanges.push(speaking),
    onVoiceUnavailable: (reason) => unavailableEvents.push(reason),
  });

  speaker.beginTurn();
  speaker.pushMarkdownDelta(
    "First sentence is long enough to schedule audio playback right away. ",
  );
  await waitFor(() => speakingChanges.includes(true), "first sentence started playing");

  speaker.pushMarkdownDelta("Second sentence triggers a mid-turn synthesis failure. ");
  await speaker.finishTurn();
  // Later deltas in the same failed turn must be ignored instead of firing more fetches.
  speaker.pushMarkdownDelta("Third sentence after failure should never fetch. ");

  assert.equal(fetchCount, 2);
  assert.equal(audio.stoppedCount() >= 1, true);
  assert.equal(audio.suspendCount() >= 1, true);
  assert.deepEqual(speakingChanges, [true, false]);
  assert.deepEqual(unavailableEvents, ["failed"]);
});

test("should_hold_multiline_display_math_and_preserve_numbered_list_items_and_chunk_overlong_sentences", async () => {
  const mathHeld = splitCompletedMarkdownUnits(
    "Consider the identity below.\n$$\nx = 1.0 + 2.0\n",
    false,
  );
  assert.deepEqual(mathHeld.units, ["Consider the identity below."]);
  assert.match(mathHeld.remainder, /^\$\$/);

  const mathClosed = splitCompletedMarkdownUnits(
    `${mathHeld.remainder}$$\nNow we continue clearly. `,
    false,
  );
  assert.deepEqual(mathClosed.units, ["Now we continue clearly."]);

  const listSplit = splitCompletedMarkdownUnits("1. First item\n2. Second item ", false);
  assert.equal(listSplit.units.length, 0, "numbered list markers do not split standalone digits");

  const fetchedTexts: string[] = [];
  const speechClient = {
    async fetchSpokenPiece(request: SpeechPieceRequest): Promise<ArrayBuffer> {
      fetchedTexts.push(request.text);
      return new ArrayBuffer(8);
    },
    async listVoiceModels(): Promise<string[]> {
      return [];
    },
  } as unknown as SpeechClient;

  const speaker = new StreamingSentenceSpeaker({
    speechClient,
    getVoiceChoice: () => null,
    createAudioContext: () => makeAudioContextSpy().context,
    onSpeakingChanged: () => undefined,
  });
  speaker.beginTurn();
  const longSentence = `${"alpha beta gamma delta ".repeat(40).trim()}.`;
  speaker.pushMarkdownDelta(longSentence);
  const finishPromise = speaker.finishTurn();
  await waitFor(() => fetchedTexts.length >= 2, "chunked overlong sentence");
  speaker.interrupt();
  await finishPromise;
  assert.ok(fetchedTexts.every((piece) => piece.length <= 600));
});

test("should_not_tear_down_restarted_voice_session_when_prior_start_resolves_late", async () => {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const pendingStarts: Array<(outcome: DictationStartResult) => void> = [];
  let stopSessionCalls = 0;

  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient: { fetchSpokenPiece: async () => new ArrayBuffer(8), listVoiceModels: async () => [] } as unknown as SpeechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: async () => true,
    hasInstalledVoiceModel: async () => true,
    transcribeWavBase64: async () => "Hello",
    voiceSessionStart: () =>
      new Promise<DictationStartResult>((resolve) => {
        pendingStarts.push(resolve);
      }),
    voiceSessionStop: async () => {
      stopSessionCalls += 1;
    },
    voiceSessionSetMuted: async () => undefined,
    voiceSessionSetAssistantSpeaking: async () => undefined,
    voiceSessionCommitUtterance: async () => undefined,
    subscribeVoiceEvents: () => () => undefined,
    sendVoiceTurn: () => true,
    stopChatStream: async () => undefined,
    openModelsPage: () => undefined,
    createAudioContext: () => makeAudioContextSpy().context,
  });

  // Attempt 1 starts, user cancels, then immediately starts Attempt 2.
  void controller.start();
  await waitFor(() => pendingStarts.length === 1, "attempt 1 start pending");
  await controller.stop();
  assert.equal(stopSessionCalls, 1);

  void controller.start();
  await waitFor(() => pendingStarts.length === 2, "attempt 2 start pending");
  pendingStarts[1]!({ outcome: "started" });
  await waitFor(() => controller.currentPhase === "listening", "attempt 2 active");

  // Late resolution of Attempt 1 must NOT stop Attempt 2's active native session.
  pendingStarts[0]!({ outcome: "started" });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(controller.currentPhase, "listening");
  assert.equal(stopSessionCalls, 1);
  controller.dispose();
});

test("should_ignore_voice_events_during_starting_and_stop_chat_stream_on_empty_interrupting_utterance", async () => {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const listeners = new Set<(event: VoiceSessionEvent) => void>();
  let resolveStart: ((outcome: DictationStartResult) => void) | null = null;
  let stopChatCalls = 0;
  let transcribeCallIndex = 0;

  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient: { fetchSpokenPiece: async () => new ArrayBuffer(8), listVoiceModels: async () => [] } as unknown as SpeechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: async () => true,
    hasInstalledVoiceModel: async () => true,
    transcribeWavBase64: async () => {
      transcribeCallIndex += 1;
      return transcribeCallIndex === 1 ? "Explain memory pools" : "   ";
    },
    voiceSessionStart: () =>
      new Promise<DictationStartResult>((resolve) => {
        resolveStart = resolve;
      }),
    voiceSessionStop: async () => undefined,
    voiceSessionSetMuted: async () => undefined,
    voiceSessionSetAssistantSpeaking: async () => undefined,
    voiceSessionCommitUtterance: async () => undefined,
    subscribeVoiceEvents: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    sendVoiceTurn: () => true,
    stopChatStream: async () => {
      stopChatCalls += 1;
    },
    openModelsPage: () => undefined,
    createAudioContext: () => makeAudioContextSpy().context,
  });

  const emit = (event: VoiceSessionEvent): void => {
    listeners.forEach((listener) => listener(event));
  };

  void controller.start();
  await waitFor(() => resolveStart !== null, "waiting for start");
  // Premature utterance during "starting" must be ignored.
  emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 300 });
  assert.equal(controller.currentPhase, "starting");

  resolveStart!({ outcome: "started" });
  await waitFor(() => controller.currentPhase === "listening", "listening");

  // First utterance enters "thinking".
  emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 600 });
  await waitFor(() => controller.currentPhase === "thinking", "thinking");
  const stopCallsBeforeInterrupt = stopChatCalls;

  // Interrupting utterance that transcribes empty must still stop the active LLM stream.
  emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 200 });
  await waitFor(() => controller.currentPhase === "listening", "returned to listening after empty interrupt");
  assert.ok(stopChatCalls > stopCallsBeforeInterrupt, "active LLM stream was stopped");
  controller.dispose();
});

test("should_restore_focus_on_stop_keep_stable_trigger_aria_label_and_ignore_escape_when_modal_is_open", async () => {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient: { fetchSpokenPiece: async () => new ArrayBuffer(8), listVoiceModels: async () => [] } as unknown as SpeechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: async () => true,
    hasInstalledVoiceModel: async () => true,
    transcribeWavBase64: async () => "Hello",
    voiceSessionStart: async () => ({ outcome: "started" }),
    voiceSessionStop: async () => undefined,
    voiceSessionSetMuted: async () => undefined,
    voiceSessionSetAssistantSpeaking: async () => undefined,
    voiceSessionCommitUtterance: async () => undefined,
    subscribeVoiceEvents: () => () => undefined,
    sendVoiceTurn: () => true,
    stopChatStream: async () => undefined,
    openModelsPage: () => undefined,
    createAudioContext: () => makeAudioContextSpy().context,
  });

  const triggerButton = document.querySelector<HTMLButtonElement>("#composer-voice-mode")!;
  const endButton = document.querySelector<HTMLButtonElement>("#voice-bar-end")!;
  assert.equal(triggerButton.getAttribute("aria-label"), "Voice conversation");
  assert.equal(triggerButton.getAttribute("aria-pressed"), "false");

  triggerButton.click();
  await waitFor(() => controller.currentPhase === "listening", "listening");
  assert.equal(triggerButton.getAttribute("aria-label"), "Voice conversation");
  assert.equal(triggerButton.getAttribute("aria-pressed"), "true");

  // Open Settings overlay: Escape must NOT terminate Voice Mode while a modal is open.
  const settingsOverlay = document.querySelector<HTMLElement>("#settings")!;
  settingsOverlay.hidden = false;
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal(controller.currentPhase, "listening");
  settingsOverlay.hidden = true;

  // Activating End while focused inside the toolbar restores focus to #composer-voice-mode.
  endButton.focus();
  endButton.click();
  await waitFor(() => controller.currentPhase === "idle", "stopped");
  assertFocusOn(triggerButton, "focus restored to voice trigger button");
  controller.dispose();
});

test("should_parse_valid_voice_events_and_ignore_malformed_ones_and_default_empty_reason_in_session_bridge", async () => {
  installDom();
  const bridge = new SessionBridge((request) => {
    if (request.op === SessionBridgeOp.VOICE_SESSION_START) {
      queueMicrotask(() => {
        window.__thintalkBridge?.resolve(request.callId, { outcome: "unavailable", reason: "" });
      });
    }
  }, 1_000);

  const startOutcome = await bridge.voiceSessionStart();
  assert.deepEqual(startOutcome, {
    outcome: "unavailable",
    reason: "Could not start voice conversation.",
  });

  const receivedEvents: VoiceSessionEvent[] = [];
  bridge.subscribeVoiceEvents((event) => receivedEvents.push(event));

  // Malformed events are dropped safely.
  window.__thintalkVoiceEvents?.(null);
  window.__thintalkVoiceEvents?.({ type: "level", level: Number.NaN });
  window.__thintalkVoiceEvents?.({ type: "utterance", audioBase64: "" });
  window.__thintalkVoiceEvents?.({ type: "unknownEvent" });

  // Valid events clamp level and pass through intact.
  window.__thintalkVoiceEvents?.({ type: "level", level: 2.5 });
  window.__thintalkVoiceEvents?.({ type: "speechStarted" });
  window.__thintalkVoiceEvents?.({ type: "bargeIn" });
  window.__thintalkVoiceEvents?.({
    type: "utterance",
    audioBase64: "UklGRg==",
    mimeType: "audio/wav",
    durationMilliseconds: 750,
  });
  window.__thintalkVoiceEvents?.({ type: "ended", reason: "audio device removed" });

  assert.deepEqual(receivedEvents, [
    { type: "level", level: 1 },
    { type: "speechStarted" },
    { type: "bargeIn" },
    { type: "utterance", audioBase64: "UklGRg==", mimeType: "audio/wav", durationMilliseconds: 750 },
    { type: "ended", reason: "audio device removed" },
  ]);
});

test("should_guard_preview_voice_commit_when_muted_or_stopped_and_clean_up_on_stop", () => {
  installDom();
  const emitted: unknown[] = [];
  window.__thintalkVoiceEvents = (event) => emitted.push(event);
  const store = {
    listSessions: () => [],
    loadSession: () => null,
    saveSession: () => undefined,
    deleteSession: () => undefined,
    loadPreferences: () => ({}),
    savePreferences: () => undefined,
  };

  // Committing while stopped emits nothing.
  handleSessionCall(SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE, null, store);
  assert.equal(emitted.length, 0);

  const started = handleSessionCall(SessionBridgeOp.VOICE_SESSION_START, null, store);
  assert.deepEqual(started, { outcome: "started" });
  assert.equal(typeof window.__thintalkPreviewEmitVoiceEvent, "function");

  // Committing while muted emits no utterance (only mute level 0).
  handleSessionCall(SessionBridgeOp.VOICE_SESSION_SET_MUTED, { muted: true }, store);
  handleSessionCall(SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE, null, store);
  assert.equal(emitted.some((entry) => (entry as { type?: string }).type === "utterance"), false);

  // Unmuting and committing emits a valid WAV utterance.
  handleSessionCall(SessionBridgeOp.VOICE_SESSION_SET_MUTED, { muted: false }, store);
  handleSessionCall(SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE, null, store);
  assert.equal(emitted.some((entry) => (entry as { type?: string }).type === "utterance"), true);

  handleSessionCall(SessionBridgeOp.VOICE_SESSION_STOP, null, store);
  assert.equal(window.__thintalkPreviewEmitVoiceEvent, undefined);
  stopPreviewVoiceSession();
});

test("should_forward_voice_turn_guidance_only_on_send_voice_turn_and_never_on_typed_send_in_chat_controller", async () => {
  installDom();
  const capturedRequests: ChatStreamRequest[] = [];
  const host = new FakeSessionHost(
    (callId, payload) => window.__thintalkBridge?.resolve(callId, payload),
    (callId, message) => window.__thintalkBridge?.reject(callId, message),
  );
  host.install();
  new FakeDaemon({
    daemonBaseURL: DAEMON_BASE_URL,
    channel: "development",
    stateDirectory: "~/.astronomical-dev",
  }).install();
  const config = new AppConfig({
    daemonBaseURL: DAEMON_BASE_URL,
    expectedChannel: "development",
    expectedStateDirectory: "~/.astronomical-dev",
  });
  const channel = new HostChannel();
  const bridge = new SessionBridge((request) => channel.postSessionCall(request));
  const daemonClient = new DaemonClient(config);
  const streamer: ChatStreamer = {
    stallTimeoutMilliseconds: 30_000,
    queueUserMessage() {
      return false;
    },
    async streamChat(request: ChatStreamRequest): Promise<void> {
      capturedRequests.push(request);
      request.onReasoning("hidden chain of thought");
      request.onText("Spoken reply.");
    },
  };

  const chatController = new ChatController({
    client: daemonClient,
    streamer,
    bridge,
    store: new SessionStore(bridge),
    imageModelDirectory: new ImageModelDirectory(daemonClient),
    imageModelSelection: new ImageModelSelection(),
  });
  await chatController.load();

  const forwardedDeltas: string[] = [];
  let settledNormally: boolean | null = null;
  const voiceAccepted = chatController.sendVoiceTurn("Hi from voice mode", {
    turnInstructions: VOICE_TURN_GUIDANCE,
    onAssistantTextDelta: (delta) => forwardedDeltas.push(delta),
    onTurnSettled: (completed) => {
      settledNormally = completed;
    },
  });
  assert.equal(voiceAccepted, true);
  await waitFor(() => settledNormally === true, "voice turn settled");
  assert.equal(capturedRequests[0]?.turnInstructions, VOICE_TURN_GUIDANCE);
  assert.deepEqual(forwardedDeltas, ["Spoken reply."]);

  // Subsequent typed send must NOT inherit VOICE_TURN_GUIDANCE or forward to voice callbacks.
  const typedAccepted = chatController.send("Hi from keyboard");
  assert.equal(typedAccepted, true);
  await waitFor(() => capturedRequests.length === 2, "typed turn streamed");
  assert.equal(capturedRequests[1]?.turnInstructions, undefined);
  assert.deepEqual(forwardedDeltas, ["Spoken reply."]);
});

function makeKeepAliveVoiceRig() {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const listeners = new Set<(event: VoiceSessionEvent) => void>();
  const sentTurns: Array<{
    callbacks: {
      onAssistantTextDelta: (markdownDelta: string) => void;
      onTurnSettled: (completedNormally: boolean) => void;
    };
  }> = [];
  let resumeCount = 0;
  let suspendCount = 0;
  let contextState = "suspended";
  let shouldFailNextSpeechFetch = false;
  const activeSources: SpeechAudioSource[] = [];
  const audioContext: SpeechAudioContext = {
    currentTime: 0,
    get state() {
      return contextState;
    },
    destination: {},
    async resume() {
      resumeCount += 1;
      contextState = "running";
    },
    async suspend() {
      suspendCount += 1;
      contextState = "suspended";
    },
    async decodeAudioData(): Promise<SpeechAudioBuffer> {
      return { duration: 0.2 };
    },
    createBufferSource(): SpeechAudioSource {
      const source: SpeechAudioSource = {
        buffer: null,
        onended: null,
        connect: () => ({}),
        start() {
          activeSources.push(source);
        },
        stop() {
          return;
        },
      };
      return source;
    },
  };
  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient: {
      async fetchSpokenPiece(): Promise<ArrayBuffer> {
        if (shouldFailNextSpeechFetch) {
          shouldFailNextSpeechFetch = false;
          throw new SpeechFetchFailure(SpeechFetchFailureKind.FAILED, "transient engine error");
        }
        return new ArrayBuffer(16);
      },
      listVoiceModels: async () => [],
    } as unknown as SpeechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: async () => true,
    hasInstalledVoiceModel: async () => true,
    transcribeWavBase64: async () => "Hello there",
    voiceSessionStart: async () => ({ outcome: "started" }),
    voiceSessionStop: async () => undefined,
    voiceSessionSetMuted: async () => undefined,
    voiceSessionSetAssistantSpeaking: async () => undefined,
    voiceSessionCommitUtterance: async () => undefined,
    subscribeVoiceEvents: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    sendVoiceTurn: (_spokenText, callbacks) => {
      sentTurns.push({ callbacks });
      return true;
    },
    stopChatStream: async () => undefined,
    openModelsPage: () => undefined,
    createAudioContext: () => audioContext,
  });
  return {
    controller,
    sentTurns,
    activeSources,
    emit: (event: VoiceSessionEvent) => listeners.forEach((listener) => listener(event)),
    failNextSpeechFetch: () => {
      shouldFailNextSpeechFetch = true;
    },
    getResumeCount: () => resumeCount,
    getSuspendCount: () => suspendCount,
  };
}

test("should_keep_audio_context_running_across_turns_barge_in_and_transient_tts_error_then_suspend_on_silent_end", async () => {
  const rig = makeKeepAliveVoiceRig();
  document.querySelector<HTMLButtonElement>("#composer-voice-mode")!.click();
  await waitFor(() => rig.controller.currentPhase === "listening", "listening");
  assert.equal(rig.getResumeCount(), 1);
  assert.equal(rig.getSuspendCount(), 0);

  // Turn 1 hits a transient TTS error: unlocked AudioContext must remain running for Turn 2.
  rig.failNextSpeechFetch();
  rig.emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 500 });
  await waitFor(() => rig.sentTurns.length === 1, "turn 1 sent");
  rig.sentTurns[0]!.callbacks.onAssistantTextDelta(
    "First turn reply fails synthesis transiently without losing WebKit audio activation. ",
  );
  rig.sentTurns[0]!.callbacks.onTurnSettled(true);
  await waitFor(() => rig.controller.currentPhase === "listening", "listening after turn 1 failure");
  assert.equal(rig.getSuspendCount(), 0, "transient TTS error must not suspend active Voice Mode AudioContext");

  // Turn 2 plays hands-free without a new user gesture, then Turn 3 barges in without suspending.
  rig.emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 500 });
  await waitFor(() => rig.sentTurns.length === 2, "turn 2 sent");
  rig.sentTurns[1]!.callbacks.onAssistantTextDelta(
    "Hello! How can I help you with your local project today? ",
  );
  await waitFor(() => rig.controller.currentPhase === "speaking", "turn 2 speaking");
  rig.sentTurns[1]!.callbacks.onTurnSettled(true);
  for (const source of rig.activeSources.splice(0)) {
    source.onended?.();
  }
  await waitFor(() => rig.controller.currentPhase === "listening", "back to listening after turn 2");
  assert.equal(rig.getResumeCount(), 1);
  assert.equal(rig.getSuspendCount(), 0);

  rig.emit({ type: "utterance", audioBase64: btoa("RIFF"), mimeType: "audio/wav", durationMilliseconds: 500 });
  await waitFor(() => rig.sentTurns.length === 3, "turn 3 sent");
  rig.sentTurns[2]!.callbacks.onAssistantTextDelta("Third reply gets interrupted mid-sentence by barge-in. ");
  await waitFor(() => rig.controller.currentPhase === "speaking", "turn 3 speaking");
  rig.emit({ type: "bargeIn" });
  assert.equal(rig.getSuspendCount(), 0);

  // Silent host stop (e.g. switching to Dictation or closing window) suspends AudioContext with no notice banner.
  rig.emit({ type: "ended", reason: "" });
  await waitFor(() => rig.controller.currentPhase === "idle", "stopped silently");
  assert.equal(rig.getSuspendCount(), 1);
  assert.equal(document.querySelector<HTMLElement>("#voice-mode-notice")!.hidden, true);
  rig.controller.dispose();
});
