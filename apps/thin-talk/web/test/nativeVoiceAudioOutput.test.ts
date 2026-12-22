import assert from "node:assert/strict";
import { test } from "node:test";
import {
  encodeArrayBufferToBase64,
  NativeVoiceAudioOutput,
} from "../src/speech/NativeVoiceAudioOutput";
import { parseVoiceSessionEvent } from "../src/speech/VoiceBridgeEventParser";
import type { SpeechAudioContext } from "../src/speech/SpeechAudioOutput";
import type { SpeechClient } from "../src/speech/SpeechClient";
import { VoiceConversationController } from "../src/speech/VoiceConversationController";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import { SessionBridge } from "../src/bridge/SessionBridge";
import type { VoiceSessionEvent } from "../src/bridge/SessionBridge";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";
import type { VoiceTurnCallbacks } from "../src/speech/VoiceTurnGuidance";
import { installDom, waitFor } from "./support/dom";

test("should_encode_empty_and_multi_chunk_wav_buffers_to_valid_base64", () => {
  assert.equal(encodeArrayBufferToBase64(new ArrayBuffer(0)), "");

  const smallBytes = new Uint8Array([0x52, 0x49, 0x46, 0x46]); // "RIFF"
  assert.equal(encodeArrayBufferToBase64(smallBytes.buffer), "UklGRg==");

  // Boundary: > 64 KB buffer exercises chunked encoding without stack overflow.
  const largeBytes = new Uint8Array(70_000);
  largeBytes.fill(0x41);
  const encoded = encodeArrayBufferToBase64(largeBytes.buffer);
  assert.equal(atob(encoded).length, 70_000);
});

test("should_parse_native_speech_audio_events_and_reject_malformed_generations", () => {
  assert.deepEqual(
    parseVoiceSessionEvent({ type: "speechAudioFinished", generation: 3 }),
    { type: "speechAudioFinished", generation: 3 },
  );
  assert.deepEqual(
    parseVoiceSessionEvent({ type: "speechAudioInterrupted", generation: 7 }),
    { type: "speechAudioInterrupted", generation: 7 },
  );
  assert.equal(parseVoiceSessionEvent({ type: "speechAudioFinished", generation: "bad" }), null);
  assert.equal(parseVoiceSessionEvent({ type: "speechAudioInterrupted", generation: Number.NaN }), null);
});

test("should_queue_fifo_native_pieces_ignore_stale_generations_and_finish_when_drained", async () => {
  const played: Array<{ audioBase64: string; generation: number }> = [];
  const stoppedGenerations: number[] = [];
  const events: string[] = [];

  const output = new NativeVoiceAudioOutput({
    playAudio: async (audioBase64, generation) => {
      played.push({ audioBase64, generation });
      return true;
    },
    stopAudio: async (generation) => {
      stoppedGenerations.push(generation);
    },
  });

  output.wake({
    onFirstSound: () => events.push("firstSound"),
    onPieceStarted: (index) => events.push(`piece:${index}`),
    onFinished: () => events.push("finished"),
    onFailed: () => events.push("failed"),
  });

  output.enqueue(new Uint8Array([1, 2, 3, 4]).buffer);
  output.enqueue(new Uint8Array([5, 6, 7, 8]).buffer);
  output.markComplete();

  await waitFor(() => played.length === 2, "both pieces scheduled on native host");
  assert.deepEqual(events, ["firstSound", "piece:0", "piece:1"]);
  const activeGeneration = played[0]!.generation;
  assert.equal(played[1]!.generation, activeGeneration);

  // Stale generation completion must be ignored.
  output.handlePieceFinished(activeGeneration - 1);
  assert.deepEqual(events, ["firstSound", "piece:0", "piece:1"]);

  output.handlePieceFinished(activeGeneration);
  assert.deepEqual(events, ["firstSound", "piece:0", "piece:1"]);

  output.handlePieceFinished(activeGeneration);
  assert.deepEqual(events, ["firstSound", "piece:0", "piece:1", "finished"]);
  assert.ok(stoppedGenerations.length >= 1);
});

test("should_report_failure_when_all_native_pieces_fail_to_schedule_and_recover_on_interruption", async () => {
  const events: string[] = [];
  let shouldSucceed = false;
  const output = new NativeVoiceAudioOutput({
    playAudio: async () => shouldSucceed,
    stopAudio: async () => undefined,
  });

  output.wake({
    onFirstSound: () => events.push("firstSound"),
    onFinished: () => events.push("finished"),
    onFailed: () => events.push("failed"),
  });
  output.enqueue(new Uint8Array([1, 2, 3, 4]).buffer);
  output.markComplete();
  await waitFor(() => events.includes("failed"), "all-failed native schedule invokes onFailed");

  // Route-change interruption resolves an in-flight native turn cleanly without hanging.
  events.length = 0;
  shouldSucceed = true;
  let capturedGeneration = 0;
  const interruptingOutput = new NativeVoiceAudioOutput({
    playAudio: async (_base64, generation) => {
      capturedGeneration = generation;
      return true;
    },
    stopAudio: async () => undefined,
  });
  interruptingOutput.wake({
    onFirstSound: () => events.push("firstSound"),
    onFinished: () => events.push("finished"),
    onFailed: () => events.push("failed"),
  });
  interruptingOutput.enqueue(new Uint8Array([9, 10, 11, 12]).buffer);
  interruptingOutput.markComplete();
  await waitFor(() => events.includes("firstSound"), "first native piece scheduled");
  interruptingOutput.handlePlaybackInterrupted(capturedGeneration);
  assert.deepEqual(events, ["firstSound", "finished"]);
});

test("should_route_voice_mode_tts_through_native_host_and_suspend_web_audio_when_handlesPlayback_is_true", async () => {
  installDom();
  const composerElement = document.querySelector<HTMLElement>("#composer")!;
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const voiceListeners = new Set<(event: VoiceSessionEvent) => void>();
  const playedPieces: Array<{ audioBase64: string; generation: number }> = [];
  const stoppedGenerations: number[] = [];
  const sentTurns: Array<{ spokenText: string; callbacks: VoiceTurnCallbacks }> = [];
  let webDecodeCount = 0;
  let webSuspendCount = 0;
  let webState = "suspended";

  const spyWebAudioContext: SpeechAudioContext = {
    currentTime: 0,
    get state() {
      return webState;
    },
    destination: {},
    async resume() {
      webState = "running";
    },
    async suspend() {
      webState = "suspended";
      webSuspendCount += 1;
    },
    async decodeAudioData() {
      webDecodeCount += 1;
      return { duration: 0.25 };
    },
    createBufferSource() {
      throw new Error("Web Audio must not schedule TTS when native handlesPlayback is true");
    },
  };

  const speechClient = {
    async fetchSpokenPiece(): Promise<ArrayBuffer> {
      return new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x01, 0x02]).buffer;
    },
  } as unknown as SpeechClient;

  const controller = new VoiceConversationController({
    composerElement,
    composerField,
    speechClient,
    getVoiceChoice: () => null,
    hasInstalledTranscriptionModel: async () => true,
    hasInstalledVoiceModel: async () => true,
    transcribeWavBase64: async () => "Tell me a joke.",
    voiceSessionStart: async () => ({ outcome: "started", handlesPlayback: true }),
    voiceSessionStop: async () => undefined,
    voiceSessionSetMuted: async () => undefined,
    voiceSessionSetAssistantSpeaking: async () => undefined,
    voiceSessionCommitUtterance: async () => undefined,
    voiceSessionPlayAudio: async (audioBase64, generation) => {
      playedPieces.push({ audioBase64, generation });
      return true;
    },
    voiceSessionStopAudio: async (generation) => {
      stoppedGenerations.push(generation);
    },
    subscribeVoiceEvents: (listener) => {
      voiceListeners.add(listener);
      return () => voiceListeners.delete(listener);
    },
    sendVoiceTurn: (spokenText, callbacks) => {
      sentTurns.push({ spokenText, callbacks });
      return true;
    },
    stopChatStream: async () => undefined,
    openModelsPage: () => undefined,
    createAudioContext: () => spyWebAudioContext,
  });

  const emitVoiceEvent = (event: VoiceSessionEvent): void => {
    for (const listener of voiceListeners) {
      listener(event);
    }
  };

  controller.toggleFromUserGesture();
  await waitFor(() => controller.currentPhase === "listening", "voice session started");
  assert.ok(webSuspendCount >= 1, "idle Web AudioContext must be suspended once native playback takes over");

  emitVoiceEvent({
    type: "utterance",
    audioBase64: "UklGRg==",
    mimeType: "audio/wav",
    durationMilliseconds: 600,
  });
  await waitFor(() => sentTurns.length === 1, "transcribed utterance dispatched");

  sentTurns[0]!.callbacks.onAssistantTextDelta(
    "Here is a crisp voice reply played natively without macOS ducking. ",
  );
  sentTurns[0]!.callbacks.onTurnSettled(true);

  await waitFor(() => playedPieces.length === 1, "native host received WAV piece");
  assert.equal(webDecodeCount, 0, "Web Audio must not decode TTS when native playback is active");
  assert.equal(controller.currentPhase, "speaking");

  emitVoiceEvent({ type: "speechAudioFinished", generation: playedPieces[0]!.generation });
  await waitFor(() => controller.currentPhase === "listening", "returns to listening after native drain");

  await controller.stop();
  assert.ok(stoppedGenerations.length >= 1);
  controller.dispose();
});

test("should_drop_stale_in_flight_send_on_interruption_and_round_trip_session_bridge_and_preview_playback_ops", async () => {
  // Interruption while a sendPiece promise is pending must drop the late resolution
  // and advance generation so subsequent pieces play cleanly on the recovered route.
  const pendingResolvers: Array<(scheduled: boolean) => void> = [];
  const seenGenerations: number[] = [];
  const events: string[] = [];
  const output = new NativeVoiceAudioOutput({
    playAudio: (_base64, generation) => {
      seenGenerations.push(generation);
      return new Promise<boolean>((resolve) => {
        pendingResolvers.push(resolve);
      });
    },
    stopAudio: async () => undefined,
  });
  output.wake({
    onFirstSound: () => events.push("firstSound"),
    onFinished: () => events.push("finished"),
    onFailed: () => events.push("failed"),
  });
  output.enqueue(new Uint8Array([1, 2, 3, 4]).buffer);
  await waitFor(() => pendingResolvers.length === 1, "first piece awaiting host bridge");
  const interruptedGeneration = seenGenerations[0]!;
  output.handlePlaybackInterrupted(interruptedGeneration);
  assert.deepEqual(events, ["finished"]);

  // Late resolution from the interrupted generation must NOT emit firstSound.
  pendingResolvers[0]!(true);
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(events, ["finished"]);

  // Next piece uses a strictly newer generation and emits firstSound + finished cleanly.
  output.enqueue(new Uint8Array([5, 6, 7, 8]).buffer);
  output.markComplete();
  await waitFor(() => pendingResolvers.length === 2, "second piece sent on new generation");
  const recoveredGeneration = seenGenerations[1]!;
  assert.ok(recoveredGeneration > interruptedGeneration);
  pendingResolvers[1]!(true);
  await waitFor(() => events.includes("firstSound"), "recovered piece started");
  output.handlePieceFinished(recoveredGeneration);
  assert.deepEqual(events, ["finished", "firstSound", "finished"]);

  // SessionBridge parses handlesPlayback and round-trips play/stop audio calls.
  installDom();
  const seenOps: Array<{ op: string; payload: unknown }> = [];
  const bridge = new SessionBridge((request) => {
    seenOps.push({ op: request.op, payload: request.payload });
    queueMicrotask(() => {
      if (request.op === SessionBridgeOp.VOICE_SESSION_START) {
        window.__thintalkBridge?.resolve(request.callId, { outcome: "started", handlesPlayback: true });
      } else if (request.op === SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO) {
        window.__thintalkBridge?.resolve(request.callId, { scheduled: true });
      } else {
        window.__thintalkBridge?.resolve(request.callId, null);
      }
    });
  }, 1_000);

  const started = await bridge.voiceSessionStart();
  assert.deepEqual(started, { outcome: "started", handlesPlayback: true });
  const didSchedule = await bridge.voiceSessionPlayAudio("UklGRg==", 4);
  assert.equal(didSchedule, true);
  await bridge.voiceSessionStopAudio(4);
  assert.deepEqual(seenOps[1], {
    op: SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO,
    payload: { audioBase64: "UklGRg==", generation: 4 },
  });
  assert.deepEqual(seenOps[2], {
    op: SessionBridgeOp.VOICE_SESSION_STOP_AUDIO,
    payload: { generation: 4 },
  });

  // Preview shim keeps handlesPlayback unset and answers play/stop cleanly.
  const store = {
    listSessions: () => [],
    loadSession: () => null,
    saveSession: () => undefined,
    deleteSession: () => undefined,
    renameSession: () => undefined,
    loadPreferences: () => ({}),
    savePreferences: () => undefined,
    loadAstroProfile: () => ({}),
    saveAstroProfile: () => undefined,
  };
  assert.deepEqual(handleSessionCall(SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO, { audioBase64: "UklGRg==", generation: 1 }, store), {
    scheduled: false,
  });
  assert.equal(handleSessionCall(SessionBridgeOp.VOICE_SESSION_STOP_AUDIO, { generation: 1 }, store), null);
});
