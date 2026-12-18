import assert from "node:assert/strict";
import { mock, test } from "node:test";
import { SpeechController } from "../src/speech/SpeechController";
import { SpeakPhase } from "../src/speech/SpeakPhase";
import type { SpeechState } from "../src/speech/SpeechState";
import type { ConversationSnapshot } from "../src/speech/SpeechController";
import { SpeechFetchFailure } from "../src/speech/SpeechFetchFailure";
import { SpeechFetchFailureKind } from "../src/speech/SpeechFetchFailureKind";
import type { SpeechPieceRequest } from "../src/speech/SpeechClient";
import type { SpeechAudioCallbacks, SpeechAudioOutput } from "../src/speech/SpeechAudioOutput";
import { SELECTION_SPEAK_MESSAGE_ID, VOICE_PREVIEW_MESSAGE_ID, VOICE_PREVIEW_TEXT, documentSpeakMessageID } from "../src/speech/SpeechController";
import { VoiceChoice } from "../src/speech/VoiceChoice";

class FakeOutput {
  public readonly enqueued: ArrayBuffer[] = [];
  public completed = 0;
  public silenced = 0;
  public paused = 0;
  public resumed = 0;
  public onFirstSound: () => void = () => undefined;
  public onPieceStarted: (pieceIndex: number) => void = () => undefined;
  public onFinished: () => void = () => undefined;
  public onFailed: () => void = () => undefined;
  public wakeThrows = false;
  public wake(callbacks: SpeechAudioCallbacks): void {
    if (this.wakeThrows) {
      throw new Error("no Web Audio");
    }
    this.onFirstSound = callbacks.onFirstSound;
    this.onPieceStarted = callbacks.onPieceStarted ?? (() => undefined);
    this.onFinished = callbacks.onFinished;
    this.onFailed = callbacks.onFailed;
  }
  public enqueue(bytes: ArrayBuffer): void { this.enqueued.push(bytes); }
  public markComplete(): void { this.completed += 1; }
  public pause(): void { this.paused += 1; }
  public resume(): void { this.resumed += 1; }
  public silence(): void { this.silenced += 1; }
}

const REPLY = "Two households, both alike in dignity. In fair Verona, where we lay our scene.";

function build(fetchSpokenPiece: (request: SpeechPieceRequest) => Promise<ArrayBuffer>, voiceModels: string[] = []) {
  const output = new FakeOutput();
  let modelsPageOpened = 0;
  const controller = new SpeechController({
    output: output as unknown as SpeechAudioOutput,
    fetchSpokenPiece,
    listVoiceModels: async () => voiceModels,
    openModelsPage: () => { modelsPageOpened += 1; },
  });
  const states: SpeechState[] = [];
  controller.subscribe((state) => states.push(state));
  return { controller, output, states, modelsPageOpened: () => modelsPageOpened };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

test("should_prepare_then_play_and_rest_when_the_reply_ends", async () => {
  const { controller, output, states } = build(async () => new ArrayBuffer(4));
  controller.press("m1", REPLY);
  assert.equal(controller.state.phase, SpeakPhase.PREPARING);
  await settle();
  assert.ok(output.enqueued.length >= 1 && output.completed === 1);
  output.onFirstSound();
  assert.equal(controller.state.phase, SpeakPhase.PLAYING);
  output.onFinished();
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
  assert.deepEqual(states.map((state) => state.phase), [SpeakPhase.PREPARING, SpeakPhase.PLAYING, SpeakPhase.RESTING]);
});

test("should_use_one_seed_for_every_piece_of_a_reply", async () => {
  const seeds: number[] = [];
  const longReply = Array(30).fill("The quality of mercy is not strained, it droppeth as the gentle rain.").join(" ");
  const { controller } = build(async (request) => { seeds.push(request.seed); return new ArrayBuffer(2); });
  controller.press("m1", longReply);
  await settle();
  assert.ok(seeds.length > 1);
  assert.ok(seeds.every((seed) => seed === seeds[0]));
});

test("should_pause_and_resume_when_the_playing_reply_is_pressed_again_without_refetching", async () => {
  let fetches = 0;
  const { controller, output } = build(async () => { fetches += 1; return new ArrayBuffer(4); });
  controller.press("m1", REPLY);
  await settle();
  const fetchesBeforePause = fetches;
  output.onFirstSound();
  controller.press("m1", REPLY);
  assert.equal(controller.state.phase, SpeakPhase.PAUSED);
  assert.equal(output.paused, 1);
  controller.press("m1", REPLY);
  assert.equal(controller.state.phase, SpeakPhase.PLAYING);
  assert.equal(output.resumed, 1);
  assert.equal(fetches, fetchesBeforePause, "resuming must not re-fetch audio");
});

test("should_move_the_reading_to_another_reply_when_its_button_is_pressed", async () => {
  const { controller, output } = build(async () => new ArrayBuffer(4));
  controller.press("m1", REPLY);
  await settle();
  output.onFirstSound();
  controller.press("m2", REPLY);
  assert.deepEqual(controller.state, { messageID: "m2", phase: SpeakPhase.PREPARING, currentPieceIndex: 0, pieceCount: 1 });
});

test("should_offer_a_voice_when_none_is_installed_and_open_models_on_the_next_press", async () => {
  const { controller, modelsPageOpened } = build(async () => {
    throw new SpeechFetchFailure(SpeechFetchFailureKind.NO_VOICE, "none");
  });
  controller.press("m1", REPLY);
  await settle();
  assert.equal(controller.state.phase, SpeakPhase.NO_VOICE);
  controller.press("m1", REPLY);
  assert.equal(modelsPageOpened(), 1);
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_name_kokoro_when_several_voices_are_installed_and_none_is_the_default", async () => {
  const models: Array<string | null> = [];
  const { controller, output } = build(async (request) => {
    models.push(request.model);
    if (request.model === null) {
      throw new SpeechFetchFailure(SpeechFetchFailureKind.AMBIGUOUS_VOICE, "several");
    }
    return new ArrayBuffer(2);
  }, ["phonon-31m-en", "Kokoro-82M-bf16"]);
  controller.press("m1", REPLY);
  await settle();
  assert.deepEqual(models.slice(0, 2), [null, "Kokoro-82M-bf16"]);
  assert.ok(output.enqueued.length >= 1);
});

test("should_show_a_passing_busy_note_and_then_rest", async () => {
  const { controller } = build(async () => { throw new SpeechFetchFailure(SpeechFetchFailureKind.BUSY, "busy"); });
  controller.press("m1", REPLY);
  await settle();
  assert.equal(controller.state.phase, SpeakPhase.BUSY);
  controller.stop();
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_play_what_was_fetched_even_when_a_later_piece_fails_before_the_first_sound", async () => {
  let fetched = 0;
  const longReply = Array(30).fill("The quality of mercy is not strained, it droppeth as the gentle rain.").join(" ");
  const { controller, output } = build(async () => {
    fetched += 1;
    if (fetched === 2) {
      throw new SpeechFetchFailure(SpeechFetchFailureKind.FAILED, "boom");
    }
    return new ArrayBuffer(2);
  });
  controller.press("m1", longReply);
  await settle();
  output.onFirstSound();
  assert.equal(output.enqueued.length, 1);
  assert.equal(output.completed, 1, "the audio already fetched plays to its end");
  assert.equal(controller.state.phase, SpeakPhase.PLAYING);
});

function conversation(overrides: Partial<ConversationSnapshot>): ConversationSnapshot {
  return { isGenerating: false, activeSessionID: "chat-1", shownMessageIDs: new Set(["m1", "m2"]), ...overrides };
}

test("should_keep_reading_while_the_conversation_stays_as_it_is", () => {
  const { controller } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.press("m1", REPLY);
  controller.followConversation(conversation({}));
  assert.equal(controller.state.phase, SpeakPhase.PREPARING);
});

test("should_stop_reading_when_its_reply_leaves_the_screen", () => {
  const { controller } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.press("m1", REPLY);
  controller.followConversation(conversation({ shownMessageIDs: new Set(["m2"]) }));
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_stop_reading_when_an_answer_starts_being_written", () => {
  const { controller } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.press("m1", REPLY);
  controller.followConversation(conversation({ isGenerating: true }));
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_stop_reading_when_another_chat_opens_even_if_message_ids_repeat", () => {
  const { controller } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.press("m1", REPLY);
  controller.followConversation(conversation({ activeSessionID: "chat-2" }));
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_publish_nothing_when_the_conversation_changes_and_nothing_is_read", () => {
  const { controller, states } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.followConversation(conversation({ isGenerating: true, activeSessionID: "chat-2" }));
  assert.equal(states.length, 0);
});

test("should_say_so_instead_of_staying_silent_when_no_audio_context_can_be_made", () => {
  const { controller, output } = build(async () => new ArrayBuffer(2));
  output.wakeThrows = true;
  controller.press("m1", REPLY);
  assert.deepEqual(controller.state, { messageID: "m1", phase: SpeakPhase.FAILED });
});

test("should_note_a_failure_when_the_audio_output_cannot_run", async () => {
  const { controller, output } = build(async () => new ArrayBuffer(2));
  controller.press("m1", REPLY);
  output.onFailed();
  assert.equal(controller.state.phase, SpeakPhase.FAILED);
});

test("should_let_a_passing_note_expire_and_the_button_rest", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const { controller, output } = build(async () => new ArrayBuffer(2));
    controller.press("m1", REPLY);
    output.onFailed();
    assert.equal(controller.state.phase, SpeakPhase.FAILED);
    mock.timers.tick(2500);
    assert.equal(controller.state.phase, SpeakPhase.RESTING);
  } finally {
    mock.timers.reset();
  }
});

test("should_remember_the_named_voice_for_later_presses_and_forget_it_when_it_fails", async () => {
  const models: Array<string | null> = [];
  let kokoroInstalled = true;
  const { controller } = build(async (request) => {
    models.push(request.model);
    if (request.model === null) {
      throw new SpeechFetchFailure(SpeechFetchFailureKind.AMBIGUOUS_VOICE, "several");
    }
    if (!kokoroInstalled) {
      throw new SpeechFetchFailure(SpeechFetchFailureKind.FAILED, "model_not_found");
    }
    return new ArrayBuffer(2);
  }, ["phonon-31m-en", "Kokoro-82M-bf16"]);
  controller.press("m1", REPLY);
  await settle();
  controller.stop();
  controller.press("m1", REPLY);
  await settle();
  assert.equal(models[2], "Kokoro-82M-bf16", "the second press names the remembered voice at once");
  controller.stop();
  kokoroInstalled = false;
  controller.press("m1", REPLY);
  await settle();
  controller.stop();
  controller.press("m1", REPLY);
  await settle();
  assert.equal(models[models.length - 2], null, "after a failure the model is not named again blindly");
});

test("should_fail_when_voices_are_ambiguous_and_none_can_be_listed", async () => {
  const { controller } = build(async () => {
    throw new SpeechFetchFailure(SpeechFetchFailureKind.AMBIGUOUS_VOICE, "several");
  }, []);
  controller.press("m1", REPLY);
  await settle();
  assert.equal(controller.state.phase, SpeakPhase.FAILED);
});

test("should_send_the_chosen_voice_and_speed_on_every_piece_of_a_reply", async () => {
  const sentRequests: SpeechPieceRequest[] = [];
  const chosenVoice = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "bf_emma", speed: 1.25 });
  const longReply = Array(30).fill("The quality of mercy is not strained, it droppeth as the gentle rain.").join(" ");
  const output = new FakeOutput();
  const controller = new SpeechController({
    output: output as unknown as SpeechAudioOutput,
    fetchSpokenPiece: async (request) => { sentRequests.push(request); return new ArrayBuffer(2); },
    listVoiceModels: async () => ["Kokoro-82M-bf16"],
    openModelsPage: () => undefined,
    currentVoiceChoice: () => chosenVoice,
  });
  controller.press("m1", longReply);
  await settle();
  assert.ok(sentRequests.length > 1);
  assert.ok(sentRequests.every((request) => request.model === "Kokoro-82M-bf16" && request.voice === "bf_emma" && request.speed === 1.25));
});

test("should_fall_back_to_default_voice_once_when_the_chosen_voice_is_unavailable", async () => {
  const sentRequests: SpeechPieceRequest[] = [];
  let unavailableCount = 0;
  const chosenVoice = new VoiceChoice({ voiceModelID: "removed-voice-model", voiceName: "af_heart", speed: 1.5 });
  const longReply = Array(30).fill("The quality of mercy is not strained, it droppeth as the gentle rain.").join(" ");
  const output = new FakeOutput();
  const controller = new SpeechController({
    output: output as unknown as SpeechAudioOutput,
    fetchSpokenPiece: async (request) => {
      sentRequests.push(request);
      if (request.model === "removed-voice-model") {
        throw new SpeechFetchFailure(SpeechFetchFailureKind.CHOSEN_VOICE_UNAVAILABLE, "model_not_found");
      }
      return new ArrayBuffer(2);
    },
    listVoiceModels: async () => ["Kokoro-82M-bf16"],
    openModelsPage: () => undefined,
    currentVoiceChoice: () => chosenVoice,
    onChosenVoiceUnavailable: () => { unavailableCount += 1; },
  });
  controller.press("m1", longReply);
  await settle();
  assert.equal(unavailableCount, 1);
  assert.equal(sentRequests[0]?.model, "removed-voice-model");
  const fallbackRequests = sentRequests.slice(1);
  assert.ok(fallbackRequests.length >= 2);
  assert.ok(fallbackRequests.every((request) => request.model === null && request.voice === undefined && request.speed === undefined));
  assert.ok(output.enqueued.length >= 2);
});

test("should_preview_and_stop_a_voice_without_stopping_for_missing_reply_ids", async () => {
  const sentRequests: SpeechPieceRequest[] = [];
  const output = new FakeOutput();
  const controller = new SpeechController({
    output: output as unknown as SpeechAudioOutput,
    fetchSpokenPiece: async (request) => { sentRequests.push(request); return new ArrayBuffer(2); },
    listVoiceModels: async () => ["Kokoro-82M-bf16"],
    openModelsPage: () => undefined,
  });
  const previewChoice = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "am_michael", speed: 0.75 });
  controller.followConversation(conversation({}));
  controller.previewVoice(previewChoice);
  assert.equal(controller.state.messageID, VOICE_PREVIEW_MESSAGE_ID);
  assert.equal(controller.state.phase, SpeakPhase.PREPARING);
  await settle();
  assert.equal(sentRequests[0]?.text, VOICE_PREVIEW_TEXT);
  assert.equal(sentRequests[0]?.voice, "am_michael");
  assert.equal(sentRequests[0]?.speed, 0.75);
  output.onFirstSound();
  controller.followConversation(conversation({ shownMessageIDs: new Set(["other-reply"]) }));
  assert.equal(controller.state.phase, SpeakPhase.PLAYING, "preview does not belong to a reply row");
  controller.previewVoice(previewChoice);
  assert.equal(controller.state.phase, SpeakPhase.RESTING);
});

test("should_not_clear_the_saved_voice_when_a_preview_is_refused", async () => {
  let unavailableCount = 0;
  const output = new FakeOutput();
  const controller = new SpeechController({
    output: output as unknown as SpeechAudioOutput,
    fetchSpokenPiece: async (request) => {
      if (request.model === "other-voice") {
        throw new SpeechFetchFailure(SpeechFetchFailureKind.CHOSEN_VOICE_UNAVAILABLE, "voice_not_found");
      }
      return new ArrayBuffer(2);
    },
    listVoiceModels: async () => ["Kokoro-82M-bf16"],
    openModelsPage: () => undefined,
    onChosenVoiceUnavailable: () => { unavailableCount += 1; },
  });
  controller.previewVoice(new VoiceChoice({ voiceModelID: "other-voice", voiceName: "missing" }));
  await settle();
  assert.equal(unavailableCount, 0);
  assert.equal(output.enqueued.length, 1);
});

test("should_ignore_pause_while_preparing_and_resume_after_finish_and_track_progress", async () => {
  const longReply = Array(30).fill("The quality of mercy is not strained, it droppeth as the gentle rain.").join(" ");
  const { controller, output } = build(async () => new ArrayBuffer(2));
  controller.press("m1", longReply);
  controller.pause();
  assert.equal(controller.state.phase, SpeakPhase.PREPARING, "pausing while preparing does nothing harmful");
  await settle();
  output.onFirstSound();
  assert.ok((controller.state.pieceCount ?? 0) > 1);
  output.onPieceStarted(1);
  assert.equal(controller.state.currentPieceIndex, 1);
  output.onFinished();
  controller.resume();
  assert.equal(controller.state.phase, SpeakPhase.RESTING, "resuming after completion is a safe no-op");
});

test("should_speak_a_selection_and_a_canvas_document_without_stopping_for_missing_reply_ids", async () => {
  const { controller, output } = build(async () => new ArrayBuffer(2));
  controller.followConversation(conversation({}));
  controller.speakSelection("Highlighted quote.");
  assert.equal(controller.state.messageID, SELECTION_SPEAK_MESSAGE_ID);
  await settle();
  output.onFirstSound();
  controller.followConversation(conversation({ shownMessageIDs: new Set(["other"]) }));
  assert.equal(controller.state.phase, SpeakPhase.PLAYING);
  controller.speakDocument("doc-1", "Document body to read aloud.");
  assert.equal(controller.state.messageID, documentSpeakMessageID("doc-1"));
  await settle();
  output.onFirstSound();
  controller.followConversation(conversation({ shownMessageIDs: new Set(["other"]) }));
  assert.equal(controller.state.phase, SpeakPhase.PLAYING);
});
