import { speakableTextOf } from "./SpeakableText";
import { speechPiecesOf } from "./SpeechPieces";
import { SpeakPhase } from "./SpeakPhase";
import { RESTING_SPEECH_STATE } from "./SpeechState";
import type { SpeechState } from "./SpeechState";
import { SpeechFetchFailure } from "./SpeechFetchFailure";
import { SpeechFetchFailureKind } from "./SpeechFetchFailureKind";
import type { SpeechPieceRequest } from "./SpeechClient";
import type { SpeechAudioOutput } from "./SpeechAudioOutput";
import type { VoiceChoice } from "./VoiceChoice";

/** How long a passing note ("Busy, try again") stays on the button. */
const PASSING_NOTE_MILLISECONDS = 2500;

/** The reading a voice preview plays under. No reply has this id, so no
 * Speak button changes while the Voice settings play a sample. */
export const VOICE_PREVIEW_MESSAGE_ID = "voice-preview";

/** What a voice preview says: short, and with the sounds that tell voices apart. */
export const VOICE_PREVIEW_TEXT = "Hello! This is how I'll sound when I read your answers aloud.";

/** Synthetic id for reading highlighted transcript text aloud. */
export const SELECTION_SPEAK_MESSAGE_ID = "selection-speak";

/** Synthetic id prefix for reading an open canvas document aloud. */
export function documentSpeakMessageID(documentID: string): string {
  return `document:${documentID}`;
}

export interface SpeechControllerDependencies {
  output: SpeechAudioOutput;
  fetchSpokenPiece: (pieceRequest: SpeechPieceRequest) => Promise<ArrayBuffer>;
  /** The installed voice models' ids, for when the daemon cannot pick one. */
  listVoiceModels: () => Promise<string[]>;
  openModelsPage: () => void;
  /** The voice the person chose, read when a reading starts; without it (or
   * when it answers null) the engine picks its default voice. */
  currentVoiceChoice?: () => VoiceChoice | null;
  /** The chosen voice could not be used and the reading went on in the
   * default voice; the owner forgets the choice and says so. */
  onChosenVoiceUnavailable?: () => void;
}

/** What the controller needs to know about the conversation on screen. */
export interface ConversationSnapshot {
  /** An answer is being written, so the engine is busy and its model is
   * about to be needed. */
  isGenerating: boolean;
  activeSessionID: string | null;
  shownMessageIDs: ReadonlySet<string>;
}

/**
 * Reads one reply aloud at a time and says, through its state, what each
 * Speak button shows.
 *
 * Every piece of the reply is fetched back to back as soon as Speak is
 * pressed, and played from memory. Fetching ahead matters beyond smoothness:
 * the engine holds one model at a time, and once the last piece is fetched it
 * is free to load the chat model again (it does so when the next question
 * arrives), even while the listener is still hearing the reply. Sending a new
 * question still ends the reading: the reply scrolls away with its Speak
 * controls, and an answer cannot be heard over a voice.
 */
export class SpeechController {
  private readonly dependencies: SpeechControllerDependencies;
  private readonly listeners: Array<(state: SpeechState) => void> = [];
  private currentState: SpeechState = RESTING_SPEECH_STATE;
  private fetchAbortController: AbortController | null = null;
  private passingNoteTimer: ReturnType<typeof setTimeout> | null = null;
  private namedVoiceModel: string | null = null;
  private latestSessionID: string | null = null;
  /** The voice the current reading uses; null once it fell back to the
   * default voice, so every later piece of that reading uses the default too. */
  private readingVoiceChoice: VoiceChoice | null = null;
  /** False for a voice preview in Settings, so a failed preview never clears a
   * different voice the person saved for Speak. */
  private readingUsesSavedChoice = false;
  private readingPieceCount = 0;
  private readingPieceIndex = 0;

  public constructor(dependencies: SpeechControllerDependencies) {
    this.dependencies = dependencies;
  }

  public get state(): SpeechState {
    return this.currentState;
  }

  public subscribe(listener: (state: SpeechState) => void): void {
    this.listeners.push(listener);
  }

  /** A press of one reply's Speak button. Must run inside the click, so the
   * audio output may start. Playing pauses in place; paused resumes without
   * re-fetching; preparing cancels. */
  public press(messageID: string, markdown: string): void {
    const isThisReply = this.currentState.messageID === messageID;
    if (isThisReply && this.currentState.phase === SpeakPhase.PREPARING) {
      this.stop();
      return;
    }
    if (isThisReply && this.currentState.phase === SpeakPhase.PLAYING) {
      this.pause();
      return;
    }
    if (isThisReply && this.currentState.phase === SpeakPhase.PAUSED) {
      this.resume();
      return;
    }
    if (isThisReply && this.currentState.phase === SpeakPhase.NO_VOICE) {
      this.publish(RESTING_SPEECH_STATE);
      this.dependencies.openModelsPage();
      return;
    }
    this.start(messageID, markdown, this.dependencies.currentVoiceChoice?.() ?? null);
  }

  /** Pauses the active reading by suspending audio output without discarding pieces. */
  public pause(): void {
    const messageID = this.currentState.messageID;
    if (messageID === null || this.currentState.phase !== SpeakPhase.PLAYING) {
      return;
    }
    this.dependencies.output.pause();
    this.publish({
      messageID,
      phase: SpeakPhase.PAUSED,
      currentPieceIndex: this.readingPieceIndex,
      pieceCount: this.readingPieceCount,
    });
  }

  /** Resumes a paused reading from the exact sample where it paused. */
  public resume(): void {
    const messageID = this.currentState.messageID;
    if (messageID === null || this.currentState.phase !== SpeakPhase.PAUSED) {
      return;
    }
    this.dependencies.output.resume();
    this.publish({
      messageID,
      phase: SpeakPhase.PLAYING,
      currentPieceIndex: this.readingPieceIndex,
      pieceCount: this.readingPieceCount,
    });
  }

  /** Reads a highlighted passage aloud with the current voice settings. */
  public speakSelection(text: string): void {
    if (text.trim().length === 0) {
      return;
    }
    this.start(SELECTION_SPEAK_MESSAGE_ID, text, this.dependencies.currentVoiceChoice?.() ?? null);
  }

  /** Toggles pause, resume, cancel, or get-a-voice on an active selection reading. */
  public toggleActiveSelection(): void {
    if (this.currentState.messageID !== SELECTION_SPEAK_MESSAGE_ID) {
      return;
    }
    if (this.currentState.phase === SpeakPhase.PLAYING) {
      this.pause();
    } else if (this.currentState.phase === SpeakPhase.PAUSED) {
      this.resume();
    } else if (this.currentState.phase === SpeakPhase.PREPARING) {
      this.stop();
    } else if (this.currentState.phase === SpeakPhase.NO_VOICE) {
      this.publish(RESTING_SPEECH_STATE);
      this.dependencies.openModelsPage();
    }
  }

  /** Reads or toggles pause/resume on an open canvas document. */
  public speakDocument(documentID: string, markdown: string): void {
    this.press(documentSpeakMessageID(documentID), markdown);
  }

  /** Plays a short sample in `voiceChoice`, for the Voice settings. A press
   * while the sample plays stops it; it never changes the saved choice. */
  public previewVoice(voiceChoice: VoiceChoice): void {
    const isPreviewing = this.currentState.messageID === VOICE_PREVIEW_MESSAGE_ID;
    if (
      isPreviewing &&
      (this.currentState.phase === SpeakPhase.PREPARING || this.currentState.phase === SpeakPhase.PLAYING || this.currentState.phase === SpeakPhase.PAUSED)
    ) {
      this.stop();
      return;
    }
    this.start(VOICE_PREVIEW_MESSAGE_ID, VOICE_PREVIEW_TEXT, voiceChoice);
  }

  /** Stops any reading at once: a send, a stop, or the reply going away. */
  public stop(): void {
    this.fetchAbortController?.abort();
    this.fetchAbortController = null;
    this.dependencies.output.silence();
    this.publish(RESTING_SPEECH_STATE);
  }

  /**
   * Ends the reading when the conversation moves on from it: an answer starts
   * being written (a send, a retry or a skill all arrive this way), another
   * chat opens, or the reply being read is no longer shown (deleted, or its
   * chat closed). Called with every published conversation state, which for a
   * streaming answer is every token, so it does nothing unless something is
   * being read.
   */
  public followConversation(conversation: ConversationSnapshot): void {
    const hasSessionChanged = conversation.activeSessionID !== this.latestSessionID;
    this.latestSessionID = conversation.activeSessionID;
    const speakingMessageID = this.currentState.messageID;
    if (speakingMessageID === null) {
      return;
    }
    // A voice preview, selection, or canvas document does not belong to a
    // transcript bubble: it ends when an answer starts or another chat opens.
    const isDetachedReading =
      speakingMessageID === VOICE_PREVIEW_MESSAGE_ID ||
      speakingMessageID === SELECTION_SPEAK_MESSAGE_ID ||
      speakingMessageID.startsWith("document:");
    const isShown = isDetachedReading || conversation.shownMessageIDs.has(speakingMessageID);
    if (conversation.isGenerating || hasSessionChanged || !isShown) {
      this.stop();
    }
  }

  private start(messageID: string, markdown: string, voiceChoice: VoiceChoice | null): void {
    const pieces = speechPiecesOf(speakableTextOf(markdown));
    if (pieces.length === 0) {
      return;
    }
    this.fetchAbortController?.abort();
    const fetchAbortController = new AbortController();
    this.fetchAbortController = fetchAbortController;
    this.readingVoiceChoice = voiceChoice;
    this.readingUsesSavedChoice = messageID !== VOICE_PREVIEW_MESSAGE_ID;
    this.readingPieceCount = pieces.length;
    this.readingPieceIndex = 0;
    try {
      this.dependencies.output.wake({
        onFirstSound: () =>
          this.publishIfCurrent(fetchAbortController, {
            messageID,
            phase: SpeakPhase.PLAYING,
            currentPieceIndex: this.readingPieceIndex,
            pieceCount: this.readingPieceCount,
          }),
        onPieceStarted: (pieceIndex) => {
          this.readingPieceIndex = pieceIndex;
          if (this.currentState.messageID === messageID && this.currentState.phase === SpeakPhase.PLAYING) {
            this.publishIfCurrent(fetchAbortController, {
              messageID,
              phase: SpeakPhase.PLAYING,
              currentPieceIndex: pieceIndex,
              pieceCount: this.readingPieceCount,
            });
          }
        },
        onFinished: () => this.publishIfCurrent(fetchAbortController, RESTING_SPEECH_STATE),
        onFailed: () => this.endWithNote(messageID, fetchAbortController, SpeakPhase.FAILED),
      });
    } catch {
      // No audio context could be made: say so rather than doing nothing.
      this.endWithNote(messageID, fetchAbortController, SpeakPhase.FAILED);
      return;
    }
    this.publish({ messageID, phase: SpeakPhase.PREPARING, currentPieceIndex: 0, pieceCount: pieces.length });
    // One seed for the whole reply keeps one voice from piece to piece.
    const seed = Math.floor(Math.random() * 2 ** 31);
    void this.fetchEveryPiece(messageID, pieces, seed, fetchAbortController);
  }

  private async fetchEveryPiece(
    messageID: string,
    pieces: readonly string[],
    seed: number,
    fetchAbortController: AbortController,
  ): Promise<void> {
    let enqueuedPieceCount = 0;
    for (const piece of pieces) {
      let pieceBytes: ArrayBuffer;
      try {
        pieceBytes = await this.fetchWithVoiceChoice(piece, seed, fetchAbortController.signal);
      } catch (fetchError) {
        if (!fetchAbortController.signal.aborted) {
          this.endAfterFailure(messageID, fetchError, fetchAbortController, enqueuedPieceCount > 0);
        }
        return;
      }
      if (fetchAbortController.signal.aborted) {
        return;
      }
      this.dependencies.output.enqueue(pieceBytes);
      enqueuedPieceCount += 1;
    }
    if (this.fetchAbortController === fetchAbortController) {
      this.fetchAbortController = null;
    }
    this.dependencies.output.markComplete();
  }

  /** Reads one piece in the chosen voice when there is one. A chosen voice
   * the engine refuses (its model removed, the voice or speed not offered)
   * is dropped for the rest of the reading, which carries on in the default
   * voice, and the owner hears about it once so the choice can be forgotten. */
  private async fetchWithVoiceChoice(text: string, seed: number, signal: AbortSignal): Promise<ArrayBuffer> {
    const voiceChoice = this.readingVoiceChoice;
    if (voiceChoice === null) {
      return this.fetchWithModelChoice(text, seed, signal);
    }
    try {
      return await this.dependencies.fetchSpokenPiece({
        text,
        seed,
        model: voiceChoice.voiceModelID,
        voice: voiceChoice.voiceName,
        speed: voiceChoice.speed,
        signal,
      });
    } catch (fetchError) {
      const isChosenVoiceRefused = fetchError instanceof SpeechFetchFailure && fetchError.kind === SpeechFetchFailureKind.CHOSEN_VOICE_UNAVAILABLE;
      if (!isChosenVoiceRefused || signal.aborted) {
        throw fetchError;
      }
      this.readingVoiceChoice = null;
      if (this.readingUsesSavedChoice) {
        this.dependencies.onChosenVoiceUnavailable?.();
      }
      return this.fetchWithModelChoice(text, seed, signal);
    }
  }

  /** Lets the daemon pick the voice model; when several are installed and none
   * is the default, names one and remembers it for later presses. A named
   * model that then fails is forgotten, so one uninstalled since is not tried
   * for the rest of the session. */
  private async fetchWithModelChoice(text: string, seed: number, signal: AbortSignal): Promise<ArrayBuffer> {
    try {
      return await this.dependencies.fetchSpokenPiece({ text, seed, model: this.namedVoiceModel, signal });
    } catch (fetchError) {
      const wasNamedBefore = this.namedVoiceModel !== null;
      const needsNamedModel = fetchError instanceof SpeechFetchFailure && fetchError.kind === SpeechFetchFailureKind.AMBIGUOUS_VOICE;
      if (!needsNamedModel || wasNamedBefore) {
        if (wasNamedBefore && !signal.aborted) {
          this.namedVoiceModel = null;
        }
        throw fetchError;
      }
      this.namedVoiceModel = SpeechController.preferredVoiceModel(await this.dependencies.listVoiceModels());
      if (this.namedVoiceModel === null) {
        throw fetchError;
      }
      return this.dependencies.fetchSpokenPiece({ text, seed, model: this.namedVoiceModel, signal });
    }
  }

  /** Kokoro first, the built-in default and the voice most people know. */
  private static preferredVoiceModel(voiceModelIDs: readonly string[]): string | null {
    const kokoroModelID = voiceModelIDs.find((voiceModelID) => voiceModelID.toLowerCase().includes("kokoro"));
    return kokoroModelID ?? voiceModelIDs[0] ?? null;
  }

  /** A failure after some audio was fetched just ends the reply early: what
   * was fetched still plays. With nothing to play, the button says what went wrong. */
  private endAfterFailure(
    messageID: string,
    fetchError: unknown,
    fetchAbortController: AbortController,
    hasFetchedAudio: boolean,
  ): void {
    if (hasFetchedAudio) {
      this.dependencies.output.markComplete();
      return;
    }
    const failureKind = fetchError instanceof SpeechFetchFailure ? fetchError.kind : SpeechFetchFailureKind.FAILED;
    if (failureKind === SpeechFetchFailureKind.NO_VOICE) {
      this.endWithNote(messageID, fetchAbortController, SpeakPhase.NO_VOICE);
      return;
    }
    const notePhase = failureKind === SpeechFetchFailureKind.BUSY ? SpeakPhase.BUSY : SpeakPhase.FAILED;
    this.endWithNote(messageID, fetchAbortController, notePhase);
  }

  /** Ends the reading and leaves a note on the reply's button: a lasting one
   * for "get a voice", a passing one for the rest. */
  private endWithNote(messageID: string, fetchAbortController: AbortController, notePhase: SpeakPhase): void {
    if (this.fetchAbortController === fetchAbortController) {
      this.fetchAbortController = null;
    }
    fetchAbortController.abort();
    this.dependencies.output.silence();
    this.publish({ messageID, phase: notePhase });
    if (notePhase === SpeakPhase.NO_VOICE) {
      return;
    }
    this.passingNoteTimer = setTimeout(() => {
      if (this.currentState.messageID === messageID && this.currentState.phase === notePhase) {
        this.publish(RESTING_SPEECH_STATE);
      }
    }, PASSING_NOTE_MILLISECONDS);
  }

  private publishIfCurrent(fetchAbortController: AbortController, nextState: SpeechState): void {
    const isStillCurrent =
      this.fetchAbortController === fetchAbortController || (this.fetchAbortController === null && !fetchAbortController.signal.aborted);
    if (isStillCurrent) {
      this.publish(nextState);
    }
  }

  private publish(nextState: SpeechState): void {
    if (this.passingNoteTimer !== null) {
      clearTimeout(this.passingNoteTimer);
      this.passingNoteTimer = null;
    }
    this.currentState = nextState;
    for (const listener of this.listeners) {
      listener(nextState);
    }
  }
}
