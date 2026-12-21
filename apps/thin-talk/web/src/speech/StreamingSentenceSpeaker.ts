import { speakableTextOf } from "./SpeakableText";
import type { VoiceSpeechOutputSink } from "./NativeVoiceAudioOutput";
import { createWebAudioContext, SpeechAudioOutput } from "./SpeechAudioOutput";
import type { SpeechAudioCallbacks, SpeechAudioContext } from "./SpeechAudioOutput";
import type { SpeechClient } from "./SpeechClient";
import { SpeechFetchFailure } from "./SpeechFetchFailure";
import { SpeechFetchFailureKind } from "./SpeechFetchFailureKind";
import { splitCompletedMarkdownUnits } from "./StreamingMarkdownSentences";
import type { VoiceChoice } from "./VoiceChoice";

export { splitCompletedMarkdownUnits } from "./StreamingMarkdownSentences";
export type { MarkdownSplitResult } from "./StreamingMarkdownSentences";

/** Short opening sentences (e.g. "Sure.") are merged with the following
 * sentence before fetching TTS so audio does not start with a choppy clip. */
const MINIMUM_OPENING_SPEECH_CHARS = 45;
/** Keeps individual Kokoro synthesis requests crisp and well below the WAV cap. */
const MAXIMUM_SPOKEN_PIECE_CHARS = 600;
/** Only snap an overlong chunk back to a word boundary when at least 120 chars
 * remain in the chunk, preventing tiny orphaned slices on long unbroken tokens. */
const MINIMUM_CHUNK_WORD_BREAK_INDEX = 120;

export interface StreamingSentenceSpeakerDependencies {
  readonly speechClient: SpeechClient;
  readonly getVoiceChoice: () => VoiceChoice | null;
  readonly onSpeakingChanged: (isSpeaking: boolean) => void;
  readonly onVoiceUnavailable?: (reason: "no_voice" | "failed", message: string) => void;
  readonly createAudioContext?: () => SpeechAudioContext;
  /** Optional native macOS playback sink sharing `AUVoiceIO`'s `AVAudioEngine`
   * so Voice Mode speaks at full un-ducked volume when the host supports it. */
  readonly nativeAudioOutput?: VoiceSpeechOutputSink;
}

/**
 * Streams assistant markdown deltas into sentence-level TTS requests over a
 * dedicated audio output sink (native `AVAudioEngine` downlink when the host
 * supports it, otherwise Web Audio `SpeechAudioOutput` — separate from manual
 * message Speak playback, which silences itself during LLM generation).
 */
export class StreamingSentenceSpeaker {
  private readonly dependencies: StreamingSentenceSpeakerDependencies;
  private readonly webAudioOutput: SpeechAudioOutput;
  private readonly nativeAudioOutput: VoiceSpeechOutputSink | null;
  private useNativePlayback = false;
  private turnGeneration = 0;
  private turnSeed = 1;
  private isSpeaking = false;
  private isAudioUnavailable = false;
  private shouldKeepAudioContextAlive = false;
  private shouldUseDefaultVoiceForTurn = false;
  private resolvedFallbackVoiceModelID: string | null = null;
  private markdownBuffer = "";
  private pendingOpeningFragment = "";
  private pendingSentences: string[] = [];
  private hasQueuedAnySpeech = false;
  private isTurnFinished = false;
  private isFetchingQueue = false;
  private activeFetchAbort: AbortController | null = null;
  private turnCompleteResolvers: Array<() => void> = [];

  public constructor(dependencies: StreamingSentenceSpeakerDependencies) {
    this.dependencies = dependencies;
    this.webAudioOutput = new SpeechAudioOutput(
      dependencies.createAudioContext ?? createWebAudioContext,
    );
    this.nativeAudioOutput = dependencies.nativeAudioOutput ?? null;
  }

  public get speaking(): boolean {
    return this.isSpeaking;
  }

  /** Selects native host playback (`AVAudioEngine` downlink) when the host
   * reports `handlesPlayback: true`, immediately suspending any Web Audio
   * context opened during the start gesture so WebKit releases audio hardware. */
  public setNativePlaybackEnabled(enabled: boolean): void {
    const shouldUseNative = enabled && this.nativeAudioOutput !== null;
    this.useNativePlayback = shouldUseNative;
    if (shouldUseNative) {
      this.shouldKeepAudioContextAlive = false;
      this.webAudioOutput.silence({ keepContextRunning: false });
    }
  }

  /** Unlocks WebKit's `AudioContext` synchronously inside the user gesture
   * that starts Voice Mode and keeps it warm across hands-free turns so later
   * replies never re-suspend or lose gesture activation. */
  public wakeFromUserGesture(): boolean {
    if (this.useNativePlayback) {
      return true;
    }
    try {
      this.shouldKeepAudioContextAlive = true;
      this.webAudioOutput.wake(this.makeAudioCallbacks(this.turnGeneration), {
        keepContextRunning: true,
      });
      return true;
    } catch {
      this.shouldKeepAudioContextAlive = false;
      return false;
    }
  }

  /** Starts a fresh spoken turn, resetting buffers and choosing one voice seed
   * for the entire reply so sampling TTS models keep a consistent timbre. */
  public beginTurn(): void {
    this.turnGeneration += 1;
    this.activeFetchAbort?.abort();
    this.activeFetchAbort = null;
    this.markdownBuffer = "";
    this.pendingOpeningFragment = "";
    this.pendingSentences = [];
    this.hasQueuedAnySpeech = false;
    this.isAudioUnavailable = false;
    this.shouldUseDefaultVoiceForTurn = false;
    this.isTurnFinished = false;
    this.isFetchingQueue = false;
    this.turnSeed = Math.max(1, Math.floor(Math.random() * 1_000_000));
    this.resolveTurnWaiters();
    this.notifySpeaking(false);
    try {
      this.activeAudioOutput().wake(this.makeAudioCallbacks(this.turnGeneration), {
        keepContextRunning: this.shouldKeepAudioContextAlive,
      });
    } catch {
      // Mark the turn finished immediately so `pushMarkdownDelta` does not
      // enqueue undecodable bytes onto a null AudioContext and deadlock `finishTurn`.
      this.isAudioUnavailable = true;
      this.isTurnFinished = true;
      this.dependencies.onVoiceUnavailable?.("failed", "Audio playback is unavailable.");
    }
  }

  /** Appends streamed assistant markdown prose (never reasoning or tool output)
   * and starts fetching TTS as soon as a complete speakable sentence closes. */
  public pushMarkdownDelta(delta: string): void {
    if (delta.length === 0 || this.isTurnFinished || this.isAudioUnavailable) {
      return;
    }
    this.markdownBuffer += delta;
    const { units, remainder } = splitCompletedMarkdownUnits(this.markdownBuffer, false);
    this.markdownBuffer = remainder;
    this.enqueueSpeakableUnits(units, false);
    void this.drainFetchQueue(this.turnGeneration);
  }

  /** Flushes any buffered trailing prose and resolves once all spoken audio
   * finishes playing (or immediately if interrupted or nothing was speakable). */
  public finishTurn(): Promise<void> {
    if (this.isTurnFinished || this.isAudioUnavailable) {
      return Promise.resolve();
    }
    const generation = this.turnGeneration;
    this.isTurnFinished = true;
    const { units } = splitCompletedMarkdownUnits(this.markdownBuffer, true);
    this.markdownBuffer = "";
    this.enqueueSpeakableUnits(units, true);
    // Register the waiter before draining so synchronous audio-completion
    // callbacks inside `markComplete()` never resolve before the waiter exists.
    return new Promise<void>((resolve) => {
      this.turnCompleteResolvers.push(resolve);
      void this.drainFetchQueue(generation);
    });
  }

  /** Immediately aborts in-flight TTS HTTP fetches and silences scheduled audio
   * for barge-in while keeping an active Voice Mode `AudioContext` running. */
  public interrupt(): void {
    this.turnGeneration += 1;
    this.activeFetchAbort?.abort();
    this.activeFetchAbort = null;
    this.markdownBuffer = "";
    this.pendingOpeningFragment = "";
    this.pendingSentences = [];
    this.hasQueuedAnySpeech = false;
    this.isTurnFinished = true;
    this.isFetchingQueue = false;
    this.activeAudioOutput().silence({ keepContextRunning: this.shouldKeepAudioContextAlive });
    this.notifySpeaking(false);
    this.resolveTurnWaiters();
  }

  /** Ends the Voice Mode speaker session, silencing the active playback sink
   * (native downlink or WebKit's `AudioContext`) and resetting native routing
   * so macOS speaker hardware is released immediately on `End` or teardown. */
  public stopSession(): void {
    this.shouldKeepAudioContextAlive = false;
    this.interrupt();
    this.useNativePlayback = false;
  }

  private activeAudioOutput(): VoiceSpeechOutputSink {
    if (this.useNativePlayback && this.nativeAudioOutput !== null) {
      return this.nativeAudioOutput;
    }
    return this.webAudioOutput;
  }

  private enqueueSpeakableUnits(
    rawMarkdownUnits: readonly string[],
    shouldFlushOpening: boolean,
  ): void {
    for (const rawUnit of rawMarkdownUnits) {
      const speakableUnit = speakableTextOf(rawUnit);
      if (speakableUnit.length === 0) {
        continue;
      }
      this.enqueueCleanedText(speakableUnit, shouldFlushOpening);
    }
    if (shouldFlushOpening && this.pendingOpeningFragment.length > 0) {
      this.pushChunkedPieces(this.pendingOpeningFragment);
      this.pendingOpeningFragment = "";
    }
  }

  private enqueueCleanedText(speakableUnit: string, shouldFlushOpening: boolean): void {
    const isFirstPiecePending =
      !this.hasQueuedAnySpeech && this.pendingSentences.length === 0 && !this.isFetchingQueue;
    if (isFirstPiecePending && !shouldFlushOpening) {
      const combinedOpeningSpeech =
        this.pendingOpeningFragment.length > 0
          ? `${this.pendingOpeningFragment} ${speakableUnit}`
          : speakableUnit;
      if (combinedOpeningSpeech.length < MINIMUM_OPENING_SPEECH_CHARS) {
        this.pendingOpeningFragment = combinedOpeningSpeech;
        return;
      }
      this.pendingOpeningFragment = "";
      this.pushChunkedPieces(combinedOpeningSpeech);
      return;
    }
    if (this.pendingOpeningFragment.length > 0) {
      const mergedOpeningSpeech = `${this.pendingOpeningFragment} ${speakableUnit}`;
      this.pendingOpeningFragment = "";
      this.pushChunkedPieces(mergedOpeningSpeech);
      return;
    }
    this.pushChunkedPieces(speakableUnit);
  }

  private pushChunkedPieces(spokenText: string): void {
    let remainingText = spokenText.trim();
    while (remainingText.length > MAXIMUM_SPOKEN_PIECE_CHARS) {
      const sliceWindow = remainingText.slice(0, MAXIMUM_SPOKEN_PIECE_CHARS);
      const breakIndex = sliceWindow.lastIndexOf(" ");
      const splitIndex =
        breakIndex > MINIMUM_CHUNK_WORD_BREAK_INDEX ? breakIndex : MAXIMUM_SPOKEN_PIECE_CHARS;
      this.pendingSentences.push(remainingText.slice(0, splitIndex).trim());
      remainingText = remainingText.slice(splitIndex).trim();
    }
    if (remainingText.length > 0) {
      this.pendingSentences.push(remainingText);
    }
  }

  private async drainFetchQueue(generation: number): Promise<void> {
    if (this.isFetchingQueue || generation !== this.turnGeneration) {
      return;
    }
    this.isFetchingQueue = true;
    try {
      while (this.pendingSentences.length > 0 && generation === this.turnGeneration) {
        const nextSentence = this.pendingSentences.shift();
        if (nextSentence === undefined || nextSentence.length === 0) {
          continue;
        }
        const audioBytes = await this.fetchSentenceAudio(nextSentence, generation);
        if (generation !== this.turnGeneration || audioBytes === null) {
          return;
        }
        this.hasQueuedAnySpeech = true;
        this.activeAudioOutput().enqueue(audioBytes);
      }
      if (generation === this.turnGeneration && this.isTurnFinished) {
        if (this.hasQueuedAnySpeech) {
          this.activeAudioOutput().markComplete();
        } else {
          this.notifySpeaking(false);
          this.resolveTurnWaiters();
        }
      }
    } finally {
      if (generation === this.turnGeneration) {
        this.isFetchingQueue = false;
      }
    }
  }

  private async fetchSentenceAudio(sentence: string, generation: number): Promise<ArrayBuffer | null> {
    const abortController = new AbortController();
    this.activeFetchAbort = abortController;
    const voiceChoice = this.shouldUseDefaultVoiceForTurn ? null : this.dependencies.getVoiceChoice();
    const requestModel = voiceChoice?.voiceModelID ?? this.resolvedFallbackVoiceModelID;
    try {
      return await this.dependencies.speechClient.fetchSpokenPiece({
        text: sentence,
        seed: this.turnSeed,
        model: requestModel,
        voice: voiceChoice?.voiceName ?? null,
        speed: voiceChoice?.speed,
        signal: abortController.signal,
      });
    } catch (error) {
      if (abortController.signal.aborted || generation !== this.turnGeneration) {
        return null;
      }
      return this.recoverOrFailSpeechFetch(error, sentence, abortController.signal, generation);
    } finally {
      if (this.activeFetchAbort === abortController) {
        this.activeFetchAbort = null;
      }
    }
  }

  private async recoverOrFailSpeechFetch(
    error: unknown,
    sentence: string,
    signal: AbortSignal,
    generation: number,
  ): Promise<ArrayBuffer | null> {
    if (
      error instanceof SpeechFetchFailure &&
      error.kind === SpeechFetchFailureKind.CHOSEN_VOICE_UNAVAILABLE
    ) {
      // Stick to the daemon default for the remainder of this turn so later
      // sentences do not pay a repeated refusal round-trip.
      this.shouldUseDefaultVoiceForTurn = true;
      return this.retryWithModel(sentence, this.resolvedFallbackVoiceModelID, signal, generation);
    }
    if (
      error instanceof SpeechFetchFailure &&
      error.kind === SpeechFetchFailureKind.AMBIGUOUS_VOICE
    ) {
      const pickedModel = await this.pickFallbackVoiceModel(signal);
      if (signal.aborted || generation !== this.turnGeneration) {
        return null;
      }
      if (pickedModel !== null) {
        this.resolvedFallbackVoiceModelID = pickedModel;
        return this.retryWithModel(sentence, pickedModel, signal, generation);
      }
    }
    this.handleSpeechFetchError(error);
    return null;
  }

  private async pickFallbackVoiceModel(signal: AbortSignal): Promise<string | null> {
    try {
      const installedVoiceModels = await this.dependencies.speechClient.listVoiceModels(signal);
      if (installedVoiceModels.length === 0) {
        return null;
      }
      return (
        installedVoiceModels.find((modelID) => /kokoro/i.test(modelID)) ??
        installedVoiceModels[0] ??
        null
      );
    } catch {
      return null;
    }
  }

  private async retryWithModel(
    sentence: string,
    modelID: string | null,
    signal: AbortSignal,
    generation: number,
  ): Promise<ArrayBuffer | null> {
    try {
      return await this.dependencies.speechClient.fetchSpokenPiece({
        text: sentence,
        seed: this.turnSeed,
        model: modelID,
        signal,
      });
    } catch (fallbackError) {
      if (signal.aborted || generation !== this.turnGeneration) {
        return null;
      }
      if (
        fallbackError instanceof SpeechFetchFailure &&
        fallbackError.kind === SpeechFetchFailureKind.AMBIGUOUS_VOICE &&
        modelID === null
      ) {
        const pickedModel = await this.pickFallbackVoiceModel(signal);
        if (!signal.aborted && generation === this.turnGeneration && pickedModel !== null) {
          this.resolvedFallbackVoiceModelID = pickedModel;
          return this.retryWithModel(sentence, pickedModel, signal, generation);
        }
      }
      this.handleSpeechFetchError(fallbackError);
      return null;
    }
  }

  private handleSpeechFetchError(error: unknown): void {
    // Halt further TTS fetches and silence any still-playing sentence before
    // notifying `speaking = false`, preventing speaker audio from bleeding into Listening.
    this.isTurnFinished = true;
    this.markdownBuffer = "";
    this.pendingOpeningFragment = "";
    this.pendingSentences = [];
    this.hasQueuedAnySpeech = false;
    this.activeAudioOutput().silence({ keepContextRunning: this.shouldKeepAudioContextAlive });
    this.notifySpeaking(false);
    this.resolveTurnWaiters();
    if (error instanceof SpeechFetchFailure && error.kind === SpeechFetchFailureKind.NO_VOICE) {
      this.dependencies.onVoiceUnavailable?.(
        "no_voice",
        "Install a voice model to hear replies in Voice Mode.",
      );
      return;
    }
    this.dependencies.onVoiceUnavailable?.(
      "failed",
      error instanceof Error ? error.message : "Could not synthesize speech.",
    );
  }

  private makeAudioCallbacks(generation: number): SpeechAudioCallbacks {
    return {
      onFirstSound: () => {
        if (generation === this.turnGeneration) {
          this.notifySpeaking(true);
        }
      },
      onFinished: () => {
        if (generation === this.turnGeneration) {
          this.notifySpeaking(false);
          this.resolveTurnWaiters();
        }
      },
      onFailed: () => {
        if (generation === this.turnGeneration) {
          this.isTurnFinished = true;
          this.notifySpeaking(false);
          this.dependencies.onVoiceUnavailable?.("failed", "Audio playback failed.");
          this.resolveTurnWaiters();
        }
      },
    };
  }

  private notifySpeaking(nextSpeaking: boolean): void {
    if (this.isSpeaking === nextSpeaking) {
      return;
    }
    this.isSpeaking = nextSpeaking;
    this.dependencies.onSpeakingChanged(nextSpeaking);
  }

  private resolveTurnWaiters(): void {
    if (this.turnCompleteResolvers.length === 0) {
      return;
    }
    const resolvers = this.turnCompleteResolvers;
    this.turnCompleteResolvers = [];
    for (const resolve of resolvers) {
      resolve();
    }
  }
}
