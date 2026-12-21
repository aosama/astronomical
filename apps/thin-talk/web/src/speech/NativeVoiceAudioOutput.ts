import type { SpeechAudioCallbacks } from "./SpeechAudioOutput";

/** Common playback sink shared by Web Audio (`SpeechAudioOutput`) and the
 * native macOS `AVAudioEngine` downlink (`NativeVoiceAudioOutput`). */
export interface VoiceSpeechOutputSink {
  wake(callbacks: SpeechAudioCallbacks, options?: { keepContextRunning?: boolean }): void;
  enqueue(audioBytes: ArrayBuffer): void;
  markComplete(): void;
  silence(options?: { keepContextRunning?: boolean }): void;
}

export interface NativeVoiceAudioOutputDependencies {
  readonly playAudio: (audioBase64: string, generation: number) => Promise<boolean>;
  readonly stopAudio: (generation: number) => Promise<void>;
}

const BASE64_CHUNK_BYTES = 0x8000;

/** Encodes raw WAV bytes to base64 in bounded chunks so large TTS pieces never
 * overflow the JavaScript argument stack. */
export function encodeArrayBufferToBase64(audioBytes: ArrayBuffer): string {
  const wavBytes = new Uint8Array(audioBytes);
  if (wavBytes.length === 0) {
    return "";
  }
  const binaryChunks: string[] = [];
  for (let byteOffset = 0; byteOffset < wavBytes.length; byteOffset += BASE64_CHUNK_BYTES) {
    const byteChunk = wavBytes.subarray(byteOffset, byteOffset + BASE64_CHUNK_BYTES);
    binaryChunks.push(String.fromCharCode(...byteChunk));
  }
  return btoa(binaryChunks.join(""));
}

/**
 * Streams synthesized assistant TTS WAV pieces over the native macOS
 * `AVAudioEngine` downlink (`AVAudioPlayerNode -> mainMixerNode -> AUVoiceIO`)
 * so Voice Mode speaks at full un-ducked volume and feeds hardware AEC directly.
 */
export class NativeVoiceAudioOutput implements VoiceSpeechOutputSink {
  private readonly dependencies: NativeVoiceAudioOutputDependencies;
  private callbacks: SpeechAudioCallbacks = { onFirstSound: noop, onFinished: noop, onFailed: noop };
  private playbackGeneration = 0;
  private waitingPieces: Array<{ bytes: ArrayBuffer; pieceIndex: number }> = [];
  private nextEnqueuedPieceIndex = 0;
  private inFlightPieceCount = 0;
  private isSending = false;
  private hasAllPieces = false;
  private hasStartedSound = false;
  private hasScheduledAnyPiece = false;

  public constructor(dependencies: NativeVoiceAudioOutputDependencies) {
    this.dependencies = dependencies;
  }

  public wake(callbacks: SpeechAudioCallbacks): void {
    this.silence();
    this.callbacks = callbacks;
  }

  public enqueue(audioBytes: ArrayBuffer): void {
    const pieceIndex = this.nextEnqueuedPieceIndex;
    this.nextEnqueuedPieceIndex += 1;
    this.waitingPieces.push({ bytes: audioBytes, pieceIndex });
    void this.drainSendQueue();
  }

  public markComplete(): void {
    this.hasAllPieces = true;
    this.finishIfDrained();
  }

  public silence(): void {
    this.playbackGeneration += 1;
    this.waitingPieces = [];
    this.nextEnqueuedPieceIndex = 0;
    this.inFlightPieceCount = 0;
    this.isSending = false;
    this.hasAllPieces = false;
    this.hasStartedSound = false;
    this.hasScheduledAnyPiece = false;
    void this.dependencies.stopAudio(this.playbackGeneration).catch(noop);
  }

  /** Called by the host bridge when one scheduled WAV buffer finishes playing out of the speaker. */
  public handlePieceFinished(generation: number): void {
    if (generation !== this.playbackGeneration) {
      return;
    }
    this.inFlightPieceCount = Math.max(0, this.inFlightPieceCount - 1);
    this.finishIfDrained();
  }

  /** Called by the host bridge when an audio route change flushes in-flight playback. */
  public handlePlaybackInterrupted(generation: number): void {
    if (generation !== this.playbackGeneration) {
      return;
    }
    const onFinished = this.callbacks.onFinished;
    // Advance generation without sending `stopAudio` so any in-flight `sendPiece`
    // from the interrupted route exits cleanly while later sentences can resume.
    this.playbackGeneration += 1;
    this.waitingPieces = [];
    this.nextEnqueuedPieceIndex = 0;
    this.inFlightPieceCount = 0;
    this.isSending = false;
    this.hasAllPieces = false;
    this.hasStartedSound = false;
    this.hasScheduledAnyPiece = false;
    onFinished();
  }

  private async drainSendQueue(): Promise<void> {
    if (this.isSending || this.waitingPieces.length === 0) {
      return;
    }
    const generation = this.playbackGeneration;
    this.isSending = true;
    while (this.waitingPieces.length > 0 && generation === this.playbackGeneration) {
      const nextPiece = this.waitingPieces.shift();
      if (nextPiece === undefined) {
        break;
      }
      await this.sendPiece(nextPiece.bytes, nextPiece.pieceIndex, generation);
    }
    if (generation !== this.playbackGeneration) {
      return;
    }
    this.isSending = false;
    this.finishIfDrained();
  }

  private async sendPiece(audioBytes: ArrayBuffer, pieceIndex: number, generation: number): Promise<void> {
    const audioBase64 = encodeArrayBufferToBase64(audioBytes);
    if (audioBase64.length === 0) {
      return;
    }
    this.inFlightPieceCount += 1;
    let didSchedule = false;
    try {
      didSchedule = await this.dependencies.playAudio(audioBase64, generation);
    } catch {
      didSchedule = false;
    }
    if (generation !== this.playbackGeneration) {
      return;
    }
    if (!didSchedule) {
      this.inFlightPieceCount = Math.max(0, this.inFlightPieceCount - 1);
      return;
    }
    this.hasScheduledAnyPiece = true;
    if (!this.hasStartedSound) {
      this.hasStartedSound = true;
      this.callbacks.onFirstSound();
    }
    this.callbacks.onPieceStarted?.(pieceIndex);
  }

  private finishIfDrained(): void {
    const isDrained =
      this.hasAllPieces &&
      !this.isSending &&
      this.waitingPieces.length === 0 &&
      this.inFlightPieceCount === 0;
    if (!isDrained) {
      return;
    }
    const didPlayAnyPiece = this.hasScheduledAnyPiece;
    const hadAnyPiece = this.nextEnqueuedPieceIndex > 0;
    const onFinished = this.callbacks.onFinished;
    const onFailed = this.callbacks.onFailed;
    this.hasAllPieces = false;
    this.hasStartedSound = false;
    this.hasScheduledAnyPiece = false;
    this.nextEnqueuedPieceIndex = 0;
    if (hadAnyPiece && !didPlayAnyPiece) {
      onFailed();
      return;
    }
    onFinished();
  }
}

function noop(): void {
  return undefined;
}
