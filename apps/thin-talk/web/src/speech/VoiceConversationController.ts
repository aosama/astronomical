import type { ModelDownloadProgress } from "../astro/ModelDownload";
import type { DictationStartResult, VoiceSessionEvent } from "../bridge/SessionBridge";
import { NativeVoiceAudioOutput } from "./NativeVoiceAudioOutput";
import { StreamingSentenceSpeaker } from "./StreamingSentenceSpeaker";
import type { SpeechAudioContext } from "./SpeechAudioOutput";
import type { SpeechClient } from "./SpeechClient";
import { TranscriptionFetchFailure } from "./TranscriptionClient";
import type { VoiceChoice } from "./VoiceChoice";
import { VoiceConversationBar } from "./VoiceConversationBar";
import type { VoiceConversationPhase } from "./VoiceConversationBar";
import { VoiceModeNoticePresenter } from "./VoiceModeNoticePresenter";
import { VOICE_TURN_GUIDANCE } from "./VoiceTurnGuidance";
import type { VoiceTurnCallbacks } from "./VoiceTurnGuidance";

const BLOCKING_MODAL_SELECTOR =
  "#app [inert], #settings:not([hidden]), #export-sheet:not([hidden]), #get-started:not([hidden]), #transcript-find-bar:not([hidden])";
const ACTIVE_SPEECH_LEVEL_THRESHOLD = 0.14;
const SPEECH_ONSET_INITIAL_METER_LEVEL = 0.45;

export interface VoiceConversationControllerDependencies {
  readonly composerElement: HTMLElement;
  readonly composerField: HTMLElement;
  readonly speechClient: SpeechClient;
  readonly getVoiceChoice: () => VoiceChoice | null;
  readonly hasInstalledTranscriptionModel: () => Promise<boolean>;
  readonly hasInstalledVoiceModel: () => Promise<boolean>;
  readonly transcribeWavBase64: (audioBase64: string, signal?: AbortSignal) => Promise<string>;
  readonly voiceSessionStart: () => Promise<DictationStartResult>;
  readonly voiceSessionStop: () => Promise<void>;
  readonly voiceSessionSetMuted: (muted: boolean) => Promise<void>;
  readonly voiceSessionSetAssistantSpeaking: (speaking: boolean) => Promise<void>;
  readonly voiceSessionCommitUtterance: () => Promise<void>;
  readonly voiceSessionPlayAudio?: (audioBase64: string, generation: number) => Promise<boolean>;
  readonly voiceSessionStopAudio?: (generation: number) => Promise<void>;
  readonly subscribeVoiceEvents: (listener: (event: VoiceSessionEvent) => void) => () => void;
  readonly sendVoiceTurn: (spokenText: string, callbacks: VoiceTurnCallbacks) => boolean;
  readonly stopChatStream: () => Promise<void>;
  readonly openMicrophoneSettings?: () => void;
  readonly followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
  readonly openModelsPage: () => void;
  readonly onBeforeStart?: () => void | Promise<void>;
  readonly createAudioContext?: () => SpeechAudioContext;
}

/**
 * Orchestrates the hands-free cascaded Speech-to-Speech conversation loop:
 * Native mic + VAD utterance -> Whisper STT -> Active Chat LLM (with reasoning,
 * tools, and Canvas) -> sentence-streamed Kokoro/Phonon TTS -> back to Listening,
 * with barge-in interrupting both TTS and LLM streaming immediately.
 */
export class VoiceConversationController {
  private readonly dependencies: VoiceConversationControllerDependencies;
  private readonly bar: VoiceConversationBar;
  private readonly notices: VoiceModeNoticePresenter;
  private readonly nativeAudioOutput: NativeVoiceAudioOutput | null;
  private readonly speaker: StreamingSentenceSpeaker;
  private readonly unsubscribeVoiceEvents: () => void;
  private readonly removeKeyListener: () => void;
  private phase: VoiceConversationPhase = "idle";
  private isMuted = false;
  private canStart = true;
  private isDisposed = false;
  private sessionGeneration = 0;
  private activeTurnID = 0;
  private isHostBargeInGuardArmed = false;
  private isAssistantStreamInFlight = false;
  private trackedSessionID: string | null = null;
  private activeTranscriptionAbort: AbortController | null = null;

  public constructor(dependencies: VoiceConversationControllerDependencies) {
    this.dependencies = dependencies;
    this.bar = new VoiceConversationBar(
      dependencies.composerElement,
      dependencies.composerField,
      {
        onToggleVoiceMode: () => this.toggleFromUserGesture(),
        onToggleMute: () => this.toggleMute(),
        onCommitUtterance: () => this.commitUtteranceNow(),
        onEndVoiceMode: () => {
          void this.stop();
        },
      },
    );
    this.notices = new VoiceModeNoticePresenter({
      bar: this.bar,
      isDisposed: () => this.isDisposed,
      openMicrophoneSettings: dependencies.openMicrophoneSettings,
      followDownload: dependencies.followDownload,
      openModelsPage: dependencies.openModelsPage,
    });
    this.nativeAudioOutput =
      dependencies.voiceSessionPlayAudio !== undefined &&
      dependencies.voiceSessionStopAudio !== undefined
        ? new NativeVoiceAudioOutput({
            playAudio: dependencies.voiceSessionPlayAudio,
            stopAudio: dependencies.voiceSessionStopAudio,
          })
        : null;
    this.speaker = new StreamingSentenceSpeaker({
      speechClient: dependencies.speechClient,
      getVoiceChoice: dependencies.getVoiceChoice,
      createAudioContext: dependencies.createAudioContext,
      nativeAudioOutput: this.nativeAudioOutput ?? undefined,
      onSpeakingChanged: (isSpeaking) => this.handleSpeakingChanged(isSpeaking),
      onVoiceUnavailable: (reason, message) => this.handleSpeakerUnavailable(reason, message),
    });
    this.unsubscribeVoiceEvents = dependencies.subscribeVoiceEvents((event) =>
      this.handleVoiceEvent(event),
    );
    this.removeKeyListener = this.installEscapeListener();
    this.render();
  }

  public get currentPhase(): VoiceConversationPhase {
    return this.phase;
  }

  public get isActive(): boolean {
    return this.phase !== "idle";
  }

  public get muted(): boolean {
    return this.isMuted;
  }

  public syncCanStart(canStart: boolean): void {
    this.canStart = canStart;
    this.render();
  }

  /** Stops Voice Mode when the user switches to a different conversation, while
   * allowing the first turn of a brand-new chat to transition `null -> id`. */
  public syncActiveSessionID(nextSessionID: string | null): void {
    const previousSessionID = this.trackedSessionID;
    this.trackedSessionID = nextSessionID;
    if (previousSessionID !== null && nextSessionID !== previousSessionID && this.isActive) {
      void this.stop();
    }
  }

  public dispose(): void {
    this.isDisposed = true;
    this.sessionGeneration += 1;
    this.activeTurnID += 1;
    this.isAssistantStreamInFlight = false;
    this.cancelActiveTurnAudioAndTranscription(true);
    this.notices.dispose();
    this.unsubscribeVoiceEvents();
    this.removeKeyListener();
    if (this.phase !== "idle") {
      this.phase = "idle";
      this.syncHostBargeInGuard();
      void this.dependencies.voiceSessionStop().catch(() => undefined);
    } else {
      this.syncHostBargeInGuard();
    }
    this.bar.dispose();
  }

  /** Starts or stops Voice Mode from the composer waveform button click. Wakes
   * Web Audio synchronously before any await to satisfy WebKit autoplay rules. */
  public toggleFromUserGesture(): void {
    if (this.isDisposed) {
      return;
    }
    if (this.isActive) {
      void this.stop();
      return;
    }
    if (!this.canStart) {
      return;
    }
    this.speaker.wakeFromUserGesture();
    void this.start();
  }

  public async start(): Promise<void> {
    if (this.isDisposed || this.phase !== "idle" || !this.canStart) {
      return;
    }
    const generation = ++this.sessionGeneration;
    this.notices.cancelDownloadFollow();
    this.notices.clear();
    this.isMuted = false;
    this.isHostBargeInGuardArmed = false;
    this.isAssistantStreamInFlight = false;
    this.phase = "starting";
    this.render();

    // Await competing microphone/speech teardown (e.g. dictation) before opening
    // AVAudioEngine capture so the two sessions never contend for input hardware.
    const beforeStartPromise = this.dependencies.onBeforeStart?.();
    if (beforeStartPromise !== undefined) {
      await beforeStartPromise.catch(() => undefined);
      if (this.isStaleStartAttempt(generation)) {
        return;
      }
    }

    const readiness = await this.checkRequiredAudioModels();
    if (this.isStaleStartAttempt(generation)) {
      return;
    }
    if (readiness !== "ready") {
      this.handleReadinessFailure(readiness);
      return;
    }

    await this.startHostVoiceSession(generation);
  }

  public async stop(noticeMessage?: string): Promise<void> {
    if (this.phase === "idle") {
      return;
    }
    const hadActiveChatTurn =
      this.phase === "thinking" || this.phase === "speaking" || this.phase === "transcribing";
    const stopGeneration = ++this.sessionGeneration;
    this.activeTurnID += 1;
    this.isAssistantStreamInFlight = false;
    this.bar.restoreFocusIfInsideToolbar();
    this.phase = "idle";
    this.cancelActiveTurnAudioAndTranscription(true);
    this.isMuted = false;
    this.render();

    if (hadActiveChatTurn) {
      void this.dependencies.stopChatStream().catch(() => undefined);
    }
    try {
      await this.dependencies.voiceSessionStop();
    } catch {
      // Host cleanup is best-effort.
    }
    if (
      noticeMessage !== undefined &&
      noticeMessage.length > 0 &&
      !this.isDisposed &&
      this.sessionGeneration === stopGeneration &&
      this.phase === "idle"
    ) {
      this.notices.showDismissible(noticeMessage);
    }
  }

  public toggleMute(): void {
    if (!this.isActive || this.phase === "starting") {
      return;
    }
    this.isMuted = !this.isMuted;
    void this.dependencies.voiceSessionSetMuted(this.isMuted).catch(() => undefined);
    if (this.isMuted && this.phase === "listening") {
      this.phase = "muted";
    } else if (!this.isMuted && this.phase === "muted") {
      this.phase = "listening";
    }
    this.render();
  }

  public commitUtteranceNow(): void {
    if (this.phase !== "listening" || this.isMuted) {
      return;
    }
    void this.dependencies.voiceSessionCommitUtterance().catch(() => undefined);
  }

  private installEscapeListener(): () => void {
    const onDocumentKeyDown = (event: KeyboardEvent): void => {
      if (
        !this.bar.toolbar.isConnected ||
        !this.isActive ||
        event.key !== "Escape" ||
        event.defaultPrevented ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.shiftKey
      ) {
        return;
      }
      if (document.querySelector(BLOCKING_MODAL_SELECTOR) !== null) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      void this.stop();
    };
    document.addEventListener("keydown", onDocumentKeyDown, true);
    return () => document.removeEventListener("keydown", onDocumentKeyDown, true);
  }

  private isStaleStartAttempt(generation: number): boolean {
    return this.isDisposed || this.sessionGeneration !== generation || this.phase !== "starting";
  }

  private handleReadinessFailure(readiness: "missing_stt" | "missing_tts" | "unreachable"): void {
    this.speaker.stopSession();
    this.phase = "idle";
    this.render();
    if (readiness === "missing_stt") {
      this.notices.showMissingModel("stt");
    } else if (readiness === "missing_tts") {
      this.notices.showMissingModel("tts");
    } else {
      this.notices.showDismissible(
        "Could not reach Astronomical's local engine to start Voice Mode.",
      );
    }
  }

  private async startHostVoiceSession(generation: number): Promise<void> {
    let startOutcome: DictationStartResult;
    try {
      startOutcome = await this.dependencies.voiceSessionStart();
    } catch (error) {
      if (this.isStaleStartAttempt(generation)) {
        return;
      }
      this.speaker.stopSession();
      this.phase = "idle";
      this.render();
      this.notices.showDismissible(
        error instanceof Error ? error.message : "Could not start the microphone for Voice Mode.",
      );
      return;
    }

    if (this.isStaleStartAttempt(generation)) {
      // Only stop host capture when idle or disposed so a late Attempt 1
      // resolution never tears down an already-restarted Attempt 2 session.
      if (startOutcome.outcome === "started" && (this.isDisposed || this.phase === "idle")) {
        void this.dependencies.voiceSessionStop().catch(() => undefined);
      }
      return;
    }
    if (startOutcome.outcome === "permissionDenied") {
      this.speaker.stopSession();
      this.phase = "idle";
      this.render();
      this.notices.showPermissionDenied();
      return;
    }
    if (startOutcome.outcome === "unavailable") {
      this.speaker.stopSession();
      this.phase = "idle";
      this.render();
      this.notices.showDismissible(startOutcome.reason);
      return;
    }

    this.speaker.setNativePlaybackEnabled(startOutcome.handlesPlayback === true);
    this.phase = "listening";
    this.render();
  }

  private async checkRequiredAudioModels(): Promise<
    "ready" | "missing_stt" | "missing_tts" | "unreachable"
  > {
    try {
      const [hasTranscriptionModel, hasVoiceModel] = await Promise.all([
        this.dependencies.hasInstalledTranscriptionModel(),
        this.dependencies.hasInstalledVoiceModel(),
      ]);
      if (!hasTranscriptionModel) {
        return "missing_stt";
      }
      if (!hasVoiceModel) {
        return "missing_tts";
      }
      return "ready";
    } catch {
      return "unreachable";
    }
  }

  private handleVoiceEvent(event: VoiceSessionEvent): void {
    if (this.isDisposed || !this.isActive) {
      return;
    }
    if (event.type === "ended") {
      void this.stop(event.reason);
      return;
    }
    // Ignore premature audio/VAD events while `start()` is still awaiting host confirmation.
    if (this.phase === "starting") {
      return;
    }
    switch (event.type) {
      case "level":
        if (this.phase === "listening") {
          this.bar.setAudioLevel(event.level, event.level >= ACTIVE_SPEECH_LEVEL_THRESHOLD);
        }
        return;
      case "speechStarted":
        if (this.phase === "listening") {
          this.bar.setAudioLevel(SPEECH_ONSET_INITIAL_METER_LEVEL, true);
        }
        return;
      case "bargeIn":
        this.handleBargeIn();
        return;
      case "utterance":
        if (!this.isMuted && event.audioBase64.length > 0) {
          void this.runVoiceTurn(event.audioBase64, this.sessionGeneration);
        }
        return;
      case "speechAudioFinished":
        this.nativeAudioOutput?.handlePieceFinished(event.generation);
        return;
      case "speechAudioInterrupted":
        this.nativeAudioOutput?.handlePlaybackInterrupted(event.generation);
        return;
    }
  }

  private handleBargeIn(): void {
    if (this.phase !== "speaking" && this.phase !== "thinking" && this.phase !== "transcribing") {
      return;
    }
    this.activeTurnID += 1;
    this.isAssistantStreamInFlight = false;
    this.phase = this.isMuted ? "muted" : "listening";
    this.cancelActiveTurnAudioAndTranscription();
    void this.dependencies.stopChatStream().catch(() => undefined);
    this.render();
  }

  private async runVoiceTurn(audioBase64: string, generation: number): Promise<void> {
    const turnID = ++this.activeTurnID;
    const interruptsRunningTurn = this.phase === "thinking" || this.phase === "speaking";
    this.isAssistantStreamInFlight = false;
    // Enter "transcribing" before interrupting prior audio so handleSpeakingChanged(false)
    // never drops the host barge-in guard or clears native preRollBuffer mid-handoff.
    this.phase = "transcribing";
    this.cancelActiveTurnAudioAndTranscription();
    if (interruptsRunningTurn) {
      // Stop any in-flight LLM stream immediately so an empty or failed
      // interrupting transcription never leaves a silent orphaned stream running.
      void this.dependencies.stopChatStream().catch(() => undefined);
    }
    this.notices.clear();
    this.render();

    const transcribedText = await this.transcribeUtterance(audioBase64, generation, turnID);
    if (transcribedText === null || this.isStaleTurn(generation, turnID)) {
      return;
    }
    if (transcribedText.length === 0) {
      this.returnToIdleListening();
      return;
    }

    await this.dispatchSpokenTurn(transcribedText, generation, turnID);
  }

  private async transcribeUtterance(
    audioBase64: string,
    generation: number,
    turnID: number,
  ): Promise<string | null> {
    const abortController = new AbortController();
    this.activeTranscriptionAbort = abortController;
    try {
      const rawTranscript = await this.dependencies.transcribeWavBase64(
        audioBase64,
        abortController.signal,
      );
      if (this.isStaleTurn(generation, turnID) || abortController.signal.aborted) {
        return null;
      }
      return rawTranscript.trim();
    } catch (error) {
      if (this.isStaleTurn(generation, turnID) || abortController.signal.aborted) {
        return null;
      }
      if (error instanceof TranscriptionFetchFailure && error.kind === "no_model") {
        const stopGeneration = this.sessionGeneration + 1;
        await this.stop();
        if (!this.isDisposed && this.sessionGeneration === stopGeneration && this.phase === "idle") {
          this.notices.showMissingModel("stt");
        }
        return null;
      }
      this.notices.showBrief(
        error instanceof Error ? error.message : "Could not transcribe what you said.",
      );
      this.returnToIdleListening();
      return null;
    } finally {
      if (this.activeTranscriptionAbort === abortController) {
        this.activeTranscriptionAbort = null;
      }
    }
  }

  private async dispatchSpokenTurn(
    spokenText: string,
    generation: number,
    turnID: number,
  ): Promise<void> {
    // Ensure any previously interrupted LLM stream has unwound before sending.
    await this.dependencies.stopChatStream().catch(() => undefined);
    if (this.isStaleTurn(generation, turnID)) {
      return;
    }
    this.phase = "thinking";
    this.isAssistantStreamInFlight = true;
    this.render();
    this.speaker.beginTurn();

    const accepted = this.dependencies.sendVoiceTurn(spokenText, {
      turnInstructions: VOICE_TURN_GUIDANCE,
      onAssistantTextDelta: (delta) => {
        if (!this.isStaleTurn(generation, turnID)) {
          this.speaker.pushMarkdownDelta(delta);
        }
      },
      onTurnSettled: (completedNormally) => {
        this.handleAssistantTurnSettled(completedNormally, generation, turnID);
      },
    });
    if (!accepted) {
      this.isAssistantStreamInFlight = false;
      this.speaker.interrupt();
      this.returnToIdleListening();
    }
  }

  private handleAssistantTurnSettled(
    completedNormally: boolean,
    generation: number,
    turnID: number,
  ): void {
    if (this.isStaleTurn(generation, turnID)) {
      return;
    }
    this.isAssistantStreamInFlight = false;
    if (!completedNormally) {
      this.speaker.interrupt();
      this.returnToIdleListening();
      return;
    }
    void this.speaker.finishTurn().finally(() => {
      if (!this.isStaleTurn(generation, turnID)) {
        this.returnToIdleListening();
      }
    });
  }

  private handleSpeakingChanged(isSpeaking: boolean): void {
    if (this.isDisposed || !this.isActive) {
      return;
    }
    if (isSpeaking && (this.phase === "thinking" || this.phase === "speaking")) {
      this.phase = "speaking";
      this.render();
      return;
    }
    if (!isSpeaking && this.phase === "speaking" && this.isAssistantStreamInFlight) {
      this.phase = "thinking";
      this.render();
    }
  }

  /** Drives the native VAD's elevated barge-in threshold from `this.phase`
   * alone so Transcribing, Thinking, and Speaking are protected uniformly. */
  private syncHostBargeInGuard(): void {
    const shouldArmGuard =
      !this.isDisposed &&
      (this.phase === "transcribing" || this.phase === "thinking" || this.phase === "speaking");
    if (this.isHostBargeInGuardArmed === shouldArmGuard) {
      return;
    }
    this.isHostBargeInGuardArmed = shouldArmGuard;
    void this.dependencies.voiceSessionSetAssistantSpeaking(shouldArmGuard).catch(() => undefined);
  }

  private handleSpeakerUnavailable(reason: "no_voice" | "failed", message: string): void {
    if (this.isDisposed || !this.isActive) {
      return;
    }
    if (reason === "no_voice") {
      const stopGeneration = this.sessionGeneration + 1;
      void this.stop().then(() => {
        if (!this.isDisposed && this.sessionGeneration === stopGeneration && this.phase === "idle") {
          this.notices.showMissingModel("tts");
        }
      });
      return;
    }
    this.notices.showBrief(message);
  }

  private cancelActiveTurnAudioAndTranscription(shouldSuspendAudioContext = false): void {
    this.activeTranscriptionAbort?.abort();
    this.activeTranscriptionAbort = null;
    if (shouldSuspendAudioContext) {
      this.speaker.stopSession();
    } else {
      this.speaker.interrupt();
    }
  }

  private isStaleTurn(generation: number, turnID: number): boolean {
    return (
      this.isDisposed ||
      !this.isActive ||
      this.sessionGeneration !== generation ||
      this.activeTurnID !== turnID
    );
  }

  private returnToIdleListening(): void {
    this.isAssistantStreamInFlight = false;
    if (!this.isActive) {
      this.syncHostBargeInGuard();
      return;
    }
    this.phase = this.isMuted ? "muted" : "listening";
    this.render();
  }

  private render(): void {
    this.syncHostBargeInGuard();
    this.bar.render({
      phase: this.phase,
      isMuted: this.isMuted,
      canStart: this.canStart,
    });
  }
}
