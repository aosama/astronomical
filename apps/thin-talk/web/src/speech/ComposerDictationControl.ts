import type { ModelDownloadProgress } from "../astro/ModelDownload";
import type { DictationStartResult, DictationStopResult } from "../bridge/SessionBridge";
import { createMicrophoneIcon, createSpinnerIcon } from "../ui/Icons";
import {
  DictationNoticeController,
  insertTranscribedTextIntoField,
} from "./DictationNoticeController";
import { TranscriptionFetchFailure } from "./TranscriptionClient";

/** Hold threshold (after recording actually begins) that turns release into push-to-talk stop. */
export const HOLD_TO_TALK_THRESHOLD_MS = 350;

export type DictationPhase = "idle" | "starting" | "recording" | "transcribing";

export interface ComposerDictationDependencies {
  readonly composerElement: HTMLElement;
  readonly field: HTMLTextAreaElement;
  readonly startDictation: () => Promise<DictationStartResult>;
  readonly stopDictation: () => Promise<DictationStopResult>;
  readonly cancelDictation: () => Promise<void>;
  readonly transcribeWavBase64: (audioBase64: string) => Promise<string>;
  readonly followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
  readonly openModelsPage: () => void;
  readonly openMicrophoneSettings?: () => void;
  readonly onBeforeRecord?: () => void | Promise<void>;
  readonly now?: () => number;
}

/**
 * Composer microphone button and push-to-talk / toggle dictation lifecycle.
 *
 * Supports both click-to-toggle and press-and-hold dictation. Transcribed speech
 * is inserted into `#composer-input` for review rather than sent automatically,
 * so recognition mistakes can be fixed before sending.
 */
export class ComposerDictationControl {
  private readonly dependencies: ComposerDictationDependencies;
  private readonly now: () => number;
  private readonly noticeController: DictationNoticeController;
  private readonly dictateButton: HTMLButtonElement;
  private readonly cancelButton: HTMLButtonElement;
  private phase: DictationPhase = "idle";
  private renderedButtonPhase: DictationPhase | null = null;
  private recordingTimerSpan: HTMLSpanElement | null = null;
  private recordingAttemptID = 0;
  private isDisposed = false;
  private acceptsInput = true;
  private recordingStartedAtMs = 0;
  private isPointerHeld = false;
  private suppressClickAfterPointerStart = false;
  private timerInterval: ReturnType<typeof setInterval> | null = null;
  private removeGlobalListeners: (() => void) | null = null;

  public constructor(dependencies: ComposerDictationDependencies) {
    this.dependencies = dependencies;
    this.now = dependencies.now ?? (() => Date.now());
    this.noticeController = new DictationNoticeController({
      composerElement: dependencies.composerElement,
      field: dependencies.field,
      followDownload: dependencies.followDownload,
      openModelsPage: dependencies.openModelsPage,
      openMicrophoneSettings: dependencies.openMicrophoneSettings,
      isIdleForDeferredTranscription: () => !this.isDisposed && this.phase === "idle",
      onDeferredAudioReadyToTranscribe: (audioBase64) => {
        void this.transcribeRecordedAudio(audioBase64);
      },
    });
    this.cancelButton = this.mountCancelButton();
    this.dictateButton = this.mountDictateButton();
    this.renderButton();
    this.wireEvents();
  }

  public get currentPhase(): DictationPhase {
    return this.phase;
  }

  public get isRecordingOrStarting(): boolean {
    return this.phase === "starting" || this.phase === "recording";
  }

  public dispose(): void {
    this.isDisposed = true;
    this.recordingAttemptID += 1;
    this.stopTimer();
    this.noticeController.dispose();
    this.removeGlobalListeners?.();
    this.removeGlobalListeners = null;
  }

  public syncAcceptsInput(acceptsInput: boolean): void {
    this.acceptsInput = acceptsInput;
    if (!acceptsInput && this.isRecordingOrStarting) {
      void this.cancelRecording(false);
      return;
    }
    this.renderButton();
  }

  /** Cancels an active recording without touching the composer draft. */
  public async cancelRecording(shouldFocusField = true): Promise<void> {
    if (!this.isRecordingOrStarting) {
      return;
    }
    this.recordingAttemptID += 1;
    this.isPointerHeld = false;
    this.stopTimer();
    this.phase = "idle";
    this.renderButton();
    try {
      await this.dependencies.cancelDictation();
    } catch {
      // Host cleanup is best-effort.
    }
    if (shouldFocusField && !this.isDisposed && this.acceptsInput && this.dependencies.field.isConnected) {
      this.dependencies.field.focus();
    }
  }

  private async beginRecording(): Promise<void> {
    if (this.isDisposed || this.phase !== "idle" || !this.acceptsInput) {
      return;
    }
    const attemptID = ++this.recordingAttemptID;
    this.noticeController.cancelDeferredDownload();
    this.noticeController.clearNotice();
    this.phase = "starting";
    this.renderButton();
    // Only await when the callback returns a promise so synchronous callers
    // preserve immediate mic acquisition without an extra microtask delay.
    const beforeRecordPromise = this.dependencies.onBeforeRecord?.();
    if (beforeRecordPromise !== undefined) {
      await beforeRecordPromise.catch(() => undefined);
      if (this.isDisposed || this.phase !== "starting" || this.recordingAttemptID !== attemptID) {
        return;
      }
    }

    let startOutcome: DictationStartResult;
    try {
      startOutcome = await this.dependencies.startDictation();
    } catch (error) {
      if (this.isDisposed || this.phase !== "starting" || this.recordingAttemptID !== attemptID) {
        return;
      }
      this.resetToIdleAfterStartFailure();
      this.noticeController.showDismissibleNotice(
        error instanceof Error ? error.message : "Could not access the microphone.",
      );
      return;
    }

    this.settleStartDictationOutcome(startOutcome, attemptID);
  }

  private settleStartDictationOutcome(startOutcome: DictationStartResult, attemptID: number): void {
    const currentPhase = this.currentPhase;
    if (this.isDisposed || currentPhase !== "starting" || this.recordingAttemptID !== attemptID) {
      // Only stop host capture when idle or torn down so a stale Attempt 1
      // resolving late never cancels an already-started Attempt 2.
      if (startOutcome.outcome === "started" && (this.isDisposed || currentPhase === "idle")) {
        void this.dependencies.cancelDictation().catch(() => undefined);
      }
      return;
    }
    if (startOutcome.outcome === "permissionDenied") {
      this.resetToIdleAfterStartFailure();
      this.noticeController.showPermissionDeniedNotice();
      return;
    }
    if (startOutcome.outcome === "unavailable") {
      this.resetToIdleAfterStartFailure();
      this.noticeController.showDismissibleNotice(startOutcome.reason);
      return;
    }
    this.recordingStartedAtMs = this.now();
    this.phase = "recording";
    this.startTimer();
    this.renderButton();
  }

  private resetToIdleAfterStartFailure(): void {
    this.isPointerHeld = false;
    this.phase = "idle";
    this.renderButton();
  }

  private async stopAndTranscribe(): Promise<void> {
    if (this.isDisposed || this.phase !== "recording") {
      return;
    }
    const attemptID = this.recordingAttemptID;
    this.isPointerHeld = false;
    this.stopTimer();
    this.phase = "transcribing";
    this.renderButton();

    let stopOutcome: DictationStopResult;
    try {
      stopOutcome = await this.dependencies.stopDictation();
    } catch (error) {
      if (this.isDisposed || this.recordingAttemptID !== attemptID) {
        return;
      }
      this.phase = "idle";
      this.renderButton();
      this.noticeController.showDismissibleNotice(
        error instanceof Error ? error.message : "Could not finish recording audio.",
      );
      return;
    }

    if (this.isDisposed || this.recordingAttemptID !== attemptID) {
      return;
    }
    if (stopOutcome.outcome === "empty") {
      this.phase = "idle";
      this.renderButton();
      this.noticeController.showBriefNotice("No speech heard.");
      return;
    }
    await this.transcribeRecordedAudio(stopOutcome.audioBase64, attemptID);
  }

  private async transcribeRecordedAudio(audioBase64: string, attemptID = this.recordingAttemptID): Promise<void> {
    if (this.isDisposed || this.recordingAttemptID !== attemptID) {
      return;
    }
    this.phase = "transcribing";
    this.renderButton();
    try {
      const transcribedText = await this.dependencies.transcribeWavBase64(audioBase64);
      if (this.isDisposed || this.recordingAttemptID !== attemptID) {
        return;
      }
      this.noticeController.clearDeferredAudio();
      this.phase = "idle";
      this.renderButton();
      if (transcribedText.length === 0) {
        this.noticeController.showBriefNotice("No speech heard.");
        return;
      }
      this.noticeController.clearNotice();
      insertTranscribedTextIntoField(this.dependencies.field, transcribedText);
    } catch (error) {
      if (this.isDisposed || this.recordingAttemptID !== attemptID) {
        return;
      }
      this.phase = "idle";
      this.renderButton();
      if (error instanceof TranscriptionFetchFailure && error.kind === "no_model") {
        this.noticeController.showMissingModelNotice(audioBase64);
        return;
      }
      this.noticeController.showDismissibleNotice(
        error instanceof Error ? error.message : "Could not transcribe the recording.",
      );
    }
  }

  private startTimer(): void {
    this.stopTimer();
    this.timerInterval = setInterval(() => {
      if (this.phase === "recording") {
        this.updateElapsedTimerText();
      }
    }, 250);
  }

  private stopTimer(): void {
    if (this.timerInterval !== null) {
      clearInterval(this.timerInterval);
      this.timerInterval = null;
    }
  }

  private formattedElapsedTime(): string {
    const elapsedSeconds = Math.max(0, Math.floor((this.now() - this.recordingStartedAtMs) / 1000));
    const minutes = Math.floor(elapsedSeconds / 60);
    const seconds = String(elapsedSeconds % 60).padStart(2, "0");
    return `${minutes}:${seconds}`;
  }

  private updateElapsedTimerText(): void {
    if (this.recordingTimerSpan !== null) {
      this.recordingTimerSpan.textContent = this.formattedElapsedTime();
    }
  }

  private renderButton(): void {
    const isRecording = this.phase === "recording";
    const isStarting = this.phase === "starting";
    const isTranscribing = this.phase === "transcribing";

    this.cancelButton.hidden = !isRecording;
    this.dictateButton.classList.toggle("composer__dictate--recording", isRecording);
    this.dictateButton.classList.toggle("composer__dictate--busy", isStarting || isTranscribing);
    this.dictateButton.setAttribute("aria-pressed", isRecording ? "true" : "false");

    if (isRecording) {
      this.renderRecordingButton();
      return;
    }
    this.recordingTimerSpan = null;
    if (isStarting) {
      this.renderStartingButton();
      return;
    }
    if (isTranscribing) {
      this.renderTranscribingButton();
      return;
    }
    this.dictateButton.disabled = !this.acceptsInput;
    this.dictateButton.setAttribute("aria-label", "Dictate message");
    this.dictateButton.title = "Dictate message (click or hold to talk)";
    if (this.renderedButtonPhase !== "idle") {
      this.dictateButton.replaceChildren(createMicrophoneIcon());
      this.renderedButtonPhase = "idle";
    }
  }

  private renderRecordingButton(): void {
    this.dictateButton.disabled = false;
    this.dictateButton.setAttribute("aria-label", "Stop dictation and transcribe");
    this.dictateButton.title = "Click to finish and transcribe";
    if (this.renderedButtonPhase !== "recording" || this.recordingTimerSpan === null) {
      const stopDot = document.createElement("span");
      stopDot.className = "composer__dictate-dot";
      stopDot.setAttribute("aria-hidden", "true");
      const timerSpan = document.createElement("span");
      timerSpan.className = "composer__dictate-timer";
      timerSpan.dataset.testid = "composer-dictate-timer";
      this.dictateButton.replaceChildren(stopDot, timerSpan);
      this.recordingTimerSpan = timerSpan;
      this.renderedButtonPhase = "recording";
    }
    this.updateElapsedTimerText();
  }

  private renderStartingButton(): void {
    this.dictateButton.disabled = true;
    this.dictateButton.setAttribute("aria-label", "Starting microphone");
    this.dictateButton.title = "Starting microphone…";
    if (this.renderedButtonPhase !== "starting") {
      this.dictateButton.replaceChildren(createMicrophoneIcon());
      this.renderedButtonPhase = "starting";
    }
  }

  private renderTranscribingButton(): void {
    this.dictateButton.disabled = true;
    this.dictateButton.setAttribute("aria-label", "Transcribing dictation");
    this.dictateButton.title = "Transcribing…";
    if (this.renderedButtonPhase !== "transcribing") {
      const statusSpan = document.createElement("span");
      statusSpan.className = "composer__dictate-status";
      statusSpan.textContent = "Transcribing…";
      this.dictateButton.replaceChildren(createSpinnerIcon("composer__dictate-spinner"), statusSpan);
      this.renderedButtonPhase = "transcribing";
    }
  }

  private wireEvents(): void {
    // Recording starts on `pointerdown` so push-to-talk captures the first word
    // immediately. Suppressing the synthesized `click` that follows `pointerup`
    // on the same press keeps a short tap in recording toggle mode; resetting
    // the latch on the next task ensures dragging off the button before release
    // never swallows the user's subsequent stop click.
    const clearClickSuppressionOnNextTask = (): void => {
      if (!this.suppressClickAfterPointerStart) {
        return;
      }
      setTimeout(() => {
        this.suppressClickAfterPointerStart = false;
      }, 0);
    };

    this.dictateButton.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || this.phase !== "idle" || !this.acceptsInput) {
        return;
      }
      this.isPointerHeld = true;
      this.suppressClickAfterPointerStart = true;
      void this.beginRecording();
    });

    const releaseHeldPointer = (): void => {
      clearClickSuppressionOnNextTask();
      if (!this.isPointerHeld) {
        return;
      }
      this.isPointerHeld = false;
      if (
        this.phase === "recording" &&
        this.now() - this.recordingStartedAtMs >= HOLD_TO_TALK_THRESHOLD_MS
      ) {
        void this.stopAndTranscribe();
      }
    };
    const releaseLatchWithoutStopping = (): void => {
      // A macOS system permission dialog steals window focus; release the hold
      // latch so granting permission leaves recording open in toggle mode.
      this.isPointerHeld = false;
      clearClickSuppressionOnNextTask();
    };
    window.addEventListener("pointerup", releaseHeldPointer);
    window.addEventListener("pointercancel", releaseLatchWithoutStopping);
    window.addEventListener("blur", releaseLatchWithoutStopping);

    this.dictateButton.addEventListener("click", () => {
      if (this.suppressClickAfterPointerStart) {
        this.suppressClickAfterPointerStart = false;
        return;
      }
      if (this.phase === "idle") {
        void this.beginRecording();
      } else if (this.phase === "recording") {
        void this.stopAndTranscribe();
      }
    });

    this.cancelButton.addEventListener("click", () => {
      void this.cancelRecording();
    });

    const onDocumentKeyDown = (event: KeyboardEvent): void => {
      if (!this.dictateButton.isConnected) {
        return;
      }
      if (event.key === "Escape" && this.isRecordingOrStarting) {
        event.preventDefault();
        event.stopPropagation();
        void this.cancelRecording();
      }
    };
    document.addEventListener("keydown", onDocumentKeyDown, true);
    this.removeGlobalListeners = () => {
      window.removeEventListener("pointerup", releaseHeldPointer);
      window.removeEventListener("pointercancel", releaseLatchWithoutStopping);
      window.removeEventListener("blur", releaseLatchWithoutStopping);
      document.removeEventListener("keydown", onDocumentKeyDown, true);
    };
  }

  private mountCancelButton(): HTMLButtonElement {
    const cancelDictationButton = document.createElement("button");
    cancelDictationButton.type = "button";
    cancelDictationButton.id = "composer-dictate-cancel";
    cancelDictationButton.dataset.testid = "composer-dictate-cancel";
    cancelDictationButton.className = "composer__dictate-cancel";
    cancelDictationButton.setAttribute("aria-label", "Cancel dictation");
    cancelDictationButton.title = "Cancel dictation (Esc)";
    cancelDictationButton.textContent = "Cancel";
    cancelDictationButton.hidden = true;
    this.insertBeforeSendButton(cancelDictationButton);
    return cancelDictationButton;
  }

  private mountDictateButton(): HTMLButtonElement {
    const dictateToggleButton = document.createElement("button");
    dictateToggleButton.type = "button";
    dictateToggleButton.id = "composer-dictate";
    dictateToggleButton.dataset.testid = "composer-dictate";
    dictateToggleButton.className = "composer__icon composer__dictate";
    this.insertBeforeSendButton(dictateToggleButton);
    return dictateToggleButton;
  }

  private insertBeforeSendButton(controlButton: HTMLButtonElement): void {
    const rightGroup = this.dependencies.composerElement.querySelector(
      ".composer__actions > .composer__group:last-child",
    );
    const sendButton = rightGroup?.querySelector("#composer-send") ?? null;
    rightGroup?.insertBefore(controlButton, sendButton);
  }
}
