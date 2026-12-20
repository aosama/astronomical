import { ModelDownloadPhase } from "../astro/ModelDownload";
import type { ModelDownloadProgress } from "../astro/ModelDownload";
import type { DictationStartResult, DictationStopResult } from "../SessionBridge";
import {
  DEFAULT_DICTATION_HUGGINGFACE_ID,
  DEFAULT_DICTATION_MODEL_LABEL,
  TranscriptionFetchFailure,
} from "./TranscriptionClient";
import { createMicrophoneIcon, createSpinnerIcon } from "../ui/Icons";

/** Hold threshold (after recording actually begins) that turns release into push-to-talk stop. */
export const HOLD_TO_TALK_THRESHOLD_MS = 350;
const BRIEF_EMPTY_NOTICE_MS = 3_500;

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
 * Composer microphone button and inline dictation notice.
 *
 * Supports both click-to-toggle and press-and-hold dictation. Transcribed speech
 * is inserted into `#composer-input` for review rather than sent automatically,
 * so recognition mistakes can be fixed before sending.
 */
export class ComposerDictationControl {
  private readonly dependencies: ComposerDictationDependencies;
  private readonly now: () => number;
  private readonly dictateButton: HTMLButtonElement;
  private readonly cancelButton: HTMLButtonElement;
  private readonly noticeBar: HTMLElement;
  private readonly noticeText: HTMLElement;
  private readonly noticeActions: HTMLElement;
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
  private briefNoticeTimer: ReturnType<typeof setTimeout> | null = null;
  private stopFollowingDownload: (() => void) | null = null;
  private removeGlobalListeners: (() => void) | null = null;
  /** Retains a recorded WAV clip when no dictation model is installed yet, so
   * installing Whisper Base from the notice transcribes what was already said. */
  private deferredAudioBase64: string | null = null;

  public constructor(dependencies: ComposerDictationDependencies) {
    this.dependencies = dependencies;
    this.now = dependencies.now ?? (() => Date.now());
    const noticeElements = this.mountNoticeBar();
    this.noticeBar = noticeElements.noticeBannerElement;
    this.noticeText = noticeElements.noticeMessageElement;
    this.noticeActions = noticeElements.noticeActionsContainer;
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
    this.clearNoticeTimers();
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = null;
    this.deferredAudioBase64 = null;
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
    this.cancelDeferredDownload();
    this.clearNotice();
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
      this.isPointerHeld = false;
      this.phase = "idle";
      this.renderButton();
      this.showDismissibleNotice(
        error instanceof Error ? error.message : "Could not access the microphone.",
      );
      return;
    }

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
      this.isPointerHeld = false;
      this.phase = "idle";
      this.renderButton();
      this.showPermissionDeniedNotice();
      return;
    }
    if (startOutcome.outcome === "unavailable") {
      this.isPointerHeld = false;
      this.phase = "idle";
      this.renderButton();
      this.showDismissibleNotice(startOutcome.reason);
      return;
    }

    this.recordingStartedAtMs = this.now();
    this.phase = "recording";
    this.startTimer();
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
      this.showDismissibleNotice(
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
      this.showBriefNotice("No speech heard.");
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
      this.deferredAudioBase64 = null;
      this.phase = "idle";
      this.renderButton();
      if (transcribedText.length === 0) {
        this.showBriefNotice("No speech heard.");
        return;
      }
      this.clearNotice();
      this.insertIntoDraft(transcribedText);
    } catch (error) {
      if (this.isDisposed || this.recordingAttemptID !== attemptID) {
        return;
      }
      this.phase = "idle";
      this.renderButton();
      if (error instanceof TranscriptionFetchFailure && error.kind === "no_model") {
        this.deferredAudioBase64 = audioBase64;
        this.showMissingModelNotice();
        return;
      }
      this.showDismissibleNotice(
        error instanceof Error ? error.message : "Could not transcribe the recording.",
      );
    }
  }

  private insertIntoDraft(transcribedText: string): void {
    const field = this.dependencies.field;
    const existing = field.value;
    const selectionStart = typeof field.selectionStart === "number" ? field.selectionStart : existing.length;
    const selectionEnd = typeof field.selectionEnd === "number" ? field.selectionEnd : existing.length;
    const before = existing.slice(0, selectionStart);
    const after = existing.slice(selectionEnd);
    const leadingSeparator = before.length > 0 && !/\s$/.test(before) ? " " : "";
    const trailingSeparator = after.length > 0 && !/^\s/.test(after) ? " " : "";
    const inserted = `${leadingSeparator}${transcribedText}${trailingSeparator}`;
    field.value = `${before}${inserted}${after}`;
    const nextCaret = before.length + leadingSeparator.length + transcribedText.length;
    field.focus();
    field.setSelectionRange(nextCaret, nextCaret);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }

  private showPermissionDeniedNotice(): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = "Microphone access is turned off for Astronomical.";
    this.noticeActions.replaceChildren();

    if (this.dependencies.openMicrophoneSettings !== undefined) {
      const openSettingsButton = document.createElement("button");
      openSettingsButton.type = "button";
      openSettingsButton.id = "composer-dictation-open-settings";
      openSettingsButton.dataset.testid = "composer-dictation-open-settings";
      openSettingsButton.className = "composer__attachment-notice-action";
      openSettingsButton.textContent = "Open Microphone Settings";
      openSettingsButton.addEventListener("click", () => {
        this.dependencies.openMicrophoneSettings?.();
      });
      this.noticeActions.appendChild(openSettingsButton);
    }

    this.noticeActions.appendChild(this.makeDismissButton());
    this.noticeBar.hidden = false;
  }

  private showMissingModelNotice(): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = "Install a speech recognition model to dictate in Thin Talk.";
    this.noticeActions.replaceChildren();

    if (this.dependencies.followDownload !== undefined) {
      const installButton = document.createElement("button");
      installButton.type = "button";
      installButton.id = "composer-dictation-install";
      installButton.dataset.testid = "composer-dictation-install";
      installButton.className = "composer__attachment-notice-action";
      installButton.textContent = `Install ${DEFAULT_DICTATION_MODEL_LABEL}`;
      installButton.addEventListener("click", () => this.startModelDownload(installButton));
      this.noticeActions.appendChild(installButton);
    }

    const modelsButton = document.createElement("button");
    modelsButton.type = "button";
    modelsButton.id = "composer-dictation-open-models";
    modelsButton.dataset.testid = "composer-dictation-open-models";
    modelsButton.className =
      this.dependencies.followDownload !== undefined
        ? "composer__dictation-secondary-action"
        : "composer__attachment-notice-action";
    modelsButton.textContent = "Open Models";
    modelsButton.addEventListener("click", () => {
      this.cancelDeferredDownload();
      this.clearNotice();
      this.dependencies.openModelsPage();
    });
    this.noticeActions.appendChild(modelsButton);
    this.noticeActions.appendChild(this.makeDismissButton());
    this.noticeBar.hidden = false;
  }

  private startModelDownload(installButton: HTMLButtonElement): void {
    const followDownload = this.dependencies.followDownload;
    if (followDownload === undefined) {
      return;
    }
    installButton.disabled = true;
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = followDownload(DEFAULT_DICTATION_HUGGINGFACE_ID, (progress) => {
      this.handleModelDownloadProgress(installButton, progress);
    });
  }

  private handleModelDownloadProgress(
    installButton: HTMLButtonElement,
    progress: ModelDownloadProgress,
  ): void {
    if (progress.phase === ModelDownloadPhase.DOWNLOADING || progress.phase === ModelDownloadPhase.STARTING) {
      const percentage =
        progress.bytesTotal > 0
          ? ` ${Math.min(99, Math.round((progress.bytesCompleted / progress.bytesTotal) * 100))}%`
          : "";
      this.noticeText.textContent = `Downloading Whisper Base…${percentage}`;
      installButton.textContent = `Downloading…${percentage}`;
      return;
    }
    if (progress.phase === ModelDownloadPhase.WAITING) {
      this.noticeText.textContent = "Waiting in queue to download Whisper Base…";
      installButton.textContent = "Queued…";
      return;
    }
    if (progress.phase === ModelDownloadPhase.FINISHING) {
      this.noticeText.textContent = "Checking Whisper Base…";
      installButton.textContent = "Finishing…";
      return;
    }
    if (progress.phase === ModelDownloadPhase.READY) {
      this.stopFollowingDownload?.();
      this.stopFollowingDownload = null;
      const audioToTranscribe = this.deferredAudioBase64;
      this.deferredAudioBase64 = null;
      this.clearNotice();
      if (this.phase !== "idle") {
        // Never clobber an active recording or transcription session.
        return;
      }
      if (audioToTranscribe !== null) {
        void this.transcribeRecordedAudio(audioToTranscribe);
      } else {
        this.showBriefNotice("Whisper Base is ready — press the microphone to dictate.");
      }
      return;
    }
    if (progress.phase === ModelDownloadPhase.FAILED || progress.phase === ModelDownloadPhase.BUSY) {
      this.stopFollowingDownload?.();
      this.stopFollowingDownload = null;
      installButton.disabled = false;
      installButton.textContent = `Retry ${DEFAULT_DICTATION_MODEL_LABEL}`;
      this.noticeText.textContent =
        progress.phase === ModelDownloadPhase.BUSY
          ? "Another paused download is holding the queue in Models."
          : "Could not download Whisper Base. Try again or open Models.";
    }
  }

  private showBriefNotice(message: string): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = message;
    this.noticeActions.replaceChildren(this.makeDismissButton());
    this.noticeBar.hidden = false;
    this.briefNoticeTimer = setTimeout(() => {
      this.briefNoticeTimer = null;
      this.clearNotice();
    }, BRIEF_EMPTY_NOTICE_MS);
  }

  private showDismissibleNotice(message: string): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = message;
    this.noticeActions.replaceChildren(this.makeDismissButton());
    this.noticeBar.hidden = false;
  }

  private clearNotice(): void {
    this.clearNoticeTimers();
    this.noticeBar.hidden = true;
    this.noticeText.textContent = "";
    this.noticeActions.replaceChildren();
  }

  private clearNoticeTimers(): void {
    if (this.briefNoticeTimer !== null) {
      clearTimeout(this.briefNoticeTimer);
      this.briefNoticeTimer = null;
    }
  }

  private cancelDeferredDownload(): void {
    this.deferredAudioBase64 = null;
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = null;
  }

  private makeDismissButton(): HTMLButtonElement {
    const dismissButton = document.createElement("button");
    dismissButton.type = "button";
    dismissButton.className = "composer__attachment-notice-dismiss";
    dismissButton.setAttribute("aria-label", "Dismiss dictation notice");
    dismissButton.textContent = "×";
    dismissButton.addEventListener("click", () => {
      this.cancelDeferredDownload();
      this.clearNotice();
    });
    return dismissButton;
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
      return;
    }
    this.recordingTimerSpan = null;
    if (isStarting) {
      this.dictateButton.disabled = true;
      this.dictateButton.setAttribute("aria-label", "Starting microphone");
      this.dictateButton.title = "Starting microphone…";
      if (this.renderedButtonPhase !== "starting") {
        this.dictateButton.replaceChildren(createMicrophoneIcon());
        this.renderedButtonPhase = "starting";
      }
      return;
    }
    if (isTranscribing) {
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
    const onPointerCancel = (): void => {
      this.isPointerHeld = false;
      clearClickSuppressionOnNextTask();
    };
    const onWindowBlur = (): void => {
      // A macOS system permission dialog steals window focus; release the hold
      // latch so granting permission leaves recording open in toggle mode.
      this.isPointerHeld = false;
      clearClickSuppressionOnNextTask();
    };
    window.addEventListener("pointerup", releaseHeldPointer);
    window.addEventListener("pointercancel", onPointerCancel);
    window.addEventListener("blur", onWindowBlur);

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
      window.removeEventListener("pointercancel", onPointerCancel);
      window.removeEventListener("blur", onWindowBlur);
      document.removeEventListener("keydown", onDocumentKeyDown, true);
    };
  }

  private mountNoticeBar(): {
    noticeBannerElement: HTMLElement;
    noticeMessageElement: HTMLElement;
    noticeActionsContainer: HTMLElement;
  } {
    const noticeBannerElement = document.createElement("div");
    noticeBannerElement.id = "composer-dictation-notice";
    noticeBannerElement.dataset.testid = "composer-dictation-notice";
    noticeBannerElement.className = "composer__attachment-notice composer__dictation-notice";
    noticeBannerElement.setAttribute("role", "status");
    noticeBannerElement.setAttribute("aria-live", "polite");
    noticeBannerElement.hidden = true;

    const noticeMessageElement = document.createElement("span");
    noticeMessageElement.className = "composer__attachment-notice-text";
    noticeMessageElement.dataset.testid = "composer-dictation-notice-text";

    const noticeActionsContainer = document.createElement("div");
    noticeActionsContainer.className = "composer__dictation-notice-actions";

    noticeBannerElement.append(noticeMessageElement, noticeActionsContainer);
    this.dependencies.composerElement.insertBefore(noticeBannerElement, this.dependencies.field);
    return { noticeBannerElement, noticeMessageElement, noticeActionsContainer };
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
    const rightGroup = this.dependencies.composerElement.querySelector(
      ".composer__actions > .composer__group:last-child",
    );
    const sendButton = rightGroup?.querySelector("#composer-send") ?? null;
    rightGroup?.insertBefore(cancelDictationButton, sendButton);
    return cancelDictationButton;
  }

  private mountDictateButton(): HTMLButtonElement {
    const dictateToggleButton = document.createElement("button");
    dictateToggleButton.type = "button";
    dictateToggleButton.id = "composer-dictate";
    dictateToggleButton.dataset.testid = "composer-dictate";
    dictateToggleButton.className = "composer__icon composer__dictate";
    const rightGroup = this.dependencies.composerElement.querySelector(
      ".composer__actions > .composer__group:last-child",
    );
    const sendButton = rightGroup?.querySelector("#composer-send") ?? null;
    rightGroup?.insertBefore(dictateToggleButton, sendButton);
    return dictateToggleButton;
  }
}
