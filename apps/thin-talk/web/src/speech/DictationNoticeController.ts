import { ModelDownloadPhase } from "../astro/ModelDownload";
import type { ModelDownloadProgress } from "../astro/ModelDownload";
import {
  DEFAULT_DICTATION_HUGGINGFACE_ID,
  DEFAULT_DICTATION_MODEL_LABEL,
} from "./TranscriptionClient";

const BRIEF_EMPTY_NOTICE_MS = 3_500;

export interface DictationNoticeDependencies {
  readonly composerElement: HTMLElement;
  readonly field: HTMLTextAreaElement;
  readonly followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
  readonly openModelsPage: () => void;
  readonly openMicrophoneSettings?: () => void;
  readonly isIdleForDeferredTranscription: () => boolean;
  readonly onDeferredAudioReadyToTranscribe: (audioBase64: string) => void;
}

export function insertTranscribedTextIntoField(
  field: HTMLTextAreaElement,
  transcribedText: string,
): void {
  const existingText = field.value;
  const selectionStart = typeof field.selectionStart === "number" ? field.selectionStart : existingText.length;
  const selectionEnd = typeof field.selectionEnd === "number" ? field.selectionEnd : existingText.length;
  const textBeforeCaret = existingText.slice(0, selectionStart);
  const textAfterCaret = existingText.slice(selectionEnd);
  const leadingSeparator = textBeforeCaret.length > 0 && !/\s$/.test(textBeforeCaret) ? " " : "";
  const trailingSeparator = textAfterCaret.length > 0 && !/^\s/.test(textAfterCaret) ? " " : "";
  const insertedSegment = `${leadingSeparator}${transcribedText}${trailingSeparator}`;
  field.value = `${textBeforeCaret}${insertedSegment}${textAfterCaret}`;
  const nextCaretOffset = textBeforeCaret.length + leadingSeparator.length + transcribedText.length;
  field.focus();
  field.setSelectionRange(nextCaretOffset, nextCaretOffset);
  field.dispatchEvent(new Event("input", { bubbles: true }));
}

/**
 * Owns `#composer-dictation-notice` above the message field, including Whisper
 * Base download progress and deferred-clip replay once installation finishes.
 */
export class DictationNoticeController {
  private readonly dependencies: DictationNoticeDependencies;
  private readonly noticeBar: HTMLElement;
  private readonly noticeText: HTMLElement;
  private readonly noticeActions: HTMLElement;
  private briefNoticeTimer: ReturnType<typeof setTimeout> | null = null;
  private stopFollowingDownload: (() => void) | null = null;
  private deferredAudioBase64: string | null = null;

  public constructor(dependencies: DictationNoticeDependencies) {
    this.dependencies = dependencies;
    const mounted = this.mountNoticeBar();
    this.noticeBar = mounted.noticeBannerElement;
    this.noticeText = mounted.noticeMessageElement;
    this.noticeActions = mounted.noticeActionsContainer;
  }

  public dispose(): void {
    this.clearNoticeTimers();
    this.cancelDeferredDownload();
  }

  public clearDeferredAudio(): void {
    this.deferredAudioBase64 = null;
  }

  public cancelDeferredDownload(): void {
    this.deferredAudioBase64 = null;
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = null;
  }

  public clearNotice(): void {
    this.clearNoticeTimers();
    this.noticeBar.hidden = true;
    this.noticeText.textContent = "";
    this.noticeActions.replaceChildren();
  }

  public showBriefNotice(message: string): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = message;
    this.noticeActions.replaceChildren(this.makeDismissButton());
    this.noticeBar.hidden = false;
    this.briefNoticeTimer = setTimeout(() => {
      this.briefNoticeTimer = null;
      this.clearNotice();
    }, BRIEF_EMPTY_NOTICE_MS);
  }

  public showDismissibleNotice(message: string): void {
    this.clearNoticeTimers();
    this.noticeText.textContent = message;
    this.noticeActions.replaceChildren(this.makeDismissButton());
    this.noticeBar.hidden = false;
  }

  public showPermissionDeniedNotice(): void {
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

  public showMissingModelNotice(recordedAudioBase64: string): void {
    this.deferredAudioBase64 = recordedAudioBase64;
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
      this.settleCompletedDownload();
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

  private settleCompletedDownload(): void {
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = null;
    const audioToTranscribe = this.deferredAudioBase64;
    this.deferredAudioBase64 = null;
    this.clearNotice();
    if (!this.dependencies.isIdleForDeferredTranscription()) {
      return;
    }
    if (audioToTranscribe !== null) {
      this.dependencies.onDeferredAudioReadyToTranscribe(audioToTranscribe);
    } else {
      this.showBriefNotice("Whisper Base is ready — press the microphone to dictate.");
    }
  }

  private clearNoticeTimers(): void {
    if (this.briefNoticeTimer !== null) {
      clearTimeout(this.briefNoticeTimer);
      this.briefNoticeTimer = null;
    }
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
}
