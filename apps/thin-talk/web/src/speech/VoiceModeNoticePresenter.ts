import { ModelDownloadPhase } from "../astro/ModelDownload";
import type { ModelDownloadProgress } from "../astro/ModelDownload";
import {
  DEFAULT_DICTATION_HUGGINGFACE_ID,
  DEFAULT_DICTATION_MODEL_LABEL,
} from "./TranscriptionClient";
import type { VoiceConversationBar, VoiceNoticeActionSpec } from "./VoiceConversationBar";
import {
  DEFAULT_VOICE_HUGGINGFACE_ID,
  DEFAULT_VOICE_MODEL_LABEL,
} from "./VoiceTurnGuidance";

const BRIEF_NOTICE_DURATION_MILLISECONDS = 4_000;

export interface VoiceModeNoticeDependencies {
  readonly bar: VoiceConversationBar;
  readonly isDisposed: () => boolean;
  readonly openMicrophoneSettings?: () => void;
  readonly followDownload?: (
    huggingfaceID: string,
    onProgress: (progress: ModelDownloadProgress) => void,
  ) => () => void;
  readonly openModelsPage: () => void;
}

/**
 * Owns Voice Mode's inline composer notices: microphone permission guidance,
 * missing Whisper/Kokoro one-click install progress, and brief/dismissible
 * error banners.
 */
export class VoiceModeNoticePresenter {
  private readonly dependencies: VoiceModeNoticeDependencies;
  private briefNoticeTimer: ReturnType<typeof setTimeout> | null = null;
  private stopFollowingDownload: (() => void) | null = null;

  public constructor(dependencies: VoiceModeNoticeDependencies) {
    this.dependencies = dependencies;
  }

  public showPermissionDenied(): void {
    this.clearNoticeTimer();
    const noticeActionButtons: VoiceNoticeActionSpec[] = [];
    if (this.dependencies.openMicrophoneSettings !== undefined) {
      noticeActionButtons.push({
        id: "voice-mode-open-settings",
        label: "Open Microphone Settings",
        style: "primary",
        onClick: () => {
          this.dependencies.openMicrophoneSettings?.();
        },
      });
    }
    noticeActionButtons.push(this.makeDismissAction());
    this.dependencies.bar.showNotice(
      "Microphone access is turned off for Astronomical.",
      noticeActionButtons,
    );
  }

  public showMissingModel(kind: "stt" | "tts"): void {
    this.clearNoticeTimer();
    const isTranscriptionModel = kind === "stt";
    const huggingfaceID = isTranscriptionModel
      ? DEFAULT_DICTATION_HUGGINGFACE_ID
      : DEFAULT_VOICE_HUGGINGFACE_ID;
    const modelLabel = isTranscriptionModel
      ? DEFAULT_DICTATION_MODEL_LABEL
      : DEFAULT_VOICE_MODEL_LABEL;
    const promptMessage = isTranscriptionModel
      ? "Install a speech recognition model to use Voice Mode."
      : "Install a voice model to hear replies in Voice Mode.";
    const noticeActionButtons: VoiceNoticeActionSpec[] = [];

    if (this.dependencies.followDownload !== undefined) {
      noticeActionButtons.push({
        id: "voice-mode-install-model",
        label: `Install ${modelLabel}`,
        style: "primary",
        onClick: (installButton) =>
          this.startModelDownload(installButton, huggingfaceID, modelLabel),
      });
    }
    noticeActionButtons.push(
      {
        id: "voice-mode-open-models",
        label: "Open Models",
        style: this.dependencies.followDownload !== undefined ? "secondary" : "primary",
        onClick: () => {
          this.cancelDownloadFollow();
          this.clear();
          this.dependencies.openModelsPage();
        },
      },
      this.makeDismissAction(),
    );
    this.dependencies.bar.showNotice(promptMessage, noticeActionButtons);
  }

  public showBrief(message: string): void {
    this.clearNoticeTimer();
    this.dependencies.bar.showNotice(message, [this.makeDismissAction()]);
    this.briefNoticeTimer = setTimeout(() => {
      this.briefNoticeTimer = null;
      this.clear();
    }, BRIEF_NOTICE_DURATION_MILLISECONDS);
  }

  public showDismissible(message: string): void {
    this.clearNoticeTimer();
    this.dependencies.bar.showNotice(message, [this.makeDismissAction()]);
  }

  public clear(): void {
    this.clearNoticeTimer();
    this.dependencies.bar.clearNotice();
  }

  public cancelDownloadFollow(): void {
    this.stopFollowingDownload?.();
    this.stopFollowingDownload = null;
  }

  public dispose(): void {
    this.clearNoticeTimer();
    this.cancelDownloadFollow();
  }

  private startModelDownload(
    installButton: HTMLButtonElement,
    huggingfaceID: string,
    modelLabel: string,
  ): void {
    const followDownload = this.dependencies.followDownload;
    if (followDownload === undefined) {
      return;
    }
    installButton.disabled = true;
    this.cancelDownloadFollow();
    this.stopFollowingDownload = followDownload(huggingfaceID, (progress) => {
      this.handleDownloadProgress(installButton, modelLabel, progress);
    });
  }

  private handleDownloadProgress(
    installButton: HTMLButtonElement,
    modelLabel: string,
    progress: ModelDownloadProgress,
  ): void {
    if (this.dependencies.isDisposed()) {
      return;
    }
    if (
      progress.phase === ModelDownloadPhase.DOWNLOADING ||
      progress.phase === ModelDownloadPhase.STARTING
    ) {
      const percentage =
        progress.bytesTotal > 0
          ? ` ${Math.min(99, Math.round((progress.bytesCompleted / progress.bytesTotal) * 100))}%`
          : "";
      this.dependencies.bar.updateNoticeMessage(`Downloading ${modelLabel}…${percentage}`);
      installButton.textContent = `Downloading…${percentage}`;
      return;
    }
    if (progress.phase === ModelDownloadPhase.WAITING) {
      this.dependencies.bar.updateNoticeMessage(`Waiting in queue to download ${modelLabel}…`);
      installButton.textContent = "Queued…";
      return;
    }
    if (progress.phase === ModelDownloadPhase.FINISHING) {
      this.dependencies.bar.updateNoticeMessage(`Checking ${modelLabel}…`);
      installButton.textContent = "Finishing…";
      return;
    }
    if (progress.phase === ModelDownloadPhase.READY) {
      this.cancelDownloadFollow();
      this.showBrief(`${modelLabel} is ready — click the waveform button to start Voice Mode.`);
      return;
    }
    if (progress.phase === ModelDownloadPhase.FAILED || progress.phase === ModelDownloadPhase.BUSY) {
      this.cancelDownloadFollow();
      installButton.disabled = false;
      installButton.textContent = `Retry ${modelLabel}`;
      this.dependencies.bar.updateNoticeMessage(
        progress.phase === ModelDownloadPhase.BUSY
          ? "Another paused download is holding the queue in Models."
          : `Could not download ${modelLabel}. Try again or open Models.`,
      );
    }
  }

  private clearNoticeTimer(): void {
    if (this.briefNoticeTimer !== null) {
      clearTimeout(this.briefNoticeTimer);
      this.briefNoticeTimer = null;
    }
  }

  private makeDismissAction(): VoiceNoticeActionSpec {
    return {
      id: "voice-mode-notice-dismiss",
      label: "×",
      style: "dismiss",
      ariaLabel: "Dismiss voice mode notice",
      onClick: () => {
        this.cancelDownloadFollow();
        this.clear();
      },
    };
  }
}
