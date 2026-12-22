import type { LibraryDownloadStatus } from "../daemon/LibraryDownloadStatus";
import {
  ModelUpdateRefusal,
  formatBinaryGigabytes,
  modelUpdateRevisionKey,
  shortRevisionLabel,
} from "./ModelUpdateTypes";
import type {
  ApplyModelUpdateResult,
  AvailableModelUpdate,
  DeferModelUpdateResult,
  ModelUpdatesResponse,
} from "./ModelUpdateTypes";

const DEFAULT_PROGRESS_POLL_MILLIS = 500;
const DEFAULT_REMINDER_CHECK_INTERVAL_MILLIS = 15 * 60 * 1_000;
const FALLBACK_LOCAL_SNOOZE_MILLIS = 4 * 60 * 60 * 1_000;
const DIALOG_TITLE_ID = "model-update-dialog-title";

/** Network surface the permission dialog needs from the daemon. */
export interface ModelUpdateDialogClient {
  fetchModelUpdates(signal?: AbortSignal): Promise<ModelUpdatesResponse>;
  checkModelUpdates(signal?: AbortSignal): Promise<ModelUpdatesResponse>;
  applyModelUpdate(huggingfaceID: string, revision: string): Promise<ApplyModelUpdateResult>;
  deferModelUpdate(huggingfaceID: string, revision: string): Promise<DeferModelUpdateResult>;
  fetchLibraryDownloadStatus(signal?: AbortSignal): Promise<LibraryDownloadStatus>;
}

export interface ModelUpdatePromptOptions {
  readonly dialogElement: HTMLDialogElement;
  readonly client: ModelUpdateDialogClient;
  readonly onModelUpdated: () => void;
  readonly isAnotherOverlayOpen?: () => boolean;
  readonly progressPollIntervalMillis?: number;
  readonly reminderCheckIntervalMillis?: number;
  readonly nowUnixMillis?: () => number;
}

type ActiveUpdateDownload = {
  readonly update: AvailableModelUpdate;
  status: LibraryDownloadStatus;
  completed: boolean;
  failureMessage: string | null;
};

/**
 * Native modal `<dialog>` asking the user's permission before downloading a
 * newer Hugging Face model version inside Astronomical. Offers only two
 * choices: Download or Not now (which snoozes the reminder and asks again
 * later).
 */
export class ModelUpdatePrompt {
  private readonly dialogElement: HTMLDialogElement;
  private readonly client: ModelUpdateDialogClient;
  private readonly onModelUpdated: () => void;
  private readonly isAnotherOverlayOpen: () => boolean;
  private readonly progressPollIntervalMillis: number;
  private readonly nowUnixMillis: () => number;
  private readonly localSnoozeUntilByRevisionKey = new Map<string, number>();
  private readonly handleDialogClose: () => void;
  private readonly handleDialogCancel: () => void;
  private visibleUpdates: AvailableModelUpdate[] = [];
  private activeDownload: ActiveUpdateDownload | null = null;
  private inlineErrorMessage: string | null = null;
  private isCheckingNow = false;
  private hasManualCheckCompleted = false;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private reminderTimer: ReturnType<typeof setInterval> | null = null;
  private isDisposed = false;

  public constructor(options: ModelUpdatePromptOptions) {
    this.dialogElement = options.dialogElement;
    this.client = options.client;
    this.onModelUpdated = options.onModelUpdated;
    this.isAnotherOverlayOpen = options.isAnotherOverlayOpen ?? (() => false);
    this.progressPollIntervalMillis = options.progressPollIntervalMillis ?? DEFAULT_PROGRESS_POLL_MILLIS;
    this.nowUnixMillis = options.nowUnixMillis ?? (() => Date.now());
    this.dialogElement.setAttribute("aria-labelledby", DIALOG_TITLE_ID);

    this.handleDialogCancel = () => {
      // Pressing Esc on the choice screen behaves the same as "Not now": defer
      // the reminder briefly and ask again later.
      if (this.activeDownload === null && this.visibleUpdates.length > 0) {
        this.recordNotNowForVisibleUpdates();
      }
    };
    this.handleDialogClose = () => {
      // Reset returnValue on close so a previous closing reason never leaks into a later open.
      this.dialogElement.returnValue = "";
      if (this.activeDownload?.completed === true) {
        this.activeDownload = null;
      }
      this.stopPolling();
    };
    this.dialogElement.addEventListener("cancel", this.handleDialogCancel);
    this.dialogElement.addEventListener("close", this.handleDialogClose);

    const reminderCheckInterval = options.reminderCheckIntervalMillis ?? DEFAULT_REMINDER_CHECK_INTERVAL_MILLIS;
    if (reminderCheckInterval > 0) {
      this.reminderTimer = setInterval(() => {
        void this.checkAndPromptIfIdle();
      }, reminderCheckInterval);
    }
  }

  public dispose(): void {
    this.isDisposed = true;
    this.stopPolling();
    if (this.reminderTimer !== null) {
      clearInterval(this.reminderTimer);
      this.reminderTimer = null;
    }
    this.dialogElement.removeEventListener("cancel", this.handleDialogCancel);
    this.dialogElement.removeEventListener("close", this.handleDialogClose);
  }

  public isOpen(): boolean {
    return this.dialogElement.open === true || this.dialogElement.hasAttribute("open");
  }

  /** Background check called on startup, window focus, and periodic reminder
   * ticks: prompts whenever an update is due for reminder and no other modal
   * is open. */
  public async checkAndPromptIfIdle(): Promise<void> {
    if (this.isDisposed || this.isOpen() || this.isAnotherOverlayOpen()) {
      return;
    }
    let response: ModelUpdatesResponse;
    try {
      response = await this.client.fetchModelUpdates();
    } catch {
      return;
    }
    if (this.isDisposed || this.isOpen() || this.isAnotherOverlayOpen()) {
      return;
    }
    const now = this.nowUnixMillis();
    const dueUpdates = response.updates.filter((update) => this.isReminderDue(update, now));
    if (dueUpdates.length === 0) {
      return;
    }
    this.visibleUpdates = dueUpdates;
    this.inlineErrorMessage = null;
    this.hasManualCheckCompleted = false;
    this.render();
    this.openModalDialog();
  }

  /** Explicit open from the Menu Bar popover or notification deep link: always
   * opens the dialog so the user sees every available update (even while
   * snoozed) or can check Hugging Face right now. */
  public async openFromHost(): Promise<void> {
    if (this.isDisposed) {
      return;
    }
    this.inlineErrorMessage = null;
    this.hasManualCheckCompleted = false;
    try {
      const response = await this.client.fetchModelUpdates();
      this.visibleUpdates = [...response.updates];
    } catch {
      this.visibleUpdates = [];
      this.inlineErrorMessage = "Could not load model update status from the local server.";
    }
    this.render();
    if (!this.isOpen()) {
      this.openModalDialog();
    }
  }

  private isReminderDue(update: AvailableModelUpdate, now: number): boolean {
    if (update.downloadState !== null) {
      return false;
    }
    if (update.reminderDeferredUntilUnixMillis !== null && now < update.reminderDeferredUntilUnixMillis) {
      return false;
    }
    const localSnoozeUntil = this.localSnoozeUntilByRevisionKey.get(modelUpdateRevisionKey(update));
    if (localSnoozeUntil !== undefined && now < localSnoozeUntil) {
      return false;
    }
    return true;
  }

  private openModalDialog(): void {
    if (typeof this.dialogElement.showModal === "function") {
      try {
        this.dialogElement.showModal();
        return;
      } catch {
        // Fallback for non-browser DOM shims that expose showModal without top-layer support.
      }
    }
    this.dialogElement.setAttribute("open", "");
  }

  private closeDialog(): void {
    this.stopPolling();
    if (typeof this.dialogElement.close === "function" && this.dialogElement.open) {
      this.dialogElement.close();
      return;
    }
    this.dialogElement.removeAttribute("open");
    this.handleDialogClose();
  }

  private handleNotNowClick(): void {
    this.recordNotNowForVisibleUpdates();
    this.closeDialog();
  }

  private recordNotNowForVisibleUpdates(): void {
    const fallbackRemindAfter = this.nowUnixMillis() + FALLBACK_LOCAL_SNOOZE_MILLIS;
    for (const update of this.visibleUpdates) {
      const revisionKey = modelUpdateRevisionKey(update);
      this.localSnoozeUntilByRevisionKey.set(revisionKey, fallbackRemindAfter);
      void this.client
        .deferModelUpdate(update.huggingfaceID, update.availableRevision)
        .then((result) => {
          this.localSnoozeUntilByRevisionKey.set(revisionKey, result.remindAfterUnixMillis);
        })
        .catch(() => undefined);
    }
  }

  private async triggerManualCheck(): Promise<void> {
    if (this.isCheckingNow) {
      return;
    }
    this.isCheckingNow = true;
    this.inlineErrorMessage = null;
    this.render();
    try {
      const response = await this.client.checkModelUpdates();
      this.visibleUpdates = [...response.updates];
      this.hasManualCheckCompleted = true;
    } catch (error) {
      this.inlineErrorMessage = error instanceof Error ? error.message : "Could not check Hugging Face right now.";
    } finally {
      this.isCheckingNow = false;
      this.render();
    }
  }

  private async approveUpdate(update: AvailableModelUpdate): Promise<void> {
    this.inlineErrorMessage = null;
    try {
      const result = await this.client.applyModelUpdate(update.huggingfaceID, update.availableRevision);
      this.localSnoozeUntilByRevisionKey.delete(modelUpdateRevisionKey(update));
      if (result.status === "current") {
        this.visibleUpdates = this.visibleUpdates.filter((candidate) => candidate.huggingfaceID !== update.huggingfaceID);
        this.onModelUpdated();
        this.render();
        return;
      }
      this.activeDownload = {
        update,
        status: {
          state: result.status === "queued" ? "queued" : "checking_disk",
          huggingfaceID: update.huggingfaceID,
          bytesCompleted: 0,
          bytesTotal: update.approximateSizeBytes,
          errorCode: null,
          waitingHuggingfaceIDs: [],
        },
        completed: false,
        failureMessage: null,
      };
      this.render();
      this.scheduleProgressPoll();
    } catch (error) {
      this.inlineErrorMessage = describeApplyFailure(error);
      this.render();
    }
  }

  private scheduleProgressPoll(): void {
    this.stopPolling();
    if (this.isDisposed || this.activeDownload === null || this.activeDownload.completed) {
      return;
    }
    this.pollTimer = setTimeout(() => {
      void this.pollDownloadProgress();
    }, this.progressPollIntervalMillis);
  }

  private stopPolling(): void {
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private async pollDownloadProgress(): Promise<void> {
    if (this.isDisposed || this.activeDownload === null) {
      return;
    }
    const trackedDownload = this.activeDownload;
    try {
      const liveStatus = await this.client.fetchLibraryDownloadStatus();
      if (this.isDisposed || this.activeDownload !== trackedDownload) {
        return;
      }
      const targetID = trackedDownload.update.huggingfaceID;
      if (liveStatus.huggingfaceID === targetID) {
        trackedDownload.status = liveStatus;
        if (liveStatus.state === "failed") {
          trackedDownload.failureMessage = describeDownloadFailureCode(liveStatus.errorCode);
          this.stopPolling();
          this.render();
          return;
        }
        this.render();
        this.scheduleProgressPoll();
        return;
      }
      if (liveStatus.waitingHuggingfaceIDs.includes(targetID)) {
        trackedDownload.status = { ...trackedDownload.status, state: "queued" };
        this.render();
        this.scheduleProgressPoll();
        return;
      }
      // Download is no longer active or waiting: the daemon published the update.
      trackedDownload.completed = true;
      this.stopPolling();
      this.visibleUpdates = this.visibleUpdates.filter((candidate) => candidate.huggingfaceID !== targetID);
      this.onModelUpdated();
      this.render();
    } catch {
      this.scheduleProgressPoll();
    }
  }

  private render(): void {
    const shell = createElement("div", "model-update-dialog__shell");
    if (this.activeDownload !== null) {
      shell.replaceChildren(...this.renderActiveDownloadContent(this.activeDownload));
    } else if (this.visibleUpdates.length === 0) {
      shell.replaceChildren(...this.renderUpToDateContent());
    } else {
      shell.replaceChildren(...this.renderUpdateChoicesContent());
    }
    this.dialogElement.replaceChildren(shell);
  }

  private renderUpdateChoicesContent(): HTMLElement[] {
    const isSingle = this.visibleUpdates.length === 1;
    const title = createDialogTitle(
      isSingle ? "Newer model version available" : "Newer model versions available",
    );
    const lead = createElement(
      "p",
      "model-update-dialog__lead",
      isSingle
        ? "A newer version of this model was published on Hugging Face. Newer releases are usually better than the existing copy on your Mac — with fixes, improved quality or speed, and expanded capabilities."
        : "Newer versions of your installed models were published on Hugging Face. Newer releases are usually better than the existing copies on your Mac — with fixes, improved quality or speed, and expanded capabilities.",
    );
    const list = createElement("div", "model-update-dialog__list");
    list.replaceChildren(
      ...this.visibleUpdates.map((update, index) => this.renderUpdateCard(update, !isSingle, index === 0)),
    );
    const elements: HTMLElement[] = [title, lead];
    if (this.inlineErrorMessage !== null) {
      const errorBox = createElement("p", "model-update-dialog__error", this.inlineErrorMessage);
      errorBox.setAttribute("role", "alert");
      elements.push(errorBox);
    }
    elements.push(list);
    const footer = createElement("div", "model-update-dialog__footer");
    const notNowButton = createButton("Not now", "model-update-dialog__button model-update-dialog__button--secondary", () => {
      this.handleNotNowClick();
    });
    notNowButton.dataset.testid = "model-update-not-now";
    if (isSingle && this.visibleUpdates[0] !== undefined) {
      const singleUpdate = this.visibleUpdates[0];
      const downloadButton = createButton("Download", "model-update-dialog__button model-update-dialog__button--primary", () => {
        void this.approveUpdate(singleUpdate);
      });
      downloadButton.dataset.testid = "model-update-apply";
      downloadButton.autofocus = true;
      footer.replaceChildren(notNowButton, downloadButton);
    } else {
      footer.replaceChildren(notNowButton);
    }
    elements.push(footer);
    return elements;
  }

  private renderUpdateCard(
    update: AvailableModelUpdate,
    includeCardDownloadButton: boolean,
    isFirstCard: boolean,
  ): HTMLElement {
    const card = createElement("section", "model-update-dialog__card");
    const header = createElement("div", "model-update-dialog__card-header");
    const modelName = createElement("h2", "model-update-dialog__model-name", update.modelID);
    const sizePill = createElement(
      "span",
      "model-update-dialog__size",
      formatBinaryGigabytes(update.approximateSizeBytes),
    );
    header.replaceChildren(modelName, sizePill);

    const revisionDetail = update.installedRevision !== null
      ? `${shortRevisionLabel(update.installedRevision)} → ${shortRevisionLabel(update.availableRevision)}`
      : `New revision ${shortRevisionLabel(update.availableRevision)}`;
    const sourceDetail = update.source === "catalog" ? "Release catalog" : "Hugging Face";
    const meta = createElement(
      "p",
      "model-update-dialog__meta",
      `${update.huggingfaceID} · ${sourceDetail} · ${revisionDetail}`,
    );

    const note = createElement(
      "p",
      "model-update-dialog__note",
      update.replacesExistingInPlace
        ? "Your current copy stays usable while the update downloads and verifies. Once verified, the older folder moves safely to Trash."
        : "Astronomical will download and verify the newer version into its models folder while your existing copy stays usable.",
    );

    if (includeCardDownloadButton) {
      const actions = createElement("div", "model-update-dialog__actions");
      const downloadButton = createButton("Download", "model-update-dialog__button model-update-dialog__button--primary", () => {
        void this.approveUpdate(update);
      });
      downloadButton.dataset.testid = "model-update-apply";
      if (isFirstCard) {
        downloadButton.autofocus = true;
      }
      actions.replaceChildren(downloadButton);
      card.replaceChildren(header, meta, note, actions);
    } else {
      card.replaceChildren(header, meta, note);
    }
    return card;
  }

  private renderActiveDownloadContent(active: ActiveUpdateDownload): HTMLElement[] {
    if (active.completed) {
      return this.renderCompletedDownloadContent(active);
    }
    if (active.failureMessage !== null) {
      return this.renderFailedDownloadContent(active);
    }
    return this.renderProgressDownloadContent(active);
  }

  private renderCompletedDownloadContent(active: ActiveUpdateDownload): HTMLElement[] {
    const title = createDialogTitle("Model updated");
    const lead = createElement(
      "p",
      "model-update-dialog__lead",
      active.update.replacesExistingInPlace
        ? `${active.update.modelID} has been verified and installed. The older copy was moved to Trash.`
        : `${active.update.modelID} has been downloaded, verified, and installed.`,
    );
    const footer = createElement("div", "model-update-dialog__footer");
    const doneButton = createButton("Done", "model-update-dialog__button model-update-dialog__button--primary", () => {
      this.activeDownload = null;
      if (this.visibleUpdates.length > 0) {
        this.render();
      } else {
        this.closeDialog();
      }
    });
    doneButton.dataset.testid = "model-update-done";
    doneButton.autofocus = true;
    footer.replaceChildren(doneButton);
    return [title, lead, footer];
  }

  private renderFailedDownloadContent(active: ActiveUpdateDownload): HTMLElement[] {
    const title = createDialogTitle(`Updating ${active.update.modelID}`);
    const errorBox = createElement("p", "model-update-dialog__error", active.failureMessage ?? "Update failed.");
    errorBox.setAttribute("role", "alert");
    const footer = createElement("div", "model-update-dialog__footer");
    const retryButton = createButton("Try again", "model-update-dialog__button model-update-dialog__button--primary", () => {
      const failedUpdate = active.update;
      this.activeDownload = null;
      void this.approveUpdate(failedUpdate);
    });
    retryButton.autofocus = true;
    const notNowButton = createButton("Not now", "model-update-dialog__button model-update-dialog__button--secondary", () => {
      this.activeDownload = null;
      this.handleNotNowClick();
    });
    footer.replaceChildren(notNowButton, retryButton);
    return [title, errorBox, footer];
  }

  private renderProgressDownloadContent(active: ActiveUpdateDownload): HTMLElement[] {
    const title = createDialogTitle(`Downloading ${active.update.modelID}`);
    const totalBytes = active.status.bytesTotal > 0 ? active.status.bytesTotal : active.update.approximateSizeBytes;
    const percent = computeProgressPercent(active.status.state, active.status.bytesCompleted, totalBytes);
    const statusLine = createElement(
      "p",
      "model-update-dialog__lead",
      describeDownloadPhase(active.status.state, active.status.bytesCompleted, totalBytes, percent, active.update.replacesExistingInPlace),
    );
    const progressTrack = createElement("div", "model-update-dialog__progress");
    progressTrack.setAttribute("role", "progressbar");
    progressTrack.setAttribute("aria-valuemin", "0");
    progressTrack.setAttribute("aria-valuemax", "100");
    progressTrack.setAttribute("aria-valuenow", String(percent));
    progressTrack.setAttribute("aria-label", `Downloading ${active.update.modelID}`);
    const progressFill = createElement("div", "model-update-dialog__progress-fill");
    progressFill.style.width = `${percent}%`;
    progressTrack.replaceChildren(progressFill);

    const reassurance = createElement(
      "p",
      "model-update-dialog__note",
      "Your previous copy stays usable until verification succeeds. You can close this dialog and let the download finish in the background.",
    );
    const footer = createElement("div", "model-update-dialog__footer");
    const backgroundButton = createButton(
      "Continue in background",
      "model-update-dialog__button model-update-dialog__button--secondary",
      () => this.closeDialog(),
    );
    backgroundButton.dataset.testid = "model-update-background";
    footer.replaceChildren(backgroundButton);
    return [title, statusLine, progressTrack, reassurance, footer];
  }

  private renderUpToDateContent(): HTMLElement[] {
    const title = createDialogTitle("Model updates");
    const leadText = this.isCheckingNow
      ? "Checking Hugging Face for newer model versions…"
      : this.hasManualCheckCompleted
        ? "All of your installed catalog models are up to date."
        : "No pending model updates were found on this Mac.";
    const lead = createElement("p", "model-update-dialog__lead", leadText);
    const elements: HTMLElement[] = [title, lead];
    if (this.inlineErrorMessage !== null) {
      const errorBox = createElement("p", "model-update-dialog__error", this.inlineErrorMessage);
      errorBox.setAttribute("role", "alert");
      elements.push(errorBox);
    }
    const footer = createElement("div", "model-update-dialog__footer");
    const checkButton = createButton(
      this.isCheckingNow ? "Checking…" : "Check Hugging Face now",
      "model-update-dialog__button model-update-dialog__button--primary",
      () => {
        void this.triggerManualCheck();
      },
    );
    checkButton.disabled = this.isCheckingNow;
    checkButton.dataset.testid = "model-update-check-now";
    const closeButton = createButton("Close", "model-update-dialog__button model-update-dialog__button--secondary", () => {
      this.closeDialog();
    });
    footer.replaceChildren(closeButton, checkButton);
    elements.push(footer);
    return elements;
  }
}

function createDialogTitle(text: string): HTMLHeadingElement {
  const title = createElement("h1", "model-update-dialog__title", text);
  title.id = DIALOG_TITLE_ID;
  return title;
}

function computeProgressPercent(state: string, bytesCompleted: number, bytesTotal: number): number {
  if (state === "verifying" || state === "publishing") {
    return 100;
  }
  if (bytesTotal <= 0) {
    return 0;
  }
  return Math.min(99, Math.max(0, Math.floor((bytesCompleted * 100) / bytesTotal)));
}

function describeDownloadPhase(
  state: string,
  bytesCompleted: number,
  bytesTotal: number,
  percent: number,
  replacesExistingInPlace: boolean,
): string {
  if (state === "queued") {
    return "Queued behind another model download…";
  }
  if (state === "verifying" || state === "publishing") {
    return replacesExistingInPlace
      ? "Verifying downloaded files and moving the older copy safely to Trash…"
      : "Verifying downloaded files and installing the newer model…";
  }
  if (state === "downloading") {
    return `Downloading ${formatBinaryGigabytes(bytesCompleted)} of ${formatBinaryGigabytes(bytesTotal)} (${percent}%)`;
  }
  return "Checking disk space and file manifest…";
}

function describeApplyFailure(error: unknown): string {
  if (error instanceof ModelUpdateRefusal) {
    if (error.refusalCode === "library_busy") {
      return "Another model download is already running. Wait for it to finish or pause it first.";
    }
    return error.message;
  }
  return error instanceof Error ? error.message : "Could not start the model download.";
}

function describeDownloadFailureCode(errorCode: string | null): string {
  switch (errorCode) {
    case "insufficient_disk":
      return "This Mac does not have enough free disk space for the download. Free up space and try again.";
    case "checksum_mismatch":
      return "Some downloaded files did not pass verification. Your previous copy was kept untouched.";
    case "model_not_executable":
      return "This version of Astronomical cannot run the newer model files yet. Update Astronomical first.";
    default:
      return "The download stopped before finishing. Your previous copy was kept untouched.";
  }
}

function createElement<K extends keyof HTMLElementTagNameMap>(
  tagName: K,
  className: string,
  textContent?: string,
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tagName);
  element.className = className;
  if (textContent !== undefined) {
    element.textContent = textContent;
  }
  return element;
}

function createButton(label: string, className: string, onClick: () => void): HTMLButtonElement {
  const button = createElement("button", className, label);
  button.type = "button";
  button.addEventListener("click", onClick);
  return button;
}
