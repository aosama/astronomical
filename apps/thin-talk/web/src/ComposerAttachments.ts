import type { ChatModel } from "./ChatModel";
import type { ComposerState } from "./ComposerState";
import {
  classifyAttachmentFile,
  MAX_ATTACHMENTS_PER_MESSAGE,
  prepareImageAttachment,
  prepareTextFileAttachment,
  readFileAsBase64,
  sanitizeAttachmentWorkFolderPath,
} from "./ImageAttachmentScaler";
import { MAX_INLINE_ATTACHMENT_CHARACTERS } from "./MessageAttachment";
import type { PendingComposerAttachment } from "./MessageAttachment";

const ICON_PAPERCLIP = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21.4 11.1l-9.2 9.2a5.5 5.5 0 0 1-7.8-7.8l9.2-9.2a3.7 3.7 0 0 1 5.2 5.2l-9.2 9.2a1.8 1.8 0 0 1-2.6-2.6l8.5-8.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON_FILE = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h9l4 4v14H6zM14 3v5h5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

export interface ComposerAttachmentsHost {
  readonly composerElement: HTMLElement;
  readonly field: HTMLTextAreaElement;
  readonly dropTarget: HTMLElement;
  readonly onChange: () => void;
  readonly onSelectModel: (modelID: string) => void;
  readonly onOpenModelsPage: () => void;
  /** Turns a PDF or Word file's bytes into its words (the macOS host does
   * this); absent where no host can, and such documents are then refused. */
  readonly extractDocumentText?: (fileName: string, base64: string) => Promise<Record<string, string>>;
}

/**
 * Owns pending composer attachments: the paperclip button, drag-and-drop onto
 * the chat window, clipboard image/file paste, removable chips above the input,
 * and up-front vision-model checks with one-click switching.
 */
export class ComposerAttachments {
  private readonly host: ComposerAttachmentsHost;
  private readonly attachButton: HTMLButtonElement;
  private readonly fileInput: HTMLInputElement;
  private readonly chipsBar: HTMLElement;
  private readonly noticeBar: HTMLElement;
  private readonly dropOverlay: HTMLElement;
  private pending: PendingComposerAttachment[] = [];
  private deferredImageFiles: File[] = [];
  private noticeMessage: string | null = null;
  private noticeOfferVisionSwitch = false;
  private renderedNoticeSignature = "";
  private latestState: ComposerState | null = null;
  private dragDepth = 0;

  public constructor(host: ComposerAttachmentsHost) {
    this.host = host;
    this.attachButton = this.mountAttachButton();
    this.fileInput = this.mountFileInput();
    this.noticeBar = this.mountNoticeBar();
    this.chipsBar = this.mountChipsBar();
    this.dropOverlay = this.mountDropOverlay();
    this.wireEvents();
  }

  public get items(): readonly PendingComposerAttachment[] {
    return this.pending;
  }

  public get hasAny(): boolean {
    return this.pending.length > 0;
  }

  /** True when the user attached an image and then switched to a text-only model. */
  public get hasBlockedImage(): boolean {
    return this.pending.some((item) => item.kind === "image") && !this.selectedModelAcceptsImages();
  }

  public syncState(state: ComposerState): void {
    this.latestState = state;
    this.attachButton.disabled = !state.acceptsInput || state.isStreaming;
    if (this.hasBlockedImage) {
      this.showVisionNotice(this.selectedModelName());
    } else if (this.noticeOfferVisionSwitch && this.selectedModelAcceptsImages()) {
      const queuedImages = this.deferredImageFiles;
      this.clearNotice();
      if (queuedImages.length > 0) {
        void this.addFiles(queuedImages);
      }
    }
    this.renderNotice();
  }

  /** Takes and clears all pending attachments when the user sends a message. */
  public takeAll(): PendingComposerAttachment[] {
    const taken = this.pending;
    this.pending = [];
    this.clearNotice();
    this.renderChips();
    return taken;
  }

  /** Adds picked, dropped, or pasted files with type, size, and vision checks. */
  public async addFiles(files: readonly File[]): Promise<void> {
    if (files.length === 0) {
      return;
    }
    this.clearNotice();
    const blockedImages: File[] = [];
    for (const file of files) {
      if (this.pending.length >= MAX_ATTACHMENTS_PER_MESSAGE) {
        this.noticeMessage = `You can attach up to ${MAX_ATTACHMENTS_PER_MESSAGE} items per message.`;
        break;
      }
      await this.attachOneFile(file, blockedImages);
    }
    if (blockedImages.length > 0) {
      this.deferredImageFiles = blockedImages;
      this.showVisionNotice(this.selectedModelName());
    }
    this.renderChips();
    this.renderNotice();
    this.host.onChange();
  }

  /** Adds a file whose text the host already read (a file handed over in the
   * open panel). Returns false when the message already holds the maximum. */
  public addReadFile(attachment: PendingComposerAttachment): boolean {
    if (this.pending.length >= MAX_ATTACHMENTS_PER_MESSAGE) {
      this.showNotice(`You can attach up to ${MAX_ATTACHMENTS_PER_MESSAGE} items per message.`);
      return false;
    }
    this.clearNotice();
    const addedAttachment = this.deduplicateWorkFolderPath(attachment);
    this.pending.push(addedAttachment);
    this.warnIfLargeFileNeedsTools(addedAttachment);
    this.renderChips();
    this.renderNotice();
    this.host.onChange();
    return true;
  }

  /** Shows a plain status or problem line above the message field; null hides it. */
  public showNotice(message: string | null): void {
    this.clearNotice();
    this.noticeMessage = message;
    this.renderNotice();
  }

  private async attachOneFile(file: File, blockedImages: File[]): Promise<void> {
    const classification = classifyAttachmentFile(file);
    if (!classification.ok) {
      this.noticeMessage = classification.reason;
      return;
    }
    if (classification.kind === "image" && !this.selectedModelAcceptsImages()) {
      blockedImages.push(file);
      return;
    }
    try {
      if (classification.kind === "image") {
        this.pending.push(await prepareImageAttachment(file));
      } else if (classification.kind === "document") {
        const documentAttachment = await this.prepareDocumentAttachment(file);
        if (documentAttachment !== null) {
          const addedAttachment = this.deduplicateWorkFolderPath(documentAttachment);
          this.pending.push(addedAttachment);
          this.warnIfLargeFileNeedsTools(addedAttachment);
        }
      } else {
        const textAttachment = this.deduplicateWorkFolderPath(await prepareTextFileAttachment(file));
        this.pending.push(textAttachment);
        this.warnIfLargeFileNeedsTools(textAttachment);
      }
    } catch (error) {
      this.noticeMessage = error instanceof Error && classification.kind === "image" ? error.message : `Could not read “${file.name}”.`;
    }
  }

  /** A PDF or Word file goes to the host for its words; the words, not the
   * bytes, are what the model is given. */
  private async prepareDocumentAttachment(file: File): Promise<PendingComposerAttachment | null> {
    const extractDocumentText = this.host.extractDocumentText;
    if (extractDocumentText === undefined) {
      this.noticeMessage = `Reading “${file.name}” needs the Astronomical app.`;
      return null;
    }
    const previousNoticeMessage = this.noticeMessage;
    this.noticeMessage = `Reading “${file.name}”…`;
    this.renderNotice();
    const extractionAnswer = await extractDocumentText(file.name, await readFileAsBase64(file));
    this.noticeMessage = previousNoticeMessage;
    const extractedText = extractionAnswer["text"] ?? "";
    if (extractionAnswer["outcome"] !== "done" || extractedText.trim().length === 0) {
      this.noticeMessage = extractionAnswer["reason"] ?? `“${file.name}” has no readable text.`;
      return null;
    }
    // Small/medium documents travel completely inline without cluttering the
    // work folder; longer documents also save their full extracted text as a
    // .txt copy in the work folder so the model can read 100% of the document.
    const exceedsInlineBudget = extractedText.length > MAX_INLINE_ATTACHMENT_CHARACTERS;
    return {
      id: crypto.randomUUID(),
      kind: "file",
      label: file.name,
      workFolderPath: exceedsInlineBudget ? sanitizeAttachmentWorkFolderPath(`${file.name}.txt`) : null,
      textContent: extractedText,
      byteCount: file.size,
      isTextTruncated: exceedsInlineBudget,
    };
  }

  /** Tells the person honestly when a long file won't fit in a single prompt
   * and Tools are off or unavailable, so they know how to let Astro read all of it. */
  private warnIfLargeFileNeedsTools(attachment: PendingComposerAttachment): void {
    if (attachment.kind !== "file") {
      return;
    }
    const isLongFile = attachment.isTextTruncated === true || attachment.textContent.length > MAX_INLINE_ATTACHMENT_CHARACTERS;
    if (!isLongFile || this.latestState === null) {
      return;
    }
    if (!this.latestState.toolsAvailable) {
      this.noticeMessage = `“${attachment.label}” is too long for one message — choose a model with Tools so Astro can read all of it.`;
    } else if (!this.latestState.toolsEnabled) {
      this.noticeMessage = `“${attachment.label}” is too long for one message — turn Tools on in the model menu so Astro can read all of it.`;
    }
  }

  private deduplicateWorkFolderPath(attachment: PendingComposerAttachment): PendingComposerAttachment {
    if (attachment.kind !== "file" || attachment.workFolderPath === null) {
      return attachment;
    }
    const usedPaths = new Set(
      this.pending.filter((item) => item.kind === "file" && item.workFolderPath !== null).map((item) => (item.kind === "file" ? item.workFolderPath : null)),
    );
    if (!usedPaths.has(attachment.workFolderPath)) {
      return attachment;
    }
    const dotIndex = attachment.workFolderPath.lastIndexOf(".");
    const base = dotIndex > "attachments/".length ? attachment.workFolderPath.slice(0, dotIndex) : attachment.workFolderPath;
    const ext = dotIndex > "attachments/".length ? attachment.workFolderPath.slice(dotIndex) : "";
    let suffix = 2;
    while (usedPaths.has(`${base}-${suffix}${ext}`)) {
      suffix += 1;
    }
    return { ...attachment, workFolderPath: `${base}-${suffix}${ext}` };
  }

  private selectedModelAcceptsImages(): boolean {
    const state = this.latestState;
    if (state === null || state.selectedModelID === null) {
      return false;
    }
    return state.models.find((model) => model.id === state.selectedModelID)?.supportsVision === true;
  }

  private selectedModelName(): string {
    return this.latestState?.selectedModelID ?? "This model";
  }

  private firstVisionModel(): ChatModel | null {
    return this.latestState?.models.find((model) => model.supportsVision) ?? null;
  }

  private showVisionNotice(modelName: string): void {
    this.noticeOfferVisionSwitch = true;
    this.noticeMessage =
      this.firstVisionModel() !== null
        ? `${modelName} doesn't support images.`
        : "None of your installed chat models support images yet.";
  }

  private clearNotice(): void {
    this.noticeMessage = null;
    this.noticeOfferVisionSwitch = false;
    this.deferredImageFiles = [];
  }

  private mountAttachButton(): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.id = "composer-attach";
    button.dataset.testid = "composer-attach";
    button.className = "composer__icon composer__attach";
    button.title = "Attach image or file";
    button.setAttribute("aria-label", "Attach image or file");
    button.innerHTML = ICON_PAPERCLIP;
    const leftGroup = this.host.composerElement.querySelector(".composer__actions > .composer__group");
    leftGroup?.prepend(button);
    return button;
  }

  private mountFileInput(): HTMLInputElement {
    const input = document.createElement("input");
    input.type = "file";
    input.id = "composer-file-input";
    input.dataset.testid = "composer-file-input";
    input.multiple = true;
    input.hidden = true;
    this.host.composerElement.appendChild(input);
    return input;
  }

  private mountNoticeBar(): HTMLElement {
    const bar = document.createElement("div");
    bar.id = "composer-attachment-notice";
    bar.dataset.testid = "composer-attachment-notice";
    bar.className = "composer__attachment-notice";
    bar.setAttribute("role", "status");
    bar.hidden = true;
    this.host.composerElement.insertBefore(bar, this.host.field);
    return bar;
  }

  private mountChipsBar(): HTMLElement {
    const bar = document.createElement("div");
    bar.id = "composer-attachments";
    bar.dataset.testid = "composer-attachments";
    bar.className = "composer__attachments";
    bar.hidden = true;
    this.host.composerElement.insertBefore(bar, this.host.field);
    return bar;
  }

  private mountDropOverlay(): HTMLElement {
    const overlay = document.createElement("div");
    overlay.className = "composer__drop-overlay";
    overlay.dataset.testid = "composer-drop-overlay";
    overlay.textContent = "Drop images, documents or text files to attach";
    overlay.hidden = true;
    this.host.dropTarget.appendChild(overlay);
    return overlay;
  }

  private wireEvents(): void {
    this.attachButton.addEventListener("click", () => {
      if (!this.attachButton.disabled) {
        this.fileInput.value = "";
        this.fileInput.click();
      }
    });
    this.fileInput.addEventListener("change", () => {
      const pickedFiles = this.fileInput.files ? [...this.fileInput.files] : [];
      this.fileInput.value = "";
      void this.addFiles(pickedFiles);
    });
    this.host.field.addEventListener("paste", (event) => {
      if (this.attachButton.disabled) {
        return;
      }
      const pastedFiles = event.clipboardData?.files ? [...event.clipboardData.files] : [];
      if (pastedFiles.length === 0) {
        return;
      }
      event.preventDefault();
      void this.addFiles(pastedFiles);
    });
    this.wireDragAndDrop();
  }

  private wireDragAndDrop(): void {
    const target = this.host.dropTarget;
    target.addEventListener("dragenter", (event) => {
      if (this.attachButton.disabled || !ComposerAttachments.hasDraggedFiles(event)) {
        return;
      }
      event.preventDefault();
      this.dragDepth += 1;
      this.dropOverlay.hidden = false;
    });
    target.addEventListener("dragover", (event) => {
      if (this.attachButton.disabled || !ComposerAttachments.hasDraggedFiles(event)) {
        return;
      }
      event.preventDefault();
      if (event.dataTransfer) {
        event.dataTransfer.dropEffect = "copy";
      }
    });
    target.addEventListener("dragleave", () => {
      if (this.dragDepth > 0) {
        this.dragDepth -= 1;
      }
      if (this.dragDepth === 0) {
        this.dropOverlay.hidden = true;
      }
    });
    target.addEventListener("drop", (event) => {
      this.dragDepth = 0;
      this.dropOverlay.hidden = true;
      if (this.attachButton.disabled) {
        return;
      }
      const droppedFiles = event.dataTransfer?.files ? [...event.dataTransfer.files] : [];
      if (droppedFiles.length === 0) {
        return;
      }
      event.preventDefault();
      void this.addFiles(droppedFiles);
    });
  }

  private static hasDraggedFiles(event: DragEvent): boolean {
    const types = event.dataTransfer?.types;
    return types != null && [...types].includes("Files");
  }

  private renderChips(): void {
    this.chipsBar.textContent = "";
    this.chipsBar.hidden = this.pending.length === 0;
    for (const attachment of this.pending) {
      const chip = document.createElement("div");
      chip.className = `composer__attachment-chip composer__attachment-chip--${attachment.kind}`;
      chip.dataset.testid = "composer-attachment-chip";
      if (attachment.kind === "image") {
        const thumb = document.createElement("img");
        thumb.className = "composer__attachment-thumb";
        thumb.src = attachment.previewDataURL;
        thumb.alt = attachment.label;
        chip.appendChild(thumb);
      } else {
        const icon = document.createElement("span");
        icon.className = "composer__attachment-file-icon";
        icon.innerHTML = ICON_FILE;
        chip.appendChild(icon);
      }
      const label = document.createElement("span");
      label.className = "composer__attachment-label";
      label.textContent = attachment.label;
      label.title = attachment.label;
      const removeButton = document.createElement("button");
      removeButton.type = "button";
      removeButton.className = "composer__attachment-remove";
      removeButton.dataset.testid = "attachment-remove";
      removeButton.setAttribute("aria-label", `Remove ${attachment.label}`);
      removeButton.textContent = "×";
      removeButton.addEventListener("click", () => this.removeAttachment(attachment.id));
      chip.append(label, removeButton);
      this.chipsBar.appendChild(chip);
    }
  }

  private removeAttachment(attachmentID: string): void {
    this.pending = this.pending.filter((item) => item.id !== attachmentID);
    if (!this.hasBlockedImage && this.noticeOfferVisionSwitch) {
      this.clearNotice();
    }
    this.renderChips();
    this.renderNotice();
    this.host.onChange();
  }

  private renderNotice(): void {
    const visionModel = this.noticeOfferVisionSwitch ? this.firstVisionModel() : null;
    const nextSignature = JSON.stringify([this.noticeMessage, this.noticeOfferVisionSwitch, visionModel?.id ?? null]);
    if (nextSignature === this.renderedNoticeSignature) {
      return;
    }
    this.renderedNoticeSignature = nextSignature;
    this.noticeBar.textContent = "";
    if (this.noticeMessage === null) {
      this.noticeBar.hidden = true;
      return;
    }
    this.noticeBar.hidden = false;
    const textSpan = document.createElement("span");
    textSpan.className = "composer__attachment-notice-text";
    textSpan.textContent = this.noticeMessage;
    this.noticeBar.appendChild(textSpan);

    if (this.noticeOfferVisionSwitch) {
      const actionButton = document.createElement("button");
      actionButton.type = "button";
      actionButton.className = "composer__attachment-notice-action";
      if (visionModel !== null) {
        actionButton.dataset.testid = "attachment-switch-vision";
        actionButton.textContent = `Switch to ${visionModel.id}`;
        actionButton.addEventListener("click", () => this.host.onSelectModel(visionModel.id));
      } else {
        actionButton.dataset.testid = "attachment-open-models";
        actionButton.textContent = "Get a vision model…";
        actionButton.addEventListener("click", () => this.host.onOpenModelsPage());
      }
      this.noticeBar.appendChild(actionButton);
    }

    const dismissButton = document.createElement("button");
    dismissButton.type = "button";
    dismissButton.className = "composer__attachment-notice-dismiss";
    dismissButton.setAttribute("aria-label", "Dismiss notice");
    dismissButton.textContent = "×";
    dismissButton.addEventListener("click", () => {
      this.clearNotice();
      this.renderNotice();
    });
    this.noticeBar.appendChild(dismissButton);
  }
}
