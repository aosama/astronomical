import { ComposerState } from "./ComposerState";
import { ComposerAction } from "./ComposerAction";
import { ComposerAttachments } from "./ComposerAttachments";
import { ComposerTuningControls } from "./ComposerTuningControls";
import { ContextUsageRing } from "./ContextUsageRing";
import type { PendingComposerAttachment } from "./MessageAttachment";
import { ModelPanelView } from "./ModelPanelView";

/** Who the field's hint names while an answer streams, when Astro is hidden.
 * A message sent then is read as soon as the model can take it, after the
 * current reply or its tool calls, and the hint says who reads it. */
const DEFAULT_ASSISTANT_NAME = "Astronomical";
const MAX_FIELD_HEIGHT_PX = 160;
const FIELD_HEIGHT_ROUNDING_ALLOWANCE_PX = 2;

/**
 * Composer layer: the ask field, the model control and its panel, and the
 * failure banner.
 *
 * This class renders the state the controller pushes and reports every intent
 * back; it owns no chat behaviour and holds no chat state beyond the field's
 * in-progress text, the same way a native field owns its caret.
 */
export class ComposerView {
  private readonly field: HTMLTextAreaElement;
  private readonly sendButton: HTMLButtonElement;
  private readonly stopButton: HTMLButtonElement;
  private readonly retryButton: HTMLButtonElement;
  private readonly modelPanel: ModelPanelView;
  private readonly attachments: ComposerAttachments | null;
  private readonly tuningControls: ComposerTuningControls | null;
  private readonly contextRing: ContextUsageRing | null;
  /** The hint shown in the empty field while no answer is streaming: the
   * markup's wording, or what setIdlePlaceholder asked for (Astro's). */
  private idlePlaceholder: string;
  /** The markup's own wording, which the Focus switch restores. */
  private readonly markupPlaceholder: string;
  /** The name the queueing hint gives the assistant. It follows the idle
   * hint: a field that says "Ask Astro anything" must not turn into
   * "Astronomical reads it next" the moment an answer starts. */
  private assistantName: string = DEFAULT_ASSISTANT_NAME;
  private readonly banner: HTMLElement;
  private readonly bannerMessage: HTMLElement;
  private readonly bannerNextAction: HTMLElement;
  private readonly onAction: (action: ComposerAction) => void;
  private state: ComposerState = new ComposerState({
    isStreaming: false,
    acceptsInput: true,
    isReady: false,
    models: [],
    selectedModelID: null,
    failure: null,
  });

  public constructor(init: {
    field: HTMLTextAreaElement;
    sendButton: HTMLButtonElement;
    stopButton: HTMLButtonElement;
    retryButton: HTMLButtonElement;
    modelControl: HTMLButtonElement;
    modelLabel: HTMLElement;
    modelPanel: HTMLElement;
    banner: HTMLElement;
    bannerMessage: HTMLElement;
    bannerNextAction: HTMLElement;
    onAction: (action: ComposerAction) => void;
    /** The host's PDF/Word text reader, so the paperclip accepts documents. */
    extractDocumentText?: (fileName: string, base64: string) => Promise<Record<string, string>>;
  }) {
    this.field = init.field;
    this.idlePlaceholder = init.field.placeholder;
    this.markupPlaceholder = init.field.placeholder;
    this.sendButton = init.sendButton;
    this.stopButton = init.stopButton;
    this.retryButton = init.retryButton;
    this.modelPanel = new ModelPanelView({
      trigger: init.modelControl,
      label: init.modelLabel,
      panel: init.modelPanel,
      onAction: (action) => this.onAction(action),
    });
    this.banner = init.banner;
    this.bannerMessage = init.bannerMessage;
    this.bannerNextAction = init.bannerNextAction;
    this.onAction = init.onAction;
    const composerElement = init.field.closest<HTMLElement>("#composer");
    this.attachments =
      composerElement !== null
        ? new ComposerAttachments({
            composerElement,
            field: init.field,
            dropTarget: document.getElementById("main") ?? composerElement,
            onChange: () => this.refreshControls(),
            onSelectModel: (modelID) => this.onAction(new ComposerAction({ kind: "selectModel", detail: modelID })),
            onOpenModelsPage: () => this.onAction(new ComposerAction({ kind: "openModelsPage" })),
            ...(init.extractDocumentText !== undefined ? { extractDocumentText: init.extractDocumentText } : {}),
          })
        : null;
    this.tuningControls =
      composerElement !== null
        ? new ComposerTuningControls({
            composerElement,
            onSetReasoningEffort: (effort) =>
              this.onAction(new ComposerAction({ kind: "setReasoningEffort", detail: effort })),
            onSetTemperature: (temperature) =>
              this.onAction(new ComposerAction({ kind: "setTemperature", detail: temperature === null ? "" : String(temperature) })),
            onSetConversationInstructions: (instructions) =>
              this.onAction(new ComposerAction({ kind: "setConversationInstructions", detail: instructions })),
          })
        : null;
    this.contextRing = composerElement !== null ? new ContextUsageRing(composerElement) : null;

    this.field.addEventListener("keydown", (event) => {
      if (
        event.key === "ArrowUp" &&
        event.metaKey &&
        !event.altKey &&
        !event.ctrlKey &&
        !event.shiftKey &&
        this.field.value.length === 0 &&
        !this.state.isStreaming
      ) {
        event.preventDefault();
        this.onAction(new ComposerAction({ kind: "editLastUserMessage" }));
        return;
      }
      if (event.key !== "Enter" || event.shiftKey) {
        return;
      }
      event.preventDefault();
      this.reportSend();
    });
    this.field.addEventListener("input", () => this.refreshControls());
    this.sendButton.addEventListener("click", () => this.reportSend());
    this.stopButton.addEventListener("click", () => this.onAction(new ComposerAction({ kind: "stop" })));
    this.retryButton.addEventListener("click", () => this.onAction(new ComposerAction({ kind: "retry" })));
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        this.modelPanel.close();
      }
    });
    document.addEventListener("click", (event) => {
      const target = event.target;
      if (this.modelPanel.isOpen && target instanceof Element && !target.closest(".composer__menu-anchor")) {
        this.modelPanel.close();
      }
    });
  }

  public render(state: ComposerState): void {
    this.state = state;
    if (state.failure) {
      this.bannerMessage.textContent = state.failure.message;
      this.bannerNextAction.textContent = state.failure.nextAction;
      this.banner.title = state.failure.detail ?? "";
      this.banner.hidden = false;
    } else {
      this.banner.hidden = true;
    }
    this.modelPanel.render(state);
    this.attachments?.syncState(state);
    this.tuningControls?.syncState(state);
    this.contextRing?.sync(state.contextUsage);
    this.refreshControls();
  }

  public draft(): string {
    return this.field.value.trim();
  }

  /** Attaches files (with the same type, size and vision checks as the paperclip). */
  public attachFiles(files: readonly File[]): Promise<void> {
    return this.attachments?.addFiles(files) ?? Promise.resolve();
  }

  /** Attaches a file whose text the host already read; false when it could not. */
  public attachReadFile(attachment: PendingComposerAttachment): boolean {
    return this.attachments?.addReadFile(attachment) ?? false;
  }

  /** Shows a status or problem line above the message field; null hides it. */
  public showAttachmentNotice(message: string | null): void {
    this.attachments?.showNotice(message);
  }

  // MARK: - Send rules

  /** A message can be sent while an answer is still coming (text-only queued);
   * with attachments, it requires an idle ready turn and no vision-blocked image. */
  private canSend(): boolean {
    if (!this.state.isReady) {
      return false;
    }
    const hasAttachments = this.attachments?.hasAny === true;
    if (hasAttachments) {
      return !this.state.isStreaming && this.attachments?.hasBlockedImage !== true;
    }
    return this.draft().length > 0;
  }

  /** Changes what the empty field says when idle: Astro's home asks for "Ask
   * Astro anything", and the Focus switch restores the original. The queueing
   * placeholder still wins while an answer streams. */
  public setIdlePlaceholder(idlePlaceholder: string): void {
    this.idlePlaceholder = idlePlaceholder;
    // VoiceOver reads the field's label, not its placeholder, so the label
    // follows the idle words; otherwise it hears "Message Astronomical" on a
    // field that shows "Ask Astro anything".
    this.field.setAttribute("aria-label", idlePlaceholder);
    this.refreshControls();
  }

  /** Names the assistant in the queueing hint, or restores the default with null. */
  public setAssistantName(assistantName: string | null): void {
    this.assistantName = assistantName ?? DEFAULT_ASSISTANT_NAME;
    this.refreshControls();
  }

  /** The placeholder the page's markup gives the field. */
  public get markupIdlePlaceholder(): string {
    return this.markupPlaceholder;
  }

  private refreshControls(): void {
    const streaming = this.state.isStreaming;
    this.sendButton.hidden = streaming;
    this.stopButton.hidden = !streaming;
    this.stopButton.disabled = !streaming;
    this.field.disabled = !this.state.acceptsInput;
    // While an answer streams, Return queues the message; the placeholder says
    // so, since the send button gives way to Stop.
    this.field.placeholder = streaming ? `Add a message; ${this.assistantName} reads it next` : this.idlePlaceholder;
    // The placeholder keeps the field discoverable while disabled; the send rule
    // needs the draft, so it is evaluated from the live value.
    this.sendButton.disabled = !this.canSend();
    this.growField();
  }

  private growField(): void {
    this.field.style.height = "auto";
    // scrollHeight is rounded to whole pixels while the line height is not
    // (18px × 1.62), so a field sized to it exactly can shave the bottom of
    // the last line; the spare pixels keep descenders whole.
    const grownHeight = Math.min(this.field.scrollHeight + FIELD_HEIGHT_ROUNDING_ALLOWANCE_PX, MAX_FIELD_HEIGHT_PX);
    this.field.style.height = `${grownHeight}px`;
    // The field scrolls only once the growth ceiling clamps it; a field that
    // still fits must never paint a scrollbar over the ask.
    this.field.style.overflowY = this.field.scrollHeight > grownHeight ? "auto" : "hidden";
  }

  /** Clears the draft and pending attachments once the controller has accepted
   * the send into the active conversation. */
  public clearDraftAndAttachments(): void {
    this.field.value = "";
    this.attachments?.takeAll();
    this.refreshControls();
  }

  private reportSend(): void {
    if (!this.canSend()) {
      return;
    }
    const ask = this.draft();
    const attachments = [...(this.attachments?.items ?? [])];
    this.onAction(new ComposerAction({ kind: "send", detail: ask, attachments }));
  }
}
