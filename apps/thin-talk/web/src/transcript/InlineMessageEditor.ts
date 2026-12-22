const MAX_EDITOR_HEIGHT_PX = 240;

/**
 * Manages the inline edit box inside one user message bubble: mounts a
 * textarea pre-filled with the message's raw Markdown, handles Enter/⌘Enter to
 * save and Escape to cancel, and tears down cleanly when editing ends or the
 * transcript switches away.
 */
export class InlineMessageEditor {
  private activeMessageID: string | null = null;
  private activeArticle: HTMLElement | null = null;
  private activeEditorElement: HTMLElement | null = null;
  private returnFocusTarget: HTMLElement | null = null;
  private readonly onCommit: (messageID: string, editedText: string) => void;
  private readonly onCancel: (messageID: string) => void;

  public constructor(init: {
    onCommit: (messageID: string, editedText: string) => void;
    onCancel: (messageID: string) => void;
  }) {
    this.onCommit = init.onCommit;
    this.onCancel = init.onCancel;
  }

  public get editingMessageID(): string | null {
    return this.activeMessageID;
  }

  public isEditing(messageID: string): boolean {
    return this.activeMessageID === messageID;
  }

  /** Opens an inline editor inside `article` pre-filled with `originalMarkdown`. */
  public open(messageID: string, article: HTMLElement, originalMarkdown: string): void {
    if (this.activeMessageID === messageID) {
      this.activeEditorElement?.querySelector<HTMLTextAreaElement>("textarea")?.focus();
      return;
    }
    this.cancel();
    const answerBox = article.querySelector<HTMLElement>(".message__answer--user");
    if (answerBox === null) {
      return;
    }
    const editorBox = this.buildEditorElement(messageID, originalMarkdown);
    const editButton = article.querySelector<HTMLElement>('[data-action="edit-message"]');
    const activeElement = article.ownerDocument.activeElement;
    this.returnFocusTarget =
      editButton ?? (activeElement instanceof HTMLElement && activeElement !== article.ownerDocument.body ? activeElement : null);
    this.activeMessageID = messageID;
    this.activeArticle = article;
    this.activeEditorElement = editorBox;
    article.classList.add("message--editing");
    answerBox.appendChild(editorBox);
    const textarea = editorBox.querySelector<HTMLTextAreaElement>("textarea");
    if (textarea !== null) {
      InlineMessageEditor.autoSize(textarea);
      textarea.focus();
      textarea.setSelectionRange(textarea.value.length, textarea.value.length);
    }
  }

  /** Closes any active inline editor and notifies the transcript to re-sync. */
  public cancel(): void {
    const previousMessageID = this.activeMessageID;
    const previousArticle = this.activeArticle;
    const focusTarget = this.returnFocusTarget;
    this.teardown();
    if (previousMessageID !== null) {
      this.onCancel(previousMessageID);
      const restoredEditButton = previousArticle?.querySelector<HTMLElement>('[data-action="edit-message"]') ?? null;
      if (restoredEditButton !== null && restoredEditButton.isConnected) {
        restoredEditButton.focus();
      } else if (focusTarget !== null && focusTarget.isConnected) {
        focusTarget.focus();
      }
    }
  }

  /** Tears down editor DOM silently when the edited message disappears or a
   * replacement snapshot takes over. */
  public teardown(): void {
    this.activeEditorElement?.remove();
    this.activeArticle?.classList.remove("message--editing");
    this.activeMessageID = null;
    this.activeArticle = null;
    this.activeEditorElement = null;
    this.returnFocusTarget = null;
  }

  private buildEditorElement(messageID: string, originalMarkdown: string): HTMLElement {
    const wrapper = document.createElement("div");
    wrapper.className = "message__editor";
    wrapper.dataset.testid = "message-editor";

    const textarea = document.createElement("textarea");
    textarea.className = "message__edit-input";
    textarea.dataset.testid = "message-edit-input";
    textarea.setAttribute("aria-label", "Edit message");
    textarea.rows = 1;
    textarea.value = originalMarkdown;

    const cancelButton = InlineMessageEditor.createButton("Cancel", "message-edit-cancel", "message__edit-btn");
    const saveButton = InlineMessageEditor.createButton(
      "Save & Send",
      "message-edit-save",
      "message__edit-btn message__edit-btn--save",
    );
    const controls = document.createElement("div");
    controls.className = "message__edit-controls";
    controls.append(cancelButton, saveButton);

    const originalTrimmed = originalMarkdown.trim();
    const syncSaveEnabled = (): void => {
      const candidate = textarea.value.trim();
      saveButton.disabled = candidate.length === 0 || candidate === originalTrimmed;
      InlineMessageEditor.autoSize(textarea);
    };
    const commitIfChanged = (): void => {
      const candidate = textarea.value.trim();
      if (candidate.length === 0 || candidate === originalTrimmed) {
        return;
      }
      this.teardown();
      this.onCommit(messageID, candidate);
    };

    syncSaveEnabled();
    textarea.addEventListener("input", syncSaveEnabled);
    textarea.addEventListener("keydown", (event) => {
      if (event.isComposing) {
        return;
      }
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        this.cancel();
      } else if (event.key === "Enter" && (!event.shiftKey || event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        commitIfChanged();
      }
    });
    wrapper.addEventListener("keydown", (event) => {
      if (!event.isComposing && event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        this.cancel();
      }
    });
    cancelButton.addEventListener("click", () => this.cancel());
    saveButton.addEventListener("click", commitIfChanged);

    wrapper.append(textarea, controls);
    return wrapper;
  }

  private static createButton(label: string, testID: string, className: string): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.dataset.testid = testID;
    button.textContent = label;
    return button;
  }

  private static autoSize(textarea: HTMLTextAreaElement): void {
    textarea.style.height = "auto";
    const measuredHeight = Math.min(Math.max(textarea.scrollHeight, 36), MAX_EDITOR_HEIGHT_PX);
    textarea.style.height = `${measuredHeight}px`;
    textarea.style.overflowY = textarea.scrollHeight > MAX_EDITOR_HEIGHT_PX ? "auto" : "hidden";
  }
}
