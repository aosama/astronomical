import { COPY_CODE_ACTION } from "../Renderer";
import type { Renderer } from "../Renderer";
import { countDocumentWords } from "./CanvasDocument";
import type { CanvasDocument } from "./CanvasDocument";
import type { DocumentPaneMode, DocumentPaneSnapshot } from "./DocumentStore";

export interface DocumentPaneCallbacks {
  readonly onSelectDocument: (documentID: string) => void;
  readonly onSetMode: (mode: DocumentPaneMode) => void;
  readonly onEditContent: (documentID: string, content: string) => void;
  readonly onFlushEdits: () => void;
  readonly onRename: (documentID: string, title: string) => void;
  readonly onCopyMarkdown: (markdown: string) => void;
  readonly onExport: (title: string, renderedBody: HTMLElement) => void;
  readonly onOpenExternal: (address: string) => void;
  readonly onClose: () => void;
}

const COPIED_CONFIRMATION_MILLISECONDS = 1500;
const COPY_BUTTON_LABEL = "Copy";

function flashCopiedLabel(button: Element): void {
  button.textContent = "Copied";
  window.setTimeout(() => {
    button.textContent = COPY_BUTTON_LABEL;
  }, COPIED_CONFIRMATION_MILLISECONDS);
}

function formatWordCount(markdown: string): string {
  const wordCount = countDocumentWords(markdown);
  return wordCount === 1 ? "1 word" : `${wordCount.toLocaleString()} words`;
}

function createControlButton(init: {
  id: string;
  className: string;
  label: string;
  text: string;
  title?: string;
}): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.id = init.id;
  button.dataset.testid = init.id;
  button.className = init.className;
  button.setAttribute("aria-label", init.label);
  if (init.title !== undefined) {
    button.title = init.title;
  }
  button.textContent = init.text;
  return button;
}

/**
 * Right-hand document canvas pane: renders the active `CanvasDocument` in
 * either formatted Preview mode (reusing `Renderer` for Markdown, DOMPurify
 * sanitization, syntax highlighting, KaTeX, and Mermaid) or raw Markdown Edit
 * mode, with copy, export, title editing, and multi-document switching.
 */
export class DocumentPaneView {
  private readonly container: HTMLElement;
  private readonly renderer: Renderer;
  private readonly callbacks: DocumentPaneCallbacks;
  private readonly titleInput: HTMLInputElement;
  private readonly switcher: HTMLSelectElement;
  private readonly previewButton: HTMLButtonElement;
  private readonly editButton: HTMLButtonElement;
  private readonly copyButton: HTMLButtonElement;
  private readonly exportButton: HTMLButtonElement;
  private readonly closeButton: HTMLButtonElement;
  private readonly previewElement: HTMLElement;
  private readonly editorElement: HTMLTextAreaElement;
  private readonly statusElement: HTMLElement;
  private latestSnapshot: DocumentPaneSnapshot | null = null;
  private renderedPreviewSignature: string | null = null;
  private renderedSwitcherSignature: string | null = null;

  public constructor(init: { container: HTMLElement; renderer: Renderer; callbacks: DocumentPaneCallbacks }) {
    this.container = init.container;
    this.renderer = init.renderer;
    this.callbacks = init.callbacks;

    const headerParts = DocumentPaneView.buildHeader();
    this.switcher = headerParts.switcher;
    this.titleInput = headerParts.titleInput;
    this.previewButton = headerParts.previewButton;
    this.editButton = headerParts.editButton;
    this.copyButton = headerParts.copyButton;
    this.exportButton = headerParts.exportButton;
    this.closeButton = headerParts.closeButton;

    const bodyParts = DocumentPaneView.buildBody();
    this.previewElement = bodyParts.previewElement;
    this.editorElement = bodyParts.editorElement;

    const footerParts = DocumentPaneView.buildFooter();
    this.statusElement = footerParts.statusElement;

    this.container.replaceChildren(headerParts.header, bodyParts.body, footerParts.footer);
    this.attachEvents();
  }

  private static buildHeader(): {
    header: HTMLElement;
    switcher: HTMLSelectElement;
    titleInput: HTMLInputElement;
    previewButton: HTMLButtonElement;
    editButton: HTMLButtonElement;
    copyButton: HTMLButtonElement;
    exportButton: HTMLButtonElement;
    closeButton: HTMLButtonElement;
  } {
    const header = document.createElement("header");
    header.className = "canvas-pane__header";
    const titleRow = document.createElement("div");
    titleRow.className = "canvas-pane__title-row";

    const switcher = document.createElement("select");
    switcher.id = "canvas-doc-switcher";
    switcher.dataset.testid = "canvas-doc-switcher";
    switcher.className = "canvas-pane__switcher";
    switcher.setAttribute("aria-label", "Switch document");
    switcher.hidden = true;

    const titleInput = document.createElement("input");
    titleInput.type = "text";
    titleInput.id = "canvas-doc-title";
    titleInput.dataset.testid = "canvas-doc-title";
    titleInput.className = "canvas-pane__title";
    titleInput.setAttribute("aria-label", "Document title");
    titleInput.placeholder = "Untitled document";
    titleRow.append(titleInput, switcher);

    const toolbar = document.createElement("div");
    toolbar.className = "canvas-pane__toolbar";
    const modeGroup = document.createElement("div");
    modeGroup.className = "canvas-pane__mode-group";
    modeGroup.setAttribute("role", "group");
    modeGroup.setAttribute("aria-label", "Document view mode");

    const previewButton = createControlButton({ id: "canvas-doc-mode-preview", className: "canvas-pane__mode-button", label: "Preview document", text: "Preview" });
    const editButton = createControlButton({ id: "canvas-doc-mode-edit", className: "canvas-pane__mode-button", label: "Edit Markdown", text: "Edit" });
    modeGroup.append(previewButton, editButton);

    const actionsGroup = document.createElement("div");
    actionsGroup.className = "canvas-pane__actions";
    const copyButton = createControlButton({ id: "canvas-doc-copy", className: "canvas-pane__action", label: "Copy Markdown", text: COPY_BUTTON_LABEL, title: "Copy Markdown" });
    const exportButton = createControlButton({ id: "canvas-doc-export", className: "canvas-pane__action", label: "Export document", text: "Export…", title: "Export as PDF, Word, or HTML" });
    const closeButton = createControlButton({ id: "canvas-doc-close", className: "canvas-pane__close", label: "Close document pane", text: "×", title: "Close" });
    actionsGroup.append(copyButton, exportButton, closeButton);

    toolbar.append(modeGroup, actionsGroup);
    header.append(titleRow, toolbar);
    return { header, switcher, titleInput, previewButton, editButton, copyButton, exportButton, closeButton };
  }

  private static buildBody(): { body: HTMLElement; previewElement: HTMLElement; editorElement: HTMLTextAreaElement } {
    const body = document.createElement("div");
    body.className = "canvas-pane__body";
    const previewElement = document.createElement("article");
    previewElement.id = "canvas-doc-preview";
    previewElement.dataset.testid = "canvas-doc-preview";
    previewElement.className = "canvas-pane__preview markdown-body";

    const editorElement = document.createElement("textarea");
    editorElement.id = "canvas-doc-editor";
    editorElement.dataset.testid = "canvas-doc-editor";
    editorElement.className = "canvas-pane__editor";
    editorElement.setAttribute("aria-label", "Edit document Markdown");
    editorElement.spellcheck = true;
    editorElement.hidden = true;

    body.append(previewElement, editorElement);
    return { body, previewElement, editorElement };
  }

  private static buildFooter(): { footer: HTMLElement; statusElement: HTMLElement } {
    const footer = document.createElement("footer");
    footer.className = "canvas-pane__footer";
    const statusElement = document.createElement("span");
    statusElement.id = "canvas-doc-status";
    statusElement.dataset.testid = "canvas-doc-status";
    statusElement.className = "canvas-pane__status";
    footer.append(statusElement);
    return { footer, statusElement };
  }

  public render(snapshot: DocumentPaneSnapshot): void {
    this.latestSnapshot = snapshot;
    const activeDocument = snapshot.activeDocument;
    if (!snapshot.isOpen || activeDocument === null) {
      this.container.hidden = true;
      return;
    }
    this.container.hidden = false;
    this.renderHeader(snapshot, activeDocument);
    this.renderBody(snapshot.mode, activeDocument);
    this.renderFooter(activeDocument);
  }

  private renderHeader(snapshot: DocumentPaneSnapshot, activeDocument: CanvasDocument): void {
    if (document.activeElement !== this.titleInput && this.titleInput.value !== activeDocument.title) {
      this.titleInput.value = activeDocument.title;
    }
    const hasMultiple = snapshot.documents.length > 1;
    this.switcher.hidden = !hasMultiple;
    if (hasMultiple) {
      const nextSwitcherSignature = JSON.stringify([activeDocument.id, snapshot.documents.map((candidate) => [candidate.id, candidate.title])]);
      if (this.renderedSwitcherSignature !== nextSwitcherSignature) {
        const options = snapshot.documents.map((candidateDocument) => {
          const option = document.createElement("option");
          option.value = candidateDocument.id;
          option.textContent = candidateDocument.title;
          option.selected = candidateDocument.id === activeDocument.id;
          return option;
        });
        this.switcher.replaceChildren(...options);
        this.renderedSwitcherSignature = nextSwitcherSignature;
      }
    } else {
      this.renderedSwitcherSignature = null;
    }
    const isPreview = snapshot.mode === "preview";
    this.previewButton.setAttribute("aria-pressed", String(isPreview));
    this.editButton.setAttribute("aria-pressed", String(!isPreview));
    this.previewButton.classList.toggle("is-active", isPreview);
    this.editButton.classList.toggle("is-active", !isPreview);
  }

  private renderBody(mode: DocumentPaneMode, activeDocument: CanvasDocument): void {
    const isPreview = mode === "preview";
    this.previewElement.hidden = !isPreview;
    this.editorElement.hidden = isPreview;
    if (isPreview) {
      const nextSignature = `${activeDocument.id}:${activeDocument.version}`;
      if (this.renderedPreviewSignature !== nextSignature) {
        this.previewElement.innerHTML = this.renderer.renderMarkdown(activeDocument.content);
        this.renderer.highlightCodeBlocks(this.previewElement);
        this.renderer.labelCodeBlocks(this.previewElement);
        this.renderer.renderDiagrams(this.previewElement);
        this.renderedPreviewSignature = nextSignature;
      }
      return;
    }
    // Avoid overwriting the textarea while it already holds the exact typed text
    // so the cursor position and undo stack stay intact.
    if (this.editorElement.value !== activeDocument.content) {
      this.editorElement.value = activeDocument.content;
    }
  }

  private renderFooter(activeDocument: CanvasDocument): void {
    const parts = [formatWordCount(activeDocument.content), `v${activeDocument.version}`];
    if (activeDocument.lastEditedBy === "user") {
      parts.push("Edited by you");
    }
    this.statusElement.textContent = parts.join(" · ");
  }

  private attachEvents(): void {
    this.switcher.addEventListener("change", () => {
      if (this.switcher.value.length > 0) {
        this.callbacks.onFlushEdits();
        this.callbacks.onSelectDocument(this.switcher.value);
      }
    });
    this.titleInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        this.titleInput.blur();
      }
    });
    this.titleInput.addEventListener("blur", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null && this.titleInput.value !== activeDocument.title) {
        this.callbacks.onRename(activeDocument.id, this.titleInput.value);
        // Sync back if normalization changed whitespace or fell back to Untitled.
        const refreshed = this.latestSnapshot?.activeDocument;
        if (refreshed != null) {
          this.titleInput.value = refreshed.title;
        }
      }
    });
    this.previewButton.addEventListener("click", () => {
      this.callbacks.onFlushEdits();
      this.callbacks.onSetMode("preview");
    });
    this.editButton.addEventListener("click", () => {
      this.callbacks.onSetMode("edit");
      this.editorElement.focus();
    });
    this.copyButton.addEventListener("click", () => this.handleCopyClick());
    this.exportButton.addEventListener("click", () => this.handleExportClick());
    this.closeButton.addEventListener("click", () => {
      this.callbacks.onFlushEdits();
      this.callbacks.onClose();
    });
    this.editorElement.addEventListener("input", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null) {
        this.callbacks.onEditContent(activeDocument.id, this.editorElement.value);
      }
    });
    this.editorElement.addEventListener("blur", () => this.callbacks.onFlushEdits());
    this.previewElement.addEventListener("click", (event) => this.handlePreviewClick(event));
  }

  private handleCopyClick(): void {
    const activeDocument = this.latestSnapshot?.activeDocument;
    if (activeDocument == null) {
      return;
    }
    this.callbacks.onCopyMarkdown(activeDocument.content);
    flashCopiedLabel(this.copyButton);
  }

  private handleExportClick(): void {
    const activeDocument = this.latestSnapshot?.activeDocument;
    if (activeDocument == null) {
      return;
    }
    this.callbacks.onFlushEdits();
    const expectedSignature = `${activeDocument.id}:${activeDocument.version}`;
    if (this.renderedPreviewSignature === expectedSignature) {
      this.callbacks.onExport(activeDocument.title, this.previewElement.cloneNode(true) as HTMLElement);
      return;
    }
    // User clicked Export while in Edit mode: render a fresh detached preview tree.
    const renderedContainer = document.createElement("div");
    renderedContainer.className = "markdown-body";
    renderedContainer.innerHTML = this.renderer.renderMarkdown(activeDocument.content);
    this.renderer.highlightCodeBlocks(renderedContainer);
    this.renderer.labelCodeBlocks(renderedContainer);
    this.callbacks.onExport(activeDocument.title, renderedContainer);
  }

  private handlePreviewClick(event: MouseEvent): void {
    const target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    const copyButton = target.closest(`button[data-action="${COPY_CODE_ACTION}"]`);
    if (copyButton) {
      const copiedCode = copyButton.closest(".code-block")?.querySelector("pre > code")?.textContent ?? "";
      this.callbacks.onCopyMarkdown(copiedCode);
      flashCopiedLabel(copyButton);
      return;
    }
    const anchor = target.closest("a[href]");
    if (anchor) {
      event.preventDefault();
      const targetAddress = anchor.getAttribute("href") ?? "";
      if (targetAddress.length > 0) {
        this.callbacks.onOpenExternal(targetAddress);
      }
    }
  }
}
