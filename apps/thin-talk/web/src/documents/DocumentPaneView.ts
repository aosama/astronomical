import { COPY_CODE_ACTION } from "../Renderer";
import type { Renderer } from "../Renderer";
import { CANVAS_DOCUMENT_KINDS, countDocumentWords, parseDocumentKind } from "./CanvasDocument";
import type { CanvasDocument, CanvasDocumentKind } from "./CanvasDocument";
import type { DocumentPaneMode, DocumentPaneSnapshot } from "./DocumentStore";

export interface DocumentPaneCallbacks {
  readonly onSelectDocument: (documentID: string) => void;
  readonly onCreateNew?: (kind: CanvasDocumentKind) => void;
  readonly onChangeKind?: (documentID: string, kind: CanvasDocumentKind) => void;
  readonly onDelete?: (documentID: string) => void;
  readonly onRestoreRevision?: (documentID: string, version: number) => void;
  readonly onSetMode: (mode: DocumentPaneMode) => void;
  readonly onEditContent: (documentID: string, content: string) => void;
  readonly onFlushEdits: () => void;
  readonly onRename: (documentID: string, title: string) => void;
  readonly onCopyMarkdown: (markdown: string) => void;
  readonly onExport: (title: string, renderedBody: HTMLElement, activeDocument?: CanvasDocument) => void;
  readonly onRenderArtifact?: (content: string, kind: "html" | "svg") => Promise<string>;
  readonly onOpenExternal: (address: string) => void;
  readonly onClose: () => void;
}

const COPIED_CONFIRMATION_MILLISECONDS = 1500;
const COPY_BUTTON_LABEL = "Copy";

const KIND_LABELS: Record<CanvasDocumentKind, string> = {
  markdown: "Markdown",
  html: "HTML",
  svg: "SVG",
  code: "Code",
};

// App-owned icon paths (never model text), matching the composer's 1.6 stroke weight.
const ICON_PLUS = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.2v9.6M3.2 8h9.6" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" fill="none"/></svg>`;
const ICON_RELOAD = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13 8a5 5 0 1 1-1.35-3.4M13 2.8v2.4h-2.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;
const ICON_COPY = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5.5" y="5.5" width="7.5" height="8" rx="1.5" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M3.5 10.5H3a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1h6.5a1 1 0 0 1 1 1v.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" fill="none"/></svg>`;
const ICON_CHECK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.2 8.4l3 3 6.6-6.8" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;
const ICON_EXPORT = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 10V2.5M5.2 5.2L8 2.4l2.8 2.8M3 9.5v3a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1v-3" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;
const ICON_MORE = `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="3.5" cy="8" r="1.2" fill="currentColor"/><circle cx="8" cy="8" r="1.2" fill="currentColor"/><circle cx="12.5" cy="8" r="1.2" fill="currentColor"/></svg>`;
const ICON_CLOSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" fill="none"/></svg>`;
const ICON_CHEVRON = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 6.2L8 9.8l3.5-3.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;

function flashCopiedText(button: Element): void {
  button.textContent = "Copied";
  window.setTimeout(() => {
    button.textContent = COPY_BUTTON_LABEL;
  }, COPIED_CONFIRMATION_MILLISECONDS);
}

function flashCopiedIcon(button: HTMLButtonElement): void {
  button.innerHTML = ICON_CHECK;
  button.classList.add("is-copied");
  window.setTimeout(() => {
    button.innerHTML = ICON_COPY;
    button.classList.remove("is-copied");
  }, COPIED_CONFIRMATION_MILLISECONDS);
}

function formatWordCount(markdown: string): string {
  const wordCount = countDocumentWords(markdown);
  return wordCount === 1 ? "1 word" : `${wordCount.toLocaleString()} words`;
}

/** Wraps source code in a backtick fence longer than any run inside `content`. */
function fencedCodeMarkdown(content: string, language: string | null): string {
  let longestRun = 2;
  for (const match of content.matchAll(/`+/g)) {
    longestRun = Math.max(longestRun, match[0].length);
  }
  const fence = "`".repeat(longestRun + 1);
  return `${fence}${language ?? ""}\n${content}\n${fence}`;
}

function createTextButton(init: { id: string; className: string; label: string; text: string; title?: string }): HTMLButtonElement {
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

function createIconButton(init: { id: string; className: string; label: string; svg: string; title?: string }): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.id = init.id;
  button.dataset.testid = init.id;
  button.className = init.className;
  button.setAttribute("aria-label", init.label);
  button.title = init.title ?? init.label;
  button.innerHTML = init.svg;
  return button;
}

/**
 * Right-hand document & artifact canvas pane: renders Markdown (via `Renderer`),
 * standalone Code (syntax-highlighted), and sandboxed HTML/SVG artifacts (inside
 * an isolated `<iframe sandbox="allow-scripts">` served from `thintalk-artifact://`),
 * with a single borderless header bar, raw source editing, `+ New`, kind
 * selector, reload, delete, version-history restore, copy, and export.
 */
export class DocumentPaneView {
  private readonly container: HTMLElement;
  private readonly renderer: Renderer;
  private readonly callbacks: DocumentPaneCallbacks;
  private readonly titleInput: HTMLInputElement;
  private readonly switcherWrap: HTMLElement;
  private readonly switcher: HTMLSelectElement;
  private readonly newButton: HTMLButtonElement;
  private readonly kindSelect: HTMLSelectElement;
  private readonly previewButton: HTMLButtonElement;
  private readonly editButton: HTMLButtonElement;
  private readonly reloadButton: HTMLButtonElement;
  private readonly copyButton: HTMLButtonElement;
  private readonly exportButton: HTMLButtonElement;
  private readonly moreButton: HTMLButtonElement;
  private readonly moreMenu: HTMLElement;
  private readonly deleteButton: HTMLButtonElement;
  private readonly closeButton: HTMLButtonElement;
  private readonly previewElement: HTMLElement;
  private readonly frameElement: HTMLIFrameElement;
  private readonly editorElement: HTMLTextAreaElement;
  private readonly statusElement: HTMLElement;
  private readonly historySelect: HTMLSelectElement;
  private latestSnapshot: DocumentPaneSnapshot | null = null;
  private renderedPreviewSignature: string | null = null;
  private renderedFrameSignature: string | null = null;
  private renderedSwitcherSignature: string | null = null;
  private renderedHistorySignature: string | null = null;
  private frameRenderGeneration = 0;

  public constructor(init: { container: HTMLElement; renderer: Renderer; callbacks: DocumentPaneCallbacks }) {
    this.container = init.container;
    this.renderer = init.renderer;
    this.callbacks = init.callbacks;

    const headerParts = DocumentPaneView.buildHeader();
    this.switcherWrap = headerParts.switcherWrap;
    this.switcher = headerParts.switcher;
    this.titleInput = headerParts.titleInput;
    this.newButton = headerParts.newButton;
    this.previewButton = headerParts.previewButton;
    this.editButton = headerParts.editButton;
    this.reloadButton = headerParts.reloadButton;
    this.copyButton = headerParts.copyButton;
    this.exportButton = headerParts.exportButton;
    this.moreButton = headerParts.moreButton;
    this.moreMenu = headerParts.moreMenu;
    this.deleteButton = headerParts.deleteButton;
    this.closeButton = headerParts.closeButton;

    const bodyParts = DocumentPaneView.buildBody();
    this.previewElement = bodyParts.previewElement;
    this.frameElement = bodyParts.frameElement;
    this.editorElement = bodyParts.editorElement;

    const footerParts = DocumentPaneView.buildFooter();
    this.kindSelect = footerParts.kindSelect;
    this.statusElement = footerParts.statusElement;
    this.historySelect = footerParts.historySelect;

    this.container.replaceChildren(headerParts.header, bodyParts.body, footerParts.footer);
    this.attachEvents();
  }

  private static buildHeader() {
    const header = document.createElement("header");
    header.className = "canvas-pane__header";

    const identityGroup = document.createElement("div");
    identityGroup.className = "canvas-pane__identity";

    const titleInput = document.createElement("input");
    titleInput.type = "text";
    titleInput.id = "canvas-doc-title";
    titleInput.dataset.testid = "canvas-doc-title";
    titleInput.className = "canvas-pane__title";
    titleInput.setAttribute("aria-label", "Document title");
    titleInput.placeholder = "Untitled document";

    // Compact chevron overlay so the title is never duplicated side by side.
    const switcherWrap = document.createElement("span");
    switcherWrap.className = "canvas-pane__switcher-wrap";
    switcherWrap.title = "Switch document";
    switcherWrap.hidden = true;
    switcherWrap.innerHTML = ICON_CHEVRON;

    const switcher = document.createElement("select");
    switcher.id = "canvas-doc-switcher";
    switcher.dataset.testid = "canvas-doc-switcher";
    switcher.className = "canvas-pane__switcher";
    switcher.setAttribute("aria-label", "Switch document");
    switcher.hidden = true;
    switcherWrap.append(switcher);

    const newButton = createIconButton({ id: "canvas-doc-new", className: "canvas-pane__icon-btn", label: "New document", svg: ICON_PLUS, title: "New blank document" });
    identityGroup.append(titleInput, switcherWrap, newButton);

    const controlsGroup = document.createElement("div");
    controlsGroup.className = "canvas-pane__controls";

    const modeGroup = document.createElement("div");
    modeGroup.className = "canvas-pane__mode-group";
    modeGroup.setAttribute("role", "group");
    modeGroup.setAttribute("aria-label", "Document view mode");
    const previewButton = createTextButton({ id: "canvas-doc-mode-preview", className: "canvas-pane__mode-button", label: "Preview document", text: "Preview" });
    const editButton = createTextButton({ id: "canvas-doc-mode-edit", className: "canvas-pane__mode-button", label: "Edit source", text: "Edit" });
    modeGroup.append(previewButton, editButton);

    const reloadButton = createIconButton({ id: "canvas-doc-reload", className: "canvas-pane__icon-btn", label: "Reload artifact", svg: ICON_RELOAD, title: "Reload preview" });
    reloadButton.hidden = true;
    const copyButton = createIconButton({ id: "canvas-doc-copy", className: "canvas-pane__icon-btn", label: "Copy source", svg: ICON_COPY, title: "Copy" });
    const exportButton = createIconButton({ id: "canvas-doc-export", className: "canvas-pane__icon-btn", label: "Export document", svg: ICON_EXPORT, title: "Export…" });

    const moreAnchor = document.createElement("div");
    moreAnchor.className = "canvas-pane__menu-anchor";
    const moreButton = createIconButton({ id: "canvas-doc-more", className: "canvas-pane__icon-btn", label: "More document actions", svg: ICON_MORE, title: "More" });
    moreButton.setAttribute("aria-haspopup", "menu");
    moreButton.setAttribute("aria-expanded", "false");
    const moreMenu = document.createElement("div");
    moreMenu.id = "canvas-doc-menu";
    moreMenu.className = "canvas-pane__menu";
    moreMenu.setAttribute("role", "menu");
    moreMenu.hidden = true;
    const deleteButton = createTextButton({ id: "canvas-doc-delete", className: "canvas-pane__menu-item canvas-pane__menu-item--danger", label: "Delete document", text: "Delete" });
    deleteButton.setAttribute("role", "menuitem");
    moreMenu.append(deleteButton);
    moreAnchor.append(moreButton, moreMenu);

    const closeButton = createIconButton({ id: "canvas-doc-close", className: "canvas-pane__icon-btn", label: "Close document pane", svg: ICON_CLOSE, title: "Close" });

    controlsGroup.append(modeGroup, reloadButton, copyButton, exportButton, moreAnchor, closeButton);
    header.append(identityGroup, controlsGroup);
    return { header, switcherWrap, switcher, titleInput, newButton, previewButton, editButton, reloadButton, copyButton, exportButton, moreButton, moreMenu, deleteButton, closeButton };
  }

  private static buildBody() {
    const body = document.createElement("div");
    body.className = "canvas-pane__body";
    const previewElement = document.createElement("article");
    previewElement.id = "canvas-doc-preview";
    previewElement.dataset.testid = "canvas-doc-preview";
    previewElement.className = "canvas-pane__preview markdown-body";

    const frameElement = document.createElement("iframe");
    frameElement.id = "canvas-doc-frame";
    frameElement.dataset.testid = "canvas-doc-frame";
    frameElement.className = "canvas-pane__frame";
    frameElement.title = "Sandboxed artifact preview";
    // Never add `allow-same-origin`: keep the artifact in a unique opaque origin.
    frameElement.setAttribute("sandbox", "allow-scripts");
    frameElement.referrerPolicy = "no-referrer";
    frameElement.hidden = true;

    const editorElement = document.createElement("textarea");
    editorElement.id = "canvas-doc-editor";
    editorElement.dataset.testid = "canvas-doc-editor";
    editorElement.className = "canvas-pane__editor";
    editorElement.setAttribute("aria-label", "Edit document source");
    editorElement.spellcheck = true;
    editorElement.hidden = true;

    body.append(previewElement, frameElement, editorElement);
    return { body, previewElement, frameElement, editorElement };
  }

  private static buildFooter() {
    const footer = document.createElement("footer");
    footer.className = "canvas-pane__footer";

    const metaLeft = document.createElement("div");
    metaLeft.className = "canvas-pane__meta";

    const kindSelect = document.createElement("select");
    kindSelect.id = "canvas-doc-kind";
    kindSelect.dataset.testid = "canvas-doc-kind";
    kindSelect.className = "canvas-pane__ghost-select";
    kindSelect.setAttribute("aria-label", "Artifact kind");
    for (const kind of CANVAS_DOCUMENT_KINDS) {
      const option = document.createElement("option");
      option.value = kind;
      option.textContent = KIND_LABELS[kind];
      kindSelect.append(option);
    }

    const statusElement = document.createElement("span");
    statusElement.id = "canvas-doc-status";
    statusElement.dataset.testid = "canvas-doc-status";
    statusElement.className = "canvas-pane__status";
    metaLeft.append(kindSelect, statusElement);

    const historySelect = document.createElement("select");
    historySelect.id = "canvas-doc-history";
    historySelect.dataset.testid = "canvas-doc-history";
    historySelect.className = "canvas-pane__ghost-select";
    historySelect.setAttribute("aria-label", "Restore an earlier version");
    historySelect.hidden = true;

    footer.append(metaLeft, historySelect);
    return { footer, kindSelect, statusElement, historySelect };
  }

  public render(snapshot: DocumentPaneSnapshot): void {
    this.latestSnapshot = snapshot;
    const activeDocument = snapshot.activeDocument;
    if (!snapshot.isOpen || activeDocument === null) {
      this.closeMoreMenu();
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
      this.titleInput.title = activeDocument.title;
    }
    const hasMultiple = snapshot.documents.length > 1;
    this.switcherWrap.hidden = !hasMultiple;
    this.switcher.hidden = !hasMultiple;
    if (hasMultiple) {
      const nextSignature = JSON.stringify([activeDocument.id, snapshot.documents.map((candidate) => [candidate.id, candidate.title])]);
      if (this.renderedSwitcherSignature !== nextSignature) {
        this.switcher.replaceChildren(
          ...snapshot.documents.map((candidate) => {
            const option = document.createElement("option");
            option.value = candidate.id;
            option.textContent = candidate.title;
            option.selected = candidate.id === activeDocument.id;
            return option;
          }),
        );
        this.renderedSwitcherSignature = nextSignature;
      }
    } else {
      this.renderedSwitcherSignature = null;
    }
    const isPreview = snapshot.mode === "preview";
    const isArtifactFrame = activeDocument.kind === "html" || activeDocument.kind === "svg";
    this.previewButton.textContent = activeDocument.kind === "code" ? "View" : "Preview";
    this.editButton.textContent = isArtifactFrame ? "Code" : "Edit";
    this.previewButton.setAttribute("aria-pressed", String(isPreview));
    this.editButton.setAttribute("aria-pressed", String(!isPreview));
    this.previewButton.classList.toggle("is-active", isPreview);
    this.editButton.classList.toggle("is-active", !isPreview);
    this.reloadButton.hidden = !(isPreview && activeDocument.kind === "html");
    this.newButton.hidden = this.callbacks.onCreateNew === undefined;
    this.moreButton.hidden = this.callbacks.onDelete === undefined;
  }

  private renderBody(mode: DocumentPaneMode, activeDocument: CanvasDocument): void {
    const isPreview = mode === "preview";
    const isSandboxed = activeDocument.kind === "html" || activeDocument.kind === "svg";
    this.previewElement.hidden = !(isPreview && !isSandboxed);
    this.frameElement.hidden = !(isPreview && isSandboxed);
    this.editorElement.hidden = isPreview;
    this.editorElement.spellcheck = activeDocument.kind === "markdown";

    if (!isPreview) {
      if (this.editorElement.value !== activeDocument.content) {
        this.editorElement.value = activeDocument.content;
      }
      return;
    }
    const nextSignature = `${activeDocument.id}:${activeDocument.version}:${activeDocument.kind}:${activeDocument.language ?? ""}`;
    if (isSandboxed) {
      if (this.renderedFrameSignature !== nextSignature) {
        this.renderedFrameSignature = nextSignature;
        this.loadSandboxedFrame(activeDocument.content, activeDocument.kind as "html" | "svg");
      }
      return;
    }
    if (this.renderedPreviewSignature !== nextSignature) {
      const source = activeDocument.kind === "code" ? fencedCodeMarkdown(activeDocument.content, activeDocument.language) : activeDocument.content;
      this.previewElement.innerHTML = this.renderer.renderMarkdown(source);
      this.renderer.highlightCodeBlocks(this.previewElement);
      this.renderer.labelCodeBlocks(this.previewElement);
      if (activeDocument.kind === "markdown") {
        this.renderer.renderDiagrams(this.previewElement);
      }
      this.renderedPreviewSignature = nextSignature;
    }
  }

  private loadSandboxedFrame(content: string, kind: "html" | "svg"): void {
    const generation = ++this.frameRenderGeneration;
    this.frameElement.setAttribute("sandbox", kind === "svg" ? "" : "allow-scripts");
    const renderArtifact = this.callbacks.onRenderArtifact;
    if (renderArtifact === undefined) {
      this.frameElement.srcdoc = content;
      return;
    }
    void renderArtifact(content, kind)
      .then((artifactURL) => {
        if (generation !== this.frameRenderGeneration) {
          return;
        }
        if (artifactURL.length > 0) {
          this.frameElement.removeAttribute("srcdoc");
          this.frameElement.src = artifactURL;
        } else {
          this.frameElement.srcdoc = content;
        }
      })
      .catch(() => {
        if (generation === this.frameRenderGeneration) {
          this.frameElement.srcdoc = content;
        }
      });
  }

  private renderFooter(activeDocument: CanvasDocument): void {
    this.kindSelect.value = activeDocument.kind;
    const parts = [formatWordCount(activeDocument.content), `v${activeDocument.version}`];
    if (activeDocument.lastEditedBy === "user") {
      parts.push("Edited by you");
    }
    this.statusElement.textContent = `· ${parts.join(" · ")}`;

    const hasRevisions = activeDocument.revisions.length > 0 && this.callbacks.onRestoreRevision !== undefined;
    this.historySelect.hidden = !hasRevisions;
    if (!hasRevisions) {
      this.renderedHistorySignature = null;
      return;
    }
    const nextSignature = `${activeDocument.id}:${activeDocument.version}:${activeDocument.revisions.map((rev) => rev.version).join(",")}`;
    if (this.renderedHistorySignature === nextSignature) {
      return;
    }
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = `History (${activeDocument.revisions.length})`;
    placeholder.selected = true;
    const revisionOptions = [...activeDocument.revisions].reverse().map((revision) => {
      const option = document.createElement("option");
      option.value = String(revision.version);
      option.textContent = `Restore v${revision.version} (${revision.editedBy === "user" ? "you" : "assistant"})`;
      return option;
    });
    this.historySelect.replaceChildren(placeholder, ...revisionOptions);
    this.renderedHistorySignature = nextSignature;
  }

  private closeMoreMenu(): void {
    this.moreMenu.hidden = true;
    this.moreButton.setAttribute("aria-expanded", "false");
  }

  private attachEvents(): void {
    this.switcher.addEventListener("change", () => {
      if (this.switcher.value.length > 0) {
        this.callbacks.onFlushEdits();
        this.callbacks.onSelectDocument(this.switcher.value);
      }
    });
    this.newButton.addEventListener("click", () => {
      this.callbacks.onFlushEdits();
      this.callbacks.onCreateNew?.("markdown");
    });
    this.kindSelect.addEventListener("change", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null) {
        this.callbacks.onFlushEdits();
        this.callbacks.onChangeKind?.(activeDocument.id, parseDocumentKind(this.kindSelect.value));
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
        const refreshed = this.latestSnapshot?.activeDocument;
        if (refreshed != null) {
          this.titleInput.value = refreshed.title;
          this.titleInput.title = refreshed.title;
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
    this.reloadButton.addEventListener("click", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null && activeDocument.kind === "html") {
        this.renderedFrameSignature = null;
        this.loadSandboxedFrame(activeDocument.content, "html");
      }
    });
    this.copyButton.addEventListener("click", () => this.handleCopyClick());
    this.exportButton.addEventListener("click", () => this.handleExportClick());
    this.moreButton.addEventListener("click", (event) => {
      event.stopPropagation();
      const willOpen = this.moreMenu.hidden;
      this.moreMenu.hidden = !willOpen;
      this.moreButton.setAttribute("aria-expanded", String(willOpen));
    });
    this.deleteButton.addEventListener("click", () => {
      this.closeMoreMenu();
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null) {
        this.callbacks.onDelete?.(activeDocument.id);
      }
    });
    this.closeButton.addEventListener("click", () => {
      this.closeMoreMenu();
      this.callbacks.onFlushEdits();
      this.callbacks.onClose();
    });
    this.historySelect.addEventListener("change", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      const targetVersion = Number(this.historySelect.value);
      this.historySelect.value = "";
      if (activeDocument != null && Number.isInteger(targetVersion) && targetVersion >= 1) {
        this.callbacks.onRestoreRevision?.(activeDocument.id, targetVersion);
      }
    });
    this.editorElement.addEventListener("input", () => {
      const activeDocument = this.latestSnapshot?.activeDocument;
      if (activeDocument != null) {
        this.callbacks.onEditContent(activeDocument.id, this.editorElement.value);
      }
    });
    this.editorElement.addEventListener("blur", () => this.callbacks.onFlushEdits());
    this.previewElement.addEventListener("click", (event) => this.handlePreviewClick(event));
    document.addEventListener("click", (event) => {
      if (!this.moreMenu.hidden && event.target instanceof Node && !this.moreMenu.contains(event.target) && event.target !== this.moreButton) {
        this.closeMoreMenu();
      }
    });
  }

  private handleCopyClick(): void {
    const activeDocument = this.latestSnapshot?.activeDocument;
    if (activeDocument == null) {
      return;
    }
    this.callbacks.onCopyMarkdown(activeDocument.content);
    flashCopiedIcon(this.copyButton);
  }

  private handleExportClick(): void {
    const activeDocument = this.latestSnapshot?.activeDocument;
    if (activeDocument == null) {
      return;
    }
    this.callbacks.onFlushEdits();
    if (activeDocument.kind === "html" || activeDocument.kind === "svg") {
      this.callbacks.onExport(activeDocument.title, document.createElement("div"), activeDocument);
      return;
    }
    this.callbacks.onExport(activeDocument.title, this.exportableBody(activeDocument), activeDocument);
  }

  /** Returns a detached rendered DOM tree for exporting a Markdown/Code document. */
  public exportableBody(activeDocument: CanvasDocument): HTMLElement {
    const expectedSignature = `${activeDocument.id}:${activeDocument.version}:${activeDocument.kind}:${activeDocument.language ?? ""}`;
    if (this.renderedPreviewSignature === expectedSignature) {
      return this.previewElement.cloneNode(true) as HTMLElement;
    }
    const renderedContainer = document.createElement("div");
    renderedContainer.className = "markdown-body";
    const source = activeDocument.kind === "code" ? fencedCodeMarkdown(activeDocument.content, activeDocument.language) : activeDocument.content;
    renderedContainer.innerHTML = this.renderer.renderMarkdown(source);
    this.renderer.highlightCodeBlocks(renderedContainer);
    this.renderer.labelCodeBlocks(renderedContainer);
    return renderedContainer;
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
      flashCopiedText(copyButton);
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
