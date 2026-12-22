import type { ExportPaperPreset, PaperSize } from "./PaperSize";
import type { ChatController } from "../chat/ChatController";
import type { ChatSurfaceState } from "../chat/ChatSurfaceState";
import { exportableMessages } from "./ExportSource";
import type { MessagePicker } from "../transcript/MessagePicker";
import type { BriefNotice } from "../ui/BriefNotice";
import type { SessionBridge } from "../bridge/SessionBridge";
import type { TranscriptView } from "../transcript/TranscriptView";
import { ASTRO_NAME } from "../astro/AstroPresentation";
import type { ExportableCanvasDocument, ExportEnvironment, ExportFeature, ExportSaveRequest } from "./ExportEnvironment";
import { ExportFormat } from "./ExportFormat";
import { defaultExportOptions } from "./ExportOptions";
import type { ExportScope } from "./ExportOptions";

/** Said when there is nothing finished to export yet, instead of a menu
 * item or toolbar button that silently does nothing. */
export const NOTHING_TO_EXPORT_NOTICE = "There's nothing to export yet. Ask something first.";

/** Served by the host from the same private scheme as the page's own script
 * inside the Mac app, and from same-origin `/export.js` in the HTTP preview
 * server (`dev-server.mjs`), both allowed by the page's Content-Security-Policy. */
export function exportScriptSource(locationProtocol: string = window.location.protocol): string {
  return locationProtocol === "http:" || locationProtocol === "https:"
    ? "/export.js"
    : "thintalk-asset://shell/export.js";
}

export interface ExportLauncherTargets {
  readonly sheetElement: HTMLElement;
  readonly printedPaper: PaperSize;
  readonly controller: ChatController;
  readonly transcript: TranscriptView;
  readonly bridge: SessionBridge;
  readonly picker: MessagePicker;
  readonly notice: BriefNotice;
  /** Draws a diagram's source again in the light theme, for paper. */
  readonly drawDiagramForPaper: (diagramSource: string) => Promise<string | null>;
  /** Returns the currently open Markdown/Code canvas document, if any, so the
   * toolbar Export button defaults to it while still offering the chat. */
  readonly activeCanvasDocument?: () => ExportableCanvasDocument | null;
  /** Loads the export script; replaced in tests, where it is bundled in. */
  readonly loadExportFeature?: () => Promise<ExportFeature>;
}

/** Adds the export script to the page once and waits for it to register. */
function loadExportScript(): Promise<ExportFeature> {
  const registeredFeature = window.__thintalkExport;
  if (registeredFeature !== undefined) {
    return Promise.resolve(registeredFeature);
  }
  return new Promise((resolve, reject) => {
    const exportScript = document.createElement("script");
    exportScript.src = exportScriptSource();
    exportScript.onload = () => (window.__thintalkExport !== undefined ? resolve(window.__thintalkExport) : reject(new Error("export.js did not register")));
    exportScript.onerror = () => reject(new Error("export.js could not be loaded"));
    document.head.appendChild(exportScript);
  });
}

/**
 * Opens the export sheet from any of its three ways in (an answer's Export
 * button, the toolbar and File menu, a conversation's right-click menu), and
 * gives the separately loaded export script what it needs from the page.
 */
export class ExportLauncher {
  private readonly targets: ExportLauncherTargets;
  private latestState: ChatSurfaceState | null = null;
  private pendingFeature: Promise<ExportFeature> | null = null;

  public constructor(targets: ExportLauncherTargets) {
    this.targets = targets;
    targets.controller.subscribe((publishedState) => {
      this.latestState = publishedState;
    });
  }

  public get hasExportableMessages(): boolean {
    // A conversation opened a moment ago may not be drawn yet.
    this.targets.transcript.flushPendingRender();
    return exportableMessages(this.targets.transcript).length > 0;
  }

  /** Opens the sheet on the chat (or active canvas document when invoked from
   * the toolbar while a document is open). */
  public async open(scope: ExportScope): Promise<void> {
    const activeCanvas = scope.kind === "wholeChat" ? this.targets.activeCanvasDocument?.() ?? null : null;
    if (activeCanvas === null && !this.hasExportableMessages) {
      this.targets.notice.show(NOTHING_TO_EXPORT_NOTICE);
      return;
    }
    const exportFeature = await this.loadFeature();
    const initialScope: ExportScope = activeCanvas !== null ? { kind: "canvasDocument" } : scope;
    exportFeature.open(this.environment(), initialScope);
  }

  /** Opens the existing export sheet (PDF, Word, HTML) directly for a single
   * canvas document, hiding the chat scope picker. */
  public async openDocument(title: string, renderedBody: HTMLElement, kindLabel = "Document"): Promise<void> {
    const exportFeature = await this.loadFeature();
    exportFeature.open(this.documentEnvironment(title, renderedBody, kindLabel), { kind: "canvasDocument" });
  }

  /** Opens the export sheet for a single canvas document pre-configured to
   * PDF + US Letter Booklet imposition for one-click booklet printing. */
  public async openDocumentBooklet(title: string, renderedBody: HTMLElement, kindLabel = "Document"): Promise<void> {
    const exportFeature = await this.loadFeature();
    const baseEnvironment = this.documentEnvironment(title, renderedBody, kindLabel);
    exportFeature.open(
      {
        ...baseEnvironment,
        rememberedChoices: () => {
          const previous = baseEnvironment.rememberedChoices();
          return {
            ...(previous ?? { includesPictures: true }),
            format: ExportFormat.PDF,
            paperSize: "booklet",
          };
        },
      },
      { kind: "canvasDocument" },
    );
  }

  /** Builds the exact PDF print payload for a single canvas document using the
   * lazily loaded export bundle so `bundle.js` stays compact. */
  public async buildDocumentPrintRequest(
    title: string,
    renderedBody: HTMLElement,
    kindLabel = "Document",
    paperSize?: ExportPaperPreset,
  ): Promise<ExportSaveRequest> {
    const exportFeature = await this.loadFeature();
    if (exportFeature.buildDocumentPrintRequest === undefined) {
      throw new Error("Print preview builder is unavailable in this export bundle.");
    }
    const baseOptions = defaultExportOptions({ kind: "canvasDocument" }, this.targets.controller.exportChoices);
    const printOptions = {
      ...baseOptions,
      format: ExportFormat.PDF,
      ...(paperSize !== undefined ? { paperSize } : {}),
    };
    return exportFeature.buildDocumentPrintRequest(this.documentEnvironment(title, renderedBody, kindLabel), printOptions);
  }

  /** Shows the standard saved-file notice (used by standalone HTML/SVG exports). */
  public announceSaved(fileName: string): void {
    this.targets.notice.show(`Saved “${fileName}”`);
  }

  private async loadFeature(): Promise<ExportFeature> {
    this.pendingFeature ??= (this.targets.loadExportFeature ?? loadExportScript)().catch((error: unknown) => {
      // A failed load is retried on the next open rather than remembered.
      this.pendingFeature = null;
      throw error;
    });
    return this.pendingFeature;
  }

  private conversationTitle(): string {
    const activeSessionID = this.latestState?.activeSessionID ?? null;
    return this.latestState?.sessions.find((session) => session.id === activeSessionID)?.title ?? "";
  }

  private environment(): ExportEnvironment {
    const { transcript, bridge, picker, notice } = this.targets;
    return {
      sheetElement: this.targets.sheetElement,
      printedPaper: this.targets.printedPaper,
      conversationTitle: () => this.conversationTitle(),
      assistantName: () => (transcript.persona.isAstroShown ? ASTRO_NAME : null),
      exportableMessages: () => exportableMessages(transcript),
      canvasDocument: () => this.targets.activeCanvasDocument?.() ?? null,
      loadPicture: (imageName) => bridge.loadGeneratedImage(imageName),
      drawDiagramForPaper: this.targets.drawDiagramForPaper,
      saveDocument: (saveRequest) => bridge.saveExport(saveRequest),
      printDocument: (printRequest) => bridge.printExport(printRequest),
      renderPdfPreview: (previewRequest) => bridge.renderExportPreview(previewRequest),
      pickMessages: (alreadyPickedIDs) =>
        picker.pick(
          exportableMessages(transcript).map((message) => message.messageID),
          alreadyPickedIDs,
        ),
      rememberedChoices: () => this.targets.controller.exportChoices,
      rememberChoices: (choices) => this.targets.controller.setExportChoices(choices),
      announceSaved: (fileName) => notice.show(`Saved “${fileName}”`),
    };
  }

  private documentEnvironment(title: string, renderedBody: HTMLElement, kindLabel: string): ExportEnvironment {
    const baseEnvironment = this.environment();
    return {
      ...baseEnvironment,
      isCanvasDocumentOnly: true,
      conversationTitle: () => title,
      canvasDocument: () => ({
        title,
        kindLabel,
        // Clone on every preview/save read because ExportContentBuilder mutates the subtree.
        renderedBody: renderedBody.cloneNode(true) as HTMLElement,
      }),
      pickMessages: () => Promise.resolve(null),
    };
  }
}
