import type { BookletBridgePayload, BookletPreviewSummary } from "./BookletOptions";
import type { ExportFormat } from "./ExportFormat";
import type { ExportChoices, ExportOptions, ExportScope } from "./ExportOptions";
import type { PaperSize } from "./PaperSize";

/** The active canvas document handed to the export sheet when exporting from
 * the canvas pane or when the toolbar Export button opens beside it. */
export interface ExportableCanvasDocument {
  readonly title: string;
  readonly kindLabel: string;
  /** A detached copy of the rendered body; the export pipeline may mutate it. */
  readonly renderedBody: HTMLElement;
}

/** One finished message as the export feature receives it: the rendered
 * answer body, cloned out of the transcript, and the stored names of the
 * pictures it generated. The feature never reads the transcript itself. */
export interface ExportableMessage {
  readonly messageID: string;
  readonly isQuestion: boolean;
  /** A detached copy of the message's rendered body; the feature may change it. */
  readonly renderedBody: HTMLElement;
  readonly generatedImageNames: readonly string[];
  /** The alternative text for each generated picture, by stored name. */
  readonly generatedImageDescriptions: ReadonlyMap<string, string>;
}

/** A stored picture's bytes, as the host returns them. */
export interface ExportPictureData {
  readonly base64: string;
  readonly mimeType: string;
}

/** The finished file handed to the host, which asks where to save it. A PDF
 * travels as the page it is printed from; the host owns the printing. */
export interface ExportSaveRequest {
  readonly format: ExportFormat;
  /** The suggested file name without its extension. */
  readonly suggestedName: string;
  /** The standalone page, for a web page or a PDF. */
  readonly html: string | null;
  /** The file's bytes in base64, for a Word document. */
  readonly base64: string | null;
  /** Optional PDF paper size in points; defaults to the Mac's paper when omitted. */
  readonly paperWidthPoints?: number;
  readonly paperHeightPoints?: number;
  /** Optional Letter booklet & signature imposition settings (PDF only). */
  readonly booklet?: BookletBridgePayload;
}

/** How a save ended. The page never learns where the file went. */
export type ExportSaveOutcome =
  | { readonly outcome: "saved"; readonly fileName: string }
  | { readonly outcome: "cancelled" };

/** Discrete PDF pages rasterized natively by the host for paginated preview. */
export interface RenderedExportPreview {
  readonly pageCount: number;
  readonly pages: readonly string[];
  readonly pageLabels?: readonly string[];
  readonly bookletSummary?: BookletPreviewSummary;
}

/** A raster snapshot of a visible rectangle captured from the native web view. */
export interface CanvasSnapshotResult {
  readonly base64: string;
  readonly mimeType: string;
  readonly width: number;
  readonly height: number;
}

/**
 * Everything the export feature needs from the rest of the page. It is an
 * interface because the feature is a separate script, loaded the first time
 * someone exports (it carries the Word library, which is nearly as large as
 * the chat itself): the two scripts share no objects, only this contract.
 */
export interface ExportEnvironment {
  /** The empty dialog element the sheet draws itself in. */
  readonly sheetElement: HTMLElement;
  /** The paper the Mac prints on: the preview, the PDF and the Word file are
   * laid out for it. */
  readonly printedPaper: PaperSize;
  conversationTitle(): string;
  /** "Astro" while Astro is shown; null for the plain chat. */
  assistantName(): string | null;
  exportableMessages(): readonly ExportableMessage[];
  /** Returns a fresh clone of the active canvas document when one is open. */
  canvasDocument?(): ExportableCanvasDocument | null;
  /** True when the sheet was opened directly from the canvas pane's Export
   * button, so the chat-only "What" scope picker stays hidden. */
  readonly isCanvasDocumentOnly?: boolean;
  loadPicture(imageName: string): Promise<ExportPictureData | null>;
  /** Draws a diagram's source again for a white page, as SVG markup; null
   * when it cannot, and the drawing on screen is used as it is. */
  drawDiagramForPaper(diagramSource: string): Promise<string | null>;
  saveDocument(request: ExportSaveRequest): Promise<ExportSaveOutcome>;
  /** Opens the host's native print sheet (with print preview) for a PDF export. */
  printDocument?(request: ExportSaveRequest): Promise<"printed" | "cancelled">;
  /** Renders discrete paginated PDF page images matching the printed output. */
  renderPdfPreview?(request: ExportSaveRequest): Promise<RenderedExportPreview | null>;
  /** Hides the sheet's host and lets the person tick messages; resolves with
   * the ticked ids, or null when they backed out. */
  pickMessages(alreadyPickedIDs: readonly string[]): Promise<readonly string[] | null>;
  /** The choices kept from the last export, or null before the first. */
  rememberedChoices(): ExportChoices | null;
  /** Keeps the choices of an export that was saved, for the next one. */
  rememberChoices(choices: ExportChoices): void;
  /** Tells the person the file was saved. */
  announceSaved(fileName: string): void;
}

/** What the lazily loaded script registers on the window. */
export interface ExportFeature {
  open(environment: ExportEnvironment, scope: ExportScope): void;
  /** Builds the exact PDF export payload for a document without opening the sheet. */
  buildDocumentPrintRequest?(environment: ExportEnvironment, options: ExportOptions): Promise<ExportSaveRequest>;
}
