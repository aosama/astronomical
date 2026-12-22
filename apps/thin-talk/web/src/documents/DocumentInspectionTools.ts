import type { ConversationTool, ToolCallContext, ToolOutput } from "../agent/ConversationTool";
import type { CanvasSnapshotResult, ExportSaveRequest, RenderedExportPreview } from "../export/ExportEnvironment";
import { ExportFormat } from "../export/ExportFormat";
import { EXPORT_PAPER_PRESETS, POINTS_PER_INCH, paperPresetFor, paperSizeForPreset, parseExportPaperPreset } from "../export/PaperSize";
import type { ExportPaperPreset, PaperSize } from "../export/PaperSize";
import type { ImageDescriber, ReadPicture } from "../workfolder/ImageDescriber";
import type { CanvasDocument } from "./CanvasDocument";
import type { DocumentStore } from "./DocumentStore";

export const INSPECT_CANVAS_TOOL_NAME = "inspect_canvas";
export const INSPECT_PRINT_PREVIEW_TOOL_NAME = "inspect_print_preview";

const INSPECTION_TIMEOUT_MILLISECONDS = 45_000;
const DATA_URL_PATTERN = /^data:([^;,]+);base64,(.+)$/;
const DEFAULT_CANVAS_QUESTION =
  "Inspect this rendered canvas document for visual or layout defects: clipped images, overlapping text, broken Markdown or tables, garbled HTML/SVG, or awkward spacing.";
const DEFAULT_PRINT_QUESTION =
  "Inspect this rendered print-preview page for layout defects: awkward page breaks, orphaned headings, clipped images, overflowing tables or code, or excessive blank space.";

export interface CanvasScrollElement {
  scrollTop: number;
  readonly scrollHeight: number;
  readonly clientHeight: number;
  readonly hidden: boolean | string;
}

export interface CanvasDomTargets {
  readonly body: { getBoundingClientRect(): Pick<DOMRect, "x" | "y" | "width" | "height"> } | null;
  readonly scroller: CanvasScrollElement | null;
}

export interface DocumentInspectionDependencies {
  readonly documentStore: DocumentStore;
  readonly imageDescriber: Pick<ImageDescriber, "textInsteadOfPicture">;
  readonly defaultPaper: () => PaperSize;
  readonly savedPaperPreset: () => ExportPaperPreset | undefined;
  readonly buildDocumentPrintRequest: (targetDocument: CanvasDocument, paperSize: ExportPaperPreset | undefined) => Promise<ExportSaveRequest>;
  readonly renderPdfPreview: (previewRequest: ExportSaveRequest, page: number) => Promise<RenderedExportPreview | null>;
  readonly captureCanvasRect: (rect: { x: number; y: number; width: number; height: number }) => Promise<CanvasSnapshotResult | null>;
  readonly waitForPaint?: () => Promise<void>;
  readonly queryCanvasElements?: () => CanvasDomTargets;
}

function ensureNotAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw new Error("The request was stopped.");
  }
}

function optionalText(toolArguments: Record<string, unknown>, fieldName: string): string | undefined {
  const candidate = toolArguments[fieldName];
  if (candidate === undefined || candidate === null) {
    return undefined;
  }
  if (typeof candidate !== "string") {
    throw new Error(`${fieldName} must be a string.`);
  }
  return candidate;
}

function parseScrollPercent(toolArguments: Record<string, unknown>): number {
  const candidate = toolArguments["scroll_percent"];
  if (candidate === undefined || candidate === null) {
    return 0;
  }
  if (typeof candidate !== "number" || !Number.isFinite(candidate)) {
    throw new Error("scroll_percent must be a number between 0 and 100.");
  }
  return Math.max(0, Math.min(100, candidate));
}

function parsePageNumber(toolArguments: Record<string, unknown>): number {
  const candidate = toolArguments["page"];
  if (candidate === undefined || candidate === null) {
    return 1;
  }
  if (typeof candidate !== "number" || !Number.isInteger(candidate) || candidate < 1) {
    throw new Error("page must be a positive integer starting at 1.");
  }
  return candidate;
}

function resolveDocument(documentStore: DocumentStore, documentID: string | undefined): CanvasDocument {
  if (documentID !== undefined && documentID.trim().length > 0) {
    const matchedDocument = documentStore.findDocument(documentID);
    if (matchedDocument === null) {
      throw new Error(`No document found with id "${documentID}". Call list_documents to see available documents.`);
    }
    return matchedDocument;
  }
  const activeDocument = documentStore.snapshot().activeDocument;
  if (activeDocument === null) {
    throw new Error("There is no active document in the canvas pane. Pass document_id or create a document first.");
  }
  return activeDocument;
}

async function defaultWaitForPaint(): Promise<void> {
  if (typeof requestAnimationFrame !== "function") {
    return;
  }
  await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

function defaultQueryCanvasElements(): CanvasDomTargets {
  return {
    body: document.querySelector<HTMLElement>("#canvas-pane .canvas-pane__body"),
    scroller: document.querySelector<HTMLElement>("#canvas-pane .canvas-pane__preview"),
  };
}

function standaloneArtifactPrintRequest(targetDocument: CanvasDocument, paper: PaperSize): ExportSaveRequest {
  const escapedTitle = targetDocument.title.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const html =
    targetDocument.kind === "svg"
      ? `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${escapedTitle}</title></head><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;">${targetDocument.content}</body></html>`
      : targetDocument.content;
  return {
    format: ExportFormat.PDF,
    suggestedName: targetDocument.title,
    html,
    base64: null,
    paperWidthPoints: Math.round(paper.widthInches * POINTS_PER_INCH * 100) / 100,
    paperHeightPoints: Math.round(paper.heightInches * POINTS_PER_INCH * 100) / 100,
  };
}

function describePaper(preset: ExportPaperPreset | undefined, fallbackPaper: PaperSize): string {
  const resolvedPreset = preset ?? paperPresetFor(fallbackPaper);
  if (resolvedPreset === "booklet") return "Booklet (Letter fold)";
  if (resolvedPreset === "a5") return "A5";
  if (resolvedPreset === "statement") return "Statement (Half Letter)";
  if (resolvedPreset === "legal") return "Legal";
  if (resolvedPreset === "letter") return "Letter";
  return `${fallbackPaper.widthInches}×${fallbackPaper.heightInches} in`;
}

async function deliverVisualInspection(
  picture: ReadPicture,
  summaryLine: string,
  question: string,
  deps: DocumentInspectionDependencies,
  context: ToolCallContext,
  signal: AbortSignal,
): Promise<string | ToolOutput> {
  const description = await deps.imageDescriber.textInsteadOfPicture(picture, context.modelID, question, signal);
  if (description !== null) {
    return `${summaryLine}\n\n${description}`;
  }
  return {
    text: summaryLine,
    imageForModel: { base64: picture.base64, mimeType: picture.mimeType },
  };
}

async function executeInspectCanvas(
  deps: DocumentInspectionDependencies,
  toolArguments: Record<string, unknown>,
  signal: AbortSignal,
  context: ToolCallContext,
): Promise<string | ToolOutput> {
  ensureNotAborted(signal);
  const targetDocument = resolveDocument(deps.documentStore, optionalText(toolArguments, "document_id"));
  const scrollPercent = parseScrollPercent(toolArguments);
  const question = optionalText(toolArguments, "question") ?? DEFAULT_CANVAS_QUESTION;
  deps.documentStore.openDocument(targetDocument.id);
  deps.documentStore.setMode("preview");
  const waitForPaint = deps.waitForPaint ?? defaultWaitForPaint;
  await waitForPaint();
  ensureNotAborted(signal);
  const { body, scroller } = (deps.queryCanvasElements ?? defaultQueryCanvasElements)();
  if (body === null) {
    return "Canvas preview is not mounted in this window, so no screenshot could be captured.";
  }
  const canScroll = scroller !== null && !scroller.hidden && scroller.scrollHeight > scroller.clientHeight;
  const previousScrollTop = canScroll ? scroller.scrollTop : 0;
  try {
    if (canScroll) {
      scroller.scrollTop = Math.round(((scroller.scrollHeight - scroller.clientHeight) * scrollPercent) / 100);
      await waitForPaint();
    }
    ensureNotAborted(signal);
    const bounds = body.getBoundingClientRect();
    const snapshot = await deps.captureCanvasRect({ x: bounds.x, y: bounds.y, width: bounds.width, height: bounds.height });
    if (snapshot === null) {
      return "Canvas screenshot capture is only available in the macOS app.";
    }
    const scrollNote = canScroll ? ` at ${Math.round(scrollPercent)}% scroll` : "";
    const summaryLine = `Canvas snapshot of "${targetDocument.title}" (${targetDocument.kind}${scrollNote}, ${snapshot.width}×${snapshot.height} px).`;
    return await deliverVisualInspection(
      { base64: snapshot.base64, mimeType: snapshot.mimeType, placeName: `canvas view of "${targetDocument.title}"` },
      summaryLine,
      question,
      deps,
      context,
      signal,
    );
  } finally {
    if (canScroll) {
      scroller.scrollTop = previousScrollTop;
    }
  }
}

async function executeInspectPrintPreview(
  deps: DocumentInspectionDependencies,
  toolArguments: Record<string, unknown>,
  signal: AbortSignal,
  context: ToolCallContext,
): Promise<string | ToolOutput> {
  ensureNotAborted(signal);
  const targetDocument = resolveDocument(deps.documentStore, optionalText(toolArguments, "document_id"));
  const page = parsePageNumber(toolArguments);
  const rawPaperSize = optionalText(toolArguments, "paper_size");
  const requestedPaperPreset = rawPaperSize !== undefined ? parseExportPaperPreset(rawPaperSize) : undefined;
  if (rawPaperSize !== undefined && requestedPaperPreset === undefined) {
    throw new Error(`paper_size must be one of: ${EXPORT_PAPER_PRESETS.join(", ")}.`);
  }
  const effectivePreset = requestedPaperPreset ?? deps.savedPaperPreset();
  const effectivePaper = effectivePreset !== undefined ? paperSizeForPreset(effectivePreset) : deps.defaultPaper();
  const printRequest =
    targetDocument.kind === "html" || targetDocument.kind === "svg"
      ? standaloneArtifactPrintRequest(targetDocument, effectivePaper)
      : await deps.buildDocumentPrintRequest(targetDocument, effectivePreset);
  ensureNotAborted(signal);
  const preview = await deps.renderPdfPreview(printRequest, page);
  if (preview === null) {
    return "Native print-preview rendering is only available in the macOS app.";
  }
  if (preview.pages.length === 0) {
    const pageWord = preview.pageCount === 1 ? "page" : "pages";
    return `Page ${page} does not exist; "${targetDocument.title}" has ${preview.pageCount} ${pageWord} (${describePaper(effectivePreset, effectivePaper)}).`;
  }
  const dataURLMatch = DATA_URL_PATTERN.exec(preview.pages[0] ?? "");
  if (dataURLMatch === null) {
    throw new Error("The host returned a print-preview image in an unexpected format.");
  }
  const mimeType = dataURLMatch[1] ?? "image/jpeg";
  const base64 = dataURLMatch[2] ?? "";
  const paperLabel = describePaper(effectivePreset, effectivePaper);
  const otherPagesHint = preview.pageCount > 1 ? ` Call ${INSPECT_PRINT_PREVIEW_TOOL_NAME} with another page number to inspect other pages.` : "";
  const summaryLine = `Print preview of "${targetDocument.title}" — Page ${page} of ${preview.pageCount} (${paperLabel}).${otherPagesHint}`;
  const question = optionalText(toolArguments, "question") ?? DEFAULT_PRINT_QUESTION;
  return await deliverVisualInspection(
    { base64, mimeType, placeName: `print preview page ${page} of "${targetDocument.title}"` },
    summaryLine,
    question,
    deps,
    context,
    signal,
  );
}

/** Creates the visual-inspection tools that let Astro see rendered canvas and print-preview pages as raster images. */
export function documentInspectionTools(deps: DocumentInspectionDependencies): ConversationTool[] {
  return [
    {
      name: INSPECT_CANVAS_TOOL_NAME,
      label: "Inspect canvas",
      description:
        "Capture a raster screenshot of the rendered canvas document pane (Markdown, code, HTML widget, or SVG) to visually verify layout, images, and styling as the person sees it.",
      timeoutMilliseconds: INSPECTION_TIMEOUT_MILLISECONDS,
      // Sequential execution avoids racing on the canvas pane's scrollTop across parallel calls.
      needsUserAttention: true,
      parameters: {
        type: "object",
        properties: {
          document_id: { type: "string", description: "Optional document id; defaults to the active canvas document." },
          scroll_percent: { type: "number", description: "Optional scroll position from 0 (top) to 100 (bottom), default 0. Restored after capture." },
          question: { type: "string", description: "Optional visual check question (used when a helper vision model inspects the image for a text-only chat model)." },
        },
        additionalProperties: false,
      },
      execute: (toolArguments, signal, context) => executeInspectCanvas(deps, toolArguments, signal, context),
    },
    {
      name: INSPECT_PRINT_PREVIEW_TOOL_NAME,
      label: "Inspect print preview",
      description:
        "Render one page of a canvas document's exact PDF print preview (matching paper size, margins, typography, and page breaks) as a raster image so you can inspect pagination and print layout.",
      timeoutMilliseconds: INSPECTION_TIMEOUT_MILLISECONDS,
      parameters: {
        type: "object",
        properties: {
          document_id: { type: "string", description: "Optional document id; defaults to the active canvas document." },
          page: { type: "integer", description: "1-based page number to render (default 1)." },
          paper_size: { type: "string", enum: [...EXPORT_PAPER_PRESETS], description: "Optional PDF paper size preset; defaults to the saved export choice or Mac paper." },
          question: { type: "string", description: "Optional visual check question (used when a helper vision model inspects the image for a text-only chat model)." },
        },
        additionalProperties: false,
      },
      execute: (toolArguments, signal, context) => executeInspectPrintPreview(deps, toolArguments, signal, context),
    },
  ];
}
