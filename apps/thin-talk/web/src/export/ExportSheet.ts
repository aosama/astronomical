import {
  EMPTY_BOOKLET_INTERIOR_STATUS,
  bookletPrintButtonLabel,
  bookletSaveButtonLabel,
  isBookletPassEmpty,
  normalizeBookletOptions,
} from "./BookletOptions";
import type { BookletOptions, BookletPreviewSummary } from "./BookletOptions";
import { exportPreviewMarkup } from "./ExportArticle";
import { ExportContentBuilder, messagesInScope } from "./ExportContentBuilder";
import type { ExportContent } from "./ExportContentBuilder";
import type { ExportEnvironment } from "./ExportEnvironment";
import { ExportFormat, exportFormatOffer } from "./ExportFormat";
import { defaultExportOptions } from "./ExportOptions";
import type { ExportOptions, ExportScope } from "./ExportOptions";
import { DEFAULT_EXPORT_TYPOGRAPHY } from "./ExportTypography";
import { ExportSheetView } from "./ExportSheetView";
import type { ExportScopeKind, ExportSheetFacts, ExportToggle } from "./ExportSheetView";
import { exportSaveRequest } from "./ExportWriter";
import { rasteriseDiagramOnCanvas } from "./DiagramRasteriser";
import type { DiagramRasteriser } from "./DiagramRasteriser";
import { pagedTextHeightPixels } from "./PageEstimate";
import { PRINTED_MARGIN_INCHES, paperPresetFor, paperSizeForPreset, textHeightInches } from "./PaperSize";
import type { PaperSize } from "./PaperSize";

const CSS_PIXELS_PER_INCH = 96;
const PRINTED_MARGINS_HEIGHT_PIXELS = 2 * PRINTED_MARGIN_INCHES * CSS_PIXELS_PER_INCH;

/** The height of the text on one printed page of `paper`. */
function printedTextHeightPixels(paper: PaperSize): number {
  return textHeightInches(paper) * CSS_PIXELS_PER_INCH;
}

/**
 * The text height of the previewed document at full size, from the size its
 * page was laid out at. The page is known to be as wide as the paper, so its
 * width gives the scale, which keeps the measure right however the preview
 * is scaled or however the browser reports a scaled size.
 */
export function previewTextHeightPixels(drawnWidthPixels: number, drawnHeightPixels: number, paper: PaperSize): number {
  if (drawnWidthPixels <= 0) {
    return 0;
  }
  const fullSizeHeightPixels = drawnHeightPixels * ((paper.widthInches * CSS_PIXELS_PER_INCH) / drawnWidthPixels);
  return Math.max(0, fullSizeHeightPixels - PRINTED_MARGINS_HEIGHT_PIXELS);
}

const SAVE_FAILED_STATUS = "That file couldn't be saved. Try again.";
const PRINT_FAILED_STATUS = "The print preview couldn't be opened. Try again.";
const NOTHING_TO_EXPORT_STATUS = "There's nothing to export with these choices yet.";

/** "About 3 pages", or what a web page is instead. */
export function pageCountText(format: ExportFormat, measuredHeightPixels: number, paper: PaperSize): string {
  if (format === ExportFormat.WEB_PAGE) {
    return "One page that scrolls";
  }
  const estimatedPages = Math.max(1, Math.ceil(measuredHeightPixels / printedTextHeightPixels(paper)));
  return estimatedPages === 1 ? "1 page" : `About ${estimatedPages} pages`;
}

/**
 * Runs one export: the options the person changes, a preview rebuilt from
 * the real document after every change, and the save.
 */
export class ExportSheet {
  private environment: ExportEnvironment;
  private readonly view: ExportSheetView;
  private readonly rasteriseDiagram: DiagramRasteriser;
  private builder: ExportContentBuilder;
  private options: ExportOptions = defaultExportOptions({ kind: "wholeChat" });
  private openedAnswerID: string | null = null;
  private pickedMessageIDs: readonly string[] = [];
  private latestContent: ExportContent | null = null;
  private latestBookletSummary: BookletPreviewSummary | null = null;
  /** Rebuilding is asynchronous (pictures are fetched), so only the newest
   * rebuild may draw; an older one finishing late would show stale choices. */
  private previewGeneration = 0;
  private pdfPreviewTimer: ReturnType<typeof setTimeout> | null = null;

  public constructor(environment: ExportEnvironment, rasteriseDiagram: DiagramRasteriser = rasteriseDiagramOnCanvas) {
    this.environment = environment;
    this.rasteriseDiagram = rasteriseDiagram;
    this.builder = this.freshBuilder();
    this.view = new ExportSheetView(environment.sheetElement, {
      chooseScope: (scopeKind) => void this.chooseScope(scopeKind),
      chooseFormat: (format) => this.update({ ...this.options, format }),
      choosePaperSize: (paperSize) => this.update({ ...this.options, paperSize }),
      changeBooklet: (patch) =>
        this.update({ ...this.options, booklet: normalizeBookletOptions({ ...this.options.booklet, ...patch }) }),
      changeTypography: (patch) => this.update({ ...this.options, typography: { ...this.options.typography, ...patch } }),
      toggle: (toggle, isOn) => this.toggle(toggle, isOn),
      print: () => void this.print(),
      save: () => void this.save(),
      cancel: () => {
        this.cancelPendingPdfPreview();
        this.view.hide();
      },
    }, environment.printedPaper);
  }

  private freshBuilder(): ExportContentBuilder {
    const isDarkAppearance = typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches;
    return new ExportContentBuilder(this.environment, isDarkAppearance);
  }

  /** Opens the sheet on a fresh reading of the conversation, starting from
   * the choices of the last export that was saved. */
  public open(scope: ExportScope, environment?: ExportEnvironment): void {
    if (environment !== undefined) {
      this.environment = environment;
    }
    this.builder = this.freshBuilder();
    this.openedAnswerID = scope.kind === "oneAnswer" ? scope.messageID : null;
    this.pickedMessageIDs = scope.kind === "pickedMessages" ? scope.messageIDs : [];
    this.latestBookletSummary = null;
    this.view.setStatus("");
    this.cancelPendingPdfPreview();
    this.view.clearPdfPages();
    this.update(defaultExportOptions(scope, this.environment.rememberedChoices()));
    this.view.show();
  }

  private facts(): ExportSheetFacts {
    const activeCanvas = this.environment.canvasDocument?.() ?? null;
    const isCanvasScope = this.options.scope.kind === "canvasDocument";
    const scopedMessages = isCanvasScope ? [] : messagesInScope(this.environment.exportableMessages(), this.options.scope);
    const hasChatMessages = this.environment.exportableMessages().length > 0;
    return {
      heading: isCanvasScope ? "Export document" : "Export",
      subtitle: isCanvasScope && activeCanvas !== null ? `${activeCanvas.title} · ${activeCanvas.kindLabel}` : "",
      hideScopePicker: this.environment.isCanvasDocumentOnly === true || (isCanvasScope && !hasChatMessages),
      canExportCanvasDocument: activeCanvas !== null,
      canExportOneAnswer: this.openedAnswerID !== null,
      hasQuestions: scopedMessages.some((message) => message.isQuestion),
      hasPictures: scopedMessages.some((message) => message.generatedImageNames.length > 0),
      pickedMessageCount: this.pickedMessageIDs.length,
      canPrint: typeof this.environment.printDocument === "function",
    };
  }

  private isBookletMode(): boolean {
    return this.options.format === ExportFormat.PDF && this.options.paperSize === "booklet";
  }

  private activeBooklet(): BookletOptions | undefined {
    return this.isBookletMode() ? this.options.booklet : undefined;
  }

  private activeSaveLabel(): string {
    const booklet = this.activeBooklet();
    return booklet !== undefined ? bookletSaveButtonLabel(booklet) : exportFormatOffer(this.options.format).saveLabel;
  }

  private activePrintLabel(): string {
    const booklet = this.activeBooklet();
    return booklet !== undefined ? bookletPrintButtonLabel(booklet) : "Print…";
  }

  private activePaper(): PaperSize {
    if (this.options.format === ExportFormat.PDF && this.options.paperSize !== undefined) {
      return paperSizeForPreset(this.options.paperSize);
    }
    return this.environment.printedPaper;
  }

  private update(options: ExportOptions): void {
    this.options = options;
    if (!this.isBookletMode()) {
      this.latestBookletSummary = null;
    }
    this.view.setPaper(this.activePaper());
    this.view.render(options, this.facts(), this.latestBookletSummary);
    void this.refreshPreview();
  }

  private toggle(toggle: ExportToggle, isOn: boolean): void {
    this.update({ ...this.options, [toggle]: isOn });
  }

  private async chooseScope(scopeKind: ExportScopeKind): Promise<void> {
    if (scopeKind === "canvasDocument") {
      this.update({ ...this.options, scope: { kind: "canvasDocument" }, includesQuestions: false });
      return;
    }
    if (scopeKind === "wholeChat") {
      this.update({ ...this.options, scope: { kind: "wholeChat" }, includesQuestions: true });
      return;
    }
    if (scopeKind === "oneAnswer" && this.openedAnswerID !== null) {
      this.update({ ...this.options, scope: { kind: "oneAnswer", messageID: this.openedAnswerID }, includesQuestions: false });
      return;
    }
    if (scopeKind === "pickedMessages") {
      await this.pickMessages();
    }
  }

  /** The sheet steps aside while the person ticks messages in the
   * conversation itself, and comes back with their choice. Backing out, or
   * ticking nothing, returns to the sheet as it was. */
  private async pickMessages(): Promise<void> {
    this.view.hide();
    const pickedMessageIDs = await this.environment.pickMessages(this.pickedMessageIDs);
    if (pickedMessageIDs !== null && pickedMessageIDs.length > 0) {
      this.pickedMessageIDs = pickedMessageIDs;
      this.update({ ...this.options, scope: { kind: "pickedMessages", messageIDs: pickedMessageIDs }, includesQuestions: true });
    }
    this.view.show();
  }

  private async refreshPreview(): Promise<void> {
    this.previewGeneration += 1;
    this.cancelPendingPdfPreview();
    const generation = this.previewGeneration;
    const content = await this.builder.build(this.options);
    if (generation !== this.previewGeneration) {
      return;
    }
    this.latestContent = content;
    const paper = this.activePaper();
    this.view.showPreview(exportPreviewMarkup(content, paper, this.view.previewScale()), "");
    this.view.setCanSave(content.entries.length > 0);
    this.view.setStatus(content.entries.length > 0 ? "" : NOTHING_TO_EXPORT_STATUS);
    await this.view.previewPicturesLoaded();
    if (generation !== this.previewGeneration) {
      return;
    }
    this.view.fitPreviewFrame();
    const renderPdfPreview = this.environment.renderPdfPreview;
    if (this.options.format !== ExportFormat.PDF || content.entries.length === 0 || renderPdfPreview === undefined) {
      this.view.clearPdfPages();
      this.view.setPageCount(pageCountText(this.options.format, this.measuredTextHeightPixels(), paper));
      return;
    }
    if (!this.view.isShowingPdfPages) {
      this.view.setPageCount(pageCountText(this.options.format, this.measuredTextHeightPixels(), paper));
    }
    const booklet = this.activeBooklet();
    const runRender = () => void this.renderNativePdfPages(content, paper, booklet, generation, renderPdfPreview);
    if (this.view.isShowingPdfPages) {
      this.view.setPdfPagesUpdating(true);
      this.pdfPreviewTimer = setTimeout(runRender, 150);
    } else {
      runRender();
    }
  }

  private cancelPendingPdfPreview(): void {
    if (this.pdfPreviewTimer !== null) {
      clearTimeout(this.pdfPreviewTimer);
      this.pdfPreviewTimer = null;
    }
  }

  private async renderNativePdfPages(
    content: ExportContent,
    paper: PaperSize,
    booklet: BookletOptions | undefined,
    generation: number,
    renderPdfPreview: NonNullable<ExportEnvironment["renderPdfPreview"]>,
  ): Promise<void> {
    try {
      const request = await exportSaveRequest(content, ExportFormat.PDF, this.rasteriseDiagram, paper, booklet);
      const rendered = await renderPdfPreview(request);
      if (generation !== this.previewGeneration) {
        return;
      }
      this.latestBookletSummary = rendered?.bookletSummary ?? null;
      this.view.render(this.options, this.facts(), this.latestBookletSummary);
      if (booklet !== undefined && isBookletPassEmpty(booklet, this.latestBookletSummary)) {
        this.view.clearPdfPages();
        this.view.setPageCount("0 sheets");
        this.view.setCanSave(false);
        this.view.setStatus(EMPTY_BOOKLET_INTERIOR_STATUS);
        return;
      }
      if (rendered !== null && rendered.pages.length > 0) {
        this.view.setCanSave(true);
        this.view.setStatus("");
        this.view.showPdfPages(rendered.pages, rendered.pageCount, rendered.pageLabels, rendered.bookletSummary);
      } else {
        this.view.clearPdfPages();
      }
    } catch {
      if (generation === this.previewGeneration) {
        this.view.clearPdfPages();
      }
    }
  }

  /** The preview's text height at full size, with the gaps left by blocks
   * that move whole to the next page. Measured once its pictures have
   * loaded: a picture still loading has no height, and the count then jumped
   * by a page as it arrived. */
  private measuredTextHeightPixels(): number {
    // Layout sizes, which a transform does not change: the page at full size.
    const previewArticle = this.view.previewArticle();
    if (previewArticle === null) {
      return 0;
    }
    const paper = this.activePaper();
    const flowingHeightPixels = previewTextHeightPixels(previewArticle.offsetWidth, previewArticle.offsetHeight, paper);
    const wholeBlocks = this.view.previewWholeBlocks(PRINTED_MARGIN_INCHES * CSS_PIXELS_PER_INCH);
    return pagedTextHeightPixels(flowingHeightPixels, wholeBlocks, printedTextHeightPixels(paper));
  }

  private async save(): Promise<void> {
    const content = this.latestContent;
    if (content === null || content.entries.length === 0) {
      return;
    }
    const saveLabel = this.activeSaveLabel();
    this.view.setSaving(true, saveLabel);
    this.view.setStatus("");
    try {
      const saveRequest = await exportSaveRequest(
        content, this.options.format, this.rasteriseDiagram, this.activePaper(), this.activeBooklet());
      const saveOutcome = await this.environment.saveDocument(saveRequest);
      if (saveOutcome.outcome === "saved") {
        // Kept only once a file was really saved: choices tried and
        // cancelled are not what the person settled on.
        this.rememberCurrentChoices();
        this.view.hide();
        this.environment.announceSaved(saveOutcome.fileName);
      }
    } catch {
      this.view.setStatus(SAVE_FAILED_STATUS);
    } finally {
      this.view.setSaving(false, saveLabel);
    }
  }

  private async print(): Promise<void> {
    const content = this.latestContent;
    const printDocument = this.environment.printDocument;
    if (content === null || content.entries.length === 0 || printDocument === undefined || this.options.format !== ExportFormat.PDF) {
      return;
    }
    const printLabel = this.activePrintLabel();
    this.view.setPrinting(true, printLabel);
    this.view.setStatus("");
    try {
      const printRequest = await exportSaveRequest(
        content, ExportFormat.PDF, this.rasteriseDiagram, this.activePaper(), this.activeBooklet());
      const printOutcome = await printDocument(printRequest);
      if (printOutcome === "printed") {
        this.rememberCurrentChoices();
      }
    } catch {
      this.view.setStatus(PRINT_FAILED_STATUS);
    } finally {
      this.view.setPrinting(false, printLabel);
    }
  }

  private rememberCurrentChoices(): void {
    const { format, includesPictures, typography, paperSize, booklet } = this.options;
    const isDefaultTypography =
      typography.fontFamily === DEFAULT_EXPORT_TYPOGRAPHY.fontFamily &&
      typography.fontSizePt === DEFAULT_EXPORT_TYPOGRAPHY.fontSizePt &&
      typography.lineSpacing === DEFAULT_EXPORT_TYPOGRAPHY.lineSpacing;
    const hostPreset = paperPresetFor(this.environment.printedPaper);
    const keepPaperSize = paperSize !== undefined && paperSize !== hostPreset;
    const keepBooklet = format === ExportFormat.PDF && paperSize === "booklet";
    this.environment.rememberChoices({
      format,
      includesPictures,
      ...(!isDefaultTypography ? { typography } : {}),
      ...(keepPaperSize ? { paperSize } : {}),
      // Reset single-run sheetPass (cover/fronts/backs) back to "all" so a new
      // export session never opens stuck on an earlier partial pass.
      ...(keepBooklet ? { booklet: { ...booklet, sheetPass: "all" } } : {}),
    });
  }
}
