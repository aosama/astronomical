import {
  bookletPrintButtonLabel,
  bookletSaveButtonLabel,
  bookletSummaryText,
} from "./BookletOptions";
import type { BookletOptions, BookletPreviewMode, BookletPreviewSummary } from "./BookletOptions";
import { ExportBookletControls } from "./ExportBookletControls";
import { ExportFormat, EXPORT_FORMAT_OFFERS, exportFormatOffer } from "./ExportFormat";
import type { ExportOptions, ExportScope } from "./ExportOptions";
import type { ExportTypography } from "./ExportTypography";
import {
  EXPORT_PAPER_OPTIONS,
  buildBookletPreviewModeTrack,
  buildPdfPreviewSheetNodes,
  enableRadioArrowKeys,
  makeCloseIcon,
  makeExportButton,
  makeExportElement,
  makeFormatIcon,
  makePrinterIcon,
  populateExportSubtitle,
  syncRadioTabStop,
} from "./ExportSheetHelpers";
import { ExportTypographyControls } from "./ExportTypographyControls";
import { PREVIEW_FRAME_CLASS, PREVIEW_SCALE, WHOLE_BLOCK_SELECTOR } from "./ExportArticle";
import { wholeBlocksIn } from "./PageEstimate";
import type { WholeBlock } from "./PageEstimate";
import { paperPresetFor } from "./PaperSize";
import type { ExportPaperPreset, PaperSize } from "./PaperSize";

/** The scope choices the sheet can show; "oneAnswer" only when it was opened
 * from an answer. */
export type ExportScopeKind = ExportScope["kind"];

/** The switches under "Include". */
export type ExportToggle = "includesQuestions" | "includesPictures";

/** What the sheet draws besides the options themselves. */
export interface ExportSheetFacts {
  readonly heading?: string;
  readonly subtitle?: string;
  readonly hideScopePicker?: boolean;
  readonly canExportCanvasDocument?: boolean;
  readonly canExportOneAnswer: boolean;
  readonly hasQuestions: boolean;
  readonly hasPictures: boolean;
  readonly pickedMessageCount: number;
  readonly canPrint?: boolean;
}

export interface ExportSheetCallbacks {
  chooseScope(scopeKind: ExportScopeKind): void;
  chooseFormat(format: ExportFormat): void;
  choosePaperSize(paperPreset: ExportPaperPreset): void;
  changeBooklet(patch: Partial<BookletOptions>): void;
  changeTypography(patch: Partial<ExportTypography>): void;
  toggle(toggle: ExportToggle, isOn: boolean): void;
  print(): void;
  save(): void;
  cancel(): void;
}

const SCOPE_LABELS: Readonly<Record<ExportScopeKind, string>> = {
  canvasDocument: "This document",
  wholeChat: "Whole chat",
  oneAnswer: "This answer",
  pickedMessages: "Pick messages…",
};

const TOGGLE_LABELS: Readonly<Record<ExportToggle, string>> = {
  includesQuestions: "My questions",
  includesPictures: "Pictures",
};

const CSS_PIXELS_PER_INCH = 96;
const MIN_FIT_PREVIEW_SCALE = 0.22;
const MAX_FIT_PREVIEW_SCALE = 0.88;
const PREVIEW_STAGE_PADDING_PIXELS = 56;
const MIN_ZOOM_MULTIPLIER = 0.75;
const MAX_ZOOM_MULTIPLIER = 1.5;
const ZOOM_STEP = 0.15;

/** One side of the paper as the preview draws it, in whole pixels. */
export function previewSidePixels(sideInches: number, scale: number = PREVIEW_SCALE): number {
  return Math.round(sideInches * CSS_PIXELS_PER_INCH * scale);
}

/** Fits the preview paper's width inside the available stage without exceeding
 * comfortable reading bounds. Falls back to `PREVIEW_SCALE` in unmeasured DOMs. */
export function computePreviewScale(paperWidthInches: number, stageWidthPixels: number): number {
  const usableWidth = stageWidthPixels - PREVIEW_STAGE_PADDING_PIXELS;
  if (usableWidth <= 0 || paperWidthInches <= 0) {
    return PREVIEW_SCALE;
  }
  const fittedScale = usableWidth / (paperWidthInches * CSS_PIXELS_PER_INCH);
  return Math.min(MAX_FIT_PREVIEW_SCALE, Math.max(MIN_FIT_PREVIEW_SCALE, fittedScale));
}

/**
 * Draws the export sheet: an elevated live paper stage with zoom controls on
 * the left, and a tactile inspector for scope, format, typography, and content
 * switches on the right.
 */
export class ExportSheetView {
  private readonly sheetElement: HTMLElement;
  private readonly callbacks: ExportSheetCallbacks;
  private paper: PaperSize;
  private readonly previewStage: HTMLElement;
  private readonly bookletSummaryBanner: HTMLElement;
  private readonly previewPaper: HTMLElement;
  private readonly pdfPagesContainer: HTMLElement;
  private readonly previewRoot: ShadowRoot;
  private readonly previewModeTrack: HTMLElement;
  private readonly previewModeButtons: Map<BookletPreviewMode, HTMLButtonElement>;
  private readonly pagePrevButton: HTMLButtonElement;
  private readonly pageCount: HTMLElement;
  private readonly pageNextButton: HTMLButtonElement;
  private readonly zoomOutButton: HTMLButtonElement;
  private readonly zoomResetButton: HTMLButtonElement;
  private readonly zoomInButton: HTMLButtonElement;
  private currentScale = PREVIEW_SCALE;
  private zoomMultiplier = 1;
  private pdfTotalPages = 0;
  private currentPdfPageIndex = 0;
  private readonly headingElement: HTMLElement;
  private readonly subtitleElement: HTMLElement;
  private readonly scopeSectionElement: HTMLElement;
  private readonly scopeGroupElement: HTMLElement;
  private readonly paperSectionElement: HTMLElement;
  private readonly bookletSectionElement: HTMLElement;
  private readonly bookletControls: ExportBookletControls;
  private readonly includeSectionElement: HTMLElement;
  private readonly typographyControls: ExportTypographyControls;
  private readonly scopeButtons = new Map<ExportScopeKind, HTMLButtonElement>();
  private readonly formatButtons = new Map<ExportFormat, HTMLButtonElement>();
  private readonly paperButtons = new Map<ExportPaperPreset, HTMLButtonElement>();
  private readonly toggleRows = new Map<ExportToggle, { row: HTMLElement; checkbox: HTMLInputElement }>();
  private readonly status: HTMLElement;
  private readonly printButton: HTMLButtonElement;
  private readonly printButtonLabel: HTMLElement;
  private readonly saveButton: HTMLButtonElement;
  private readonly cancelButton: HTMLButtonElement;

  public constructor(sheetElement: HTMLElement, callbacks: ExportSheetCallbacks, paper: PaperSize) {
    this.sheetElement = sheetElement;
    this.callbacks = callbacks;
    this.paper = paper;
    this.previewStage = makeExportElement("div", "export-sheet__preview-stage");
    this.bookletSummaryBanner = makeExportElement("p", "export-sheet__booklet-summary");
    this.bookletSummaryBanner.dataset.testid = "export-booklet-summary";
    this.bookletSummaryBanner.hidden = true;
    this.previewPaper = this.buildPreviewPaper(paper);
    this.pdfPagesContainer = makeExportElement("div", "export-sheet__pdf-pages");
    this.pdfPagesContainer.dataset.testid = "export-pdf-pages";
    this.pdfPagesContainer.hidden = true;
    this.previewRoot = this.previewPaper.attachShadow({ mode: "open" });
    const previewMode = buildBookletPreviewModeTrack((mode) => this.callbacks.changeBooklet({ previewMode: mode }));
    this.previewModeTrack = previewMode.track;
    this.previewModeButtons = previewMode.buttons;
    this.previewModeTrack.hidden = true;
    this.pagePrevButton = makeExportButton("export-page-prev", "export-sheet__zoom-btn", "‹");
    this.pagePrevButton.setAttribute("aria-label", "Previous page");
    this.pagePrevButton.hidden = true;
    this.pageCount = makeExportElement("p", "export-sheet__pages");
    this.pageCount.dataset.testid = "export-page-count";
    this.pageNextButton = makeExportButton("export-page-next", "export-sheet__zoom-btn", "›");
    this.pageNextButton.setAttribute("aria-label", "Next page");
    this.pageNextButton.hidden = true;
    this.zoomOutButton = makeExportButton("export-zoom-out", "export-sheet__zoom-btn", "−");
    this.zoomOutButton.setAttribute("aria-label", "Zoom out preview");
    this.zoomResetButton = makeExportButton("export-zoom-reset", "export-sheet__zoom-readout", "100%");
    this.zoomResetButton.setAttribute("aria-label", "Reset preview zoom");
    this.zoomInButton = makeExportButton("export-zoom-in", "export-sheet__zoom-btn", "+");
    this.zoomInButton.setAttribute("aria-label", "Zoom in preview");
    this.headingElement = makeExportElement("h2", "export-sheet__title", "Export");
    this.headingElement.id = "export-sheet-title";
    this.headingElement.dataset.testid = "export-sheet-title";
    this.sheetElement.setAttribute("aria-labelledby", this.headingElement.id);
    this.subtitleElement = makeExportElement("p", "export-sheet__subtitle");
    this.subtitleElement.dataset.testid = "export-sheet-subtitle";
    this.subtitleElement.hidden = true;
    this.scopeGroupElement = this.buildScopeGroup();
    this.scopeSectionElement = this.wrapSection("What", this.scopeGroupElement);
    this.paperSectionElement = this.wrapSection("Paper size", this.buildPaperGroup());
    this.bookletControls = new ExportBookletControls((patch) => this.callbacks.changeBooklet(patch));
    this.bookletSectionElement = this.wrapSection("Booklet setup", this.bookletControls.element);
    this.bookletSectionElement.dataset.testid = "export-booklet-section";
    this.bookletSectionElement.hidden = true;
    this.typographyControls = new ExportTypographyControls((patch) => this.callbacks.changeTypography(patch));
    this.includeSectionElement = this.wrapSection("Include", this.buildToggleGroup());
    this.status = makeExportElement("p", "export-sheet__status");
    this.status.setAttribute("role", "status");
    this.status.dataset.testid = "export-status";
    this.printButton = makeExportButton("export-print", "export-sheet__print");
    this.printButtonLabel = makeExportElement("span", "export-sheet__print-label", "Print…");
    this.printButton.append(makePrinterIcon(), this.printButtonLabel);
    this.saveButton = makeExportButton("export-save", "export-sheet__save");
    this.cancelButton = makeExportButton("export-cancel", "export-sheet__cancel", "Cancel");
    const panel = makeExportElement("div", "export-sheet__panel");
    panel.append(this.buildPreviewColumn(), this.buildControlsColumn());
    this.sheetElement.replaceChildren(panel);
    this.bindGlobalEvents();
  }

  private buildPreviewPaper(paper: PaperSize): HTMLElement {
    const previewPaper = makeExportElement("div", "export-sheet__paper");
    previewPaper.dataset.testid = "export-preview";
    previewPaper.setAttribute("role", "img");
    previewPaper.setAttribute("aria-label", "Preview of the exported file");
    previewPaper.style.width = `${previewSidePixels(paper.widthInches)}px`;
    previewPaper.style.height = `${previewSidePixels(paper.heightInches)}px`;
    return previewPaper;
  }

  private buildPreviewColumn(): HTMLElement {
    const previewColumn = makeExportElement("div", "export-sheet__preview-column");
    this.previewStage.append(this.bookletSummaryBanner, this.previewPaper, this.pdfPagesContainer);
    this.previewStage.addEventListener("scroll", () => this.updateCurrentPageFromScroll(), { passive: true });
    const previewBar = makeExportElement("div", "export-sheet__preview-bar");
    const pageCluster = makeExportElement("div", "export-sheet__page-nav");
    this.pagePrevButton.addEventListener("click", () => this.jumpToPdfPage(this.currentPdfPageIndex - 1));
    this.pageNextButton.addEventListener("click", () => this.jumpToPdfPage(this.currentPdfPageIndex + 1));
    pageCluster.append(this.pagePrevButton, this.pageCount, this.pageNextButton);
    const zoomCluster = makeExportElement("div", "export-sheet__zoom");
    this.zoomOutButton.addEventListener("click", () => this.adjustZoom(-ZOOM_STEP));
    this.zoomResetButton.addEventListener("click", () => this.resetZoom());
    this.zoomInButton.addEventListener("click", () => this.adjustZoom(ZOOM_STEP));
    zoomCluster.append(this.zoomOutButton, this.zoomResetButton, this.zoomInButton);
    previewBar.append(this.previewModeTrack, pageCluster, zoomCluster);
    previewColumn.append(this.previewStage, previewBar);
    return previewColumn;
  }

  private buildControlsColumn(): HTMLElement {
    const controls = makeExportElement("div", "export-sheet__controls");
    const header = makeExportElement("header", "export-sheet__header");
    const titleRow = makeExportElement("div", "export-sheet__title-row");
    const closeButton = makeExportButton("export-close", "export-sheet__close");
    closeButton.setAttribute("aria-label", "Close");
    closeButton.appendChild(makeCloseIcon());
    closeButton.addEventListener("click", () => this.callbacks.cancel());
    titleRow.append(this.headingElement, closeButton);
    header.append(titleRow, this.subtitleElement);

    const body = makeExportElement("div", "export-sheet__body");
    body.append(
      this.scopeSectionElement,
      this.wrapSection("Format", this.buildFormatGroup()),
      this.paperSectionElement,
      this.bookletSectionElement,
      this.wrapSection("Typography", this.typographyControls.element),
      this.includeSectionElement,
    );

    const footer = makeExportElement("footer", "export-sheet__footer");
    const actions = makeExportElement("div", "export-sheet__actions");
    this.printButton.addEventListener("click", () => this.callbacks.print());
    this.cancelButton.addEventListener("click", () => this.callbacks.cancel());
    this.saveButton.addEventListener("click", () => this.callbacks.save());
    actions.append(this.printButton, this.cancelButton, this.saveButton);
    footer.append(this.status, actions);

    controls.append(header, body, footer);
    return controls;
  }

  private wrapSection(labelText: string, contentElement: HTMLElement): HTMLElement {
    const section = makeExportElement("section", "export-sheet__section");
    section.append(makeExportElement("p", "export-sheet__label", labelText), contentElement);
    return section;
  }

  private buildScopeGroup(): HTMLElement {
    const scopeGroup = makeExportElement("div", "export-sheet__choices");
    scopeGroup.setAttribute("role", "radiogroup");
    scopeGroup.setAttribute("aria-label", "What to export");
    for (const scopeKind of Object.keys(SCOPE_LABELS) as ExportScopeKind[]) {
      const scopeButton = makeExportButton(`export-scope-${scopeKind}`, "export-sheet__choice", SCOPE_LABELS[scopeKind]);
      scopeButton.setAttribute("role", "radio");
      scopeButton.addEventListener("click", () => this.callbacks.chooseScope(scopeKind));
      this.scopeButtons.set(scopeKind, scopeButton);
      scopeGroup.appendChild(scopeButton);
    }
    enableRadioArrowKeys(scopeGroup);
    return scopeGroup;
  }

  private buildFormatGroup(): HTMLElement {
    const formatGroup = makeExportElement("div", "export-sheet__formats");
    formatGroup.setAttribute("role", "radiogroup");
    formatGroup.setAttribute("aria-label", "File type");
    for (const offer of EXPORT_FORMAT_OFFERS) {
      const formatButton = makeExportButton(`export-format-${offer.format}`, "export-sheet__format");
      formatButton.setAttribute("role", "radio");
      const iconBadge = makeExportElement("span", "export-sheet__format-icon");
      iconBadge.appendChild(makeFormatIcon(offer.format));
      const textStack = makeExportElement("span", "export-sheet__format-meta");
      textStack.append(
        makeExportElement("span", "export-sheet__format-name", offer.label),
        makeExportElement("span", "export-sheet__format-hint", offer.hint),
      );
      formatButton.append(iconBadge, textStack);
      formatButton.addEventListener("click", () => this.callbacks.chooseFormat(offer.format));
      this.formatButtons.set(offer.format, formatButton);
      formatGroup.appendChild(formatButton);
    }
    enableRadioArrowKeys(formatGroup);
    return formatGroup;
  }

  private buildPaperGroup(): HTMLElement {
    const paperTrack = makeExportElement("div", "export-typo__segment-track export-typo__segment-track--tall");
    paperTrack.setAttribute("role", "radiogroup");
    paperTrack.setAttribute("aria-label", "Paper size");
    for (const option of EXPORT_PAPER_OPTIONS) {
      const pill = makeExportButton(`export-paper-${option.id}`, "export-typo__segment export-typo__segment--stacked");
      pill.setAttribute("role", "radio");
      pill.append(
        makeExportElement("span", "export-typo__segment-main", option.label),
        makeExportElement("span", "export-typo__segment-sub", option.hint),
      );
      pill.addEventListener("click", () => this.callbacks.choosePaperSize(option.id));
      this.paperButtons.set(option.id, pill);
      paperTrack.appendChild(pill);
    }
    enableRadioArrowKeys(paperTrack);
    return paperTrack;
  }

  private buildToggleGroup(): HTMLElement {
    const toggleGroup = makeExportElement("div", "export-sheet__toggles");
    for (const toggle of Object.keys(TOGGLE_LABELS) as ExportToggle[]) {
      const row = makeExportElement("label", "export-sheet__toggle");
      const textSpan = makeExportElement("span", "export-sheet__toggle-label", TOGGLE_LABELS[toggle]);
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "export-sheet__switch";
      checkbox.id = `export-include-${toggle}`;
      checkbox.dataset.testid = checkbox.id;
      checkbox.addEventListener("change", () => this.callbacks.toggle(toggle, checkbox.checked));
      row.append(textSpan, checkbox);
      this.toggleRows.set(toggle, { row, checkbox });
      toggleGroup.appendChild(row);
    }
    return toggleGroup;
  }

  private bindGlobalEvents(): void {
    this.sheetElement.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        this.callbacks.cancel();
      }
    });
    window.addEventListener("resize", () => {
      if (!this.sheetElement.hidden) {
        this.fitPreviewFrame();
      }
    });
  }

  private adjustZoom(delta: number): void {
    const clampedZoom = Math.min(MAX_ZOOM_MULTIPLIER, Math.max(MIN_ZOOM_MULTIPLIER, Math.round((this.zoomMultiplier + delta) * 100) / 100));
    if (clampedZoom !== this.zoomMultiplier) {
      this.zoomMultiplier = clampedZoom;
      this.fitPreviewFrame();
    }
  }

  private resetZoom(): void {
    if (this.zoomMultiplier !== 1) {
      this.zoomMultiplier = 1;
      this.fitPreviewFrame();
    }
  }

  /** The sheet is modal: while it is open the window behind it takes no
   * focus and is not read by VoiceOver. */
  private setWindowBehindInert(isInert: boolean): void {
    const windowRoot = this.sheetElement.parentElement;
    for (const sibling of windowRoot !== null ? [...windowRoot.children] : []) {
      if (sibling !== this.sheetElement) {
        sibling.toggleAttribute("inert", isInert);
      }
    }
  }

  public show(): void {
    this.zoomMultiplier = 1;
    this.clearPdfPages();
    this.sheetElement.hidden = false;
    this.syncPreviewScale();
    this.previewPaper.scrollTop = 0;
    this.previewStage.scrollTop = 0;
    this.setWindowBehindInert(true);
    this.saveButton.focus();
  }

  public hide(): void {
    this.sheetElement.hidden = true;
    this.setWindowBehindInert(false);
  }

  public get isShown(): boolean {
    return !this.sheetElement.hidden;
  }

  public render(options: ExportOptions, facts: ExportSheetFacts, bookletSummary: BookletPreviewSummary | null = null): void {
    this.headingElement.textContent = facts.heading ?? "Export";
    const subtitleText = facts.subtitle ?? "";
    populateExportSubtitle(this.subtitleElement, subtitleText);
    this.subtitleElement.hidden = subtitleText.length === 0;
    const hideScope = facts.hideScopePicker === true;
    this.scopeSectionElement.hidden = hideScope;
    this.scopeGroupElement.hidden = hideScope;
    for (const [scopeKind, scopeButton] of this.scopeButtons) {
      scopeButton.setAttribute("aria-checked", String(options.scope.kind === scopeKind));
      if (scopeKind === "oneAnswer") {
        scopeButton.hidden = !facts.canExportOneAnswer;
      } else if (scopeKind === "canvasDocument") {
        scopeButton.hidden = facts.canExportCanvasDocument !== true;
      } else {
        scopeButton.hidden = false;
      }
    }
    const pickedButton = this.scopeButtons.get("pickedMessages");
    if (pickedButton !== undefined) {
      pickedButton.textContent = facts.pickedMessageCount > 0 ? `${facts.pickedMessageCount} picked…` : SCOPE_LABELS.pickedMessages;
    }
    for (const [format, formatButton] of this.formatButtons) {
      formatButton.setAttribute("aria-checked", String(options.format === format));
    }
    syncRadioTabStop(this.scopeButtons.values());
    syncRadioTabStop(this.formatButtons.values());
    const isPdf = options.format === ExportFormat.PDF;
    this.paperSectionElement.hidden = !isPdf;
    const activePreset = options.paperSize ?? paperPresetFor(this.paper);
    for (const [preset, paperButton] of this.paperButtons) {
      paperButton.setAttribute("aria-checked", String(activePreset === preset));
    }
    syncRadioTabStop(this.paperButtons.values());
    const isBooklet = isPdf && activePreset === "booklet";
    this.renderBookletState(options, isBooklet, bookletSummary);
    this.printButton.hidden = !isPdf || facts.canPrint !== true;
    this.printButtonLabel.textContent = isBooklet ? bookletPrintButtonLabel(options.booklet) : "Print…";
    this.renderToggle("includesQuestions", options.includesQuestions, facts.hasQuestions);
    this.renderToggle("includesPictures", options.includesPictures, facts.hasPictures);
    this.includeSectionElement.hidden = !facts.hasQuestions && !facts.hasPictures;
    this.typographyControls.render(options.typography);
    this.saveButton.textContent = isBooklet ? bookletSaveButtonLabel(options.booklet) : exportFormatOffer(options.format).saveLabel;
  }

  private renderBookletState(
    options: ExportOptions,
    isBooklet: boolean,
    bookletSummary: BookletPreviewSummary | null,
  ): void {
    this.bookletSectionElement.hidden = !isBooklet;
    this.previewModeTrack.hidden = !isBooklet;
    if (!isBooklet) {
      this.bookletSummaryBanner.hidden = true;
      return;
    }
    this.bookletControls.render(options.booklet, bookletSummary);
    for (const [mode, button] of this.previewModeButtons) {
      button.setAttribute("aria-checked", String(options.booklet.previewMode === mode));
    }
    syncRadioTabStop(this.previewModeButtons.values());
    this.bookletSummaryBanner.textContent = bookletSummary !== null ? bookletSummaryText(bookletSummary) : "";
    this.bookletSummaryBanner.hidden = bookletSummary === null;
  }

  private renderToggle(toggle: ExportToggle, isOn: boolean, isRelevant: boolean): void {
    const toggleRow = this.toggleRows.get(toggle);
    if (toggleRow !== undefined) {
      toggleRow.checkbox.checked = isOn;
      toggleRow.row.hidden = !isRelevant;
    }
  }

  public setPaper(paper: PaperSize): void {
    this.paper = paper;
    this.syncPreviewScale();
  }

  public previewScale(): number {
    return this.currentScale;
  }

  private syncPreviewScale(): void {
    const widthFitScale = computePreviewScale(this.paper.widthInches, this.previewStage.clientWidth);
    const usableHeight = this.previewStage.clientHeight - 76;
    const heightFitScale =
      !this.pdfPagesContainer.hidden && usableHeight > 0 && this.paper.heightInches > 0
        ? Math.max(MIN_FIT_PREVIEW_SCALE, usableHeight / (this.paper.heightInches * CSS_PIXELS_PER_INCH))
        : MAX_FIT_PREVIEW_SCALE;
    const fittedScale = Math.min(widthFitScale, heightFitScale);
    this.currentScale = Math.round(fittedScale * this.zoomMultiplier * 1000) / 1000;
    this.zoomResetButton.textContent = `${Math.round(this.zoomMultiplier * 100)}%`;
    this.zoomOutButton.disabled = this.zoomMultiplier <= MIN_ZOOM_MULTIPLIER;
    this.zoomInButton.disabled = this.zoomMultiplier >= MAX_ZOOM_MULTIPLIER;
    const pageWidthPixels = `${previewSidePixels(this.paper.widthInches, this.currentScale)}px`;
    this.previewPaper.style.width = pageWidthPixels;
    for (const card of this.pdfPagesContainer.querySelectorAll<HTMLElement>(".export-sheet__pdf-card")) {
      card.style.width = pageWidthPixels;
    }
    if (this.previewStage.clientHeight <= 0) {
      this.previewPaper.style.height = `${previewSidePixels(this.paper.heightInches, this.currentScale)}px`;
    } else {
      this.previewPaper.style.height = "";
    }
    const scaler = this.previewRoot.querySelector<HTMLElement>(".export-preview-scaler");
    if (scaler !== null) {
      scaler.style.transform = `scale(${this.currentScale})`;
    }
  }

  public showPreview(previewMarkup: string, pageCountText: string): void {
    this.previewRoot.innerHTML = previewMarkup;
    if (this.pdfPagesContainer.hidden) {
      this.pageCount.textContent = pageCountText;
    }
  }

  public get isShowingPdfPages(): boolean {
    return !this.pdfPagesContainer.hidden;
  }

  public setPdfPagesUpdating(isUpdating: boolean): void {
    this.pdfPagesContainer.classList.toggle("export-sheet__pdf-pages--updating", isUpdating);
  }

  public showPdfPages(
    pageDataURLs: readonly string[],
    totalPageCount: number,
    pageLabels?: readonly string[],
    bookletSummary?: BookletPreviewSummary,
  ): void {
    const pageWidthPixels = `${previewSidePixels(this.paper.widthInches, this.currentScale)}px`;
    const aspectRatio = `${this.paper.widthInches} / ${this.paper.heightInches}`;
    const nodes = buildPdfPreviewSheetNodes(pageDataURLs, totalPageCount, pageWidthPixels, aspectRatio, pageLabels);
    this.pdfPagesContainer.replaceChildren(...nodes);
    this.pdfPagesContainer.classList.remove("export-sheet__pdf-pages--updating");
    this.pdfPagesContainer.hidden = false;
    this.previewPaper.hidden = true;
    if (bookletSummary !== undefined) {
      this.bookletSummaryBanner.textContent = bookletSummaryText(bookletSummary);
      this.bookletSummaryBanner.hidden = false;
    }
    this.pdfTotalPages = totalPageCount;
    this.currentPdfPageIndex = Math.min(this.currentPdfPageIndex, Math.max(0, pageDataURLs.length - 1));
    this.syncPreviewScale();
    this.syncPdfPageNav(pageDataURLs.length);
  }

  public clearPdfPages(): void {
    this.pdfPagesContainer.hidden = true;
    this.pdfPagesContainer.classList.remove("export-sheet__pdf-pages--updating");
    this.pdfPagesContainer.replaceChildren();
    this.previewPaper.hidden = false;
    this.pdfTotalPages = 0;
    this.currentPdfPageIndex = 0;
    this.pagePrevButton.hidden = true;
    this.pageNextButton.hidden = true;
  }

  private syncPdfPageNav(renderedCount: number): void {
    const showArrows = renderedCount > 1;
    this.pagePrevButton.hidden = !showArrows;
    this.pageNextButton.hidden = !showArrows;
    this.pagePrevButton.disabled = this.currentPdfPageIndex <= 0;
    this.pageNextButton.disabled = this.currentPdfPageIndex >= renderedCount - 1;
    this.pageCount.textContent = this.pdfTotalPages === 1 ? "1 page" : `Page ${this.currentPdfPageIndex + 1} of ${this.pdfTotalPages}`;
  }

  private jumpToPdfPage(targetIndex: number): void {
    const sheets = this.pdfPagesContainer.querySelectorAll<HTMLElement>(".export-sheet__pdf-sheet");
    const clampedIndex = Math.max(0, Math.min(sheets.length - 1, targetIndex));
    const targetSheet = sheets[clampedIndex];
    if (targetSheet === undefined) {
      return;
    }
    this.currentPdfPageIndex = clampedIndex;
    this.syncPdfPageNav(sheets.length);
    if (typeof targetSheet.scrollIntoView === "function") {
      targetSheet.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  private updateCurrentPageFromScroll(): void {
    if (this.pdfPagesContainer.hidden) {
      return;
    }
    const sheets = this.pdfPagesContainer.querySelectorAll<HTMLElement>(".export-sheet__pdf-sheet");
    if (sheets.length <= 1) {
      return;
    }
    const stageTop = this.previewStage.getBoundingClientRect().top;
    let closestIndex = 0;
    let closestDistance = Number.POSITIVE_INFINITY;
    for (let sheetIndex = 0; sheetIndex < sheets.length; sheetIndex += 1) {
      const distance = Math.abs(sheets[sheetIndex]!.getBoundingClientRect().top - stageTop - 24);
      if (distance < closestDistance) {
        closestDistance = distance;
        closestIndex = sheetIndex;
      }
    }
    if (closestIndex !== this.currentPdfPageIndex) {
      this.currentPdfPageIndex = closestIndex;
      this.syncPdfPageNav(sheets.length);
    }
  }

  public fitPreviewFrame(): void {
    this.syncPreviewScale();
    const previewFrame = this.previewRoot.querySelector<HTMLElement>(`.${PREVIEW_FRAME_CLASS}`);
    const previewArticle = this.previewArticle();
    if (previewFrame !== null && previewArticle !== null) {
      previewFrame.style.height = `${Math.ceil(previewArticle.offsetHeight * this.currentScale)}px`;
    }
  }

  public setPageCount(pageCountText: string): void {
    this.pageCount.textContent = pageCountText;
  }

  public async previewPicturesLoaded(): Promise<void> {
    const previewPictures = [...this.previewRoot.querySelectorAll("img")];
    await Promise.all(
      previewPictures.map((previewPicture) =>
        typeof previewPicture.decode === "function" ? previewPicture.decode().catch(() => undefined) : undefined,
      ),
    );
  }

  public previewArticle(): HTMLElement | null {
    return this.previewRoot.querySelector<HTMLElement>(".export-article");
  }

  public previewWholeBlocks(textInsetPixels: number): WholeBlock[] {
    const article = this.previewArticle();
    return article !== null ? wholeBlocksIn(article, WHOLE_BLOCK_SELECTOR, textInsetPixels) : [];
  }

  public setSaving(isSaving: boolean, idleLabel: string): void {
    this.saveButton.disabled = isSaving;
    this.cancelButton.disabled = isSaving;
    this.printButton.disabled = isSaving;
    this.saveButton.textContent = isSaving ? "Saving…" : idleLabel;
  }

  public setPrinting(isPrinting: boolean, idleLabel: string = "Print…"): void {
    this.saveButton.disabled = isPrinting;
    this.cancelButton.disabled = isPrinting;
    this.printButton.disabled = isPrinting;
    this.printButtonLabel.textContent = isPrinting ? "Opening print…" : idleLabel;
  }

  public setCanSave(canSave: boolean): void {
    this.saveButton.disabled = !canSave;
    this.printButton.disabled = !canSave;
  }

  public setStatus(statusText: string): void {
    this.status.textContent = statusText;
  }
}
