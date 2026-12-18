import { EXPORT_FORMAT_OFFERS, exportFormatOffer } from "./ExportFormat";
import type { ExportFormat } from "./ExportFormat";
import type { ExportOptions, ExportScope } from "./ExportOptions";
import type { ExportTypography } from "./ExportTypography";
import { enableRadioArrowKeys, makeCloseIcon, makeFormatIcon, syncRadioTabStop } from "./ExportSheetHelpers";
import { ExportTypographyControls } from "./ExportTypographyControls";
import { PREVIEW_FRAME_CLASS, PREVIEW_SCALE, WHOLE_BLOCK_SELECTOR } from "./ExportArticle";
import { wholeBlocksIn } from "./PageEstimate";
import type { WholeBlock } from "./PageEstimate";
import type { PaperSize } from "./PaperSize";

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
}

export interface ExportSheetCallbacks {
  chooseScope(scopeKind: ExportScopeKind): void;
  chooseFormat(format: ExportFormat): void;
  changeTypography(patch: Partial<ExportTypography>): void;
  toggle(toggle: ExportToggle, isOn: boolean): void;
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

function makeElement<K extends keyof HTMLElementTagNameMap>(
  tagName: K,
  className: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const createdElement = document.createElement(tagName);
  createdElement.className = className;
  if (text !== undefined) {
    createdElement.textContent = text;
  }
  return createdElement;
}

/** A button with an id equal to its test id, as every Thin Talk control has. */
function makeButton(testID: string, className: string, text: string): HTMLButtonElement {
  const createdButton = makeElement("button", className, text);
  createdButton.type = "button";
  createdButton.id = testID;
  createdButton.dataset.testid = testID;
  return createdButton;
}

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

function populateSubtitle(subtitleElement: HTMLElement, subtitleText: string): void {
  const separator = " · ";
  const splitIndex = subtitleText.lastIndexOf(separator);
  if (splitIndex <= 0) {
    subtitleElement.textContent = subtitleText;
    return;
  }
  const titleSpan = makeElement("span", "export-sheet__subtitle-name", subtitleText.slice(0, splitIndex));
  const separatorSpan = makeElement("span", "export-sheet__subtitle-sep", separator);
  const badgeSpan = makeElement("span", "export-sheet__subtitle-badge", subtitleText.slice(splitIndex + separator.length));
  subtitleElement.replaceChildren(titleSpan, separatorSpan, badgeSpan);
}

/**
 * Draws the export sheet: an elevated live paper stage with zoom controls on
 * the left, and a tactile inspector for scope, format, typography, and content
 * switches on the right.
 */
export class ExportSheetView {
  private readonly sheetElement: HTMLElement;
  private readonly callbacks: ExportSheetCallbacks;
  private readonly paper: PaperSize;
  private readonly previewStage: HTMLElement;
  private readonly previewPaper: HTMLElement;
  private readonly previewRoot: ShadowRoot;
  private readonly pageCount: HTMLElement;
  private readonly zoomOutButton: HTMLButtonElement;
  private readonly zoomResetButton: HTMLButtonElement;
  private readonly zoomInButton: HTMLButtonElement;
  private currentScale = PREVIEW_SCALE;
  private zoomMultiplier = 1;
  private readonly headingElement: HTMLElement;
  private readonly subtitleElement: HTMLElement;
  private readonly scopeSectionElement: HTMLElement;
  private readonly scopeGroupElement: HTMLElement;
  private readonly includeSectionElement: HTMLElement;
  private readonly typographyControls: ExportTypographyControls;
  private readonly scopeButtons = new Map<ExportScopeKind, HTMLButtonElement>();
  private readonly formatButtons = new Map<ExportFormat, HTMLButtonElement>();
  private readonly toggleRows = new Map<ExportToggle, { row: HTMLElement; checkbox: HTMLInputElement }>();
  private readonly status: HTMLElement;
  private readonly saveButton: HTMLButtonElement;
  private readonly cancelButton: HTMLButtonElement;

  public constructor(sheetElement: HTMLElement, callbacks: ExportSheetCallbacks, paper: PaperSize) {
    this.sheetElement = sheetElement;
    this.callbacks = callbacks;
    this.paper = paper;
    this.previewStage = makeElement("div", "export-sheet__preview-stage");
    this.previewPaper = this.buildPreviewPaper(paper);
    this.previewRoot = this.previewPaper.attachShadow({ mode: "open" });
    this.pageCount = makeElement("p", "export-sheet__pages");
    this.pageCount.dataset.testid = "export-page-count";
    this.zoomOutButton = makeButton("export-zoom-out", "export-sheet__zoom-btn", "−");
    this.zoomOutButton.setAttribute("aria-label", "Zoom out preview");
    this.zoomResetButton = makeButton("export-zoom-reset", "export-sheet__zoom-readout", "100%");
    this.zoomResetButton.setAttribute("aria-label", "Reset preview zoom");
    this.zoomInButton = makeButton("export-zoom-in", "export-sheet__zoom-btn", "+");
    this.zoomInButton.setAttribute("aria-label", "Zoom in preview");
    this.headingElement = makeElement("h2", "export-sheet__title", "Export");
    this.headingElement.id = "export-sheet-title";
    this.headingElement.dataset.testid = "export-sheet-title";
    this.sheetElement.setAttribute("aria-labelledby", this.headingElement.id);
    this.subtitleElement = makeElement("p", "export-sheet__subtitle");
    this.subtitleElement.dataset.testid = "export-sheet-subtitle";
    this.subtitleElement.hidden = true;
    this.scopeGroupElement = this.buildScopeGroup();
    this.scopeSectionElement = this.wrapSection("What", this.scopeGroupElement);
    this.typographyControls = new ExportTypographyControls((patch) => this.callbacks.changeTypography(patch));
    this.includeSectionElement = this.wrapSection("Include", this.buildToggleGroup());
    this.status = makeElement("p", "export-sheet__status");
    this.status.setAttribute("role", "status");
    this.status.dataset.testid = "export-status";
    this.saveButton = makeButton("export-save", "export-sheet__save", "");
    this.cancelButton = makeButton("export-cancel", "export-sheet__cancel", "Cancel");
    const panel = makeElement("div", "export-sheet__panel");
    panel.append(this.buildPreviewColumn(), this.buildControlsColumn());
    this.sheetElement.replaceChildren(panel);
    this.bindGlobalEvents();
  }

  private buildPreviewPaper(paper: PaperSize): HTMLElement {
    const previewPaper = makeElement("div", "export-sheet__paper");
    previewPaper.dataset.testid = "export-preview";
    previewPaper.setAttribute("role", "img");
    previewPaper.setAttribute("aria-label", "Preview of the exported file");
    previewPaper.style.width = `${previewSidePixels(paper.widthInches)}px`;
    previewPaper.style.height = `${previewSidePixels(paper.heightInches)}px`;
    return previewPaper;
  }

  private buildPreviewColumn(): HTMLElement {
    const previewColumn = makeElement("div", "export-sheet__preview-column");
    this.previewStage.appendChild(this.previewPaper);
    const previewBar = makeElement("div", "export-sheet__preview-bar");
    const zoomCluster = makeElement("div", "export-sheet__zoom");
    this.zoomOutButton.addEventListener("click", () => this.adjustZoom(-ZOOM_STEP));
    this.zoomResetButton.addEventListener("click", () => this.resetZoom());
    this.zoomInButton.addEventListener("click", () => this.adjustZoom(ZOOM_STEP));
    zoomCluster.append(this.zoomOutButton, this.zoomResetButton, this.zoomInButton);
    previewBar.append(this.pageCount, zoomCluster);
    previewColumn.append(this.previewStage, previewBar);
    return previewColumn;
  }

  private buildControlsColumn(): HTMLElement {
    const controls = makeElement("div", "export-sheet__controls");
    const header = makeElement("header", "export-sheet__header");
    const titleRow = makeElement("div", "export-sheet__title-row");
    const closeButton = makeButton("export-close", "export-sheet__close", "");
    closeButton.setAttribute("aria-label", "Close");
    closeButton.appendChild(makeCloseIcon());
    closeButton.addEventListener("click", () => this.callbacks.cancel());
    titleRow.append(this.headingElement, closeButton);
    header.append(titleRow, this.subtitleElement);

    const body = makeElement("div", "export-sheet__body");
    body.append(
      this.scopeSectionElement,
      this.wrapSection("Format", this.buildFormatGroup()),
      this.wrapSection("Typography", this.typographyControls.element),
      this.includeSectionElement,
    );

    const footer = makeElement("footer", "export-sheet__footer");
    const actions = makeElement("div", "export-sheet__actions");
    this.cancelButton.addEventListener("click", () => this.callbacks.cancel());
    this.saveButton.addEventListener("click", () => this.callbacks.save());
    actions.append(this.cancelButton, this.saveButton);
    footer.append(this.status, actions);

    controls.append(header, body, footer);
    return controls;
  }

  private wrapSection(labelText: string, contentElement: HTMLElement): HTMLElement {
    const section = makeElement("section", "export-sheet__section");
    section.append(makeElement("p", "export-sheet__label", labelText), contentElement);
    return section;
  }

  private buildScopeGroup(): HTMLElement {
    const scopeGroup = makeElement("div", "export-sheet__choices");
    scopeGroup.setAttribute("role", "radiogroup");
    scopeGroup.setAttribute("aria-label", "What to export");
    for (const scopeKind of Object.keys(SCOPE_LABELS) as ExportScopeKind[]) {
      const scopeButton = makeButton(`export-scope-${scopeKind}`, "export-sheet__choice", SCOPE_LABELS[scopeKind]);
      scopeButton.setAttribute("role", "radio");
      scopeButton.addEventListener("click", () => this.callbacks.chooseScope(scopeKind));
      this.scopeButtons.set(scopeKind, scopeButton);
      scopeGroup.appendChild(scopeButton);
    }
    enableRadioArrowKeys(scopeGroup);
    return scopeGroup;
  }

  private buildFormatGroup(): HTMLElement {
    const formatGroup = makeElement("div", "export-sheet__formats");
    formatGroup.setAttribute("role", "radiogroup");
    formatGroup.setAttribute("aria-label", "File type");
    for (const offer of EXPORT_FORMAT_OFFERS) {
      const formatButton = makeButton(`export-format-${offer.format}`, "export-sheet__format", "");
      formatButton.setAttribute("role", "radio");
      const iconBadge = makeElement("span", "export-sheet__format-icon");
      iconBadge.appendChild(makeFormatIcon(offer.format));
      formatButton.append(
        iconBadge,
        makeElement("span", "export-sheet__format-name", offer.label),
        makeElement("span", "export-sheet__format-hint", offer.hint),
      );
      formatButton.addEventListener("click", () => this.callbacks.chooseFormat(offer.format));
      this.formatButtons.set(offer.format, formatButton);
      formatGroup.appendChild(formatButton);
    }
    enableRadioArrowKeys(formatGroup);
    return formatGroup;
  }

  private buildToggleGroup(): HTMLElement {
    const toggleGroup = makeElement("div", "export-sheet__toggles");
    for (const toggle of Object.keys(TOGGLE_LABELS) as ExportToggle[]) {
      const row = makeElement("label", "export-sheet__toggle");
      const textSpan = makeElement("span", "export-sheet__toggle-label", TOGGLE_LABELS[toggle]);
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
    this.sheetElement.hidden = false;
    this.syncPreviewScale();
    this.previewPaper.scrollTop = 0;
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

  public render(options: ExportOptions, facts: ExportSheetFacts): void {
    this.headingElement.textContent = facts.heading ?? "Export";
    const subtitleText = facts.subtitle ?? "";
    populateSubtitle(this.subtitleElement, subtitleText);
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
    this.renderToggle("includesQuestions", options.includesQuestions, facts.hasQuestions);
    this.renderToggle("includesPictures", options.includesPictures, facts.hasPictures);
    this.includeSectionElement.hidden = !facts.hasQuestions && !facts.hasPictures;
    this.typographyControls.render(options.typography);
    this.saveButton.textContent = exportFormatOffer(options.format).saveLabel;
  }

  private renderToggle(toggle: ExportToggle, isOn: boolean, isRelevant: boolean): void {
    const toggleRow = this.toggleRows.get(toggle);
    if (toggleRow !== undefined) {
      toggleRow.checkbox.checked = isOn;
      toggleRow.row.hidden = !isRelevant;
    }
  }

  public previewScale(): number {
    return this.currentScale;
  }

  private syncPreviewScale(): void {
    const fittedScale = computePreviewScale(this.paper.widthInches, this.previewStage.clientWidth);
    this.currentScale = Math.round(fittedScale * this.zoomMultiplier * 1000) / 1000;
    this.zoomResetButton.textContent = `${Math.round(this.zoomMultiplier * 100)}%`;
    this.zoomOutButton.disabled = this.zoomMultiplier <= MIN_ZOOM_MULTIPLIER;
    this.zoomInButton.disabled = this.zoomMultiplier >= MAX_ZOOM_MULTIPLIER;
    this.previewPaper.style.width = `${previewSidePixels(this.paper.widthInches, this.currentScale)}px`;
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
    this.pageCount.textContent = pageCountText;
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
    this.saveButton.textContent = isSaving ? "Saving…" : idleLabel;
  }

  public setCanSave(canSave: boolean): void {
    this.saveButton.disabled = !canSave;
  }

  public setStatus(statusText: string): void {
    this.status.textContent = statusText;
  }
}
