import { enableRadioArrowKeys, syncRadioTabStop } from "./ExportSheetHelpers";
import { DEFAULT_EXPORT_TYPOGRAPHY, EXPORT_FONT_OPTIONS, EXPORT_FONT_SIZES_PT, EXPORT_LINE_SPACINGS } from "./ExportTypography";
import type { ExportFontFamily, ExportTypography } from "./ExportTypography";

const FONT_STYLE_HINTS: Readonly<Record<ExportFontFamily, string>> = {
  system: "Modern sans",
  avenir: "Geometric sans",
  helvetica: "Editorial sans",
  georgia: "Screen serif",
  baskerville: "Book serif",
  palatino: "Literary serif",
  times: "Classic serif",
  menlo: "Monospace",
};

const LINE_SPACING_HINTS: Readonly<Record<string, string>> = {
  "1.15": "Tight",
  "1.3": "Snug",
  "1.5": "Normal",
  "1.8": "Relaxed",
  "2": "Double",
};

function makeControlElement<K extends keyof HTMLElementTagNameMap>(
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

function makeControlButton(testID: string, className: string, text?: string): HTMLButtonElement {
  const createdButton = makeControlElement("button", className, text);
  createdButton.type = "button";
  createdButton.id = testID;
  createdButton.dataset.testid = testID;
  return createdButton;
}

/**
 * Tactile typography inspector: live-rendered typeface specimen cards,
 * segmented point-size track with +/- steppers, and rhythmic line-spacing pills.
 */
export class ExportTypographyControls {
  public readonly element: HTMLElement;
  private readonly onChange: (patch: Partial<ExportTypography>) => void;
  private readonly fontButtons = new Map<ExportFontFamily, HTMLButtonElement>();
  private readonly sizeButtons = new Map<number, HTMLButtonElement>();
  private readonly spacingButtons = new Map<number, HTMLButtonElement>();
  private readonly sizeReadout: HTMLElement;
  private readonly sizeDownButton: HTMLButtonElement;
  private readonly sizeUpButton: HTMLButtonElement;
  private currentSizePt: number = DEFAULT_EXPORT_TYPOGRAPHY.fontSizePt;

  public constructor(onChange: (patch: Partial<ExportTypography>) => void) {
    this.onChange = onChange;
    this.element = makeControlElement("div", "export-typo");
    this.sizeReadout = makeControlElement("span", "export-typo__value-pill", "11 pt");
    this.sizeReadout.dataset.testid = "export-font-size-value";
    this.sizeDownButton = makeControlButton("export-font-size-down", "export-typo__step-btn", "−");
    this.sizeDownButton.setAttribute("aria-label", "Smaller text size");
    this.sizeUpButton = makeControlButton("export-font-size-up", "export-typo__step-btn", "+");
    this.sizeUpButton.setAttribute("aria-label", "Larger text size");
    this.sizeDownButton.addEventListener("click", () => this.stepFontSize(-1));
    this.sizeUpButton.addEventListener("click", () => this.stepFontSize(1));
    this.element.append(this.buildFontSection(), this.buildSizeSection(), this.buildSpacingSection());
  }

  private buildFontSection(): HTMLElement {
    const section = makeControlElement("div", "export-typo__block");
    const header = makeControlElement("div", "export-typo__row-head");
    header.append(makeControlElement("span", "export-typo__sublabel", "Typeface"));
    const grid = makeControlElement("div", "export-typo__font-grid");
    grid.setAttribute("role", "radiogroup");
    grid.setAttribute("aria-label", "Font");
    for (const option of EXPORT_FONT_OPTIONS) {
      const card = makeControlButton(`export-font-${option.id}`, "export-typo__font-card");
      card.setAttribute("role", "radio");
      const glyph = makeControlElement("span", "export-typo__font-glyph", "Aa");
      glyph.style.fontFamily = option.cssStack;
      const meta = makeControlElement("span", "export-typo__font-meta");
      const name = makeControlElement("span", "export-typo__font-name", option.label);
      name.style.fontFamily = option.cssStack;
      const hint = makeControlElement("span", "export-typo__font-hint", FONT_STYLE_HINTS[option.id]);
      meta.append(name, hint);
      card.append(glyph, meta);
      card.addEventListener("click", () => this.onChange({ fontFamily: option.id }));
      this.fontButtons.set(option.id, card);
      grid.appendChild(card);
    }
    enableRadioArrowKeys(grid);
    section.append(header, grid);
    return section;
  }

  private buildSizeSection(): HTMLElement {
    const section = makeControlElement("div", "export-typo__block");
    const header = makeControlElement("div", "export-typo__row-head");
    const stepperCluster = makeControlElement("div", "export-typo__stepper");
    stepperCluster.append(this.sizeDownButton, this.sizeReadout, this.sizeUpButton);
    header.append(makeControlElement("span", "export-typo__sublabel", "Text size"), stepperCluster);
    const track = makeControlElement("div", "export-typo__segment-track");
    track.setAttribute("role", "radiogroup");
    track.setAttribute("aria-label", "Text size");
    for (const sizePt of EXPORT_FONT_SIZES_PT) {
      const pill = makeControlButton(`export-font-size-${sizePt}`, "export-typo__segment", String(sizePt));
      pill.setAttribute("role", "radio");
      pill.setAttribute("aria-label", `${sizePt} pt`);
      pill.addEventListener("click", () => this.onChange({ fontSizePt: sizePt }));
      this.sizeButtons.set(sizePt, pill);
      track.appendChild(pill);
    }
    enableRadioArrowKeys(track);
    section.append(header, track);
    return section;
  }

  private buildSpacingSection(): HTMLElement {
    const section = makeControlElement("div", "export-typo__block");
    const header = makeControlElement("div", "export-typo__row-head");
    header.append(makeControlElement("span", "export-typo__sublabel", "Line spacing"));
    const track = makeControlElement("div", "export-typo__segment-track export-typo__segment-track--tall");
    track.setAttribute("role", "radiogroup");
    track.setAttribute("aria-label", "Line spacing");
    for (const spacing of EXPORT_LINE_SPACINGS) {
      const pill = makeControlButton(`export-line-spacing-${spacing}`, "export-typo__segment export-typo__segment--stacked");
      pill.setAttribute("role", "radio");
      const formattedValue = spacing === 2 ? "2.0" : String(spacing);
      const hintText = LINE_SPACING_HINTS[String(spacing)] ?? "";
      pill.append(
        makeControlElement("span", "export-typo__segment-main", formattedValue),
        makeControlElement("span", "export-typo__segment-sub", hintText),
      );
      pill.addEventListener("click", () => this.onChange({ lineSpacing: spacing }));
      this.spacingButtons.set(spacing, pill);
      track.appendChild(pill);
    }
    enableRadioArrowKeys(track);
    section.append(header, track);
    return section;
  }

  private stepFontSize(direction: -1 | 1): void {
    const sizes = EXPORT_FONT_SIZES_PT as readonly number[];
    const currentIndex = sizes.indexOf(this.currentSizePt);
    const fallbackIndex = Math.max(0, sizes.indexOf(DEFAULT_EXPORT_TYPOGRAPHY.fontSizePt));
    const targetSize = EXPORT_FONT_SIZES_PT[(currentIndex < 0 ? fallbackIndex : currentIndex) + direction];
    if (targetSize !== undefined) {
      this.onChange({ fontSizePt: targetSize });
    }
  }

  public render(typography: ExportTypography): void {
    this.currentSizePt = typography.fontSizePt;
    this.sizeReadout.textContent = `${typography.fontSizePt} pt`;
    const sizeIndex = (EXPORT_FONT_SIZES_PT as readonly number[]).indexOf(typography.fontSizePt);
    this.sizeDownButton.disabled = sizeIndex <= 0;
    this.sizeUpButton.disabled = sizeIndex < 0 || sizeIndex >= EXPORT_FONT_SIZES_PT.length - 1;
    for (const [fontFamily, fontButton] of this.fontButtons) {
      fontButton.setAttribute("aria-checked", String(typography.fontFamily === fontFamily));
    }
    for (const [sizePt, sizeButton] of this.sizeButtons) {
      sizeButton.setAttribute("aria-checked", String(typography.fontSizePt === sizePt));
    }
    for (const [spacing, spacingButton] of this.spacingButtons) {
      spacingButton.setAttribute("aria-checked", String(typography.lineSpacing === spacing));
    }
    syncRadioTabStop(this.fontButtons.values());
    syncRadioTabStop(this.sizeButtons.values());
    syncRadioTabStop(this.spacingButtons.values());
  }
}
