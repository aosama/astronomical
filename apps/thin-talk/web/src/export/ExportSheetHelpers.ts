import type { BookletPreviewMode } from "./BookletOptions";
import { ExportFormat } from "./ExportFormat";
import type { ExportPaperPreset } from "./PaperSize";

export interface ExportPaperOption {
  readonly id: ExportPaperPreset;
  readonly label: string;
  readonly hint: string;
}

export const EXPORT_PAPER_OPTIONS: readonly ExportPaperOption[] = [
  { id: "letter", label: "Letter", hint: "8.5 × 11″" },
  { id: "booklet", label: "Booklet", hint: "Letter fold" },
  { id: "a5", label: "A5", hint: "148 × 210 mm" },
  { id: "statement", label: "Statement", hint: "Half Letter" },
  { id: "legal", label: "Legal", hint: "8.5 × 14″" },
];

export function makeExportElement<K extends keyof HTMLElementTagNameMap>(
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
export function makeExportButton(testID: string, className: string, text: string = ""): HTMLButtonElement {
  const createdButton = makeExportElement("button", className, text);
  createdButton.type = "button";
  createdButton.id = testID;
  createdButton.dataset.testid = testID;
  return createdButton;
}

export function populateExportSubtitle(subtitleElement: HTMLElement, subtitleText: string): void {
  const separator = " · ";
  const splitIndex = subtitleText.lastIndexOf(separator);
  if (splitIndex <= 0) {
    subtitleElement.textContent = subtitleText;
    return;
  }
  const titleSpan = makeExportElement("span", "export-sheet__subtitle-name", subtitleText.slice(0, splitIndex));
  const separatorSpan = makeExportElement("span", "export-sheet__subtitle-sep", separator);
  const badgeSpan = makeExportElement("span", "export-sheet__subtitle-badge", subtitleText.slice(splitIndex + separator.length));
  subtitleElement.replaceChildren(titleSpan, separatorSpan, badgeSpan);
}

/** Builds the `Print sheets | Book view` toggle track shown in booklet mode. */
export function buildBookletPreviewModeTrack(
  onSelectMode: (mode: BookletPreviewMode) => void,
): { track: HTMLElement; buttons: Map<BookletPreviewMode, HTMLButtonElement> } {
  const track = makeExportElement("div", "export-sheet__preview-mode");
  track.setAttribute("role", "radiogroup");
  track.setAttribute("aria-label", "Booklet preview view");
  const buttons = new Map<BookletPreviewMode, HTMLButtonElement>();
  const modes: readonly { id: BookletPreviewMode; label: string }[] = [
    { id: "sheets", label: "Print sheets" },
    { id: "book", label: "Book view" },
  ];
  for (const mode of modes) {
    const button = makeExportButton(`export-booklet-view-${mode.id}`, "export-sheet__preview-mode-btn", mode.label);
    button.setAttribute("role", "radio");
    button.addEventListener("click", () => onSelectMode(mode.id));
    buttons.set(mode.id, button);
    track.appendChild(button);
  }
  enableRadioArrowKeys(track);
  return { track, buttons };
}

/** Builds paginated PDF figure cards and captions for the export preview stage. */
export function buildPdfPreviewSheetNodes(
  pageDataURLs: readonly string[],
  totalPageCount: number,
  pageWidthPixels: string,
  aspectRatio: string,
  pageLabels?: readonly string[],
): Node[] {
  const nodes: Node[] = [];
  for (let pageIndex = 0; pageIndex < pageDataURLs.length; pageIndex += 1) {
    const sheet = makeExportElement("figure", "export-sheet__pdf-sheet");
    const card = makeExportElement("div", "export-sheet__pdf-card");
    card.style.width = pageWidthPixels;
    card.style.aspectRatio = aspectRatio;
    const labelText = pageLabels?.[pageIndex] ?? `Page ${pageIndex + 1} of ${totalPageCount}`;
    const image = makeExportElement("img", "export-sheet__pdf-img");
    image.src = pageDataURLs[pageIndex]!;
    image.alt = labelText;
    card.appendChild(image);
    const caption = makeExportElement("figcaption", "export-sheet__pdf-caption", labelText);
    sheet.append(card, caption);
    nodes.push(sheet);
  }
  if (totalPageCount > pageDataURLs.length) {
    nodes.push(makeExportElement("p", "export-sheet__pdf-more", `Showing first ${pageDataURLs.length} of ${totalPageCount} pages`));
  }
  return nodes;
}

const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
const NEXT_RADIO_KEYS = ["ArrowRight", "ArrowDown"];
const PREVIOUS_RADIO_KEYS = ["ArrowLeft", "ArrowUp"];

function makeStrokeSvg(className: string, pathDataList: readonly string[]): SVGSVGElement {
  const svgElement = document.createElementNS(SVG_NAMESPACE, "svg");
  svgElement.setAttribute("class", className);
  svgElement.setAttribute("viewBox", "0 0 24 24");
  svgElement.setAttribute("fill", "none");
  svgElement.setAttribute("stroke", "currentColor");
  svgElement.setAttribute("stroke-width", "1.75");
  svgElement.setAttribute("stroke-linecap", "round");
  svgElement.setAttribute("stroke-linejoin", "round");
  svgElement.setAttribute("aria-hidden", "true");
  for (const pathData of pathDataList) {
    const pathElement = document.createElementNS(SVG_NAMESPACE, "path");
    pathElement.setAttribute("d", pathData);
    svgElement.appendChild(pathElement);
  }
  return svgElement;
}

/** Crisp format icons for PDF, Word, and Web page cards. */
export function makeFormatIcon(format: ExportFormat): SVGSVGElement {
  if (format === ExportFormat.PDF) {
    return makeStrokeSvg("export-sheet__format-svg", [
      "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z",
      "M14 2v6h6",
      "M8 13h8",
      "M8 17h5",
    ]);
  }
  if (format === ExportFormat.WORD) {
    return makeStrokeSvg("export-sheet__format-svg", [
      "M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z",
      "M7 9l2 6 3-5 3 5 2-6",
    ]);
  }
  return makeStrokeSvg("export-sheet__format-svg", [
    "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z",
    "M2 12h20",
    "M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z",
  ]);
}

export function makeCloseIcon(): SVGSVGElement {
  return makeStrokeSvg("export-sheet__close-svg", ["M18 6L6 18", "M6 6l12 12"]);
}

export function makePrinterIcon(): SVGSVGElement {
  return makeStrokeSvg("export-sheet__print-svg", [
    "M6 9V2h12v7",
    "M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2",
    "M6 14h12v8H6z",
  ]);
}

/**
 * Makes a group of radio buttons one stop for the Tab key, moved through
 * with the arrow keys without activating on focus move.
 */
export function enableRadioArrowKeys(radioGroup: HTMLElement): void {
  radioGroup.addEventListener("keydown", (event) => {
    const step = NEXT_RADIO_KEYS.includes(event.key) ? 1 : PREVIOUS_RADIO_KEYS.includes(event.key) ? -1 : 0;
    const shownRadios = [...radioGroup.querySelectorAll<HTMLElement>('[role="radio"]')].filter((radio) => !radio.hidden);
    const focusedPosition = shownRadios.indexOf(event.target as HTMLElement);
    if (step === 0 || focusedPosition < 0) {
      return;
    }
    event.preventDefault();
    shownRadios[(focusedPosition + step + shownRadios.length) % shownRadios.length]?.focus();
  });
}

/** Leaves only the chosen radio of a group in the Tab order. */
export function syncRadioTabStop(radioButtons: Iterable<HTMLElement>): void {
  for (const radioButton of radioButtons) {
    radioButton.tabIndex = radioButton.getAttribute("aria-checked") === "true" ? 0 : -1;
  }
}
