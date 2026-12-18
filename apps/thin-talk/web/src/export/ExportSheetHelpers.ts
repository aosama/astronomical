import { ExportFormat } from "./ExportFormat";
import type { ExportPaperPreset } from "./PaperSize";

export interface ExportPaperOption {
  readonly id: ExportPaperPreset;
  readonly label: string;
  readonly hint: string;
}

export const EXPORT_PAPER_OPTIONS: readonly ExportPaperOption[] = [
  { id: "letter", label: "Letter", hint: "8.5 × 11″" },
  { id: "a5", label: "A5", hint: "148 × 210 mm" },
  { id: "statement", label: "Statement", hint: "Half Letter" },
  { id: "legal", label: "Legal", hint: "8.5 × 14″" },
];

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
