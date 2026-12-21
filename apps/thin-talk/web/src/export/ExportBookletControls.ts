import {
  bookletPrintingTip,
  bookletThicknessHint,
} from "./BookletOptions";
import type {
  BookletOptions,
  BookletPreviewSummary,
  BookletSheetPass,
  BookletSignatureSheets,
} from "./BookletOptions";
import { enableRadioArrowKeys, makeExportButton, makeExportElement, syncRadioTabStop } from "./ExportSheetHelpers";

interface SignatureOption {
  readonly sheets: BookletSignatureSheets | null;
  readonly id: string;
  readonly label: string;
  readonly hint: string;
}

interface SheetPassOption {
  readonly pass: BookletSheetPass;
  readonly label: string;
  readonly hint: string;
  readonly coverOnly: boolean;
}

const SIGNATURE_OPTIONS: readonly SignatureOption[] = [
  { sheets: null, id: "single", label: "One booklet", hint: "All together" },
  { sheets: 4, id: "16", label: "16 pages", hint: "4 sheets/pack" },
  { sheets: 5, id: "20", label: "20 pages", hint: "5 sheets/pack" },
  { sheets: 8, id: "32", label: "32 pages", hint: "8 sheets/pack" },
];

const SHEET_PASS_OPTIONS: readonly SheetPassOption[] = [
  { pass: "all", label: "All", hint: "2-sided", coverOnly: false },
  { pass: "cover", label: "Cover", hint: "Cardstock", coverOnly: true },
  { pass: "interior", label: "Interior", hint: "2-sided", coverOnly: true },
  { pass: "fronts", label: "Fronts", hint: "1-sided #1", coverOnly: false },
  { pass: "backs", label: "Backs", hint: "1-sided #2", coverOnly: false },
];

/**
 * Inspector controls for US Letter booklet & signature (folding-pack) printing:
 * pack size, sheet pass (double-sided, cardstock cover, or single-sided fronts
 * and backs), and switches for cover wrap, fold/staple marks, and long-edge flip.
 */
export class ExportBookletControls {
  public readonly element: HTMLElement;
  private readonly onChange: (patch: Partial<BookletOptions>) => void;
  private readonly signatureButtons = new Map<BookletSignatureSheets | null, HTMLButtonElement>();
  private readonly passButtons = new Map<BookletSheetPass, HTMLButtonElement>();
  private readonly thicknessHintElement: HTMLElement;
  private readonly printingTipElement: HTMLElement;
  private readonly separateCoverSwitch: HTMLInputElement;
  private readonly foldMarksSwitch: HTMLInputElement;
  private readonly flipBacksSwitch: HTMLInputElement;

  public constructor(onChange: (patch: Partial<BookletOptions>) => void) {
    this.onChange = onChange;
    this.element = makeExportElement("div", "export-booklet");
    this.thicknessHintElement = makeExportElement("p", "export-booklet__hint");
    this.thicknessHintElement.dataset.testid = "export-booklet-thickness-hint";
    this.thicknessHintElement.hidden = true;
    this.printingTipElement = makeExportElement("p", "export-booklet__tip");
    this.printingTipElement.dataset.testid = "export-booklet-tip";
    const switches = this.buildSwitchCard();
    this.separateCoverSwitch = switches.separateCoverSwitch;
    this.foldMarksSwitch = switches.foldMarksSwitch;
    this.flipBacksSwitch = switches.flipBacksSwitch;

    this.element.append(
      this.buildSignatureBlock(),
      this.buildPassBlock(),
      switches.card,
    );
  }

  private buildSignatureBlock(): HTMLElement {
    const block = makeExportElement("div", "export-typo__block");
    const head = makeExportElement("div", "export-typo__row-head");
    head.append(makeExportElement("span", "export-typo__sublabel", "Folding packs (signatures)"));
    const track = makeExportElement("div", "export-typo__segment-track export-typo__segment-track--tall");
    track.setAttribute("role", "radiogroup");
    track.setAttribute("aria-label", "Folding packs");
    for (const option of SIGNATURE_OPTIONS) {
      const pill = makeExportButton(`export-booklet-pack-${option.id}`, "export-typo__segment export-typo__segment--stacked");
      pill.setAttribute("role", "radio");
      pill.append(
        makeExportElement("span", "export-typo__segment-main", option.label),
        makeExportElement("span", "export-typo__segment-sub", option.hint),
      );
      pill.addEventListener("click", () => this.onChange({ sheetsPerSignature: option.sheets }));
      this.signatureButtons.set(option.sheets, pill);
      track.appendChild(pill);
    }
    enableRadioArrowKeys(track);
    block.append(head, track, this.thicknessHintElement);
    return block;
  }

  private buildPassBlock(): HTMLElement {
    const block = makeExportElement("div", "export-typo__block");
    const head = makeExportElement("div", "export-typo__row-head");
    head.append(makeExportElement("span", "export-typo__sublabel", "Sheets to print"));
    const track = makeExportElement("div", "export-typo__segment-track export-typo__segment-track--tall");
    track.setAttribute("role", "radiogroup");
    track.setAttribute("aria-label", "Sheets to print");
    for (const option of SHEET_PASS_OPTIONS) {
      const pill = makeExportButton(`export-booklet-pass-${option.pass}`, "export-typo__segment export-typo__segment--stacked");
      pill.setAttribute("role", "radio");
      pill.append(
        makeExportElement("span", "export-typo__segment-main", option.label),
        makeExportElement("span", "export-typo__segment-sub", option.hint),
      );
      pill.addEventListener("click", () => this.onChange({ sheetPass: option.pass }));
      this.passButtons.set(option.pass, pill);
      track.appendChild(pill);
    }
    enableRadioArrowKeys(track);
    block.append(head, track, this.printingTipElement);
    return block;
  }

  private buildSwitchCard(): {
    card: HTMLElement;
    separateCoverSwitch: HTMLInputElement;
    foldMarksSwitch: HTMLInputElement;
    flipBacksSwitch: HTMLInputElement;
  } {
    const card = makeExportElement("div", "export-sheet__toggles export-booklet__toggles");
    const separateCoverSwitch = this.appendSwitchRow(
      card,
      "export-booklet-separate-cover",
      "Separate cardstock cover",
      "Put page 1 on its own outer cover sheet",
      (checked) => this.onChange({ separateCoverSheet: checked }),
    );
    const foldMarksSwitch = this.appendSwitchRow(
      card,
      "export-booklet-fold-marks",
      "Fold & staple guide marks",
      "Subtle center ticks for folding and stapling",
      (checked) => this.onChange({ showFoldMarks: checked }),
    );
    const flipBacksSwitch = this.appendSwitchRow(
      card,
      "export-booklet-flip-backs",
      "Flip backs 180°",
      "Use if your copier flips on the long edge",
      (checked) => this.onChange({ flipBackSides180: checked }),
    );
    return { card, separateCoverSwitch, foldMarksSwitch, flipBacksSwitch };
  }

  private appendSwitchRow(
    container: HTMLElement,
    testID: string,
    title: string,
    subtitle: string,
    onToggle: (checked: boolean) => void,
  ): HTMLInputElement {
    const row = makeExportElement("label", "export-sheet__toggle export-booklet__toggle");
    const copy = makeExportElement("span", "export-booklet__toggle-copy");
    copy.append(
      makeExportElement("span", "export-sheet__toggle-label", title),
      makeExportElement("span", "export-booklet__toggle-sub", subtitle),
    );
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    // Native Safari/WKWebView switch semantics with graceful CSS switch fallback.
    checkbox.setAttribute("switch", "");
    checkbox.className = "export-sheet__switch";
    checkbox.id = testID;
    checkbox.dataset.testid = testID;
    checkbox.addEventListener("change", () => onToggle(checkbox.checked));
    row.append(copy, checkbox);
    container.appendChild(row);
    return checkbox;
  }

  public render(options: BookletOptions, summary: BookletPreviewSummary | null): void {
    for (const [sheets, button] of this.signatureButtons) {
      button.setAttribute("aria-checked", String(options.sheetsPerSignature === sheets));
    }
    for (const option of SHEET_PASS_OPTIONS) {
      const button = this.passButtons.get(option.pass);
      if (button !== undefined) {
        button.hidden = option.coverOnly && !options.separateCoverSheet;
        button.setAttribute("aria-checked", String(options.sheetPass === option.pass));
      }
    }
    syncRadioTabStop(this.signatureButtons.values());
    syncRadioTabStop(this.passButtons.values());

    this.separateCoverSwitch.checked = options.separateCoverSheet;
    this.foldMarksSwitch.checked = options.showFoldMarks;
    this.flipBacksSwitch.checked = options.flipBackSides180;

    const thicknessHint = bookletThicknessHint(options, summary);
    this.thicknessHintElement.textContent = thicknessHint ?? "";
    this.thicknessHintElement.hidden = thicknessHint === null;
    this.printingTipElement.textContent = bookletPrintingTip(options, summary);
  }
}
