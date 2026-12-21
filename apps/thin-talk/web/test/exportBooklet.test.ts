import assert from "node:assert/strict";
import { test } from "node:test";
import {
  DEFAULT_BOOKLET_OPTIONS,
  EMPTY_BOOKLET_INTERIOR_STATUS,
  bookletPrintingTip,
  bookletSummaryText,
  bookletThicknessHint,
  normalizeBookletOptions,
  parseBookletOptions,
} from "../src/export/BookletOptions";
import type { BookletPreviewSummary } from "../src/export/BookletOptions";
import { ExportSheet } from "../src/export/ExportSheet";
import type { ExportEnvironment, ExportSaveRequest, ExportableMessage, RenderedExportPreview } from "../src/export/ExportEnvironment";
import { ExportFormat } from "../src/export/ExportFormat";
import { parseExportChoices } from "../src/export/ExportOptions";
import type { ExportChoices } from "../src/export/ExportOptions";
import { LETTER_PAPER } from "../src/export/PaperSize";
import { waitFor } from "./support/dom";

function sampleMessage(text: string): ExportableMessage {
  const renderedBody = document.createElement("div");
  renderedBody.innerHTML = `<p>${text}</p>`;
  return {
    messageID: "a1",
    isQuestion: false,
    renderedBody,
    generatedImageNames: [],
    generatedImageDescriptions: new Map(),
  };
}

function makeSummary(overrides: Partial<BookletPreviewSummary> = {}): BookletPreviewSummary {
  return {
    logicalPageCount: 6,
    paddedPageCount: 8,
    blankPageCount: 2,
    physicalSheetCount: 2,
    interiorSheetCount: 2,
    coverSheetCount: 0,
    signatureCount: 1,
    sheetsPerSignature: null,
    hasSeparateCover: false,
    outputPageCount: 4,
    sheetPass: "all",
    previewMode: "sheets",
    ...overrides,
  };
}

function click(element: Element): void {
  element.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true }));
}

function toggleSwitch(element: HTMLInputElement, checked: boolean): void {
  element.checked = checked;
  element.dispatchEvent(new window.Event("change", { bubbles: true }));
}

test("should_normalize_parse_and_reject_invalid_booklet_options", () => {
  assert.deepEqual(
    normalizeBookletOptions({ ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: false, sheetPass: "cover" }),
    { ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: false, sheetPass: "all" },
    "disabling separate cover resets cover-only pass back to all",
  );
  assert.deepEqual(
    normalizeBookletOptions({ ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: false, sheetPass: "interior" }),
    { ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: false, sheetPass: "all" },
  );
  assert.deepEqual(
    normalizeBookletOptions({ ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: true, sheetPass: "cover" }).sheetPass,
    "cover",
  );

  // Negative / malformed inputs fall back safely.
  assert.equal(parseBookletOptions(null), undefined);
  assert.equal(parseBookletOptions("booklet"), undefined);
  assert.equal(parseBookletOptions([]), undefined);
  assert.deepEqual(
    parseBookletOptions({ sheetsPerSignature: 99, sheetPass: "bogus", previewMode: "bogus", showFoldMarks: "yes" }),
    DEFAULT_BOOKLET_OPTIONS,
  );

  // Valid round-trip through parseExportChoices.
  const parsedChoices = parseExportChoices({
    format: "pdf",
    includesPictures: true,
    paperSize: "booklet",
    booklet: {
      sheetsPerSignature: 4,
      separateCoverSheet: true,
      showFoldMarks: false,
      flipBackSides180: true,
      sheetPass: "interior",
      previewMode: "book",
    },
  });
  assert.equal(parsedChoices?.paperSize, "booklet");
  assert.deepEqual(parsedChoices?.booklet, {
    sheetsPerSignature: 4,
    separateCoverSheet: true,
    showFoldMarks: false,
    flipBackSides180: true,
    sheetPass: "interior",
    previewMode: "book",
  });
});

test("should_format_booklet_summary_printing_tips_and_thickness_guidance", () => {
  assert.equal(
    bookletSummaryText(makeSummary()),
    "2 Letter sheets · 6 book pages (2 blank at end)",
  );
  assert.equal(
    bookletSummaryText(
      makeSummary({
        logicalPageCount: 20,
        paddedPageCount: 24,
        blankPageCount: 4,
        physicalSheetCount: 6,
        interiorSheetCount: 5,
        coverSheetCount: 1,
        signatureCount: 2,
        sheetsPerSignature: 4,
        hasSeparateCover: true,
      }),
    ),
    "1 cover + 5 white Letter sheets · 2 folding packs · 20 book pages",
  );

  // Boundary: 6 sheets is comfortable; 7 sheets triggers the signature pack tip.
  assert.equal(bookletThicknessHint(DEFAULT_BOOKLET_OPTIONS, makeSummary({ interiorSheetCount: 6 })), null);
  assert.match(
    bookletThicknessHint(DEFAULT_BOOKLET_OPTIONS, makeSummary({ interiorSheetCount: 7 })) ?? "",
    /7 folded sheets is thick/,
  );
  // Once signatures are chosen, the thickness warning clears.
  assert.equal(
    bookletThicknessHint({ ...DEFAULT_BOOKLET_OPTIONS, sheetsPerSignature: 4 }, makeSummary({ interiorSheetCount: 10 })),
    null,
  );

  assert.match(bookletPrintingTip({ ...DEFAULT_BOOKLET_OPTIONS, sheetPass: "fronts" }, makeSummary()), /Step 1 of 2.*2 sheets/);
  assert.match(bookletPrintingTip({ ...DEFAULT_BOOKLET_OPTIONS, sheetPass: "backs" }, makeSummary()), /Step 2 of 2.*2 sheets/);
  assert.match(bookletPrintingTip({ ...DEFAULT_BOOKLET_OPTIONS, flipBackSides180: true }, makeSummary()), /rotated 180°/);
  assert.match(bookletPrintingTip({ ...DEFAULT_BOOKLET_OPTIONS, separateCoverSheet: true, sheetPass: "cover" }, makeSummary()), /cardstock/);
});

test("should_show_booklet_controls_render_sheet_and_book_previews_and_send_booklet_payload", async () => {
  const sheetElement = document.createElement("section");
  sheetElement.hidden = true;
  document.body.appendChild(sheetElement);
  const previewRequests: ExportSaveRequest[] = [];
  const printRequests: ExportSaveRequest[] = [];
  const saveRequests: ExportSaveRequest[] = [];
  let keptChoices: ExportChoices | null = null;
  let nextPreviewAnswer: (request: ExportSaveRequest) => RenderedExportPreview = (request) => {
    const isBook = request.booklet?.previewMode === "book";
    return {
      pageCount: 4,
      pages: ["data:image/jpeg;base64,AA==", "data:image/jpeg;base64,BB==", "data:image/jpeg;base64,CC==", "data:image/jpeg;base64,DD=="],
      pageLabels: isBook
        ? ["Front Cover · Page 1", "Pages 2 – 3", "Pages 4 – 5", "Page 6 · Back"]
        : [
            "Sheet 1 Front · Pages Blank | 1",
            "Sheet 1 Back · Pages 2 | Blank",
            "Sheet 2 Front · Pages 6 | 3",
            "Sheet 2 Back · Pages 4 | 5",
          ],
      bookletSummary: makeSummary({
        hasSeparateCover: request.booklet?.separateCoverSheet === true,
        coverSheetCount: request.booklet?.separateCoverSheet === true ? 1 : 0,
        sheetsPerSignature: request.booklet?.sheetsPerSignature ?? null,
        signatureCount: request.booklet?.sheetsPerSignature === 4 ? 2 : 1,
        interiorSheetCount: request.booklet?.sheetsPerSignature === null ? 7 : 2,
        sheetPass: request.booklet?.sheetPass ?? "all",
        previewMode: request.booklet?.previewMode ?? "sheets",
      }),
    };
  };

  const environment: ExportEnvironment = {
    sheetElement,
    printedPaper: LETTER_PAPER,
    conversationTitle: () => "Captain Zoe",
    assistantName: () => "Astro",
    exportableMessages: () => [sampleMessage("Chapter 1: Blast off into outer space.")],
    loadPicture: async () => null,
    drawDiagramForPaper: async () => null,
    saveDocument: async (request) => {
      saveRequests.push(request);
      return { outcome: "saved", fileName: "Captain Zoe (Booklet).pdf" };
    },
    printDocument: async (request) => {
      printRequests.push(request);
      return "printed";
    },
    renderPdfPreview: async (request) => {
      previewRequests.push(request);
      return nextPreviewAnswer(request);
    },
    pickMessages: async () => null,
    rememberedChoices: () => keptChoices,
    rememberChoices: (choices) => {
      keptChoices = choices;
    },
    announceSaved: () => undefined,
  };

  const sheet = new ExportSheet(environment, async () => null);
  sheet.open({ kind: "wholeChat" });
  const control = <T extends HTMLElement>(id: string): T => {
    const found = sheetElement.querySelector<T>(`[data-testid="${id}"]`);
    assert.ok(found, `missing ${id}`);
    return found;
  };

  await waitFor(() => previewRequests.length >= 1, "initial standard preview");
  assert.equal(control("export-booklet-section").hidden, true, "booklet controls stay hidden on Letter");

  // Switch to Booklet (Letter fold).
  click(control("export-paper-booklet"));
  assert.equal(control("export-booklet-section").hidden, false);
  assert.equal(control("export-save").textContent, "Save booklet…");
  assert.equal(control("export-print").textContent, "Print booklet…");
  assert.equal(control("export-booklet-pass-cover").hidden, true, "cover pass hidden until separate cover is on");

  await waitFor(
    () => previewRequests.some((req) => req.booklet?.enabled === true) && !control("export-booklet-summary").hidden,
    "booklet preview rendered",
  );
  assert.equal(sheetElement.querySelector(".export-sheet__pdf-caption")?.textContent, "Sheet 1 Front · Pages Blank | 1");
  assert.equal(control("export-booklet-thickness-hint").hidden, false, "thickness hint appears above 6 interior sheets");

  // Switch preview to Book view.
  click(control("export-booklet-view-book"));
  await waitFor(
    () => sheetElement.querySelector(".export-sheet__pdf-caption")?.textContent === "Front Cover · Page 1",
    "book view caption shown",
  );

  // Choose 16-page packs, enable separate cardstock cover, pick Cover pass, and print.
  click(control("export-booklet-pack-16"));
  toggleSwitch(control<HTMLInputElement>("export-booklet-separate-cover"), true);
  assert.equal(control("export-booklet-pass-cover").hidden, false);
  click(control("export-booklet-pass-cover"));
  assert.equal(control("export-save").textContent, "Save cover…");
  assert.equal(control("export-print").textContent, "Print cover…");

  click(control("export-print"));
  await waitFor(() => printRequests.length === 1, "print settled");
  assert.equal(printRequests[0]?.paperWidthPoints, 792);
  assert.equal(printRequests[0]?.paperHeightPoints, 612);
  assert.deepEqual(printRequests[0]?.booklet, {
    enabled: true,
    sheetsPerSignature: 4,
    separateCoverSheet: true,
    showFoldMarks: true,
    flipBackSides180: false,
    sheetPass: "cover",
    previewMode: "book",
  });
  assert.equal(keptChoices?.paperSize, "booklet");
  assert.equal(keptChoices?.booklet?.sheetsPerSignature, 4);
  assert.equal(keptChoices?.booklet?.sheetPass, "all", "one-off pass resets to all when remembered for future exports");

  // Turning off Separate Cover resets sheetPass back to All.
  toggleSwitch(control<HTMLInputElement>("export-booklet-separate-cover"), false);
  assert.equal(control("export-booklet-pass-all").getAttribute("aria-checked"), "true");
  assert.equal(control("export-save").textContent, "Save booklet…");

  // Edge case: 1-page document with Separate Cover + Interior pass disables Save/Print with friendly message.
  toggleSwitch(control<HTMLInputElement>("export-booklet-separate-cover"), true);
  nextPreviewAnswer = () => ({
    pageCount: 0,
    pages: [],
    pageLabels: [],
    bookletSummary: makeSummary({
      logicalPageCount: 1,
      paddedPageCount: 4,
      blankPageCount: 3,
      physicalSheetCount: 1,
      interiorSheetCount: 0,
      coverSheetCount: 1,
      signatureCount: 0,
      hasSeparateCover: true,
      outputPageCount: 0,
      sheetPass: "interior",
    }),
  });
  click(control("export-booklet-pass-interior"));
  await waitFor(() => control("export-status").textContent === EMPTY_BOOKLET_INTERIOR_STATUS, "empty interior status shown");
  assert.equal(control<HTMLButtonElement>("export-save").disabled, true);
  assert.equal(control<HTMLButtonElement>("export-print").disabled, true);
  assert.equal(saveRequests.length, 0);
});
