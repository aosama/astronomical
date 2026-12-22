import { A4_PAPER, LETTER_PAPER } from "../src/export/PaperSize";
import { previewSidePixels } from "../src/export/ExportSheetView";
import assert from "node:assert/strict";
import { test } from "node:test";
import { assertFocusOn, waitFor } from "./support/dom";
import { ExportSheet, pageCountText, previewTextHeightPixels } from "../src/export/ExportSheet";
import type { ExportEnvironment, ExportSaveOutcome, ExportSaveRequest, ExportableMessage } from "../src/export/ExportEnvironment";
import { ExportFormat } from "../src/export/ExportFormat";
import { parseExportChoices } from "../src/export/ExportOptions";
import type { ExportChoices } from "../src/export/ExportOptions";
import { SessionPreferences } from "../src/chat/SessionPreferences";

interface SheetScene {
  sheet: ExportSheet;
  sheetElement: HTMLElement;
  saveRequests: ExportSaveRequest[];
  printRequests: ExportSaveRequest[];
  announcedFileNames: string[];
  setSaveAnswer(answer: ExportSaveOutcome | Error): void;
  setPrintAnswer(answer: "printed" | "cancelled" | Error): void;
  setPickAnswer(answer: readonly string[] | null): void;
  rememberedChoices(): ExportChoices | null;
}

function exportableMessage(messageID: string, isQuestion: boolean, text: string): ExportableMessage {
  const renderedBody = document.createElement("div");
  renderedBody.innerHTML = `<p>${text}</p>`;
  return { messageID, isQuestion, renderedBody, generatedImageNames: [], generatedImageDescriptions: new Map() };
}

function sheetScene(): SheetScene {
  const sheetElement = document.createElement("section");
  sheetElement.hidden = true;
  document.body.appendChild(sheetElement);
  const saveRequests: ExportSaveRequest[] = [];
  const printRequests: ExportSaveRequest[] = [];
  const announcedFileNames: string[] = [];
  let saveAnswer: ExportSaveOutcome | Error = { outcome: "saved", fileName: "Mitosis explained.pdf" };
  let printAnswer: "printed" | "cancelled" | Error = "printed";
  let pickAnswer: readonly string[] | null = null;
  let keptChoices: ExportChoices | null = null;
  const environment: ExportEnvironment = {
    sheetElement,
    printedPaper: LETTER_PAPER,
    conversationTitle: () => "Mitosis explained",
    assistantName: () => "Astro",
    exportableMessages: () => [exportableMessage("q1", true, "What is mitosis?"), exportableMessage("a1", false, "Cell division."), exportableMessage("q2", true, "Thanks"), exportableMessage("a2", false, "You're welcome.")],
    loadPicture: async () => null,
    drawDiagramForPaper: async () => null,
    saveDocument: async (saveRequest) => {
      saveRequests.push(saveRequest);
      if (saveAnswer instanceof Error) {
        throw saveAnswer;
      }
      return saveAnswer;
    },
    printDocument: async (printRequest) => {
      printRequests.push(printRequest);
      if (printAnswer instanceof Error) {
        throw printAnswer;
      }
      return printAnswer;
    },
    pickMessages: async () => pickAnswer,
    rememberedChoices: () => keptChoices,
    rememberChoices: (choices) => { keptChoices = choices; },
    announceSaved: (fileName) => announcedFileNames.push(fileName),
  };
  const sheet = new ExportSheet(environment, async () => null);
  return {
    sheet, sheetElement, saveRequests, printRequests, announcedFileNames,
    setSaveAnswer: (answer) => { saveAnswer = answer; },
    setPrintAnswer: (answer) => { printAnswer = answer; },
    setPickAnswer: (answer) => { pickAnswer = answer; },
    rememberedChoices: () => keptChoices,
  };
}

function control<T extends HTMLElement>(scene: SheetScene, testID: string): T {
  const found = scene.sheetElement.querySelector<T>(`[data-testid="${testID}"]`);
  assert.ok(found, `the sheet has ${testID}`);
  return found;
}

function previewText(scene: SheetScene): string {
  return control(scene, "export-preview").shadowRoot?.textContent ?? "";
}

function click(element: Element): void {
  element.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true }));
}

test("should_open_on_the_whole_chat_as_a_pdf_with_every_message_in_the_preview", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });

  await waitFor(() => previewText(scene).includes("You're welcome."), "the preview to show the chat");
  assert.equal(scene.sheetElement.hidden, false);
  assert.equal(control(scene, "export-scope-wholeChat").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-scope-oneAnswer").hidden, true, "there is no answer to export on its own");
  assert.equal(control(scene, "export-format-pdf").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-save").textContent, "Save as PDF…");
  assert.match(previewText(scene), /Mitosis explained[\s\S]*What is mitosis\?[\s\S]*You're welcome\./);
  assert.doesNotMatch(previewText(scene), /Written with help/);
});

test("should_show_one_answer_without_its_question_and_bring_the_question_back_when_ticked", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "oneAnswer", messageID: "a1" });
  await waitFor(() => previewText(scene).includes("Cell division."), "the answer in the preview");
  assert.doesNotMatch(previewText(scene), /What is mitosis\?|You're welcome/);

  const questionsBox = control<HTMLInputElement>(scene, "export-include-includesQuestions");
  questionsBox.checked = true;
  questionsBox.dispatchEvent(new window.Event("change"));

  await waitFor(() => previewText(scene).includes("What is mitosis?"), "the question to come back");
  assert.doesNotMatch(previewText(scene), /You're welcome/);
});

test("should_save_a_word_file_and_say_where_it_went", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  click(control(scene, "export-format-docx"));
  assert.equal(control(scene, "export-save").textContent, "Save as Word…");
  await waitFor(() => previewText(scene).includes("You're welcome."), "the preview");
  scene.setSaveAnswer({ outcome: "saved", fileName: "Mitosis explained.docx" });

  click(control(scene, "export-save"));

  await waitFor(() => scene.announcedFileNames.length === 1, "the save to be announced");
  assert.equal(scene.saveRequests[0]?.format, ExportFormat.WORD);
  assert.equal(scene.saveRequests[0]?.suggestedName, "Mitosis explained");
  assert.ok((scene.saveRequests[0]?.base64 ?? "").length > 100, "the Word file travels as its bytes");
  assert.deepEqual(scene.announcedFileNames, ["Mitosis explained.docx"]);
  assert.equal(scene.sheetElement.hidden, true);
});

test("should_stay_open_when_the_save_panel_is_cancelled_and_say_when_saving_fails", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  await waitFor(() => previewText(scene).includes("You're welcome."), "the preview");
  scene.setSaveAnswer({ outcome: "cancelled" });

  click(control(scene, "export-save"));
  await waitFor(() => scene.saveRequests.length === 1 && !control<HTMLButtonElement>(scene, "export-save").disabled, "the cancelled save to settle");
  assert.equal(scene.sheetElement.hidden, false);
  assert.equal(control(scene, "export-status").textContent, "");

  scene.setSaveAnswer(new Error("disk full"));
  click(control(scene, "export-save"));
  await waitFor(() => control(scene, "export-status").textContent !== "", "the failure to be said");
  assert.equal(control(scene, "export-status").textContent, "That file couldn't be saved. Try again.");
  assert.equal(scene.sheetElement.hidden, false);
  assert.deepEqual(scene.announcedFileNames, []);
});

test("should_not_save_when_the_choices_leave_nothing_to_export", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "oneAnswer", messageID: "missing" });

  await waitFor(() => control(scene, "export-status").textContent !== "", "the empty choice to be explained");
  assert.equal(control<HTMLButtonElement>(scene, "export-save").disabled, true);
  click(control(scene, "export-save"));
  assert.deepEqual(scene.saveRequests, []);
});

test("should_export_the_picked_messages_and_keep_the_sheet_as_it_was_when_picking_is_cancelled", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  scene.setPickAnswer(null);
  click(control(scene, "export-scope-pickedMessages"));
  await waitFor(() => !scene.sheetElement.hidden, "the sheet to come back");
  assert.equal(control(scene, "export-scope-wholeChat").getAttribute("aria-checked"), "true");

  scene.setPickAnswer(["a2"]);
  click(control(scene, "export-scope-pickedMessages"));

  await waitFor(() => control(scene, "export-scope-pickedMessages").textContent === "1 picked…", "the picked count");
  await waitFor(() => !previewText(scene).includes("Cell division.") && previewText(scene).includes("You're welcome."), "the preview of the pick");
  assert.equal(control(scene, "export-scope-pickedMessages").getAttribute("aria-checked"), "true");
});

test("should_close_on_cancel_and_on_escape", () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  click(control(scene, "export-cancel"));
  assert.equal(scene.sheetElement.hidden, true);

  scene.sheet.open({ kind: "wholeChat" });
  scene.sheetElement.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal(scene.sheetElement.hidden, true);
});

test("should_estimate_pages_for_paper_formats_and_none_for_a_web_page", () => {
  assert.equal(pageCountText(ExportFormat.PDF, 0, LETTER_PAPER), "1 page");
  assert.equal(pageCountText(ExportFormat.PDF, 864, LETTER_PAPER), "1 page");
  assert.equal(pageCountText(ExportFormat.PDF, 865, LETTER_PAPER), "About 2 pages");
  assert.equal(pageCountText(ExportFormat.WORD, 864 * 3, LETTER_PAPER), "About 3 pages");
  assert.equal(pageCountText(ExportFormat.WEB_PAGE, 864 * 3, LETTER_PAPER), "One page that scrolls");
});

test("should_measure_the_previewed_text_at_full_size_whatever_scale_the_page_was_drawn_at", () => {
  const fullPageWidth = 8.5 * 96;
  const fiveInchesOfText = 5 * 96;
  const fullPageHeight = fiveInchesOfText + 2 * 96;
  assert.equal(previewTextHeightPixels(fullPageWidth, fullPageHeight, LETTER_PAPER), fiveInchesOfText, "reported unzoomed, as WebKit does");
  assert.equal(previewTextHeightPixels(fullPageWidth * 0.3, fullPageHeight * 0.3, LETTER_PAPER), fiveInchesOfText, "reported zoomed");
  assert.equal(previewTextHeightPixels(0, 500, LETTER_PAPER), 0, "a preview not drawn yet");
  assert.equal(previewTextHeightPixels(fullPageWidth, 100, LETTER_PAPER), 0, "margins alone are no text");
});

function pressKey(target: Element, key: string): void {
  target.dispatchEvent(new window.KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
}

test("should_move_through_a_radio_group_with_the_arrow_keys_without_choosing", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  const pdf = control(scene, "export-format-pdf");
  const word = control(scene, "export-format-docx");
  const webPage = control(scene, "export-format-html");

  pdf.focus();
  pressKey(pdf, "ArrowRight");
  assertFocusOn(word);
  pressKey(word, "ArrowDown");
  assertFocusOn(webPage);
  pressKey(webPage, "ArrowRight");
  assertFocusOn(pdf, "the arrows wrap round");
  pressKey(pdf, "ArrowLeft");
  assertFocusOn(webPage);

  assert.equal(pdf.getAttribute("aria-checked"), "true", "moving the focus chooses nothing");
  assert.deepEqual([pdf.tabIndex, word.tabIndex, webPage.tabIndex], [0, -1, -1], "Tab stops on the chosen one only");
});

test("should_skip_a_hidden_choice_and_never_start_picking_from_an_arrow_key", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  const wholeChat = control(scene, "export-scope-wholeChat");
  const pickMessages = control(scene, "export-scope-pickedMessages");

  wholeChat.focus();
  pressKey(wholeChat, "ArrowRight");

  assertFocusOn(pickMessages, "the hidden 'This answer' is skipped");
  assert.equal(scene.sheetElement.hidden, false, "arrowing onto Pick messages does not leave the sheet");
  pressKey(pickMessages, "a");
  assertFocusOn(pickMessages, "other keys are left alone");
});

test("should_move_the_tab_stop_to_the_newly_chosen_format", () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });

  click(control(scene, "export-format-docx"));

  assert.deepEqual(
    [control(scene, "export-format-pdf").tabIndex, control(scene, "export-format-docx").tabIndex],
    [-1, 0],
  );
});

function setCheckbox(scene: SheetScene, testID: string, isOn: boolean): void {
  const checkbox = control<HTMLInputElement>(scene, testID);
  checkbox.checked = isOn;
  checkbox.dispatchEvent(new window.Event("change"));
}

// Someone who hands in Word files without pictures wants that next time.
test("should_open_on_the_choices_of_the_last_export_that_was_saved", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  click(control(scene, "export-format-docx"));
  await waitFor(() => previewText(scene).includes("You're welcome."), "the preview to load");
  scene.setSaveAnswer({ outcome: "saved", fileName: "Mitosis explained.docx" });
  click(control(scene, "export-save"));
  await waitFor(() => scene.announcedFileNames.length === 1 || control(scene, "export-status").textContent !== "", "the save");
  assert.equal(control(scene, "export-status").textContent, "");

  assert.deepEqual(scene.rememberedChoices(), { format: ExportFormat.WORD, includesPictures: true });
  scene.sheet.open({ kind: "wholeChat" });
  assert.equal(control(scene, "export-format-docx").getAttribute("aria-checked"), "true");
  assert.equal(control<HTMLInputElement>(scene, "export-include-includesQuestions").checked, true, "whose messages follows the scope, not the last export");
});

test("should_not_keep_choices_that_were_tried_and_cancelled", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  click(control(scene, "export-format-html"));
  click(control(scene, "export-cancel"));
  assert.equal(scene.rememberedChoices(), null);

  scene.sheet.open({ kind: "wholeChat" });
  assert.equal(control(scene, "export-format-pdf").getAttribute("aria-checked"), "true");
});

test("should_read_saved_choices_and_refuse_ones_this_version_does_not_offer", () => {
  assert.deepEqual(parseExportChoices({ format: "docx", includesPictures: false, includesAiNote: true }), { format: ExportFormat.WORD, includesPictures: false });
  assert.deepEqual(parseExportChoices({ format: "pdf", includesPictures: true }), { format: ExportFormat.PDF, includesPictures: true });
  for (const unusable of [null, "pdf", {}, { format: "rtf", includesPictures: true }, { format: "pdf", includesPictures: "yes" }]) {
    assert.equal(parseExportChoices(unusable), null, JSON.stringify(unusable));
  }
});

test("should_keep_export_choices_through_a_save_and_reload_of_the_preferences", () => {
  const savedPreferences = new SessionPreferences({ exportChoices: { format: ExportFormat.WEB_PAGE, includesPictures: false } });

  const reloadedPreferences = SessionPreferences.fromPlain(JSON.parse(JSON.stringify(savedPreferences.toPlain())));

  assert.deepEqual(reloadedPreferences.exportChoices, { format: ExportFormat.WEB_PAGE, includesPictures: false });
  assert.equal(SessionPreferences.fromPlain({ modelID: "m" }).exportChoices, null, "preferences saved before exports existed");
  assert.equal(SessionPreferences.fromPlain({ exportChoices: { format: "rtf" } }).exportChoices, null);
});

// A4 holds 9.69 inches of text a page where Letter holds 9: the same text
// that needs a second Letter page can fit on one A4 page.
test("should_count_pages_by_the_height_of_the_macs_paper", () => {
  const nineAndAHalfInchesOfText = 9.5 * 96;

  assert.equal(pageCountText(ExportFormat.PDF, nineAndAHalfInchesOfText, LETTER_PAPER), "About 2 pages");
  assert.equal(pageCountText(ExportFormat.PDF, nineAndAHalfInchesOfText, A4_PAPER), "1 page");
  assert.equal(previewTextHeightPixels(8.27 * 96, 7 * 96, A4_PAPER), 5 * 96, "the A4 page's own width gives the scale");
});

test("should_shape_the_preview_box_as_one_page_of_the_macs_paper", () => {
  assert.equal(previewSidePixels(8.5), 530);
  assert.equal(previewSidePixels(11), 686);
  assert.equal(previewSidePixels(8.27), 516);
  assert.equal(previewSidePixels(11.69), 729);

  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  const previewPaper = scene.sheetElement.querySelector<HTMLElement>('[data-testid="export-preview"]');
  assert.equal(previewPaper?.style.width, "530px");
  assert.equal(previewPaper?.style.height, "686px");
});

test("should_apply_and_remember_custom_export_typography", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  click(control(scene, "export-font-georgia"));
  click(control(scene, "export-font-size-12"));
  click(control(scene, "export-font-size-up"));
  click(control(scene, "export-line-spacing-1.8"));
  assert.equal(control(scene, "export-font-georgia").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-font-size-13").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-font-size-value").textContent, "13 pt");
  assert.equal(control(scene, "export-line-spacing-1.8").getAttribute("aria-checked"), "true");
  await waitFor(
    () => (scene.sheetElement.querySelector<HTMLElement>('[data-testid="export-preview"]')?.shadowRoot?.innerHTML ?? "").includes("Georgia"),
    "preview updated with Georgia",
  );
  scene.setSaveAnswer({ outcome: "saved", fileName: "Mitosis.pdf" });
  click(control(scene, "export-save"));
  await waitFor(() => scene.announcedFileNames.length === 1, "save completed");
  assert.deepEqual(scene.rememberedChoices(), {
    format: ExportFormat.PDF,
    includesPictures: true,
    typography: { fontFamily: "georgia", fontSizePt: 13, lineSpacing: 1.8 },
  });
});

test("should_clamp_size_stepper_and_preview_zoom_at_boundaries_and_reject_unknown_typography", () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });

  click(control(scene, "export-font-size-9"));
  assert.equal(control<HTMLButtonElement>(scene, "export-font-size-down").disabled, true);
  click(control(scene, "export-font-size-16"));
  assert.equal(control<HTMLButtonElement>(scene, "export-font-size-up").disabled, true);

  const previewPaper = control(scene, "export-preview");
  assert.equal(control(scene, "export-zoom-reset").textContent, "100%");
  click(control(scene, "export-zoom-in"));
  assert.equal(control(scene, "export-zoom-reset").textContent, "115%");
  assert.notEqual(previewPaper.style.width, "530px");
  click(control(scene, "export-zoom-reset"));
  assert.equal(control(scene, "export-zoom-reset").textContent, "100%");
  assert.equal(previewPaper.style.width, "530px");

  for (let stepCount = 0; stepCount < 6; stepCount += 1) {
    click(control(scene, "export-zoom-out"));
  }
  assert.equal(control(scene, "export-zoom-reset").textContent, "75%");
  assert.equal(control<HTMLButtonElement>(scene, "export-zoom-out").disabled, true);

  click(control(scene, "export-close"));
  assert.equal(scene.sheetElement.hidden, true);

  assert.deepEqual(
    parseExportChoices({
      format: "pdf",
      includesPictures: true,
      typography: { fontFamily: "comic-sans", fontSizePt: 99, lineSpacing: 4.5 },
    }),
    {
      format: ExportFormat.PDF,
      includesPictures: true,
      typography: { fontFamily: "system", fontSizePt: 11, lineSpacing: 1.5 },
    },
  );
});

test("should_show_pdf_paper_sizes_resize_preview_for_statement_and_open_print_preview", async () => {
  const scene = sheetScene();
  scene.sheet.open({ kind: "wholeChat" });
  await waitFor(() => previewText(scene).includes("You're welcome."), "preview loaded");

  const paperGroup = scene.sheetElement.querySelector<HTMLElement>('[aria-label="Paper size"]');
  const printButton = control<HTMLButtonElement>(scene, "export-print");
  assert.ok(paperGroup);
  assert.equal(paperGroup.closest<HTMLElement>(".export-sheet__section")?.hidden, false);
  assert.equal(printButton.hidden, false);
  assert.equal(control(scene, "export-paper-letter").getAttribute("aria-checked"), "true");
  assert.equal(scene.sheetElement.querySelector('[data-testid="export-paper-a4"]'), null);
  assert.ok(control(scene, "export-paper-a5"));

  // Select A5 (148 x 210 mm = 5.83 x 8.27 in).
  click(control(scene, "export-paper-a5"));
  assert.equal(control(scene, "export-paper-a5").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-preview").style.width, "364px");
  assert.equal(control(scene, "export-preview").style.height, "516px");

  // Select Statement (Half Letter: 5.5 x 8.5 in = 396 x 612 pt).
  click(control(scene, "export-paper-statement"));
  assert.equal(control(scene, "export-paper-statement").getAttribute("aria-checked"), "true");
  assert.equal(control(scene, "export-preview").style.width, "343px");
  assert.equal(control(scene, "export-preview").style.height, "530px");

  // Trigger Print… and confirm Statement dimensions are sent.
  click(printButton);
  await waitFor(() => scene.printRequests.length === 1 && !printButton.disabled, "print request settled");
  assert.equal(scene.printRequests[0]?.paperWidthPoints, 396);
  assert.equal(scene.printRequests[0]?.paperHeightPoints, 612);
  assert.deepEqual(scene.rememberedChoices(), { format: ExportFormat.PDF, includesPictures: true, paperSize: "statement" });

  // Failed print reports status without closing.
  scene.setPrintAnswer(new Error("printer offline"));
  click(printButton);
  await waitFor(() => control(scene, "export-status").textContent !== "", "print error shown");
  assert.equal(scene.sheetElement.hidden, false);

  // Switching to Word hides PDF-only paper size picker and Print button.
  click(control(scene, "export-format-docx"));
  assert.equal(paperGroup.closest<HTMLElement>(".export-sheet__section")?.hidden, true);
  assert.equal(printButton.hidden, true);
});

test("should_render_discrete_pdf_pages_with_navigation_and_clear_on_format_switch", async () => {
  const sheetElement = document.createElement("section");
  sheetElement.hidden = true;
  document.body.appendChild(sheetElement);
  let renderCalls = 0;
  const environment: ExportEnvironment = {
    sheetElement,
    printedPaper: LETTER_PAPER,
    conversationTitle: () => "Story",
    assistantName: () => "Astro",
    exportableMessages: () => [exportableMessage("a1", false, "Once upon a time.")],
    loadPicture: async () => null,
    drawDiagramForPaper: async () => null,
    saveDocument: async () => ({ outcome: "cancelled" }),
    renderPdfPreview: async () => {
      renderCalls += 1;
      return { pageCount: 3, pages: ["data:image/jpeg;base64,AA==", "data:image/jpeg;base64,BB==", "data:image/jpeg;base64,CC=="] };
    },
    pickMessages: async () => null,
    rememberedChoices: () => null,
    rememberChoices: () => undefined,
    announceSaved: () => undefined,
  };
  const sheet = new ExportSheet(environment, async () => null);
  sheet.open({ kind: "wholeChat" });
  await waitFor(() => !sheetElement.querySelector<HTMLElement>('[data-testid="export-pdf-pages"]')?.hidden, "PDF pages shown");
  assert.equal(renderCalls, 1);
  assert.equal(sheetElement.querySelectorAll(".export-sheet__pdf-sheet").length, 3);
  assert.equal(sheetElement.querySelector('[data-testid="export-page-count"]')?.textContent, "Page 1 of 3");
  const prev = sheetElement.querySelector<HTMLButtonElement>('[data-testid="export-page-prev"]')!;
  const next = sheetElement.querySelector<HTMLButtonElement>('[data-testid="export-page-next"]')!;
  assert.equal(prev.disabled, true);
  assert.equal(next.disabled, false);

  click(next);
  assert.equal(sheetElement.querySelector('[data-testid="export-page-count"]')?.textContent, "Page 2 of 3");
  assert.equal(prev.disabled, false);

  // Switching to Web page clears stacked PDF pages and updates page label.
  click(sheetElement.querySelector('[data-testid="export-format-html"]')!);
  await waitFor(() => sheetElement.querySelector<HTMLElement>('[data-testid="export-pdf-pages"]')?.hidden === true, "PDF pages hidden");
  assert.equal(sheetElement.querySelector('[data-testid="export-page-count"]')?.textContent, "One page that scrolls");
  assert.equal(prev.hidden, true);
  assert.equal(next.hidden, true);
});
