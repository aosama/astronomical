import assert from "node:assert/strict";
import { test } from "node:test";
import type { ConversationTool, ToolOutput } from "../src/agent/ConversationTool";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";
import { astroInstructions } from "../src/astro/AstroRole";
import {
  INSPECT_CANVAS_TOOL_NAME,
  INSPECT_PRINT_PREVIEW_TOOL_NAME,
  documentInspectionTools,
} from "../src/documents/DocumentInspectionTools";
import type { CanvasScrollElement, DocumentInspectionDependencies } from "../src/documents/DocumentInspectionTools";
import { DocumentStore } from "../src/documents/DocumentStore";
import { ExportFormat } from "../src/export/ExportFormat";
import type { ExportPaperPreset } from "../src/export/PaperSize";
import { LETTER_PAPER } from "../src/export/PaperSize";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import type { SessionStoreAdapter } from "../src/preview/handleSessionCall";

const VISION_CONTEXT = { conversationID: "conv-1", modelID: "qwen-vision" };
const TEXT_CONTEXT = { conversationID: "conv-1", modelID: "qwen-text" };

function toolByName(tools: readonly ConversationTool[], name: string): ConversationTool {
  const matchedTool = tools.find((candidate) => candidate.name === name);
  assert.ok(matchedTool, `expected tool ${name}`);
  return matchedTool;
}

function makeStore(): DocumentStore {
  let nextID = 1;
  return new DocumentStore({
    createIdentifier: () => `33333333-3333-4333-8333-33333333330${nextID++}`,
    now: () => "2026-12-17T00:00:00.000Z",
  });
}

function makeHarness(overrides: Partial<DocumentInspectionDependencies> = {}) {
  const documentStore = overrides.documentStore ?? makeStore();
  const capturedRects: Array<{ x: number; y: number; width: number; height: number }> = [];
  const requestedPages: Array<{ page: number; html: string | null; widthPoints?: number; heightPoints?: number }> = [];
  const builtPapers: Array<ExportPaperPreset | undefined> = [];
  const scroller: CanvasScrollElement = { scrollTop: 180, scrollHeight: 1400, clientHeight: 400, hidden: false };
  const deps: DocumentInspectionDependencies = {
    documentStore,
    imageDescriber: {
      textInsteadOfPicture: async (picture, modelID, question) =>
        modelID === "qwen-vision" ? null : `What helper-vl sees in ${picture.placeName}: ${question}`,
    },
    defaultPaper: () => LETTER_PAPER,
    savedPaperPreset: () => undefined,
    buildDocumentPrintRequest: async (targetDocument, paperSize) => {
      builtPapers.push(paperSize);
      return {
        format: ExportFormat.PDF,
        suggestedName: targetDocument.title,
        html: `<html><body>${targetDocument.content}</body></html>`,
        base64: null,
        paperWidthPoints: paperSize === "a5" ? 419.76 : paperSize === "statement" ? 396 : 612,
        paperHeightPoints: paperSize === "a5" ? 595.44 : paperSize === "statement" ? 612 : 792,
      };
    },
    renderPdfPreview: async (previewRequest, page) => {
      requestedPages.push({
        page,
        html: previewRequest.html,
        widthPoints: previewRequest.paperWidthPoints,
        heightPoints: previewRequest.paperHeightPoints,
      });
      if (page > 5) {
        return { pageCount: 5, pages: [] };
      }
      return { pageCount: 5, pages: ["data:image/jpeg;base64,/9j/PAGEBYTES=="] };
    },
    captureCanvasRect: async (rect) => {
      capturedRects.push(rect);
      return { base64: "/9j/CANVASBYTES==", mimeType: "image/jpeg", width: 900, height: 1100 };
    },
    waitForPaint: async () => undefined,
    queryCanvasElements: () => ({
      body: { getBoundingClientRect: () => ({ x: 520, y: 64, width: 480, height: 640 }) },
      scroller,
    }),
    ...overrides,
  };
  return { deps, documentStore, scroller, capturedRects, requestedPages, builtPapers, tools: documentInspectionTools(deps) };
}

test("should_capture_canvas_image_for_vision_model_and_restore_scroll_position", async () => {
  const harness = makeHarness();
  const created = harness.documentStore.createDocument("Field Guide", "# Birds\n\nLong text", "assistant", "markdown", null, "edit");
  let observedScrollDuringCapture = -1;
  harness.deps.captureCanvasRect = async (rect) => {
    observedScrollDuringCapture = harness.scroller.scrollTop;
    harness.capturedRects.push(rect);
    return { base64: "/9j/CANVAS==", mimeType: "image/jpeg", width: 960, height: 1280 };
  };
  const inspectCanvas = toolByName(documentInspectionTools(harness.deps), INSPECT_CANVAS_TOOL_NAME);
  assert.equal(inspectCanvas.needsUserAttention, true);

  const output = (await inspectCanvas.execute({ scroll_percent: 50 }, new AbortController().signal, VISION_CONTEXT)) as ToolOutput;
  assert.equal(harness.documentStore.snapshot().mode, "preview");
  assert.equal(harness.documentStore.snapshot().activeDocument?.id, created.id);
  assert.equal(observedScrollDuringCapture, 500);
  assert.equal(harness.scroller.scrollTop, 180);
  assert.deepEqual(harness.capturedRects, [{ x: 520, y: 64, width: 480, height: 640 }]);
  assert.deepEqual(output.imageForModel, { base64: "/9j/CANVAS==", mimeType: "image/jpeg" });
  assert.match(output.text, /Field Guide.*50% scroll.*960×1280 px/);
});

test("should_route_canvas_snapshot_through_image_describer_for_text_only_model_and_clamp_scroll", async () => {
  const harness = makeHarness();
  harness.documentStore.createDocument("Notes", "Hello");
  let observedScroll = -1;
  const tools = documentInspectionTools({
    ...harness.deps,
    captureCanvasRect: async () => {
      observedScroll = harness.scroller.scrollTop;
      return { base64: "/9j/ABC==", mimeType: "image/jpeg", width: 400, height: 500 };
    },
  });
  const inspectCanvas = toolByName(tools, INSPECT_CANVAS_TOOL_NAME);

  const output = await inspectCanvas.execute(
    { scroll_percent: 250, question: "Is the footer clipped?" },
    new AbortController().signal,
    TEXT_CONTEXT,
  );
  assert.equal(observedScroll, 1000);
  assert.equal(harness.scroller.scrollTop, 180);
  assert.equal(typeof output, "string");
  assert.match(String(output), /helper-vl sees in canvas view of "Notes": Is the footer clipped\?/);
});

test("should_render_single_print_preview_page_with_paper_size_and_wrap_svg_artifacts", async () => {
  const harness = makeHarness();
  harness.documentStore.createDocument("Story", "Once upon a time");
  const svgDoc = harness.documentStore.createDocument("Badge", "<svg><circle r='10'/></svg>", "assistant", "svg");
  const inspectPrint = toolByName(harness.tools, INSPECT_PRINT_PREVIEW_TOOL_NAME);

  const storyID = harness.documentStore.listDocuments()[0]?.id;
  const storyOutput = (await inspectPrint.execute(
    { document_id: storyID, page: 2, paper_size: "a5" },
    new AbortController().signal,
    VISION_CONTEXT,
  )) as ToolOutput;
  assert.deepEqual(harness.builtPapers, ["a5"]);
  assert.equal(harness.requestedPages[0]?.page, 2);
  assert.equal(harness.requestedPages[0]?.widthPoints, 419.76);
  assert.deepEqual(storyOutput.imageForModel, { base64: "/9j/PAGEBYTES==", mimeType: "image/jpeg" });
  assert.match(storyOutput.text, /Page 2 of 5 \(A5\)/);

  const svgOutput = (await inspectPrint.execute(
    { document_id: svgDoc.id, paper_size: "statement" },
    new AbortController().signal,
    VISION_CONTEXT,
  )) as ToolOutput;
  assert.equal(harness.builtPapers.length, 1);
  assert.match(harness.requestedPages[1]?.html ?? "", /<!DOCTYPE html>.*<svg><circle r='10'\/><\/svg>/);
  assert.equal(harness.requestedPages[1]?.widthPoints, 396);
  assert.equal(harness.requestedPages[1]?.heightPoints, 612);
  assert.match(svgOutput.text, /Statement \(Half Letter\)/);

  const bookletOutput = (await inspectPrint.execute(
    { document_id: storyID, page: 1, paper_size: "booklet" },
    new AbortController().signal,
    VISION_CONTEXT,
  )) as ToolOutput;
  assert.match(bookletOutput.text, /Booklet \(Letter fold\)/);
});

test("should_reject_invalid_inspection_arguments_and_handle_out_of_range_or_unavailable_preview", async () => {
  const harness = makeHarness();
  const inspectCanvas = toolByName(harness.tools, INSPECT_CANVAS_TOOL_NAME);
  const inspectPrint = toolByName(harness.tools, INSPECT_PRINT_PREVIEW_TOOL_NAME);

  await assert.rejects(() => inspectCanvas.execute({}, new AbortController().signal, VISION_CONTEXT), /no active document/i);
  await assert.rejects(() => inspectPrint.execute({ document_id: "missing-id" }, new AbortController().signal, VISION_CONTEXT), /No document found/);

  harness.documentStore.createDocument("Spec", "Body");
  await assert.rejects(() => inspectPrint.execute({ page: 0 }, new AbortController().signal, VISION_CONTEXT), /positive integer/);
  await assert.rejects(() => inspectPrint.execute({ page: 1.5 }, new AbortController().signal, VISION_CONTEXT), /positive integer/);
  await assert.rejects(() => inspectPrint.execute({ paper_size: "a4" }, new AbortController().signal, VISION_CONTEXT), /letter, booklet, a5, statement, legal/);
  await assert.rejects(() => inspectCanvas.execute({ scroll_percent: Number.NaN }, new AbortController().signal, VISION_CONTEXT), /scroll_percent/);

  const aborted = new AbortController();
  aborted.abort();
  await assert.rejects(() => inspectCanvas.execute({}, aborted.signal, VISION_CONTEXT), /stopped/i);
  await assert.rejects(() => inspectPrint.execute({}, aborted.signal, VISION_CONTEXT), /stopped/i);

  const outOfRange = await inspectPrint.execute({ page: 99 }, new AbortController().signal, VISION_CONTEXT);
  assert.match(String(outOfRange), /Page 99 does not exist.*"Spec" has 5 pages/);

  const unavailableTools = documentInspectionTools({
    ...harness.deps,
    captureCanvasRect: async () => null,
    renderPdfPreview: async () => null,
  });
  assert.match(String(await toolByName(unavailableTools, INSPECT_CANVAS_TOOL_NAME).execute({}, new AbortController().signal, VISION_CONTEXT)), /only available in the macOS app/);
  assert.match(String(await toolByName(unavailableTools, INSPECT_PRINT_PREVIEW_TOOL_NAME).execute({}, new AbortController().signal, VISION_CONTEXT)), /only available in the macOS app/);
});

test("should_advertise_inspection_tools_in_astro_instructions_and_return_null_in_preview_shim", () => {
  assert.doesNotMatch(astroInstructions(["get_current_time"]), new RegExp(INSPECT_CANVAS_TOOL_NAME));
  const withInspection = astroInstructions(["get_current_time", INSPECT_CANVAS_TOOL_NAME, INSPECT_PRINT_PREVIEW_TOOL_NAME]);
  assert.match(withInspection, new RegExp(INSPECT_CANVAS_TOOL_NAME));
  assert.match(withInspection, new RegExp(INSPECT_PRINT_PREVIEW_TOOL_NAME));

  const dummyAdapter = {} as SessionStoreAdapter;
  assert.equal(handleSessionCall(SessionBridgeOp.CAPTURE_CANVAS_RECT, { x: 0, y: 0, width: 100, height: 100 }, dummyAdapter), null);
});
