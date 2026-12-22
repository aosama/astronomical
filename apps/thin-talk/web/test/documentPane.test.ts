import assert from "node:assert/strict";
import { test } from "node:test";
import { installDom } from "./support/dom";
import { SANITIZE_OPTIONS, TrustBoundary } from "../src/transcript/TrustBoundary";
import { MathPipeline } from "../src/transcript/MathPipeline";
import { DiagramPipeline } from "../src/transcript/DiagramPipeline";
import { Renderer } from "../src/transcript/Renderer";
import { DocumentStore } from "../src/documents/DocumentStore";
import { DocumentPaneView } from "../src/documents/DocumentPaneView";
import { DocumentPaneResizer } from "../src/documents/DocumentPaneResizer";
import { speakableDocumentText } from "../src/documents/DocumentSpeakButton";
import { SpeakPhase } from "../src/speech/SpeakPhase";
import { documentSpeakMessageID } from "../src/speech/SpeechController";
import { TranscriptMessage } from "../src/transcript/TranscriptMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { TranscriptView } from "../src/transcript/TranscriptView";
import { MIN_DOCUMENT_PANE_WIDTH_PIXELS } from "../src/chat/SessionPreferences";
import { ExportLauncher } from "../src/export/ExportLauncher";
import { createExportFeature } from "../src/export/exportEntry";
import { ExportContentBuilder } from "../src/export/ExportContentBuilder";
import { ExportFormat } from "../src/export/ExportFormat";
import { DEFAULT_EXPORT_TYPOGRAPHY } from "../src/export/ExportTypography";
import type { ExportEnvironment } from "../src/export/ExportEnvironment";
import type { ExportScope } from "../src/export/ExportOptions";

function makeRenderer(): Renderer {
  const trust = new TrustBoundary();
  return new Renderer({ trust, math: new MathPipeline(trust), diagrams: new DiagramPipeline() });
}

test("should_render_sanitized_markdown_toggle_edit_mode_and_fire_actions", () => {
  installDom();
  const container = document.getElementById("canvas-pane") as HTMLElement;
  const renderer = makeRenderer();
  const store = new DocumentStore({
    createIdentifier: () => "33333333-3333-4333-8333-333333333333",
    now: () => "2026-12-17T00:00:00.000Z",
  });
  const copied: string[] = [];
  const exported: Array<{ title: string; text: string }> = [];
  const openedLinks: string[] = [];

  const view = new DocumentPaneView({
    container,
    renderer,
    callbacks: {
      onSelectDocument: (id) => store.openDocument(id),
      onSetMode: (mode) => store.setMode(mode),
      onEditContent: (id, content) => store.editDocumentByUser(id, content),
      onFlushEdits: () => store.flushEdits(),
      onRename: (id, title) => store.renameDocument(id, title),
      onCopyMarkdown: (markdown) => copied.push(markdown),
      onExport: (title, body) => exported.push({ title, text: body.textContent ?? "" }),
      onOpenExternal: (href) => openedLinks.push(href),
      onClose: () => store.closePane(),
    },
  });
  store.subscribe((snapshot) => view.render(snapshot));

  view.render(store.snapshot());
  assert.equal(container.hidden, true);

  store.createDocument("Report", "# Heading\n\nVisit [site](https://example.com).");
  assert.equal(container.hidden, false);
  const preview = document.getElementById("canvas-doc-preview") as HTMLElement;
  assert.ok(Array.isArray(SANITIZE_OPTIONS.FORBID_TAGS) && SANITIZE_OPTIONS.FORBID_TAGS.includes("script"));
  assert.match(preview.textContent ?? "", /Heading/);

  const link = preview.querySelector("a");
  assert.equal(link !== null, true, "expected rendered anchor");
  link!.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true }));
  assert.deepEqual(openedLinks, ["https://example.com"]);

  // Toggle to Edit mode, modify text, then export directly from Edit mode.
  (document.getElementById("canvas-doc-mode-edit") as HTMLButtonElement).click();
  const editor = document.getElementById("canvas-doc-editor") as HTMLTextAreaElement;
  assert.equal(editor.hidden, false);
  assert.equal(preview.hidden, true);
  editor.value = "# Updated\n\nFresh content.";
  editor.dispatchEvent(new window.Event("input", { bubbles: true }));

  (document.getElementById("canvas-doc-copy") as HTMLButtonElement).click();
  assert.deepEqual(copied, ["# Updated\n\nFresh content."]);

  (document.getElementById("canvas-doc-export") as HTMLButtonElement).click();
  assert.equal(exported.length, 1);
  assert.equal(exported[0]?.title, "Report");
  assert.match(exported[0]?.text ?? "", /Fresh content/);

  assert.match(document.getElementById("canvas-doc-status")?.textContent ?? "", /Edited by you/);

  (document.getElementById("canvas-doc-close") as HTMLButtonElement).click();
  assert.equal(container.hidden, true);
});

test("should_fire_onSpeak_and_reflect_speech_phase_in_the_document_toolbar", () => {
  installDom();
  const container = document.getElementById("canvas-pane") as HTMLElement;
  const spokenTitles: string[] = [];
  let stopCount = 0;
  let counter = 0;
  const store = new DocumentStore({
    createIdentifier: () => `55555555-5555-4555-8555-00000000000${++counter}`,
  });
  const view = new DocumentPaneView({
    container,
    renderer: makeRenderer(),
    callbacks: {
      onSelectDocument: (id) => store.openDocument(id),
      onSetMode: (mode) => store.setMode(mode),
      onEditContent: (id, content) => store.editDocumentByUser(id, content),
      onFlushEdits: () => store.flushEdits(),
      onRename: (id, title) => store.renameDocument(id, title),
      onCopyMarkdown: () => undefined,
      onSpeak: (activeDocument) => spokenTitles.push(activeDocument.title),
      onStopSpeak: () => { stopCount += 1; },
      onExport: () => undefined,
      onOpenExternal: () => undefined,
      onClose: () => store.closePane(),
    },
  });
  store.subscribe((snapshot) => view.render(snapshot));
  const firstDoc = store.createDocument("Release notes", "Some spoken text.");
  const speakButton = document.getElementById("canvas-doc-speak") as HTMLButtonElement;
  const stopButton = document.getElementById("canvas-doc-speak-stop") as HTMLButtonElement;
  speakButton.click();
  assert.deepEqual(spokenTitles, ["Release notes"]);
  view.showSpeechState(
    { messageID: documentSpeakMessageID(firstDoc.id), phase: SpeakPhase.PLAYING, currentPieceIndex: 0, pieceCount: 2 },
    false,
  );
  assert.equal(speakButton.dataset.speakPhase, SpeakPhase.PLAYING);
  assert.equal(speakButton.getAttribute("aria-label"), "Pause reading");
  assert.equal(speakButton.style.getPropertyValue("--speak-progress"), "50%");
  assert.equal(stopButton.hidden, false);
  stopButton.click();
  assert.equal(stopCount, 1);

  view.showSpeechState(
    { messageID: documentSpeakMessageID(firstDoc.id), phase: SpeakPhase.PAUSED, currentPieceIndex: 0, pieceCount: 2 },
    false,
  );
  assert.equal(speakButton.dataset.speakPhase, SpeakPhase.PAUSED);
  assert.equal(speakButton.getAttribute("aria-label"), "Resume reading");

  // Switching tabs while firstDoc is playing resets the toolbar for the newly active tab.
  const secondDoc = store.createDocument("Second note", "Another note.");
  assert.equal(store.snapshot().activeDocument?.id, secondDoc.id);
  assert.equal(speakButton.dataset.speakPhase, SpeakPhase.RESTING);
  assert.equal(stopButton.hidden, true);
  assert.equal(speakButton.disabled, false);

  // Switching to a code or SVG document disables Speak; HTML strips scripts, styles, and tags.
  const codeDoc = store.createDocument("Script", "const x = 1;", "assistant", "code");
  assert.equal(speakButton.disabled, true);
  const svgDoc = store.createDocument("Diagram", "<svg><circle/></svg>", "assistant", "svg");
  assert.equal(speakButton.disabled, true);
  const htmlDoc = store.createDocument("Page", "<style>p{color:red}</style><script>alert(1)</script><h1>Hello</h1><p>World</p>", "assistant", "html");
  assert.equal(speakableDocumentText(htmlDoc), "Hello World");
  assert.equal(speakableDocumentText(codeDoc), "");
  assert.equal(speakableDocumentText(svgDoc), "");
});

test("should_show_switcher_for_multiple_documents_and_allow_renaming", () => {
  installDom();
  const container = document.getElementById("canvas-pane") as HTMLElement;
  let counter = 0;
  const store = new DocumentStore({
    createIdentifier: () => `44444444-4444-4444-8444-00000000000${++counter}`,
  });
  const view = new DocumentPaneView({
    container,
    renderer: makeRenderer(),
    callbacks: {
      onSelectDocument: (id) => store.openDocument(id),
      onSetMode: (mode) => store.setMode(mode),
      onEditContent: (id, content) => store.editDocumentByUser(id, content),
      onFlushEdits: () => store.flushEdits(),
      onRename: (id, title) => store.renameDocument(id, title),
      onCopyMarkdown: () => undefined,
      onExport: () => undefined,
      onOpenExternal: () => undefined,
      onClose: () => store.closePane(),
    },
  });
  store.subscribe((snapshot) => view.render(snapshot));

  const first = store.createDocument("Doc One", "First");
  const switcher = document.getElementById("canvas-doc-switcher") as HTMLSelectElement;
  assert.equal(switcher.hidden, true);

  store.createDocument("Doc Two", "Second");
  assert.equal(switcher.hidden, false);
  assert.equal(switcher.options.length, 2);

  const tabs = [...document.querySelectorAll<HTMLButtonElement>('#canvas-doc-tabs [role="tab"]')];
  assert.equal(tabs.length, 2);
  assert.equal(tabs[0]?.getAttribute("aria-selected"), "false");
  assert.equal(tabs[1]?.getAttribute("aria-selected"), "true");
  tabs[0]?.click();
  assert.equal(store.snapshot().activeDocument?.id, first.id);

  const refreshedTabs = [...document.querySelectorAll<HTMLButtonElement>('#canvas-doc-tabs [role="tab"]')];
  refreshedTabs[0]?.focus();
  refreshedTabs[0]?.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
  assert.equal(document.activeElement, refreshedTabs[1]);
  refreshedTabs[1]?.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Home", bubbles: true }));
  assert.equal(document.activeElement, refreshedTabs[0]);

  switcher.value = first.id;
  switcher.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.equal(store.snapshot().activeDocument?.id, first.id);

  const titleInput = document.getElementById("canvas-doc-title") as HTMLInputElement;
  titleInput.value = "  Renamed One  ";
  titleInput.dispatchEvent(new window.Event("blur"));
  assert.equal(store.findDocument(first.id)?.title, "Renamed One");
});

test("should_resize_document_pane_and_reset_on_double_click", () => {
  installDom();
  Object.defineProperty(window, "innerWidth", { value: 1400, configurable: true });
  const container = document.getElementById("canvas-pane") as HTMLElement;
  container.getBoundingClientRect = () =>
    ({ left: 900, right: 1400, top: 0, bottom: 800, width: 500, height: 800, x: 900, y: 0, toJSON: () => ({}) }) as DOMRect;
  const reportedWidths: Array<number | null> = [];
  const resizer = new DocumentPaneResizer({
    paneElement: container,
    onResizeEnd: (width) => reportedWidths.push(width),
  });
  const handle = document.getElementById("canvas-pane-resize-handle") as HTMLElement;

  // Dragging too far right clamps to MIN_DOCUMENT_PANE_WIDTH_PIXELS.
  handle.dispatchEvent(new window.PointerEvent("pointerdown", { button: 0, clientX: 900, pointerId: 1, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointermove", { clientX: 1350, pointerId: 1, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointerup", { clientX: 1350, pointerId: 1, bubbles: true }));
  assert.deepEqual(reportedWidths, [MIN_DOCUMENT_PANE_WIDTH_PIXELS]);

  handle.dispatchEvent(new window.MouseEvent("dblclick", { bubbles: true }));
  assert.deepEqual(reportedWidths, [MIN_DOCUMENT_PANE_WIDTH_PIXELS, null]);

  // Right-click and click-without-drag must be ignored.
  handle.dispatchEvent(new window.PointerEvent("pointerdown", { button: 2, clientX: 900, pointerId: 2, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointermove", { clientX: 1100, pointerId: 2, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointerup", { clientX: 1100, pointerId: 2, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointerdown", { button: 0, clientX: 900, pointerId: 3, bubbles: true }));
  handle.dispatchEvent(new window.PointerEvent("pointerup", { clientX: 900, pointerId: 3, bubbles: true }));
  assert.deepEqual(reportedWidths, [MIN_DOCUMENT_PANE_WIDTH_PIXELS, null]);

  resizer.applyWidth(null);
  assert.equal(document.documentElement.style.getPropertyValue("--document-pane-width"), "");
});

test("should_render_clickable_document_card_in_transcript", () => {
  installDom();
  const openedIDs: string[] = [];
  const transcript = new TranscriptView({
    transcript: document.getElementById("transcript") as HTMLElement,
    emptyState: document.getElementById("empty-state") as HTMLElement,
    renderer: makeRenderer(),
    onAction: (action) => {
      if (action.kind === "openDocument") {
        openedIDs.push(action.detail);
      }
    },
    onError: (detail) => {
      throw new Error(detail);
    },
  });
  const docID = "55555555-5555-4555-8555-555555555555";
  transcript.render({
    messages: [
      new TranscriptMessage({
        id: "m1",
        role: ChatRole.ASSISTANT,
        markdown: "I wrote the spec for you.",
        reasoning: "",
        state: ChatMessageState.COMPLETE,
        toolSteps: [
          new ToolStep({
            toolCallID: "call-doc",
            toolName: "create_document",
            label: "Write document",
            argumentsJSON: "{}",
            resultText: "Created",
            state: ToolStepState.SUCCEEDED,
            documentID: docID,
            documentTitle: "Architecture Spec",
          }),
          new ToolStep({
            toolCallID: "call-doc-running",
            toolName: "create_document",
            label: "Write document",
            argumentsJSON: "{}",
            resultText: "",
            state: ToolStepState.RUNNING,
            documentID: docID,
            documentTitle: "Pending",
          }),
          new ToolStep({
            toolCallID: "call-doc-failed",
            toolName: "create_document",
            label: "Write document",
            argumentsJSON: "{}",
            resultText: "Error",
            state: ToolStepState.FAILED,
            documentID: docID,
            documentTitle: "Failed",
          }),
        ],
      }),
    ],
    notice: null,
  });
  transcript.flushPendingRender();

  const card = document.querySelector<HTMLButtonElement>('[data-testid="document-card:call-doc"]');
  assert.ok(card);
  assert.match(card.textContent ?? "", /Architecture Spec/);
  card.click();
  assert.deepEqual(openedIDs, [docID]);
  assert.equal(document.querySelector('[data-testid="document-card:call-doc-running"]'), null);
  assert.equal(document.querySelector('[data-testid="document-card:call-doc-failed"]'), null);
});

test("should_open_export_sheet_with_cloned_canvas_document_body", async () => {
  installDom();
  let capturedEnvironment: ExportEnvironment | null = null;
  let capturedScope: ExportScope | null = null;
  const launcher = new ExportLauncher({
    sheetElement: document.getElementById("export-sheet") as HTMLElement,
    printedPaper: { widthInches: 8.5, heightInches: 11 },
    controller: { subscribe: () => () => undefined, exportChoices: null, setExportChoices: () => undefined } as never,
    transcript: new TranscriptView({
      transcript: document.getElementById("transcript") as HTMLElement,
      emptyState: document.getElementById("empty-state") as HTMLElement,
      renderer: makeRenderer(),
      onAction: () => undefined,
      onError: () => undefined,
    }),
    bridge: { loadGeneratedImage: async () => null, saveExport: async () => ({ outcome: "cancelled" as const }) } as never,
    picker: { pick: async () => null } as never,
    notice: { show: () => undefined } as never,
    drawDiagramForPaper: async () => null,
    loadExportFeature: async () => ({
      open: (environment, scope) => {
        capturedEnvironment = environment;
        capturedScope = scope;
      },
    }),
  });
  const sourceBody = document.createElement("div");
  sourceBody.innerHTML = "<p>Original body</p>";
  await launcher.openDocument("Release Brief", sourceBody, "Markdown");

  assert.deepEqual(capturedScope, { kind: "canvasDocument" });
  const env = capturedEnvironment as ExportEnvironment | null;
  assert.ok(env);
  assert.equal(env.isCanvasDocumentOnly, true);
  assert.equal(env.conversationTitle(), "Release Brief");
  const firstRead = env.canvasDocument?.();
  assert.ok(firstRead);
  assert.equal(firstRead.title, "Release Brief");
  assert.equal(firstRead.kindLabel, "Markdown");
  // Mutating the exported clone must leave the original body and subsequent reads intact.
  firstRead.renderedBody.textContent = "Mutated";
  assert.equal(sourceBody.textContent, "Original body");
  assert.equal(env.canvasDocument?.()?.renderedBody.textContent, "Original body");
});

test("should_render_html_and_svg_artifacts_in_sandboxed_iframe_and_restore_history", async () => {
  installDom();
  const container = document.getElementById("canvas-pane") as HTMLElement;
  let seq = 0;
  const store = new DocumentStore({ createIdentifier: () => `66666666-6666-4666-8666-00000000000${++seq}` });
  const renderedCalls: Array<{ kind: string; content: string }> = [];
  const view = new DocumentPaneView({
    container,
    renderer: makeRenderer(),
    callbacks: {
      onSelectDocument: (id) => store.openDocument(id),
      onCreateNew: (kind) => store.createDocument("Untitled", "", "user", kind, null, "edit"),
      onChangeKind: (id, kind) => store.updateDocument({ documentID: id, kind, editedBy: "user" }),
      onDelete: (id) => store.deleteDocument(id),
      onRestoreRevision: (id, version) => store.restoreRevision(id, version),
      onSetMode: (mode) => store.setMode(mode),
      onEditContent: (id, content) => store.editDocumentByUser(id, content),
      onFlushEdits: () => store.flushEdits(),
      onRename: (id, title) => store.renameDocument(id, title),
      onCopyMarkdown: () => undefined,
      onExport: () => undefined,
      onRenderArtifact: async (content, kind) => {
        renderedCalls.push({ kind, content });
        return `thintalk-artifact://render/tok-${renderedCalls.length}`;
      },
      onOpenExternal: () => undefined,
      onClose: () => store.closePane(),
    },
  });
  store.subscribe((snapshot) => view.render(snapshot));

  const htmlDoc = store.createDocument("Counter", "<button>0</button>", "assistant", "html");
  await Promise.resolve();
  const frame = document.getElementById("canvas-doc-frame") as HTMLIFrameElement;
  assert.equal(frame.hidden, false);
  assert.equal(frame.getAttribute("sandbox"), "allow-scripts");
  assert.equal(frame.getAttribute("sandbox")?.includes("allow-same-origin"), false);
  assert.equal(frame.src, "thintalk-artifact://render/tok-1");
  assert.equal((document.getElementById("canvas-doc-reload") as HTMLButtonElement).hidden, false);
  assert.equal((document.getElementById("canvas-doc-mode-edit") as HTMLButtonElement).textContent, "Code");

  store.updateDocument({ documentID: htmlDoc.id, kind: "svg", content: "<svg></svg>" });
  await Promise.resolve();
  assert.equal(frame.getAttribute("sandbox"), "");
  assert.equal((document.getElementById("canvas-doc-reload") as HTMLButtonElement).hidden, true);

  const history = document.getElementById("canvas-doc-history") as HTMLSelectElement;
  assert.equal(history.hidden, false);
  history.value = "1";
  history.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.equal(store.findDocument(htmlDoc.id)?.kind, "html");
  assert.equal(store.findDocument(htmlDoc.id)?.version, 3);
});

function makeExportEnvironment(overrides: Partial<ExportEnvironment>): ExportEnvironment {
  return {
    sheetElement: document.getElementById("export-sheet") as HTMLElement,
    printedPaper: { widthInches: 8.5, heightInches: 11 },
    conversationTitle: () => "Chat Title",
    assistantName: () => "Astro",
    exportableMessages: () => [],
    loadPicture: async () => null,
    drawDiagramForPaper: async () => null,
    saveDocument: async () => ({ outcome: "cancelled" }),
    pickMessages: async () => null,
    rememberedChoices: () => null,
    rememberChoices: () => undefined,
    announceSaved: () => undefined,
    ...overrides,
  };
}

test("should_switch_export_sheet_between_canvas_document_and_chat_contexts", () => {
  installDom();
  const exportFeature = createExportFeature();
  const body = document.createElement("div");
  body.innerHTML = "<p>Printer deals</p>";
  const messageBody = document.createElement("div");
  messageBody.innerHTML = "<p>Hello</p>";

  // Canvas-only open (from the canvas pane Export button).
  exportFeature.open(
    makeExportEnvironment({
      isCanvasDocumentOnly: true,
      conversationTitle: () => "Release Brief",
      canvasDocument: () => ({ title: "Release Brief", kindLabel: "Markdown", renderedBody: body.cloneNode(true) as HTMLElement }),
    }),
    { kind: "canvasDocument" },
  );
  const titleEl = document.querySelector<HTMLElement>('[data-testid="export-sheet-title"]');
  const subtitleEl = document.querySelector<HTMLElement>('[data-testid="export-sheet-subtitle"]');
  const scopeGroup = document.querySelector<HTMLElement>('[aria-label="What to export"]');
  const paperEl = document.querySelector<HTMLElement>(".export-sheet__paper");
  assert.equal(titleEl?.textContent, "Export document");
  assert.equal(subtitleEl?.textContent, "Release Brief · Markdown");
  assert.equal(subtitleEl?.hidden, false);
  assert.equal(scopeGroup?.hidden, true);
  assert.ok(paperEl);
  paperEl.scrollTop = 240;

  // Re-open the same cached feature for chat-only export (covers stale environment bug).
  exportFeature.open(
    makeExportEnvironment({
      exportableMessages: () => [
        { messageID: "m1", isQuestion: false, renderedBody: messageBody.cloneNode(true) as HTMLElement, generatedImageNames: [], generatedImageDescriptions: new Map() },
      ],
    }),
    { kind: "wholeChat" },
  );
  assert.equal(titleEl?.textContent, "Export");
  assert.equal(subtitleEl?.hidden, true);
  assert.equal(scopeGroup?.hidden, false);
  assert.equal(document.querySelector<HTMLButtonElement>('[data-testid="export-scope-canvasDocument"]')?.hidden, true);
  assert.equal(document.querySelector<HTMLButtonElement>('[data-testid="export-scope-wholeChat"]')?.getAttribute("aria-checked"), "true");
  assert.equal(paperEl.scrollTop, 0);

  // Re-open from toolbar while a canvas document and chat messages both exist.
  exportFeature.open(
    makeExportEnvironment({
      exportableMessages: () => [
        { messageID: "m1", isQuestion: false, renderedBody: messageBody.cloneNode(true) as HTMLElement, generatedImageNames: [], generatedImageDescriptions: new Map() },
      ],
      canvasDocument: () => ({ title: "Snippet", kindLabel: "Code", renderedBody: body.cloneNode(true) as HTMLElement }),
    }),
    { kind: "canvasDocument" },
  );
  assert.equal(titleEl?.textContent, "Export document");
  assert.equal(subtitleEl?.textContent, "Snippet · Code");
  assert.equal(scopeGroup?.hidden, false);
  assert.equal(document.querySelector<HTMLButtonElement>('[data-testid="export-scope-canvasDocument"]')?.hidden, false);
  assert.equal(document.querySelector<HTMLButtonElement>('[data-testid="export-scope-canvasDocument"]')?.getAttribute("aria-checked"), "true");
});

test("should_deduplicate_matching_canvas_heading_and_default_blank_title", async () => {
  installDom();
  const buildFor = async (title: string, html: string) => {
    const renderedBody = document.createElement("div");
    renderedBody.innerHTML = html;
    const builder = new ExportContentBuilder(
      makeExportEnvironment({ canvasDocument: () => ({ title, kindLabel: "Markdown", renderedBody }) }),
      false,
    );
    return builder.build({
      scope: { kind: "canvasDocument" },
      format: ExportFormat.PDF,
      includesQuestions: false,
      includesPictures: true,
      typography: DEFAULT_EXPORT_TYPOGRAPHY,
    });
  };

  const matching = await buildFor("Printer Deals", "<h1>printer deals</h1><p>Body</p>");
  assert.equal(matching.title, "Printer Deals");
  assert.equal(matching.entries[0]?.body.querySelector("h1"), null);

  const afterHero = await buildFor("Printer Deals", `<p><img src="data:image/png;base64,AA==" alt="Hero"></p><h1>Printer Deals</h1><p>Body</p>`);
  assert.equal(afterHero.entries[0]?.body.querySelector("h1"), null);

  const distinct = await buildFor("Printer Deals", "<h1>Summary</h1><p>Body</p>");
  assert.equal(distinct.entries[0]?.body.querySelector("h1")?.textContent, "Summary");

  const promoted = await buildFor("   ", "<h2>Picked Heading</h2><p>Body</p>");
  assert.equal(promoted.title, "Picked Heading");
  assert.equal(promoted.entries[0]?.body.querySelector("h2"), null);

  const fallback = await buildFor("", "<p>Only text</p>");
  assert.equal(fallback.title, "Document");
});

test("should_inline_embedded_generated_images_when_exporting_canvas_document", async () => {
  installDom();
  const renderedBody = document.createElement("div");
  renderedBody.innerHTML = `<p>Banner</p><img src="thintalk-asset://generated/abc.png" alt="Hero">`;
  const builder = new ExportContentBuilder(
    makeExportEnvironment({
      canvasDocument: () => ({ title: "Post", kindLabel: "Markdown", renderedBody }),
      loadPicture: async (name) => (name === "abc.png" ? { base64: "iVBORw0=", mimeType: "image/png" } : null),
    }),
    false,
  );
  const content = await builder.build({
    scope: { kind: "canvasDocument" },
    format: ExportFormat.WEB_PAGE,
    includesQuestions: false,
    includesPictures: true,
    typography: DEFAULT_EXPORT_TYPOGRAPHY,
  });
  const img = content.entries[0]?.body.querySelector("img");
  assert.equal(img?.getAttribute("src"), "data:image/png;base64,iVBORw0=");
});
