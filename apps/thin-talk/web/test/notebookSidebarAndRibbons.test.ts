import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ChatRole } from "../src/chat/ChatRole";
import { ConversationSkill, sidebarArtifactBadge, skillForToolName } from "../src/agent/ConversationSkill";
import { latestTurnDocumentID, readingCornerFollowUpChipsHtml, summarizeToolSteps } from "../src/transcript/CraftRibbon";
import { ExportLauncher } from "../src/export/ExportLauncher";
import { ExportFormat } from "../src/export/ExportFormat";
import type { ExportEnvironment, ExportScope } from "../src/export/ExportFeature";
import { DiagramPipeline } from "../src/transcript/DiagramPipeline";
import { MathPipeline } from "../src/transcript/MathPipeline";
import { Renderer } from "../src/transcript/Renderer";
import { TrustBoundary } from "../src/transcript/TrustBoundary";
import { SessionDocument } from "../src/chat/SessionDocument";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import type { TranscriptAction } from "../src/transcript/TranscriptAction";
import { TranscriptMessage } from "../src/transcript/TranscriptMessage";
import { TranscriptView } from "../src/transcript/TranscriptView";
import { homeIdeasFor, homeIdeasForDeskMode, homePromptForDeskMode } from "../src/astro/AstroLines";
import { CanvasDocument } from "../src/documents/CanvasDocument";
import { applySpeechToButtons } from "../src/speech/SpeakButtonSync";
import { SpeakPhase } from "../src/speech/SpeakPhase";
import { installDom, waitFor } from "./support/dom";
import { bootJourney, MET_ASTRO_PROFILE } from "./support/journey";

function step(toolCallID: string, toolName: string, overrides: Partial<{ state: ToolStepState; documentID: string | null; documentTitle: string | null }> = {}): ToolStep {
  return new ToolStep({
    toolCallID,
    toolName,
    label: toolName,
    argumentsJSON: "{}",
    resultText: "ok",
    state: overrides.state ?? ToolStepState.SUCCEEDED,
    documentID: overrides.documentID ?? null,
    documentTitle: overrides.documentTitle ?? null,
  });
}

function makeRenderer(): Renderer {
  const trust = new TrustBoundary();
  return new Renderer({ trust, math: new MathPipeline(trust), diagrams: new DiagramPipeline() });
}

test("should_map_conversation_skills_to_subtle_sidebar_artifact_badges_and_skip_plain_chats", () => {
  assert.deepEqual(sidebarArtifactBadge(ConversationSkill.DOCUMENT), { kind: "book", label: "Book" });
  assert.deepEqual(sidebarArtifactBadge(ConversationSkill.PICTURES), { kind: "art", label: "Art" });
  assert.deepEqual(sidebarArtifactBadge(ConversationSkill.CODE), { kind: "code", label: "Code" });
  assert.deepEqual(sidebarArtifactBadge(ConversationSkill.WEB), { kind: "web", label: "Web" });
  for (const plainSkill of [ConversationSkill.CHAT, ConversationSkill.LOOK, ConversationSkill.READ, ConversationSkill.SEARCH, ConversationSkill.MATHS]) {
    assert.equal(sidebarArtifactBadge(plainSkill), null);
  }
  assert.equal(skillForToolName("create_document"), ConversationSkill.DOCUMENT);
  assert.equal(skillForToolName("read"), ConversationSkill.READ);
  assert.equal(skillForToolName("bash"), ConversationSkill.CODE);
  assert.equal(skillForToolName("write"), ConversationSkill.CODE);
  assert.equal(skillForToolName("fetch"), ConversationSkill.WEB);
  assert.equal(skillForToolName("browser_open"), ConversationSkill.WEB);
  assert.equal(skillForToolName("browser_read"), ConversationSkill.WEB);
  assert.equal(skillForToolName("unknown_tool"), null);

  // Canvas documents prioritize the "document" skill ("Book" badge) even when
  // images were also generated inside the same conversation.
  const docSession = new SessionDocument({
    id: "sess-book",
    title: "Quiet Hours",
    createdAt: "2026-12-21T10:00:00Z",
    updatedAt: "2026-12-21T10:05:00Z",
    messages: [new ChatMessage({ id: "a1", role: ChatRole.ASSISTANT, content: "Painted!", state: ChatMessageState.COMPLETE, toolSteps: [step("img-1", "generate_image")] })],
    documents: [new CanvasDocument({ id: "doc-1", title: "The Quiet Hours", kind: "markdown", content: "# Story", createdAt: "2026-12-21T10:00:00Z", updatedAt: "2026-12-21T10:05:00Z" })],
  });
  assert.equal((docSession.toPlain() as Record<string, unknown>)["skill"], ConversationSkill.DOCUMENT);
});

test("should_strip_conversational_lead_ins_from_auto_titles_while_preserving_short_or_empty_prompts", () => {
  const titleFor = (prompt: string) =>
    SessionDocument.titleFromFirstUserMessage([new ChatMessage({ id: "u1", role: ChatRole.USER, content: prompt, state: ChatMessageState.COMPLETE })]);

  assert.equal(titleFor("can you create a space adventure story for third graders"), "Create a space adventure story for third graders");
  assert.equal(titleFor("Hey Astro, draw a cosy reading nook"), "Draw a cosy reading nook");
  assert.equal(titleFor("Could you please help me plan fractions lesson"), "Plan fractions lesson");
  assert.equal(titleFor("I want you to build a quiet hours booklet"), "Build a quiet hours booklet");
  assert.equal(titleFor("MLX KV cache audit"), "MLX KV cache audit");
  // Boundary & negative cases: short remainder keeps original words; empty stays empty; >48 chars truncates cleanly.
  assert.equal(titleFor("can you hi"), "Can you hi");
  assert.equal(titleFor("   "), "");
  assert.equal(SessionDocument.titleFromFirstUserMessage([]), "");
  const longTitle = titleFor("please write a very thorough illustrated natural history guide for coastal tidepools");
  assert.equal(longTitle.endsWith("…"), true);
  assert.equal(longTitle.length, 49);
});

test("should_summarize_tool_steps_into_human_craft_narratives_for_running_completed_and_empty_runs", () => {
  assert.equal(summarizeToolSteps([]), "");
  assert.equal(summarizeToolSteps([step("c1", "generate_image", { state: ToolStepState.RUNNING })]), "Astro is painting a picture…");
  assert.equal(summarizeToolSteps([step("c1", "create_document", { state: ToolStepState.RUNNING })]), "Astro is drafting your document…");
  assert.equal(summarizeToolSteps([step("c1", "inspect_print_preview", { state: ToolStepState.RUNNING })]), "Astro is checking the layout…");
  assert.equal(summarizeToolSteps([step("c1", "mystery_tool", { state: ToolStepState.RUNNING })]), "Astro is working…");

  const storySteps = [
    step("p1", "generate_image"),
    step("p2", "generate_image"),
    step("p3", "generate_image"),
    step("p4", "generate_image"),
    step("i1", "inspect_canvas"),
  ];
  assert.equal(summarizeToolSteps(storySteps), "Astro painted 4 pictures and checked the layout");
  assert.equal(
    summarizeToolSteps([step("d1", "create_document", { documentID: "doc-1" }), step("d2", "update_document", { documentID: "doc-1" })]),
    "Astro drafted your document and refined it",
  );
  assert.equal(summarizeToolSteps([step("r1", "read")]), "Astro read your file");
  assert.equal(summarizeToolSteps([step("r1", "read", { state: ToolStepState.RUNNING })]), "Astro is reading your file…");
  assert.equal(summarizeToolSteps([step("b1", "bash")]), "Astro ran your folder tools");
  assert.equal(summarizeToolSteps([step("f1", "fetch")]), "Astro checked the web");
  assert.equal(summarizeToolSteps([step("i1", "inspect_document_canvas")]), "Astro checked the layout");
  assert.equal(summarizeToolSteps([step("x1", "custom_a"), step("x2", "custom_b")]), "Astro completed 2 steps");
  assert.equal(summarizeToolSteps([step("p1", "generate_image")], "Assistant"), "Assistant painted a picture");

  // latestTurnDocumentID ignores running or failed document calls.
  const okDocID = "11111111-1111-4111-8111-111111111111";
  const failDocID = "22222222-2222-4222-8222-222222222222";
  const runDocID = "33333333-3333-4333-8333-333333333333";
  assert.equal(
    latestTurnDocumentID([
      step("d1", "create_document", { documentID: okDocID, state: ToolStepState.SUCCEEDED }),
      step("d2", "update_document", { documentID: failDocID, state: ToolStepState.FAILED }),
      step("d3", "update_document", { documentID: runDocID, state: ToolStepState.RUNNING }),
    ]),
    okDocID,
  );
  assert.equal(latestTurnDocumentID([step("p1", "generate_image")]), null);
});

test("should_wrap_tool_steps_in_a_collapsible_craft_ribbon_outside_studio_while_keeping_cards_outside", () => {
  installDom();
  const dispatched: TranscriptAction[] = [];
  const renderer = makeRenderer();
  const transcript = new TranscriptView({
    transcript: document.getElementById("transcript") as HTMLElement,
    emptyState: document.getElementById("empty-state") as HTMLElement,
    renderer,
    onAction: (action) => dispatched.push(action),
    onError: (detail) => {
      throw new Error(detail);
    },
  });
  const quietDocID = "44444444-4444-4444-8444-444444444444";
  const docStep = step("call-doc", "create_document", { documentID: quietDocID, documentTitle: "The Quiet Hours" });
  const renderSnapshot = (markdown: string) => {
    transcript.render({
      messages: [new TranscriptMessage({ id: "a1", role: ChatRole.ASSISTANT, markdown, reasoning: "", state: ChatMessageState.COMPLETE, toolSteps: [step("img-1", "generate_image"), docStep] })],
      notice: null,
    });
    transcript.flushPendingRender();
  };

  // Studio keeps inline tool rows with zero craft ribbon, while still offering Print Booklet….
  renderer.setDeskMode("studio");
  renderSnapshot("Ready to read.");
  assert.equal(document.querySelector(".craft-ribbon"), null);
  assert.equal(document.querySelector('[data-testid="reading-corner-chips"]'), null, "Studio emits no Reading Corner chips");
  assert.ok(document.querySelector('[data-testid="document-card:call-doc"]'));
  assert.ok(document.querySelector('[data-testid="document-card-booklet:call-doc"]'));

  // Everyday wraps tool steps in a collapsible ribbon while keeping the document card row outside.
  transcript.setDeskMode("everyday");
  renderSnapshot("Ready to read.");
  const ribbon = document.querySelector<HTMLDetailsElement>('[data-testid="craft-ribbon:tool-steps:a1"]');
  assert.ok(ribbon);
  assert.equal(ribbon.open, false);
  assert.match(ribbon.querySelector(".craft-ribbon__text")?.textContent ?? "", /Assistant painted a picture and drafted your document/);
  assert.equal(ribbon.contains(document.querySelector('[data-testid="document-card:call-doc"]')), false);

  // Expanding the craft ribbon survives subsequent message updates.
  ribbon.open = true;
  renderSnapshot("Ready to read — updated.");
  assert.equal(document.querySelector<HTMLDetailsElement>('[data-testid="craft-ribbon:tool-steps:a1"]')?.open, true);

  // Clicking Print Booklet… dispatches printBooklet; clicking the card opens the document.
  document.querySelector<HTMLButtonElement>('[data-testid="document-card-booklet:call-doc"]')!.click();
  document.querySelector<HTMLButtonElement>('[data-testid="document-card:call-doc"]')!.click();
  assert.deepEqual(
    dispatched.map((action) => `${action.kind}:${action.detail}`),
    [`printBooklet:${quietDocID}`, `openDocument:${quietDocID}`],
  );
});

test("should_preselect_pdf_and_booklet_preset_when_opening_document_booklet_export", async () => {
  installDom();
  let capturedEnvironment: ExportEnvironment | null = null;
  let capturedScope: ExportScope | null = null;
  const launcher = new ExportLauncher({
    sheetElement: document.getElementById("export-sheet") as HTMLElement,
    printedPaper: { widthInches: 8.5, heightInches: 11 },
    controller: { subscribe: () => () => undefined, exportChoices: { format: ExportFormat.WORD, includesPictures: false, paperSize: "a4" }, setExportChoices: () => undefined } as never,
    transcript: new TranscriptView({ transcript: document.getElementById("transcript") as HTMLElement, emptyState: document.getElementById("empty-state") as HTMLElement, renderer: makeRenderer(), onAction: () => undefined, onError: () => undefined }),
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
  const body = document.createElement("div");
  body.innerHTML = "<p>Chapter One</p>";
  await launcher.openDocumentBooklet("The Quiet Hours", body, "Markdown");
  assert.deepEqual(capturedScope, { kind: "canvasDocument" });
  const choices = (capturedEnvironment as ExportEnvironment | null)?.rememberedChoices();
  assert.equal(choices?.format, ExportFormat.PDF);
  assert.equal(choices?.paperSize, "booklet");
  assert.equal(choices?.includesPictures, false);
});

test("should_render_reading_corner_follow_up_chips_with_resting_read_aloud_label_and_skip_incomplete_turns", () => {
  installDom();
  const escapeHtml = (raw: string) => raw;
  const streamingMessage = new TranscriptMessage({ id: "s1", role: ChatRole.ASSISTANT, markdown: "Once upon", reasoning: "", state: ChatMessageState.STREAMING });
  assert.equal(readingCornerFollowUpChipsHtml(streamingMessage, "speak-answer", escapeHtml), "");
  const userMessage = new TranscriptMessage({ id: "u1", role: ChatRole.USER, markdown: "Tell a story", reasoning: "", state: ChatMessageState.COMPLETE });
  assert.equal(readingCornerFollowUpChipsHtml(userMessage, "speak-answer", escapeHtml), "");

  const dispatched: TranscriptAction[] = [];
  const renderer = makeRenderer();
  renderer.setDeskMode("reading-corner");
  const transcript = new TranscriptView({
    transcript: document.getElementById("transcript") as HTMLElement,
    emptyState: document.getElementById("empty-state") as HTMLElement,
    renderer,
    onAction: (action) => dispatched.push(action),
    onError: (detail) => {
      throw new Error(detail);
    },
  });
  const foxDocID = "55555555-5555-4555-8555-555555555555";
  transcript.render({
    messages: [new TranscriptMessage({ id: "a1", role: ChatRole.ASSISTANT, markdown: "A brave fox stepped out.", reasoning: "", state: ChatMessageState.COMPLETE, toolSteps: [step("d1", "create_document", { documentID: foxDocID, documentTitle: "Brave Fox" })] })],
    notice: null,
  });
  transcript.flushPendingRender();

  const speakChip = document.querySelector<HTMLButtonElement>('[data-testid="reading-chip-speak"]')!;
  assert.equal(speakChip.textContent, "Read aloud");
  applySpeechToButtons(document, "speak-answer", { messageID: "a1", phase: SpeakPhase.PLAYING, pieceCount: 2, currentPieceIndex: 0 }, false);
  assert.equal(speakChip.textContent, "Pause");
  applySpeechToButtons(document, "speak-answer", null, false);
  assert.equal(speakChip.textContent, "Read aloud", "resting Read aloud label survives SpeakButtonSync");

  document.querySelector<HTMLButtonElement>('[data-testid="reading-chip-picture"]')!.click();
  document.querySelector<HTMLButtonElement>('[data-testid="reading-chip-booklet"]')!.click();
  assert.deepEqual(
    dispatched.map((action) => `${action.kind}:${action.detail}`),
    ["starterPrompt:Paint one more picture for this story", `printBooklet:${foxDocID}`],
  );
});

test("should_adapt_astro_home_prompt_and_starter_ideas_live_across_desk_modes", async () => {
  const fixedDay = new Date("2026-12-21T12:00:00Z");
  assert.deepEqual(homeIdeasForDeskMode("studio", fixedDay), homeIdeasFor(fixedDay));
  assert.match(homePromptForDeskMode("everyday"), /write, illustrate, or print/i);
  assert.match(homePromptForDeskMode("reading-corner"), /story or adventure/i);
  for (const idea of homeIdeasForDeskMode("reading-corner", fixedDay)) {
    if (idea.needsImageModel) {
      assert.doesNotMatch(idea.prompt, /\b(poster|sign|card|label)\b/i, "picture prompts avoid lettering words");
    }
  }

  bootJourney(undefined, { astroProfile: MET_ASTRO_PROFILE, seedPreferences: { deskMode: "everyday" } });
  await waitFor(() => document.documentElement.dataset.desk === "everyday", "everyday mode restored");
  await waitFor(() => /write, illustrate, or print/i.test(document.querySelector('[data-testid="astro-home-prompt"]')?.textContent ?? ""), "everyday home prompt");
  const everydayChips = [...document.querySelectorAll<HTMLButtonElement>(".astro-idea")];
  assert.equal(everydayChips.length, 4);
  const testIDs = new Set(everydayChips.map((chip) => chip.dataset.testid));
  assert.equal(testIDs.size, 4, "every home starter chip carries a unique data-testid");

  // Switching Desk Mode in Settings refreshes Home starters immediately.
  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => !document.querySelector<HTMLElement>('[data-testid="settings"]')!.hidden, "settings open");
  document.querySelector<HTMLButtonElement>('[data-testid="settings-desk-mode-reading-corner"]')!.click();
  await waitFor(() => /story or adventure/i.test(document.querySelector('[data-testid="astro-home-prompt"]')?.textContent ?? ""), "reading corner home prompt updated live");
});
