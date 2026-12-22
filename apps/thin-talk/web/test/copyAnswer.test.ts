import assert from "node:assert/strict";
import { test } from "node:test";
import { installDom, waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";
import { TranscriptView } from "../src/transcript/TranscriptView";
import { Renderer } from "../src/transcript/Renderer";
import { TranscriptMessage } from "../src/transcript/TranscriptMessage";
import { TrustBoundary } from "../src/transcript/TrustBoundary";
import { MathPipeline } from "../src/transcript/MathPipeline";
import { DiagramPipeline } from "../src/transcript/DiagramPipeline";
import { ChatRole } from "../src/chat/ChatRole";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { TurnSegment } from "../src/transcript/TurnSegment";

// Copy must carry the reply and nothing else: the bubble also renders the role
// label, the state label, and the action buttons, and an earlier version pasted
// that chrome into the clipboard because it read the whole article's text.

function assistantMessageID(): string {
  const article = document.querySelector<HTMLElement>("#transcript article.message--assistant");
  const messageID: string | undefined = article?.dataset.messageId;
  return messageID != null ? messageID : "";
}

function copiedAnswerText(): string {
  const testEntry = window.__thintalk;
  return testEntry != null ? testEntry.renderedText(assistantMessageID()) : "";
}

test("should_copy_only_the_answer_body_without_bubble_chrome", async () => {
  const journey = bootJourney();
  await waitUntilReady();

  sendUserMessage("Summarize the prologue of Romeo and Juliet.");
  await waitFor(
    () => copiedAnswerText().includes("Hello from the fake daemon."),
    "the streamed reply to become copyable",
  );
  // The Copy button (and its label) only render on a finished turn, so waiting
  // for the save means the assertion below reads the same DOM the real copy
  // action would.
  await waitFor(() => journey.host.fileCount() === 1, "the finished turn to be saved");

  const copiedText = copiedAnswerText();
  assert.match(copiedText, /Hello from the fake daemon\./);
  assert.ok(!copiedText.includes("Assistant"), "the role label must not be copied");
  assert.ok(!copiedText.includes("Copy"), "the action button label must not be copied");
  assert.ok(!copiedText.includes("Reasoning"), "the reasoning disclosure must not be copied");
}, { timeout: 30_000 });

test("should_copy_a_user_turn_without_its_role_label", async () => {
  bootJourney();
  await waitUntilReady();

  sendUserMessage("What does the prologue ask of the audience?");
  await waitFor(() => {
    const article = document.querySelector<HTMLElement>("#transcript article.message--user");
    return article != null && article.dataset.messageId != null;
  }, "the sent user turn to render");
  const userArticle = document.querySelector<HTMLElement>("#transcript article.message--user");
  const messageID: string | undefined = userArticle?.dataset.messageId;

  const testEntry = window.__thintalk;
  assert.ok(testEntry != null && messageID != null, "the test entry and message id exist");
  const copiedText = testEntry.renderedText(messageID);
  assert.match(copiedText, /What does the prologue ask of the audience\?/);
  assert.ok(!copiedText.includes("You"), "the sender label must not be copied");
}, { timeout: 30_000 });

// A turn that wrote text between tool calls has an answer body per stretch of
// text (issue #3227); Copy and Export join them, in order, without the tool
// rows or reasoning drawn between them.
test("should_copy_and_export_every_stretch_of_text_in_order_without_tool_rows", async () => {
  installDom();
  const transcript = document.querySelector<HTMLElement>("#transcript");
  const emptyState = document.querySelector<HTMLElement>("#empty-state");
  assert.ok(transcript && emptyState, "index.html must carry #transcript and #empty-state");
  const trust = new TrustBoundary();
  const view = new TranscriptView({
    transcript,
    emptyState,
    renderer: new Renderer({ trust, math: new MathPipeline(trust), diagrams: new DiagramPipeline() }),
    onAction: () => undefined,
    onError: (detail) => {
      throw new Error(`transcript reported an error: ${detail}`);
    },
  });
  view.render({
    notice: null,
    messages: [
      new TranscriptMessage({
        id: "m-joined",
        role: ChatRole.ASSISTANT,
        markdown: "Let me check.\n\nIt is 2 PM.",
        reasoning: "Need the clock.",
        state: ChatMessageState.COMPLETE,
        toolSteps: [new ToolStep({ toolCallID: "call-1", toolName: "get_current_time", label: "Current time", argumentsJSON: "{}", resultText: "2 PM", state: ToolStepState.SUCCEEDED })],
        segments: [TurnSegment.reasoning("Need the clock."), TurnSegment.text("Let me check."), TurnSegment.toolCall("call-1"), TurnSegment.text("\n\nIt is 2 PM.")],
      }),
    ],
  });
  view.flushPendingRender();

  assert.equal(view.renderedText("m-joined"), "Let me check.\n\nIt is 2 PM.");
  const exportedBody = view.renderedBodyClone("m-joined");
  assert.equal(exportedBody?.className, "markdown-body");
  const exportedText = exportedBody?.textContent ?? "";
  assert.ok(exportedText.indexOf("Let me check.") >= 0 && exportedText.indexOf("Let me check.") < exportedText.indexOf("It is 2 PM."), "both stretches are exported, in order");
  assert.equal(exportedBody?.querySelector(".tool-step, details"), null, "no tool row or reasoning is exported");
});
