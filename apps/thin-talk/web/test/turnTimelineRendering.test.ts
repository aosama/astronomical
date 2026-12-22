import assert from "node:assert/strict";
import { test } from "node:test";
import { TrustBoundary } from "../src/transcript/TrustBoundary";
import { MathPipeline } from "../src/transcript/MathPipeline";
import { DiagramPipeline } from "../src/transcript/DiagramPipeline";
import { Renderer } from "../src/transcript/Renderer";
import { TranscriptMessage } from "../src/transcript/TranscriptMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { TurnSegment } from "../src/transcript/TurnSegment";
import { REASONING_ACTIVE_ATTRIBUTE } from "../src/transcript/ReasoningDisclosure";

// The transcript must draw a turn in the order the model produced it: a
// thought that follows a tool call comes after that call (issue #3227).

const trust = new TrustBoundary();
const renderer = new Renderer({ trust, math: new MathPipeline(trust), diagrams: new DiagramPipeline() });

function clockStep(toolCallID: string): ToolStep {
  return new ToolStep({ toolCallID, toolName: "get_current_time", label: "Current time", argumentsJSON: "{}", resultText: "2 PM", state: ToolStepState.SUCCEEDED });
}

function renderedTurn(init: { segments: TurnSegment[]; toolSteps: ToolStep[]; state: ChatMessageState; markdown?: string; reasoning?: string }): HTMLElement {
  const container = document.createElement("div");
  container.innerHTML = renderer.messageHtml(
    new TranscriptMessage({
      id: "turn-1",
      role: ChatRole.ASSISTANT,
      markdown: init.markdown ?? "",
      reasoning: init.reasoning ?? "",
      state: init.state,
      toolSteps: init.toolSteps,
      segments: init.segments,
    }),
  );
  return container;
}

/** Each drawn part of the answer, in document order, as a short label. */
function drawnOrder(container: HTMLElement): string[] {
  const parts = container.querySelectorAll(".message__answer > details.reasoning, .message__answer > .tool-steps, .message__answer > .markdown-body");
  return [...parts].map((part) => {
    if (part.matches("details.reasoning")) {
      return `reasoning: ${part.querySelector(".reasoning__body")?.textContent ?? ""}`;
    }
    if (part.matches(".tool-steps")) {
      return `tools: ${[...part.querySelectorAll("details.tool-step")].map((row) => row.id).join(", ")}`;
    }
    return `text: ${(part.textContent ?? "").trim()}`;
  });
}

const interleavedSegments = [
  TurnSegment.reasoning("Need the clock."),
  TurnSegment.text("Let me check."),
  TurnSegment.toolCall("call-1"),
  TurnSegment.reasoning("It said 2 PM."),
  TurnSegment.text("\n\nIt is 2 PM."),
];

// Positive: think, write, call, think, write is drawn in exactly that order.
test("should_draw_a_turn_in_the_order_it_happened", () => {
  const container = renderedTurn({ segments: interleavedSegments, toolSteps: [clockStep("call-1")], state: ChatMessageState.COMPLETE });
  assert.deepEqual(drawnOrder(container), [
    "reasoning: Need the clock.",
    "text: Let me check.",
    "tools: tool-step:turn-1:call-1",
    "reasoning: It said 2 PM.",
    "text: It is 2 PM.",
  ]);
});

// Positive: the first reasoning block keeps its old selector; later ones are numbered.
test("should_keep_the_first_reasoning_selector_and_number_later_blocks", () => {
  const container = renderedTurn({ segments: interleavedSegments, toolSteps: [clockStep("call-1")], state: ChatMessageState.COMPLETE });
  const disclosureIDs = [...container.querySelectorAll("details.reasoning")].map((disclosure) => disclosure.id);
  assert.deepEqual(disclosureIDs, ["reasoning:turn-1", "reasoning:turn-1:1"]);
});

// Edge: only the block still being written is open and marked active.
test("should_open_only_the_reasoning_block_still_being_written", () => {
  const container = renderedTurn({
    segments: [TurnSegment.reasoning("Need the clock."), TurnSegment.toolCall("call-1"), TurnSegment.reasoning("It said")],
    toolSteps: [clockStep("call-1")],
    state: ChatMessageState.STREAMING,
  });
  const disclosures = [...container.querySelectorAll<HTMLDetailsElement>("details.reasoning")];
  assert.deepEqual(disclosures.map((disclosure) => disclosure.open), [false, true]);
  assert.deepEqual(disclosures.map((disclosure) => disclosure.getAttribute(REASONING_ACTIVE_ATTRIBUTE)), ["false", "true"]);
  assert.deepEqual(disclosures.map((disclosure) => disclosure.querySelector("summary")?.textContent), ["Reasoning", "Thinking…"]);
});

// Edge: a finished turn has no block marked as being written.
test("should_mark_no_block_active_once_the_turn_is_finished", () => {
  const container = renderedTurn({ segments: [TurnSegment.reasoning("Done thinking.")], toolSteps: [], state: ChatMessageState.COMPLETE });
  const disclosure = container.querySelector<HTMLDetailsElement>("details.reasoning");
  assert.equal(disclosure?.getAttribute(REASONING_ACTIVE_ATTRIBUTE), "false");
  assert.equal(disclosure?.open, false);
});

// Positive: a picture is drawn right after the call that made it, not at the top.
test("should_draw_a_generated_picture_right_after_its_tool_call", () => {
  const imageStep = new ToolStep({
    toolCallID: "call-2", toolName: "generate_image", label: "Image generation", argumentsJSON: "{\"prompt\":\"A rose\"}",
    resultText: "Generated.", state: ToolStepState.SUCCEEDED, generatedImageName: "0f3c2a51-7d7e-4c55-9e1a-2b8d4f6a9c10.png",
  });
  const container = renderedTurn({
    segments: [TurnSegment.text("Here is the story."), TurnSegment.toolCall("call-2"), TurnSegment.text("And the picture.")],
    toolSteps: [imageStep],
    state: ChatMessageState.COMPLETE,
  });
  const answerChildren = [...(container.querySelector(".message__answer")?.children ?? [])].map((child) => child.className.split(" ")[0]);
  assert.deepEqual(answerChildren, ["markdown-body", "tool-steps", "generated-image", "markdown-body"]);
});

// Edge: separate rounds of calls get separate groups with distinct selectors.
test("should_give_each_run_of_tool_calls_its_own_group", () => {
  const container = renderedTurn({
    segments: [TurnSegment.toolCall("call-1"), TurnSegment.reasoning("Again."), TurnSegment.toolCall("call-2")],
    toolSteps: [clockStep("call-1"), clockStep("call-2")],
    state: ChatMessageState.COMPLETE,
  });
  const groupIDs = [...container.querySelectorAll(".tool-steps")].map((group) => group.getAttribute("data-testid"));
  assert.deepEqual(groupIDs, ["tool-steps:turn-1", "tool-steps:turn-1:1"]);
});

// Negative: a turn with nothing visible yet still has one empty answer body.
test("should_keep_one_empty_answer_body_before_any_text_arrives", () => {
  const container = renderedTurn({ segments: [TurnSegment.reasoning("Hmm")], toolSteps: [], state: ChatMessageState.STREAMING });
  const answerBodies = container.querySelectorAll(".markdown-body");
  assert.equal(answerBodies.length, 1);
  assert.equal(answerBodies[0]?.textContent, "");
});

// Edge: a turn saved before segments existed draws as it always did.
test("should_draw_a_turn_without_segments_in_the_old_order", () => {
  const container = renderedTurn({
    segments: [],
    toolSteps: [clockStep("call-1")],
    state: ChatMessageState.COMPLETE,
    reasoning: "Recall.",
    markdown: "It is 2 PM.",
  });
  assert.deepEqual(drawnOrder(container), ["reasoning: Recall.", "tools: tool-step:turn-1:call-1", "text: It is 2 PM."]);
});
