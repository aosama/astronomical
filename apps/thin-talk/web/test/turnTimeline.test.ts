import assert from "node:assert/strict";
import { test } from "node:test";
import { TurnSegment, TurnSegmentKind } from "../src/transcript/TurnSegment";
import { appendTurnText, appendTurnToolCall, displayedSegments } from "../src/transcript/TurnTimeline";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";

function described(segments: readonly TurnSegment[]): Array<[TurnSegmentKind, string, string | null]> {
  return segments.map((segment) => [segment.kind, segment.text, segment.toolCallID]);
}

function clockStep(toolCallID: string): ToolStep {
  return new ToolStep({ toolCallID, toolName: "get_current_time", label: "Current time", argumentsJSON: "{}", resultText: "2 PM", state: ToolStepState.SUCCEEDED });
}

// Positive: think, write, call, think, write builds five segments in order.
test("should_start_a_new_segment_whenever_the_kind_of_output_changes", () => {
  const segments: TurnSegment[] = [];
  appendTurnText(segments, TurnSegmentKind.REASONING, "Need ");
  appendTurnText(segments, TurnSegmentKind.REASONING, "the clock.");
  appendTurnText(segments, TurnSegmentKind.TEXT, "Let me check.");
  appendTurnToolCall(segments, "call-1");
  appendTurnText(segments, TurnSegmentKind.REASONING, "It said 2 PM.");
  appendTurnText(segments, TurnSegmentKind.TEXT, "It is 2 PM.");
  assert.deepEqual(described(segments), [
    [TurnSegmentKind.REASONING, "Need the clock.", null],
    [TurnSegmentKind.TEXT, "Let me check.", null],
    [TurnSegmentKind.TOOL, "", "call-1"],
    [TurnSegmentKind.REASONING, "It said 2 PM.", null],
    [TurnSegmentKind.TEXT, "It is 2 PM.", null],
  ]);
});

// Negative: an empty delta adds nothing, and a call's result adds no second segment.
test("should_ignore_empty_deltas_and_a_repeated_tool_call", () => {
  const segments: TurnSegment[] = [];
  appendTurnText(segments, TurnSegmentKind.REASONING, "");
  appendTurnToolCall(segments, "call-1");
  appendTurnToolCall(segments, "call-1");
  appendTurnText(segments, TurnSegmentKind.TEXT, "");
  assert.deepEqual(described(segments), [[TurnSegmentKind.TOOL, "", "call-1"]]);
});

// Edge: two calls in one round stay as two consecutive tool segments.
test("should_keep_two_calls_of_one_round_side_by_side", () => {
  const segments: TurnSegment[] = [];
  appendTurnToolCall(segments, "call-1");
  appendTurnToolCall(segments, "call-2");
  assert.deepEqual(segments.map((segment) => segment.toolCallID), ["call-1", "call-2"]);
});

// Edge: a turn saved before segments existed is drawn in the old order.
test("should_draw_a_turn_without_segments_in_the_old_order", () => {
  const drawn = displayedSegments({ segments: [], reasoning: "Recall.", answerText: "Shakespeare.", toolSteps: [clockStep("call-1")] });
  assert.deepEqual(described(drawn), [
    [TurnSegmentKind.REASONING, "Recall.", null],
    [TurnSegmentKind.TOOL, "", "call-1"],
    [TurnSegmentKind.TEXT, "Shakespeare.", null],
  ]);
});

// Negative: blank reasoning and text are not drawn, in either kind of turn.
test("should_leave_out_blank_reasoning_and_text", () => {
  assert.deepEqual(displayedSegments({ segments: [], reasoning: "", answerText: " \n", toolSteps: [] }), []);
  const drawn = displayedSegments({
    segments: [TurnSegment.reasoning("\n"), TurnSegment.text("Hi"), TurnSegment.text("  ")],
    reasoning: "\n",
    answerText: "Hi  ",
    toolSteps: [],
  });
  assert.deepEqual(described(drawn), [[TurnSegmentKind.TEXT, "Hi", null]]);
});

// Edge: a tool step no segment names is still drawn, after the rest.
test("should_draw_a_tool_step_no_segment_names_at_the_end", () => {
  const drawn = displayedSegments({
    segments: [TurnSegment.toolCall("call-1"), TurnSegment.text("Done.")],
    reasoning: "",
    answerText: "Done.",
    toolSteps: [clockStep("call-1"), clockStep("call-2")],
  });
  assert.deepEqual(described(drawn), [
    [TurnSegmentKind.TOOL, "", "call-1"],
    [TurnSegmentKind.TEXT, "Done.", null],
    [TurnSegmentKind.TOOL, "", "call-2"],
  ]);
});

// Negative: a dangling tool-call segment whose tool step was dropped is filtered out.
test("should_drop_dangling_tool_call_segments_without_a_matching_tool_step", () => {
  const drawn = displayedSegments({
    segments: [TurnSegment.toolCall("missing-call"), TurnSegment.text("Answer.")],
    reasoning: "",
    answerText: "Answer.",
    toolSteps: [],
  });
  assert.deepEqual(described(drawn), [[TurnSegmentKind.TEXT, "Answer.", null]]);
});
