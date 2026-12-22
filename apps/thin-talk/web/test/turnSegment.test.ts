import assert from "node:assert/strict";
import { test } from "node:test";
import { TurnSegment, TurnSegmentKind } from "../src/transcript/TurnSegment";

// Positive: every kind survives its plain form.
test("should_round_trip_each_kind_through_its_plain_form", () => {
  for (const segment of [TurnSegment.reasoning("Think."), TurnSegment.text("Say."), TurnSegment.toolCall("call-1")]) {
    const reloaded = TurnSegment.fromPlain(segment.toPlain());
    assert.deepEqual([reloaded?.kind, reloaded?.text, reloaded?.toolCallID], [segment.kind, segment.text, segment.toolCallID]);
  }
});

// Negative: anything damaged or unknown is refused rather than guessed.
test("should_refuse_damaged_or_unknown_entries", () => {
  for (const damaged of [null, 7, "text", {}, { kind: "tool" }, { kind: "tool", toolCallID: "" }, { kind: "text" }, { kind: "text", text: 3 }, { kind: "song", text: "la" }]) {
    assert.equal(TurnSegment.fromPlain(damaged), null, JSON.stringify(damaged));
  }
});

// Edge: growing a segment makes a new value and leaves the old one as it was.
test("should_extend_into_a_new_value_without_changing_the_original", () => {
  const original = TurnSegment.text("Two");
  const extended = original.extended(" households");
  assert.equal(original.text, "Two");
  assert.equal(extended.text, "Two households");
  assert.equal(extended.kind, TurnSegmentKind.TEXT);
});

// Edge: only reasoning and text can be blank; a tool call never is.
test("should_treat_whitespace_text_as_blank_but_never_a_tool_call", () => {
  assert.equal(TurnSegment.text(" \n\t").isBlank, true);
  assert.equal(TurnSegment.reasoning("").isBlank, true);
  assert.equal(TurnSegment.reasoning("a").isBlank, false);
  assert.equal(TurnSegment.toolCall("call-1").isBlank, false);
});
