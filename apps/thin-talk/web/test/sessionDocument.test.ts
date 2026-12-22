import assert from "node:assert/strict";
import { test } from "node:test";
import { SESSION_SCHEMA_VERSION, SessionDocument } from "../src/chat/SessionDocument";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { TurnSegment, TurnSegmentKind } from "../src/transcript/TurnSegment";
import { MessageAttachment } from "../src/chat/MessageAttachment";

test("should_decode_a_plain_host_document", () => {
  const document = SessionDocument.fromPlain({
    id: "abc-123",
    title: "Romeo and Juliet notes",
    updatedAt: "2026-02-14T10:00:00.000Z",
    messages: [
      { id: "m1", role: "user", content: "Who wrote it?", reasoning: null, state: "complete" },
      { id: "m2", role: "assistant", content: "Shakespeare.", reasoning: "recall", state: "complete" },
    ],
  });
  assert.ok(document);
  assert.equal(document.id, "abc-123");
  assert.equal(document.messages.length, 2);
  assert.equal(document.messages[1].reasoning, "recall");
});

test("should_reject_non_objects_and_empty_ids", () => {
  assert.throws(() => SessionDocument.fromPlain(null));
  assert.throws(() => SessionDocument.fromPlain("nope"));
  assert.throws(() => SessionDocument.fromPlain({ id: "", title: "t", updatedAt: "u", messages: [] }));
  assert.throws(() => SessionDocument.fromPlain({ id: 7, title: "t", updatedAt: "u", messages: [] }));
});

test("should_keep_a_document_unchanged_through_to_plain", () => {
  const document = SessionDocument.fromPlain({
    id: "abc-123",
    title: "t",
    updatedAt: "u",
    messages: [{ id: "m1", role: "user", content: "hi", reasoning: null, state: "complete" }],
  });
  assert.ok(document);
  const plain = document.toPlain();
  const decoded = SessionDocument.fromPlain(plain);
  assert.ok(decoded);
  assert.deepEqual(decoded.toPlain(), plain);
});

test("should_round_trip_tool_steps_in_a_version_2_document", () => {
  const savedPlain = {
    schemaVersion: 2,
    id: "tools-1",
    title: "What time is it?",
    createdAt: "2026-11-07T10:00:00.000Z",
    updatedAt: "2026-11-07T10:00:00.000Z",
    messages: [
      { id: "m1", role: "user", content: "What time is it?", reasoning: "", state: "complete", toolSteps: [] },
      {
        id: "m2", role: "assistant", content: "It is 2 PM.", reasoning: "", state: "complete",
        toolSteps: [{ toolCallID: "call-1", toolName: "get_current_time", label: "Current time", argumentsJSON: "{}", resultText: "2 PM", state: "succeeded", roundIndex: 0, generatedImageName: null, generatedImageModelName: null }],
      },
    ],
  };
  const reloadedPlain = SessionDocument.fromPlain(savedPlain).toPlain() as typeof savedPlain & { documents: unknown[] };
  assert.equal(reloadedPlain.schemaVersion, SESSION_SCHEMA_VERSION);
  assert.deepEqual(reloadedPlain.messages[1]?.toolSteps, savedPlain.messages[1]?.toolSteps);
  assert.deepEqual(reloadedPlain.documents, []);
  assert.equal("segments" in (reloadedPlain.messages[1] ?? {}), false, "a turn saved without segments is written back without them");
});

test("should_load_a_version_1_document_with_no_tool_steps", () => {
  const versionOneDocument = SessionDocument.fromPlain({
    schemaVersion: 1,
    id: "old-1",
    messages: [{ id: "m1", role: "assistant", content: "Hello.", reasoning: "", state: "complete" }],
  });
  assert.deepEqual(versionOneDocument.messages[0]?.toolSteps, []);
});

test("should_drop_only_the_damaged_tool_step", () => {
  const document = SessionDocument.fromPlain({
    id: "mixed-1",
    messages: [{
      id: "m1", role: "assistant", content: "", reasoning: "", state: "complete",
      toolSteps: [{ toolCallID: "", toolName: "x" }, { toolCallID: "call-2", toolName: "get_current_time", state: "failed" }],
    }],
  });
  assert.deepEqual(document.messages[0]?.toolSteps.map((toolStep) => toolStep.toolCallID), ["call-2"]);
});

test("should_keep_a_turn_that_only_called_tools_when_saving", () => {
  const document = SessionDocument.fromPlain({
    id: "steps-only",
    messages: [{
      id: "m1", role: "assistant", content: "", reasoning: "", state: "streaming",
      toolSteps: [{ toolCallID: "call-1", toolName: "get_current_time", state: "running" }],
    }],
  });
  const persistable = SessionDocument.persistableMessages(document.messages);
  assert.equal(persistable.length, 1);
  assert.equal(persistable[0]?.toolSteps.length, 1);
});

test("should_reload_a_message_saved_while_queued_as_not_sent", () => {
  const document = SessionDocument.fromPlain({ id: "q", messages: [{ id: "m1", role: "user", content: "Later", reasoning: "", state: "queued" }] });
  assert.equal(document.messages[0]?.state, "failed");
});

test("should_round_trip_canvas_documents_and_drop_malformed_entries", () => {
  const validID = "11111111-2222-3333-4444-555555555555";
  const decoded = SessionDocument.fromPlain({
    schemaVersion: 3,
    id: "docs-1",
    messages: [],
    documents: [
      { id: "not-a-uuid", title: "Bad", content: "x" },
      { id: validID, title: "Design doc", content: "# Hello", createdAt: "2026-12-17T00:00:00Z", updatedAt: "2026-12-17T01:00:00Z", version: 2, lastEditedBy: "user" },
    ],
  });
  assert.equal(decoded.documents.length, 1);
  assert.equal(decoded.documents[0]?.id, validID);
  assert.equal(decoded.documents[0]?.version, 2);
  assert.equal(decoded.documents[0]?.lastEditedBy, "user");
  const roundTripped = SessionDocument.fromPlain(decoded.toPlain());
  assert.deepEqual(roundTripped.documents.map((canvasDocument) => canvasDocument.toPlain()), decoded.documents.map((canvasDocument) => canvasDocument.toPlain()));
});

// Positive: a turn's segments survive saving and reloading, in order, next to
// the by-kind fields an older build reads.
test("should_round_trip_a_turns_segments_alongside_its_by_kind_fields", () => {
  const thinkingTurn = new ChatMessage({
    id: "m2",
    role: ChatRole.ASSISTANT,
    content: "Let me check.\n\nIt is 2 PM.",
    reasoning: "Need the clock.Clock said 2 PM.",
    state: ChatMessageState.COMPLETE,
    segments: [
      TurnSegment.reasoning("Need the clock."),
      TurnSegment.text("Let me check."),
      TurnSegment.toolCall("call-1"),
      TurnSegment.reasoning("Clock said 2 PM."),
      TurnSegment.text("\n\nIt is 2 PM."),
    ],
  });
  const document = new SessionDocument({ id: "timeline-1", title: "t", createdAt: "c", updatedAt: "u", messages: [thinkingTurn] });
  const plain = document.toPlain() as { messages: Array<Record<string, unknown>> };
  assert.equal(plain.messages[0]?.["content"], "Let me check.\n\nIt is 2 PM.", "older builds still read the answer");
  const reloadedTurn = SessionDocument.fromPlain(plain).messages[0];
  assert.deepEqual(
    reloadedTurn?.segments.map((segment) => [segment.kind, segment.text, segment.toolCallID]),
    [
      [TurnSegmentKind.REASONING, "Need the clock.", null],
      [TurnSegmentKind.TEXT, "Let me check.", null],
      [TurnSegmentKind.TOOL, "", "call-1"],
      [TurnSegmentKind.REASONING, "Clock said 2 PM.", null],
      [TurnSegmentKind.TEXT, "\n\nIt is 2 PM.", null],
    ],
  );
});

// Negative: damaged segment entries are dropped one by one; the rest load.
test("should_drop_only_the_damaged_segments", () => {
  const document = SessionDocument.fromPlain({
    id: "damaged-segments",
    messages: [{
      id: "m1", role: "assistant", content: "Hi", reasoning: "", state: "complete",
      segments: [{ kind: "text", text: "Hi" }, { kind: "tool" }, { kind: "poem", text: "x" }, "nope", { kind: "reasoning", text: 7 }],
    }],
  });
  assert.deepEqual(document.messages[0]?.segments.map((segment) => segment.kind), [TurnSegmentKind.TEXT]);
});

// Edge: a turn caught mid-stream keeps its segments when saved as stopped.
test("should_keep_segments_when_a_streaming_turn_is_saved_as_stopped", () => {
  const streamingTurn = new ChatMessage({
    id: "m1",
    role: ChatRole.ASSISTANT,
    content: "",
    reasoning: "Thinking",
    state: ChatMessageState.STREAMING,
    segments: [TurnSegment.reasoning("Thinking")],
  });
  const [persistedTurn] = SessionDocument.persistableMessages([streamingTurn]);
  assert.equal(persistedTurn?.state, ChatMessageState.STOPPED);
  assert.deepEqual(persistedTurn?.segments.map((segment) => segment.text), ["Thinking"]);
});

test("should_round_trip_message_alternates_and_drop_damaged_alternate_branches", () => {
  const archivedReply = new ChatMessage({ id: "a1", role: ChatRole.ASSISTANT, content: "First answer" });
  const activeReply = new ChatMessage({
    id: "a2",
    role: ChatRole.ASSISTANT,
    content: "Second answer",
    alternates: [[archivedReply], []],
    activeAlternateIndex: 1,
  });
  const doc = new SessionDocument({
    id: "branch-1",
    title: "Branch test",
    createdAt: "2026-12-18T00:00:00Z",
    updatedAt: "2026-12-18T00:00:00Z",
    messages: [new ChatMessage({ id: "u1", role: ChatRole.USER, content: "Hi" }), activeReply],
  });
  const plain = doc.toPlain() as { schemaVersion: number; messages: Array<Record<string, unknown>> };
  assert.equal(plain.schemaVersion, SESSION_SCHEMA_VERSION);
  assert.equal("alternates" in (plain.messages[0] ?? {}), false, "unbranched message omits alternates");
  const reloaded = SessionDocument.fromPlain(plain);
  assert.equal(reloaded.messages[1]?.alternates.length, 2);
  assert.equal(reloaded.messages[1]?.activeAlternateIndex, 1);
  assert.equal(reloaded.messages[1]?.alternates[0]?.[0]?.content, "First answer");

  // Negative: corrupt alternate branches or bad activeAlternateIndex are pruned without failing load.
  const damaged = SessionDocument.fromPlain({
    id: "branch-damaged",
    messages: [{
      id: "a2",
      role: "assistant",
      content: "Kept",
      state: "complete",
      alternates: [["not-a-message"], []],
      activeAlternateIndex: 1,
    }],
  });
  assert.equal(damaged.messages[0]?.content, "Kept");
  assert.equal(damaged.messages[0]?.alternates.length, 0);
});

test("should_round_trip_user_attachments_and_drop_malformed_entries", () => {
  const imageAttachment = new MessageAttachment({
    id: "att-1",
    kind: "image",
    label: "photo.png",
    storedImageName: "11111111-2222-3333-4444-555555555555.png",
    mimeType: "image/png",
  });
  const fileAttachment = new MessageAttachment({
    id: "att-2",
    kind: "file",
    label: "notes.md",
    workFolderPath: "attachments/notes.md",
  });
  const doc = new SessionDocument({
    id: "attach-1",
    title: "Attachments",
    createdAt: "2026-12-18T00:00:00Z",
    updatedAt: "2026-12-18T00:00:00Z",
    messages: [new ChatMessage({ id: "u1", role: ChatRole.USER, content: "", attachments: [imageAttachment, fileAttachment] })],
  });
  assert.equal(SessionDocument.persistableMessages(doc.messages).length, 1, "attachment-only user message is persisted");
  const reloaded = SessionDocument.fromPlain(doc.toPlain());
  assert.equal(reloaded.messages[0]?.attachments.length, 2);
  assert.equal(reloaded.messages[0]?.attachments[0]?.storedImageName, "11111111-2222-3333-4444-555555555555.png");
  assert.equal(reloaded.messages[0]?.attachments[1]?.workFolderPath, "attachments/notes.md");

  // Negative: path traversal and non-UUID image names are rejected on reload.
  const damaged = SessionDocument.fromPlain({
    id: "attach-bad",
    messages: [{
      id: "u1",
      role: "user",
      content: "Check",
      state: "complete",
      attachments: [
        { id: "bad-img", kind: "image", label: "x.png", storedImageName: "../secret.png" },
        { id: "bad-file", kind: "file", label: "etc", workFolderPath: "../passwd" },
        { id: "ok-file", kind: "file", label: "ok.txt", workFolderPath: "attachments/ok.txt" },
      ],
    }],
  });
  assert.deepEqual(damaged.messages[0]?.attachments.map((att) => att.id), ["ok-file"]);
});
