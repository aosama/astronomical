import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CanvasDocument,
  MAXIMUM_DOCUMENT_TITLE_LENGTH,
  UNTITLED_DOCUMENT_TITLE,
  isDocumentIdentifier,
  normalizeDocumentTitle,
} from "../src/documents/CanvasDocument";
import {
  MAX_DOCUMENT_PANE_WIDTH_PIXELS,
  MIN_DOCUMENT_PANE_WIDTH_PIXELS,
  SessionPreferences,
} from "../src/chat/SessionPreferences";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import type { SessionStoreAdapter, SessionStoreRecord } from "../src/preview/handleSessionCall";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";

const VALID_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";

test("should_validate_uuid_document_identifiers", () => {
  assert.equal(isDocumentIdentifier(VALID_ID), true);
  assert.equal(isDocumentIdentifier(VALID_ID.toUpperCase()), true);
  assert.equal(isDocumentIdentifier("not-a-uuid"), false);
  assert.equal(isDocumentIdentifier(""), false);
  assert.equal(isDocumentIdentifier(`${VALID_ID}x`), false);
});

test("should_normalize_blank_multiline_and_overlong_titles", () => {
  assert.equal(normalizeDocumentTitle("   \n\t  "), UNTITLED_DOCUMENT_TITLE);
  assert.equal(normalizeDocumentTitle("  Quarterly\n\tReport  "), "Quarterly Report");
  const overlong = "A".repeat(MAXIMUM_DOCUMENT_TITLE_LENGTH + 25);
  assert.equal(normalizeDocumentTitle(overlong).length, MAXIMUM_DOCUMENT_TITLE_LENGTH);
});

test("should_round_trip_valid_canvas_document_and_default_optional_fields", () => {
  const minimal = CanvasDocument.fromPlain({ id: VALID_ID, content: "Body" });
  assert.ok(minimal);
  assert.equal(minimal.title, UNTITLED_DOCUMENT_TITLE);
  assert.equal(minimal.version, 1);
  assert.equal(minimal.lastEditedBy, "assistant");

  const rehydrated = CanvasDocument.fromPlain(minimal.toPlain());
  assert.deepEqual(rehydrated?.toPlain(), minimal.toPlain());
});

test("should_reject_malformed_canvas_documents", () => {
  assert.equal(CanvasDocument.fromPlain(null), null);
  assert.equal(CanvasDocument.fromPlain("text"), null);
  assert.equal(CanvasDocument.fromPlain({ id: "bad", content: "hi" }), null);
  assert.equal(CanvasDocument.fromPlain({ id: VALID_ID, content: 42 }), null);
  assert.equal(CanvasDocument.fromPlain({ id: VALID_ID }), null);
});

test("should_clamp_and_round_trip_document_pane_width_in_preferences", () => {
  const narrow = SessionPreferences.fromPlain({ documentPaneWidthPixels: 100 });
  assert.equal(narrow.documentPaneWidthPixels, MIN_DOCUMENT_PANE_WIDTH_PIXELS);
  const wide = SessionPreferences.fromPlain({ documentPaneWidthPixels: 5000 });
  assert.equal(wide.documentPaneWidthPixels, MAX_DOCUMENT_PANE_WIDTH_PIXELS);
  const invalid = SessionPreferences.fromPlain({ documentPaneWidthPixels: Number.NaN });
  assert.equal(invalid.documentPaneWidthPixels, null);
  const exact = SessionPreferences.fromPlain({ documentPaneWidthPixels: 540.4 });
  assert.equal(exact.toPlain().documentPaneWidthPixels, 540);
});

test("should_preserve_valid_document_reference_on_tool_step_and_omit_when_absent", () => {
  const withDocument = new ToolStep({
    toolCallID: "call-1",
    toolName: "create_document",
    label: "Write document",
    argumentsJSON: "{}",
    resultText: "Created",
    state: ToolStepState.SUCCEEDED,
    documentID: VALID_ID,
    documentTitle: "Spec",
  });
  const encoded = withDocument.toPlain();
  assert.equal(encoded["documentID"], VALID_ID);
  assert.equal(encoded["documentTitle"], "Spec");
  const decoded = ToolStep.fromPlain(encoded);
  assert.equal(decoded?.documentID, VALID_ID);
  assert.equal(decoded?.documentTitle, "Spec");

  const withInvalidDocument = new ToolStep({
    toolCallID: "call-2",
    toolName: "create_document",
    label: "Write document",
    argumentsJSON: "{}",
    resultText: "Created",
    state: ToolStepState.SUCCEEDED,
    documentID: "../escape",
    documentTitle: "Bad",
  });
  assert.equal(withInvalidDocument.documentID, null);
  assert.equal(withInvalidDocument.documentTitle, null);
  assert.equal("documentID" in withInvalidDocument.toPlain(), false);
});

test("should_preserve_canvas_documents_in_preview_session_save", () => {
  let savedRecord: SessionStoreRecord | null = null;
  const adapter: SessionStoreAdapter = {
    listSessions: () => (savedRecord ? [savedRecord] : []),
    loadSession: () => savedRecord,
    saveSession: (record) => {
      savedRecord = record;
    },
    deleteSession: () => undefined,
    renameSession: () => undefined,
    loadPreferences: () => ({}),
    savePreferences: () => undefined,
    loadAstroProfile: () => null,
    saveAstroProfile: () => undefined,
  };
  const savedDocument = { id: VALID_ID, title: "Spec", content: "# Body" };
  handleSessionCall(SessionBridgeOp.SAVE, { id: "s1", title: "Chat", updatedAt: "u", messages: [], documents: [savedDocument] }, adapter);
  assert.deepEqual((savedRecord as SessionStoreRecord | null)?.documents, [savedDocument]);

  handleSessionCall(SessionBridgeOp.SAVE, { id: "s2", title: "Plain", updatedAt: "u", messages: [] }, adapter);
  assert.equal("documents" in ((savedRecord as SessionStoreRecord | null) ?? {}), false);
});
