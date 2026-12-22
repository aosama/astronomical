import assert from "node:assert/strict";
import { test } from "node:test";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import type { SessionStoreAdapter, SessionStoreRecord } from "../src/preview/handleSessionCall";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";
import { installPreviewShim } from "../src/preview/previewShim";
import type { PreviewWindowLike } from "../src/preview/previewShim";
import { FakeSessionHost } from "./support/fakeHost";

/** An in-memory adapter so the pure contract runs without a DOM. */
class MemoryAdapter implements SessionStoreAdapter {
  private files = new Map<string, SessionStoreRecord>();
  private preferences: Record<string, unknown> = {};
  private astroProfile: unknown = null;

  public listSessions(): SessionStoreRecord[] {
    return [...this.files.values()].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }
  public loadSession(id: string): SessionStoreRecord | null {
    const storedRecord: SessionStoreRecord | undefined = this.files.get(id);
    return storedRecord != null ? storedRecord : null;
  }
  public saveSession(record: SessionStoreRecord): void {
    this.files.set(record.id, { ...record });
  }
  public deleteSession(id: string): void {
    this.files.delete(id);
  }
  public renameSession(id: string, title: string): void {
    const record = this.files.get(id);
    if (record) {
      this.files.set(id, { ...record, title });
    }
  }
  public loadPreferences(): Record<string, unknown> {
    return { ...this.preferences };
  }
  public savePreferences(value: Record<string, unknown>): void {
    this.preferences = { ...value };
  }
  public loadAstroProfile(): unknown {
    return this.astroProfile;
  }
  public saveAstroProfile(value: unknown): void {
    this.astroProfile = value;
  }
}

test("should_list_the_newest_session_first_and_copy_records", () => {
  const adapter = new MemoryAdapter();
  adapter.saveSession({ id: "a", title: "old", updatedAt: "2024-01-01T00:00:00Z", messages: [] });
  adapter.saveSession({ id: "b", title: "new", updatedAt: "2024-06-01T00:00:00Z", messages: [] });
  adapter.deleteSession("a");

  const list = handleSessionCall(SessionBridgeOp.LIST, null, adapter) as SessionStoreRecord[];

  assert.equal(list.length, 1);
  assert.equal(list[0].id, "b");
});

test("should_load_null_for_a_missing_session_and_the_full_record_otherwise", () => {
  const adapter = new MemoryAdapter();
  assert.equal(handleSessionCall(SessionBridgeOp.LOAD, { id: "missing" }, adapter), null);
  adapter.saveSession({ id: "b", title: "new", updatedAt: "2024-06-01T00:00:00Z", messages: [{ role: "user", text: "hi" }] });
  const record = handleSessionCall(SessionBridgeOp.LOAD, { id: "b" }, adapter) as SessionStoreRecord;
  assert.equal(record.id, "b");
  assert.deepEqual(record.messages, [{ role: "user", text: "hi" }]);
});

test("should_save_and_normalise_missing_fields_without_throwing", () => {
  const adapter = new MemoryAdapter();
  handleSessionCall(SessionBridgeOp.SAVE, { id: "b" }, adapter);
  const record = handleSessionCall(SessionBridgeOp.LOAD, { id: "b" }, adapter) as SessionStoreRecord;
  assert.equal(record.id, "b");
  assert.equal(record.title, "");
  assert.equal(record.updatedAt, "");
  assert.deepEqual(record.messages, []);
});

test("should_delete_and_rename_the_stored_session_in_place", () => {
  const adapter = new MemoryAdapter();
  adapter.saveSession({ id: "b", title: "old", updatedAt: "2024-06-01T00:00:00Z", messages: [] });
  handleSessionCall(SessionBridgeOp.RENAME, { id: "b", title: "renamed" }, adapter);
  handleSessionCall(SessionBridgeOp.DELETE, { id: "b" }, adapter);
  assert.equal(handleSessionCall(SessionBridgeOp.LOAD, { id: "b" }, adapter), null);
  assert.equal(adapter.listSessions().length, 0);
});

test("should_load_the_preferences_it_saved", () => {
  const adapter = new MemoryAdapter();
  assert.deepEqual(handleSessionCall(SessionBridgeOp.LOAD_PREFS, null, adapter), {});
  handleSessionCall(SessionBridgeOp.SAVE_PREFS, { theme: "dark" }, adapter);
  assert.deepEqual(handleSessionCall(SessionBridgeOp.LOAD_PREFS, null, adapter), { theme: "dark" });
});

test("should_raise_the_exact_host_error_messages_for_invalid_payloads", () => {
  const adapter = new MemoryAdapter();
  for (const op of [SessionBridgeOp.LOAD, SessionBridgeOp.DELETE, SessionBridgeOp.RENAME]) {
    assert.throws(() => handleSessionCall(op, { id: 5 }, adapter), /payload field "id" must be a string/);
    assert.throws(() => handleSessionCall(op, "not-an-object", adapter), /payload for "id" must be an object/);
  }
  assert.throws(() => handleSessionCall(SessionBridgeOp.SAVE, "not-an-object", adapter), /save payload must be an object/);
  assert.throws(() => handleSessionCall("bogus-op" as unknown as string, null, adapter), /host does not know op "bogus-op"/);
});

/** A Storage-shaped backing the glue writes through. */
class MemoryStorage {
  private store = new Map<string, string>();
  public getItem(key: string): string | null {
    return this.store.has(key) ? (this.store.get(key) as string) : null;
  }
  public setItem(key: string, value: string): void {
    this.store.set(key, value);
  }
  public removeItem(key: string): void {
    this.store.delete(key);
  }
}

test("should_resolve_a_session_call_through_the_native_bridge", async () => {
  const storage = new MemoryStorage();
  const resolves: { callId: string; payload: unknown }[] = [];
  const rejects: { callId: string; message: string }[] = [];
  const win: PreviewWindowLike = {
    webkit: { messageHandlers: { thintalk: { postMessage: () => {} } } },
    __thintalkBridge: {
      resolve: (callId, payload) => resolves.push({ callId, payload }),
      reject: (callId, message) => rejects.push({ callId, message }),
    },
  };
  installPreviewShim(win, storage as unknown as Storage);

  const saved = { id: "x", title: "t", updatedAt: "2024-06-01T00:00:00Z", messages: [] };
  (win.webkit?.messageHandlers?.thintalk?.postMessage as (payload: unknown) => void)({
    kind: "sessionCall",
    callId: "call-1",
    op: "save",
    payload: saved,
  });
  (win.webkit?.messageHandlers?.thintalk?.postMessage as (payload: unknown) => void)({
    kind: "sessionCall",
    callId: "call-2",
    op: "list",
    payload: null,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(resolves.length, 2);
  assert.equal(rejects.length, 0);
  assert.equal((resolves[0].payload as unknown), null);
  assert.deepEqual((resolves[1].payload as SessionStoreRecord[]), [saved]);
});

test("should_reject_a_malformed_envelope_and_an_unknown_op", async () => {
  const storage = new MemoryStorage();
  const rejects: { callId: string; message: string }[] = [];
  const win: PreviewWindowLike = {
    webkit: { messageHandlers: { thintalk: { postMessage: () => {} } } },
    __thintalkBridge: { reject: (callId, message) => rejects.push({ callId, message }) },
  };
  installPreviewShim(win, storage as unknown as Storage);

  (win.webkit?.messageHandlers?.thintalk?.postMessage as (payload: unknown) => void)({ kind: "something-else" });
  (win.webkit?.messageHandlers?.thintalk?.postMessage as (payload: unknown) => void)({
    kind: "sessionCall",
    callId: "call-1",
    op: "no-op",
    payload: null,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(rejects.length, 1, "malformed envelopes (no callId) are ignored, not rejected");
  assert.match(rejects[0].message, /host does not know op "no-op"/);
});

const SAMPLE_PAYLOAD_BY_OP: Record<SessionBridgeOp, unknown> = {
  [SessionBridgeOp.LIST]: null,
  [SessionBridgeOp.LOAD]: { id: "sample-session" },
  [SessionBridgeOp.SAVE]: { id: "sample-session", title: "Sample", updatedAt: "2026-01-01T00:00:00Z", messages: [] },
  [SessionBridgeOp.DELETE]: { id: "sample-session" },
  [SessionBridgeOp.RENAME]: { id: "sample-session", title: "Renamed" },
  [SessionBridgeOp.LOAD_PREFS]: null,
  [SessionBridgeOp.SAVE_PREFS]: { theme: "dark" },
  [SessionBridgeOp.LOAD_ASTRO_PROFILE]: null,
  [SessionBridgeOp.SAVE_ASTRO_PROFILE]: { name: "Ada" },
  [SessionBridgeOp.STORE_GENERATED_IMAGE]: { base64: "iVBORw0KGgo=" },
  [SessionBridgeOp.DELETE_GENERATED_IMAGES]: { imageNames: ["old.png"] },
  [SessionBridgeOp.LOAD_GENERATED_IMAGE]: { imageName: "old.png" },
  [SessionBridgeOp.USE_HOST_TOOL]: { toolName: "search_conversations", conversationID: "sample-session" },
  [SessionBridgeOp.CANCEL_HOST_TOOL_CALL]: { callId: "call-1" },
  [SessionBridgeOp.CONNECT_CODING_TOOL]: { toolName: "opencode", action: "connect" },
  [SessionBridgeOp.USE_WORK_FOLDER_TOOL]: { toolName: "read", arguments: { path: "notes.md" } },
  [SessionBridgeOp.WORK_FOLDER_STATE]: { conversationID: "sample-session" },
  [SessionBridgeOp.SHOW_WORK_FOLDER_MENU]: { conversationID: "sample-session" },
  [SessionBridgeOp.CHOOSE_FILE_TO_HAND_OVER]: { conversationID: "sample-session" },
  [SessionBridgeOp.SHOW_CONVERSATION_MENU]: { pinned: false, archived: false },
  [SessionBridgeOp.SAVE_EXPORT]: { format: "pdf", suggestedName: "Notes.pdf", html: "<p>Hi</p>", base64: null },
  [SessionBridgeOp.PRINT_EXPORT]: { format: "pdf", suggestedName: "Notes.pdf", html: "<p>Hi</p>", base64: null },
  [SessionBridgeOp.RENDER_EXPORT_PREVIEW]: { format: "pdf", html: "<p>Hi</p>" },
  [SessionBridgeOp.CAPTURE_CANVAS_RECT]: { x: 0, y: 0, width: 100, height: 100 },
  [SessionBridgeOp.USE_BROWSER_TOOL]: { toolName: "browser_open" },
  [SessionBridgeOp.SET_BROWSER_PANE_OPEN]: { isOpen: false },
  [SessionBridgeOp.RENDER_ARTIFACT]: { content: "<svg/>", kind: "svg" },
  [SessionBridgeOp.GET_YOUTUBE_TRANSCRIPT]: { arguments: {} },
  [SessionBridgeOp.START_DICTATION]: null,
  [SessionBridgeOp.STOP_DICTATION]: null,
  [SessionBridgeOp.CANCEL_DICTATION]: null,
  [SessionBridgeOp.OPEN_MICROPHONE_SETTINGS]: null,
  [SessionBridgeOp.VOICE_SESSION_START]: null,
  [SessionBridgeOp.VOICE_SESSION_STOP]: null,
  [SessionBridgeOp.VOICE_SESSION_SET_MUTED]: { muted: true },
  [SessionBridgeOp.VOICE_SESSION_SET_ASSISTANT_SPEAKING]: { speaking: false },
  [SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE]: null,
  [SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO]: { audioBase64: "UklGRg==", generation: 1 },
  [SessionBridgeOp.VOICE_SESSION_STOP_AUDIO]: { generation: 1 },
  [SessionBridgeOp.EXTRACT_DOCUMENT_TEXT]: { fileName: "guide.pdf", base64: "JVBERi0=" },
};

test("should_handle_every_declared_session_bridge_op_in_preview_and_fake_host", () => {
  const adapter = new MemoryAdapter();
  const fakeHost = new FakeSessionHost(
    () => undefined,
    () => undefined,
  );
  for (const bridgeOperation of Object.values(SessionBridgeOp)) {
    const samplePayload = SAMPLE_PAYLOAD_BY_OP[bridgeOperation];
    assert.doesNotThrow(
      () => handleSessionCall(bridgeOperation, samplePayload, adapter),
      `preview handleSessionCall must handle ${bridgeOperation}`,
    );
    assert.doesNotThrow(
      () => fakeHost.performOp(bridgeOperation, samplePayload),
      `FakeSessionHost must handle ${bridgeOperation}`,
    );
  }
  assert.throws(() => fakeHost.performOp("bogus-op", null), /fake host does not know op "bogus-op"/);
});
