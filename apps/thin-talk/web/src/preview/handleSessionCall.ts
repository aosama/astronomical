import { SessionBridgeOp } from "../bridge/SessionBridgeOp";
import { SessionBridgeError } from "../bridge/SessionBridgeError";
import {
  commitPreviewVoiceUtterance,
  setPreviewVoiceMuted,
  startPreviewVoiceSession,
  stopPreviewVoiceSession,
} from "./previewVoiceSession";

/** A session record as stored by the adapter (the persisted shape). */
export interface SessionStoreRecord {
  id: string;
  title: string;
  updatedAt: string;
  messages: unknown[];
  /** Canvas documents owned by the conversation, passed through opaquely. */
  documents?: unknown[];
  /** The chat's main skill as the page saved it, passed back in the list. */
  skill?: string;
  customInstructions?: string;
  temperature?: number;
  reasoningEffort?: string;
  pinned?: boolean;
  archived?: boolean;
}

/**
 * The read/write operations the preview shim answers. Each method is one axis
 * of the on-disk (here, localStorage-backed) session store; the pure logic that
 * maps a bridge op onto these — validation, ordering, null-for-missing, error
 * words — lives in {@link handleSessionCall} so the preview shim and any fake
 * host share exactly one implementation instead of hand-written string glue
 * that can silently drift.
 */
export interface SessionStoreAdapter {
  listSessions(): SessionStoreRecord[];
  loadSession(id: string): SessionStoreRecord | null;
  saveSession(record: SessionStoreRecord): void;
  deleteSession(id: string): void;
  renameSession(id: string, title: string): void;
  loadPreferences(): unknown;
  savePreferences(value: unknown): void;
  loadAstroProfile(): unknown;
  saveAstroProfile(value: unknown): void;
}

const previewStoredImages = new Map<string, { base64: string; mimeType: string }>();

function makePreviewDictationWavBase64(): string {
  const sampleCount = 8_000;
  const dataLength = sampleCount * 2;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, text: string): void => {
    for (let index = 0; index < text.length; index += 1) {
      view.setUint8(offset + index, text.charCodeAt(index));
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16_000, true);
  view.setUint32(28, 32_000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataLength, true);
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex += 1) {
    const sample = Math.round(Math.sin((2 * Math.PI * 440 * sampleIndex) / 16_000) * 6_000);
    view.setInt16(44 + sampleIndex * 2, sample, true);
  }
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let index = 0; index < bytes.length; index += 1) {
    binary += String.fromCharCode(bytes[index] ?? 0);
  }
  return btoa(binary);
}

function previewDictationQueryMode(): string {
  try {
    return typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("dictation") ?? "" : "";
  } catch {
    return "";
  }
}

function stringField(payload: unknown, key: string): string {
  if (typeof payload !== "object" || payload === null) {
    throw new SessionBridgeError(`payload for "${key}" must be an object`);
  }
  const value = (payload as Record<string, unknown>)[key];
  if (typeof value !== "string") {
    throw new SessionBridgeError(`payload field "${key}" must be a string`);
  }
  return value;
}

function normalizeSave(payload: unknown): SessionStoreRecord {
  if (typeof payload !== "object" || payload === null) {
    throw new SessionBridgeError("save payload must be an object");
  }
  const record = payload as Record<string, unknown>;
  return {
    id: stringField(record, "id"),
    title: typeof record["title"] === "string" ? record["title"] : "",
    updatedAt: typeof record["updatedAt"] === "string" ? record["updatedAt"] : "",
    messages: Array.isArray(record["messages"]) ? record["messages"] : [],
    ...(Array.isArray(record["documents"]) ? { documents: record["documents"] } : {}),
    ...(typeof record["skill"] === "string" ? { skill: record["skill"] } : {}),
    ...(typeof record["customInstructions"] === "string" ? { customInstructions: record["customInstructions"] } : {}),
    ...(typeof record["temperature"] === "number" ? { temperature: record["temperature"] } : {}),
    ...(typeof record["reasoningEffort"] === "string" ? { reasoningEffort: record["reasoningEffort"] } : {}),
    ...(record["pinned"] === true && record["archived"] !== true ? { pinned: true } : {}),
    ...(record["archived"] === true ? { archived: true } : {}),
  };
}

type PreviewSessionCallHandler = (payload: unknown, adapter: SessionStoreAdapter) => unknown;

function booleanField(payload: unknown, key: string): boolean {
  if (typeof payload !== "object" || payload === null) {
    return false;
  }
  return (payload as Record<string, unknown>)[key] === true;
}

function previewHostToolOutcome(payload: unknown): Record<string, string> {
  const toolName =
    typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>)["toolName"] : null;
  if (toolName === "search_conversations") {
    return { outcome: "approved" };
  }
  return { outcome: "unavailable", reason: "host tools are only available in the macOS app" };
}

function previewSaveExportOutcome(payload: unknown): { outcome: "saved"; fileName: string } {
  const suggestedName =
    typeof payload === "object" &&
    payload !== null &&
    typeof (payload as Record<string, unknown>)["suggestedName"] === "string"
      ? ((payload as Record<string, unknown>)["suggestedName"] as string).trim()
      : "";
  return { outcome: "saved", fileName: suggestedName.length > 0 ? suggestedName : "Exported.pdf" };
}

/**
 * Exhaustive compile-time table covering every {@link SessionBridgeOp}. Adding a
 * new bridge op in `SessionBridgeOp.ts` fails `tsc` until its preview handler is
 * registered here.
 */
const PREVIEW_SESSION_CALL_HANDLERS: Record<SessionBridgeOp, PreviewSessionCallHandler> = {
  [SessionBridgeOp.LIST]: (_payload, adapter) => adapter.listSessions(),
  [SessionBridgeOp.LOAD]: (payload, adapter) => adapter.loadSession(stringField(payload, "id")),
  [SessionBridgeOp.SAVE]: (payload, adapter) => {
    adapter.saveSession(normalizeSave(payload));
    return null;
  },
  [SessionBridgeOp.DELETE]: (payload, adapter) => {
    adapter.deleteSession(stringField(payload, "id"));
    return null;
  },
  [SessionBridgeOp.RENAME]: (payload, adapter) => {
    adapter.renameSession(stringField(payload, "id"), stringField(payload, "title"));
    return null;
  },
  [SessionBridgeOp.LOAD_PREFS]: (_payload, adapter) => adapter.loadPreferences(),
  [SessionBridgeOp.SAVE_PREFS]: (payload, adapter) => {
    adapter.savePreferences(payload);
    return null;
  },
  [SessionBridgeOp.LOAD_ASTRO_PROFILE]: (_payload, adapter) => adapter.loadAstroProfile(),
  [SessionBridgeOp.SAVE_ASTRO_PROFILE]: (payload, adapter) => {
    adapter.saveAstroProfile(payload);
    return null;
  },
  [SessionBridgeOp.STORE_GENERATED_IMAGE]: (payload) => {
    const base64Image = stringField(payload, "base64");
    const imageName = `${crypto.randomUUID()}.png`;
    previewStoredImages.set(imageName, { base64: base64Image, mimeType: "image/png" });
    return { imageName };
  },
  [SessionBridgeOp.LOAD_GENERATED_IMAGE]: (payload) => {
    const imageName = stringField(payload, "imageName");
    return previewStoredImages.get(imageName) ?? null;
  },
  [SessionBridgeOp.DELETE_GENERATED_IMAGES]: () => null,
  [SessionBridgeOp.USE_HOST_TOOL]: (payload) => previewHostToolOutcome(payload),
  [SessionBridgeOp.CANCEL_HOST_TOOL_CALL]: () => null,
  [SessionBridgeOp.CONNECT_CODING_TOOL]: () => ({
    outcome: "unavailable",
    reason: "coding tool connections are only available in the macOS app",
  }),
  [SessionBridgeOp.USE_WORK_FOLDER_TOOL]: (payload) => {
    // Reading the sample handed-over file answers like the macOS host, so
    // the paper button's attach flow can be inspected in a browser.
    if (stringField(payload, "toolName") === "read") {
      return { outcome: "done", text: "My summer holiday was spent at the observatory, counting meteors until dawn." };
    }
    return { outcome: "done", text: "Written to preview work folder." };
  },
  [SessionBridgeOp.WORK_FOLDER_STATE]: () => ({ outcome: "unavailable" }),
  [SessionBridgeOp.SHOW_WORK_FOLDER_MENU]: () => ({ outcome: "unavailable" }),
  [SessionBridgeOp.CHOOSE_FILE_TO_HAND_OVER]: () => ({
    // The browser preview has no open panel; it hands over a sample file so
    // the eye and paper buttons can be seen filling the message field.
    outcome: "chosen",
    path: "~/Documents/essay.docx",
  }),
  [SessionBridgeOp.SHOW_CONVERSATION_MENU]: () => ({
    // The browser preview has no native menu; the row is left as it was.
    choice: "dismissed",
  }),
  [SessionBridgeOp.SAVE_EXPORT]: (payload) => previewSaveExportOutcome(payload),
  [SessionBridgeOp.PRINT_EXPORT]: () => ({ outcome: "cancelled" }),
  [SessionBridgeOp.RENDER_EXPORT_PREVIEW]: () => null,
  [SessionBridgeOp.CAPTURE_CANVAS_RECT]: () => null,
  [SessionBridgeOp.USE_BROWSER_TOOL]: () => ({
    outcome: "unavailable",
    reason: "the side browser is only available in the macOS app",
  }),
  [SessionBridgeOp.SET_BROWSER_PANE_OPEN]: () => null,
  [SessionBridgeOp.RENDER_ARTIFACT]: () => ({ url: "" }),
  [SessionBridgeOp.GET_YOUTUBE_TRANSCRIPT]: () => ({
    outcome: "unavailable",
    reason: "YouTube transcripts are only available in the macOS app",
  }),
  [SessionBridgeOp.START_DICTATION]: () => {
    const mode = previewDictationQueryMode();
    if (mode === "denied") {
      return { outcome: "permissionDenied" };
    }
    if (mode === "unavailable") {
      return { outcome: "unavailable", reason: "No microphone or audio input device is connected." };
    }
    return { outcome: "started" };
  },
  [SessionBridgeOp.STOP_DICTATION]: () => {
    if (previewDictationQueryMode() === "empty") {
      return { outcome: "empty" };
    }
    return {
      outcome: "recorded",
      audioBase64: makePreviewDictationWavBase64(),
      mimeType: "audio/wav",
      durationMs: 500,
    };
  },
  [SessionBridgeOp.CANCEL_DICTATION]: () => null,
  [SessionBridgeOp.OPEN_MICROPHONE_SETTINGS]: () => null,
  [SessionBridgeOp.VOICE_SESSION_START]: () => startPreviewVoiceSession(),
  [SessionBridgeOp.VOICE_SESSION_STOP]: () => {
    stopPreviewVoiceSession();
    return null;
  },
  [SessionBridgeOp.VOICE_SESSION_SET_MUTED]: (payload) => {
    setPreviewVoiceMuted(booleanField(payload, "muted"));
    return null;
  },
  [SessionBridgeOp.VOICE_SESSION_SET_ASSISTANT_SPEAKING]: () => null,
  [SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE]: () => {
    commitPreviewVoiceUtterance(makePreviewDictationWavBase64());
    return null;
  },
  [SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO]: () => ({ scheduled: false }),
  [SessionBridgeOp.VOICE_SESSION_STOP_AUDIO]: () => null,
  [SessionBridgeOp.EXTRACT_DOCUMENT_TEXT]: (payload) => ({
    // The browser preview has no macOS document readers; it answers with a
    // short sample so the chip and the inline prompt can be inspected.
    outcome: "done",
    text: `Preview text extracted from ${stringField(payload, "fileName")}.`,
  }),
};

/**
 * Maps one bridge op onto the store adapter, mirroring the store's semantics
 * exactly: newest-first listing, `null` for a missing load, and the exact error
 * messages a real store uses, so drift between the preview shim and a fake host
 * is caught by the contract test rather than surfacing in a running app.
 */
export function handleSessionCall(op: string, payload: unknown, adapter: SessionStoreAdapter): unknown {
  if (!Object.prototype.hasOwnProperty.call(PREVIEW_SESSION_CALL_HANDLERS, op)) {
    throw new SessionBridgeError(`host does not know op "${op}"`);
  }
  const operationHandler = PREVIEW_SESSION_CALL_HANDLERS[op as SessionBridgeOp];
  return operationHandler(payload, adapter);
}
