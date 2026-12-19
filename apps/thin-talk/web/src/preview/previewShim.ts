import { handleSessionCall } from "./handleSessionCall";
import type { SessionStoreAdapter, SessionStoreRecord } from "./handleSessionCall";

/**
 * The minimal host bridge shape the shim reads/writes: the single
 * `webkit.messageHandlers.thintalk.postMessage` entry the native shell listens
 * on (see `vendor-globals.d.ts`), plus the op-resolver the native side calls
 * back into. The shim installs only this surface — nothing about `thintalk`
 * itself is referenced, so this lives in preview and the production shim does
 * not either.
 */
export interface PreviewWindowLike {
  webkit?: { messageHandlers?: { thintalk?: { postMessage(payload: unknown): void } } };
  __thintalkBridge?: {
    resolve?(callId: string, payload: unknown): void;
    reject?(callId: string, message: string): void;
  };
}

const SESSIONS_KEY = "thintalk.preview.sessions";
const PREFERENCES_KEY = "thintalk.preview.preferences";
const ASTRO_PROFILE_KEY = "thintalk.preview.astro-profile";

/** JSON-backed persistence the adapter reads and writes, keyed by session id. */
function makeStorageAdapter(storage: Storage): SessionStoreAdapter {
  const readSessions = (): Record<string, SessionStoreRecord> =>
    storage.getItem(SESSIONS_KEY) ? JSON.parse(storage.getItem(SESSIONS_KEY) as string) : {};
  const writeSessions = (sessions: Record<string, SessionStoreRecord>): void => {
    if (Object.keys(sessions).length === 0) {
      storage.removeItem(SESSIONS_KEY);
    } else {
      storage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
    }
  };

  return {
    listSessions: () =>
      Object.values(readSessions())
        .map((record) => ({ ...record }))
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)),
    loadSession: (id) => {
      const record = readSessions()[id];
      return record ? { ...record } : null;
    },
    saveSession: (record) => {
      const sessions = readSessions();
      sessions[record.id] = { ...record };
      writeSessions(sessions);
    },
    deleteSession: (id) => {
      const sessions = readSessions();
      delete sessions[id];
      writeSessions(sessions);
    },
    renameSession: (id, title) => {
      const sessions = readSessions();
      if (sessions[id]) {
        sessions[id] = { ...sessions[id], title };
        writeSessions(sessions);
      }
    },
    loadPreferences: () => {
      return storage.getItem(PREFERENCES_KEY) ? JSON.parse(storage.getItem(PREFERENCES_KEY) as string) : {};
    },
    savePreferences: (value) => {
      storage.setItem(PREFERENCES_KEY, JSON.stringify(value));
    },
    // Null before the first save, as the Swift store answers, so the preview
    // also opens on Astro's get-started journey.
    loadAstroProfile: () => {
      return storage.getItem(ASTRO_PROFILE_KEY) ? JSON.parse(storage.getItem(ASTRO_PROFILE_KEY) as string) : null;
    },
    saveAstroProfile: (value) => {
      storage.setItem(ASTRO_PROFILE_KEY, JSON.stringify(value));
    },
  };
}

/**
 * Installs the single `webkit.messageHandlers.thintalk.postMessage` surface the
 * native shell dispatches to, routing each `sessionCall` envelope through the
 * shared {@link handleSessionCall} contract and resolving or rejecting it on
 * the native side via `window.__thintalkBridge`.
 */
export function installPreviewShim(win: PreviewWindowLike, storage: Storage): void {
  const adapter = makeStorageAdapter(storage);

  const postMessage = (payload: unknown): void => {
    const envelope = payload as { kind: string; callId?: string; op?: string; payload?: unknown };
    if (envelope.kind !== "sessionCall" || !envelope.callId || !envelope.op) {
      return;
    }

    try {
      const requestPayload = envelope.payload != null ? envelope.payload : null;
      if (envelope.op === "showConversationMenu" && typeof document !== "undefined" && document.body != null) {
        showPreviewConversationMenu(requestPayload, (choice) => {
          win.__thintalkBridge?.resolve?.(envelope.callId as string, { choice });
        });
        return;
      }
      const reply = handleSessionCall(envelope.op, requestPayload, adapter);
      win.__thintalkBridge?.resolve?.(envelope.callId, reply);
    } catch (error) {
      win.__thintalkBridge?.reject?.(envelope.callId, error instanceof Error ? error.message : String(error));
    }
  };

  win.webkit = win.webkit || {};
  win.webkit.messageHandlers = win.webkit.messageHandlers || {};
  win.webkit.messageHandlers.thintalk = { postMessage };
}

/** Browser-preview stand-in for macOS's native ConversationContextMenu. */
function showPreviewConversationMenu(payload: unknown, onPick: (choice: string) => void): void {
  document.getElementById("preview-conversation-menu")?.remove();
  const record = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>) : {};
  const conversationID = typeof record["conversationID"] === "string" ? record["conversationID"] : "";
  const isPinned = record["pinned"] === true;
  const isArchived = record["archived"] === true;
  const anchor =
    document.querySelector<HTMLElement>(`[data-more-for-session-id="${conversationID}"]`) ??
    document.querySelector<HTMLElement>(`[data-session-id="${conversationID}"]`);
  const anchorRect = anchor?.getBoundingClientRect();

  const menu = document.createElement("div");
  menu.id = "preview-conversation-menu";
  menu.dataset.testid = "preview-conversation-menu";
  menu.setAttribute("role", "menu");
  menu.style.cssText =
    `position:fixed;z-index:9999;min-width:156px;padding:6px;border-radius:12px;` +
    `border:1px solid var(--line-strong);background:var(--surface);` +
    `box-shadow:0 10px 28px rgba(0,0,0,0.32);display:flex;flex-direction:column;gap:2px;` +
    `left:${Math.round((anchorRect?.right ?? 180) + 6)}px;top:${Math.round(anchorRect?.top ?? 120)}px;`;

  let settled = false;
  const finish = (choice: string): void => {
    if (settled) return;
    settled = true;
    document.removeEventListener("mousedown", onOutsideClick, true);
    document.removeEventListener("keydown", onEscape, true);
    menu.remove();
    onPick(choice);
  };
  const onOutsideClick = (event: MouseEvent): void => {
    if (event.target instanceof Node && !menu.contains(event.target)) finish("dismissed");
  };
  const onEscape = (event: KeyboardEvent): void => {
    if (event.key === "Escape") {
      event.preventDefault();
      finish("dismissed");
    }
  };
  const items: Array<{ label: string; choice: string; danger?: boolean }> = [
    ...(!isArchived ? [{ label: isPinned ? "Unpin" : "Pin", choice: isPinned ? "unpin" : "pin" }] : []),
    { label: "Rename…", choice: "rename" },
    { label: "Export…", choice: "export" },
    { label: isArchived ? "Unarchive" : "Archive", choice: isArchived ? "unarchive" : "archive" },
    { label: "Delete…", choice: "delete", danger: true },
  ];
  for (const entry of items) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("role", "menuitem");
    button.dataset.testid = `preview-menu-${entry.choice}`;
    button.textContent = entry.label;
    button.style.cssText =
      `border:0;background:transparent;text-align:left;padding:7px 10px;border-radius:7px;` +
      `font:inherit;font-size:14px;cursor:pointer;color:${entry.danger ? "var(--danger,#e56b6f)" : "var(--ink)"};`;
    button.addEventListener("click", () => finish(entry.choice));
    menu.appendChild(button);
  }
  document.body.appendChild(menu);
  const menuRect = menu.getBoundingClientRect();
  const clampedTop = Math.max(8, Math.min(anchorRect?.top ?? 120, window.innerHeight - menuRect.height - 8));
  menu.style.top = `${Math.round(clampedTop)}px`;
  setTimeout(() => {
    document.addEventListener("mousedown", onOutsideClick, true);
    document.addEventListener("keydown", onEscape, true);
  }, 0);
}
