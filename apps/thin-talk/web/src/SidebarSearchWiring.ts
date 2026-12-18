import { ChatMessage } from "./ChatMessage";
import { SessionDocument } from "./SessionDocument";
import type { SessionBridge } from "./SessionBridge";
import type { SessionStore } from "./SessionStore";
import type { SessionSummary } from "./SessionSummary";
import { SidebarSearch } from "./SidebarSearch";
import type { SidebarView } from "./SidebarView";
import type { TranscriptView } from "./TranscriptView";

/** True when any modal overlay is open and owns keyboard focus. */
function isBlockingOverlayOpen(): boolean {
  for (const overlaySelector of ["#settings", "#get-started", "#export-sheet", "#pick-bar"]) {
    const overlay = document.querySelector<HTMLElement>(overlaySelector);
    if (overlay !== null && !overlay.hidden) {
      return true;
    }
  }
  return false;
}

/** Snapshot of the currently open conversation's live messages so unsaved
 * messages remain findable before the debounced save lands. */
function currentTranscriptSession(store: SessionStore, transcript: TranscriptView): SessionDocument | null {
  const activeID = store.activeSessionID();
  if (activeID == null) {
    return null;
  }
  const activeSummary = store.listSessions().find((session) => session.id === activeID);
  return new SessionDocument({
    id: activeID,
    title: activeSummary?.title ?? "",
    createdAt: "",
    updatedAt: activeSummary?.updatedAt ?? "",
    messages: transcript.latestMessages().map((message) => new ChatMessage({
      id: message.id, role: message.role, content: message.markdown, reasoning: message.reasoning,
    })),
  });
}

function sessionListSignature(sessions: readonly SessionSummary[]): string {
  return sessions.map((session) => `${session.id}:${session.title}:${session.updatedAt}`).join("\n");
}

/** Wires SidebarSearch, ⌘K / Ctrl+K focus shortcut (respecting open overlays),
 * and automatic search refresh whenever the session list changes. */
export function wireSidebarSearch(init: {
  sidebar: SidebarView;
  store: SessionStore;
  bridge: SessionBridge;
  transcript: TranscriptView;
}): {
  search: SidebarSearch;
  onSessionsPublished(sessions: readonly SessionSummary[]): void;
} {
  const search = new SidebarSearch({
    listSessions: () => init.store.listSessions(),
    loadSession: (sessionID) => init.bridge.load(sessionID),
    currentSession: () => currentTranscriptSession(init.store, init.transcript),
    onResults: (searchState) => init.sidebar.renderSearchResults(searchState),
  });
  window.addEventListener("keydown", (event) => {
    if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== "k" || event.shiftKey || event.altKey) {
      return;
    }
    if (isBlockingOverlayOpen()) {
      return;
    }
    event.preventDefault();
    init.sidebar.focusSearch();
  });
  let lastSignature = "";
  return {
    search,
    onSessionsPublished: (sessions) => {
      const nextSignature = sessionListSignature(sessions);
      if (nextSignature !== lastSignature) {
        lastSignature = nextSignature;
        search.refresh();
      }
    },
  };
}
