import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { ConversationSearch } from "../src/chat/ConversationSearch";
import { SessionDocument } from "../src/chat/SessionDocument";
import { SidebarSearch } from "../src/sidebar/SidebarSearch";
import type { SidebarSearchState } from "../src/sidebar/SidebarSearch";
import { SidebarView } from "../src/sidebar/SidebarView";
import { waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";

function makeConversation(
  id: string,
  title: string,
  updatedAt: string,
  messages: Array<{ id: string; role: ChatRole; content: string; reasoning?: string }>,
): SessionDocument {
  return new SessionDocument({
    id,
    title,
    createdAt: "2026-12-01T10:00:00.000Z",
    updatedAt,
    messages: messages.map((message) => new ChatMessage(message)),
  });
}

const VERONA_CHAT = makeConversation("verona", "Verona trip", "2026-12-02T10:00:00.000Z", [
  { id: "v-1", role: ChatRole.USER, content: "Where is Juliet's balcony?" },
  { id: "v-2", role: ChatRole.ASSISTANT, content: "It is on Via Cappello.", reasoning: "secretthoughtword" },
]);

const HAMLET_CHAT = makeConversation("hamlet", "Hamlet notes", "2026-12-03T10:00:00.000Z", [
  { id: "h-1", role: ChatRole.USER, content: "To be, or not to be." },
]);

function makeSidebarHarness() {
  const container = document.createElement("div");
  const newChatButton = document.createElement("button");
  const searchInput = document.createElement("input");
  searchInput.type = "search";
  const searchWrap = document.createElement("div");
  searchWrap.append(searchInput);
  const sessionList = document.createElement("ul");
  container.append(newChatButton, searchWrap, sessionList);
  document.body.replaceChildren(container);
  const selections: Array<{ id: string; messageID: string | null | undefined }> = [];
  const queries: string[] = [];
  const sidebar = new SidebarView({
    newChatButton,
    sessionList,
    searchInput,
    onSelect: (id, messageID) => selections.push({ id, messageID }),
    onNewChat: () => undefined,
    onConversationMenu: () => undefined,
    onRename: () => undefined,
    onSearchQuery: (query) => queries.push(query),
  });
  return { sidebar, searchInput, sessionList, selections, queries };
}

test("should_find_title_and_body_matches_and_ignore_reasoning_only_text", async () => {
  const documentsByID = new Map([[VERONA_CHAT.id, VERONA_CHAT], [HAMLET_CHAT.id, HAMLET_CHAT]]);
  const summaries = [
    { id: HAMLET_CHAT.id, title: HAMLET_CHAT.title, updatedAt: HAMLET_CHAT.updatedAt },
    { id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt },
  ];
  let loads = 0;
  let lastState: SidebarSearchState | null = null;
  const search = new SidebarSearch({
    listSessions: () => summaries,
    loadSession: async (id) => { loads += 1; return documentsByID.get(id) ?? null; },
    currentSession: () => null,
    onResults: (state) => { lastState = state; },
  });

  // Positive: title match appears synchronously before body loads settle.
  search.updateQuery("hamlet");
  assert.equal((lastState as SidebarSearchState | null)?.matches[0]?.id, "hamlet");
  await waitFor(() => lastState !== null && !lastState.isSearching, "hamlet search to finish");
  assert.equal((lastState as SidebarSearchState).matches.length, 1);
  assert.equal(loads, 2);

  // Positive: body match returns messageID and snippet; cache avoids reloading unchanged sessions.
  search.updateQuery("balcony");
  await waitFor(() => lastState !== null && !lastState.isSearching, "balcony search to finish");
  assert.equal(loads, 2, "cached sessions should not be reloaded while updatedAt matches");
  assert.deepEqual((lastState as SidebarSearchState).matches.map((match) => ({ id: match.id, messageID: match.messageID })), [
    { id: "verona", messageID: "v-1" },
  ]);
  assert.match((lastState as SidebarSearchState).matches[0]?.snippet ?? "", /balcony/i);

  // Edge: query matching only reasoning text returns no match.
  search.updateQuery("secretthoughtword");
  await waitFor(() => lastState !== null && !lastState.isSearching, "reasoning search to finish");
  assert.equal((lastState as SidebarSearchState).matches.length, 0);

  // Negative: absent query returns no match.
  search.updateQuery("macbeth");
  await waitFor(() => lastState !== null && !lastState.isSearching, "absent search to finish");
  assert.equal((lastState as SidebarSearchState).matches.length, 0);

  // Clearing restores null search state.
  search.clear();
  assert.equal(lastState, null);
});

test("should_render_highlighted_matches_empty_state_and_clear_on_escape", () => {
  const { sidebar, searchInput, sessionList, selections, queries } = makeSidebarHarness();
  sidebar.render({
    sessions: [{ id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt }],
    activeSessionID: null,
  });
  sidebar.renderSearchResults({
    query: "balcony",
    isSearching: false,
    matches: [{
      id: VERONA_CHAT.id,
      title: VERONA_CHAT.title,
      updatedAt: VERONA_CHAT.updatedAt,
      snippet: "Where is Juliet's balcony?",
      messageID: "v-1",
    }],
  });
  assert.equal(sessionList.querySelector(".sidebar__match-mark")?.textContent, "balcony");
  sessionList.querySelector<HTMLButtonElement>('[data-testid="session-search-match"]')?.click();
  assert.deepEqual(selections, [{ id: "verona", messageID: "v-1" }]);

  sidebar.renderSearchResults({
    query: "balcony",
    isSearching: false,
    matches: [{
      id: VERONA_CHAT.id,
      title: VERONA_CHAT.title,
      updatedAt: VERONA_CHAT.updatedAt,
      snippet: VERONA_CHAT.title,
      messageID: "v-1",
    }],
  });
  assert.equal(sessionList.querySelector(".sidebar__session-snippet"), null, "snippet identical to title is omitted");

  sidebar.renderSearchResults({ query: "missing", isSearching: false, matches: [] });
  assert.match(sessionList.querySelector('[data-testid="sidebar-search-empty"]')?.textContent ?? "", /No conversations match “missing”/);

  searchInput.value = "missing";
  searchInput.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
  assert.equal(searchInput.value, "");
  assert.deepEqual(queries, [""]);
  assert.deepEqual(ConversationSearch.highlightParts("No hit here", "missing"), null);
});

test("should_focus_sidebar_search_on_command_k_and_jump_to_matching_message", async () => {
  bootJourney();
  await waitUntilReady();
  sendUserMessage("Meet under the famous balcony at noon.");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "first turn to finish");
  const firstUserMessageID = document.querySelector<HTMLElement>("#transcript article.message--user")?.dataset.messageId ?? "";
  assert.ok(firstUserMessageID.length > 0);
  document.querySelector<HTMLButtonElement>('[data-testid="sidebar-new-chat"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 0, "new chat to open");

  window.dispatchEvent(new window.KeyboardEvent("keydown", { key: "k", metaKey: true, cancelable: true }));
  const searchInput = document.querySelector<HTMLInputElement>("#sidebar-search")!;
  assert.equal(document.activeElement?.id, "sidebar-search");

  searchInput.value = "balcony";
  searchInput.dispatchEvent(new window.Event("input"));
  await waitFor(
    () => document.querySelector(`[data-testid="session-search-match"][data-message-id="${firstUserMessageID}"]`) !== null,
    "search result with message target to appear",
  );
  document.querySelector<HTMLButtonElement>('[data-testid="session-search-match"]')?.click();
  await waitFor(() => document.getElementById(`message:user:${firstUserMessageID}`) !== null, "matching message to open");
  await waitFor(() => document.getElementById(`message:user:${firstUserMessageID}`)?.classList.contains("message--highlighted") === true, "message highlight to appear");

  // Command+K must not steal focus while an overlay such as the export sheet is open.
  const exportSheet = document.getElementById("export-sheet") as HTMLElement;
  exportSheet.hidden = false;
  (document.activeElement as HTMLElement | null)?.blur();
  window.dispatchEvent(new window.KeyboardEvent("keydown", { key: "k", metaKey: true, cancelable: true }));
  assert.notEqual(document.activeElement?.id, "sidebar-search");
  exportSheet.hidden = true;
});

test("should_clear_search_on_rename_prune_deleted_sessions_on_refresh_and_ignore_stale_loads", async () => {
  const { sidebar, searchInput, sessionList, queries } = makeSidebarHarness();
  sidebar.render({
    sessions: [{ id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt }],
    activeSessionID: VERONA_CHAT.id,
  });
  searchInput.value = "verona";
  sidebar.renderSearchResults({
    query: "verona",
    isSearching: false,
    matches: [{ id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt, snippet: null, messageID: null }],
  });
  sidebar.beginRename(VERONA_CHAT.id);
  assert.equal(searchInput.value, "");
  assert.equal(queries.at(-1), "");
  assert.ok(sessionList.querySelector('[data-testid="session-rename"]'), "rename field mounts cleanly after exiting search mode");

  // Deleted sessions vanish on refresh(), and stale slow loads cannot overwrite a newer query.
  let summaries = [
    { id: HAMLET_CHAT.id, title: HAMLET_CHAT.title, updatedAt: HAMLET_CHAT.updatedAt },
    { id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt },
  ];
  let resolveSlowLoad: ((session: SessionDocument | null) => void) | null = null;
  let lastState: SidebarSearchState | null = null;
  const search = new SidebarSearch({
    listSessions: () => summaries,
    loadSession: (sessionID) => {
      if (sessionID === VERONA_CHAT.id && resolveSlowLoad === null) {
        return new Promise((resolve) => { resolveSlowLoad = resolve; });
      }
      return Promise.resolve(sessionID === HAMLET_CHAT.id ? HAMLET_CHAT : VERONA_CHAT);
    },
    currentSession: () => null,
    onResults: (state) => { lastState = state; },
  });

  search.updateQuery("balcony");
  search.updateQuery("hamlet");
  assert.ok(resolveSlowLoad);
  (resolveSlowLoad as (session: SessionDocument | null) => void)(VERONA_CHAT);
  await waitFor(() => lastState !== null && !lastState.isSearching, "newer hamlet query to finish");
  assert.equal((lastState as SidebarSearchState).query, "hamlet");
  assert.deepEqual((lastState as SidebarSearchState).matches.map((match) => match.id), ["hamlet"]);

  // Deleting Hamlet and refreshing updates the active search results immediately.
  summaries = [{ id: VERONA_CHAT.id, title: VERONA_CHAT.title, updatedAt: VERONA_CHAT.updatedAt }];
  search.refresh();
  await waitFor(() => lastState !== null && !lastState.isSearching && lastState.matches.length === 0, "deleted session to disappear after refresh");
});
