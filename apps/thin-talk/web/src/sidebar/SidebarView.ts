import { ConversationSearch } from "../chat/ConversationSearch";
import { groupSessionsByDate, partitionSessionsForSidebar } from "./SidebarGrouping";
import type { SidebarSearchMatch, SidebarSearchState } from "./SidebarSearch";
import { SessionSummary } from "../chat/SessionSummary";
import { sidebarArtifactBadge } from "../agent/ConversationSkill";
import { createPinIcon } from "../ui/Icons";

const UNTITLED_SESSION_LABEL = "New chat";

/**
 * Sidebar layer: the new-chat button and the session list.
 *
 * This class renders the session list the controller publishes and reports
 * intents back (select, open the right-click menu, rename); it holds no
 * conversation state. The one thing it owns is an edit in progress: the row
 * being renamed keeps its field across re-renders, so a reply streaming in
 * elsewhere never wipes what the user is typing.
 */
export class SidebarView {
  private readonly newChatButton: HTMLButtonElement;
  private readonly sessionList: HTMLElement;
  private readonly searchInput: HTMLInputElement | null;
  private readonly onSelect: (id: string, messageID?: string | null) => void;
  private readonly onNewChat: () => void;
  private readonly onConversationMenu: (id: string) => void;
  private readonly onRename: (id: string, title: string) => void;
  private readonly onSearchQuery: ((query: string) => void) | null;
  private renameField: HTMLInputElement | null = null;
  private renamingSessionID: string | null = null;
  /** Set while the list is rebuilt: moving the rename field to its new row
   * can blur it, and that blur is not the user leaving the field. */
  private isRendering = false;
  private latestState: { sessions: readonly SessionSummary[]; activeSessionID: string | null } = { sessions: [], activeSessionID: null };
  private searchState: SidebarSearchState | null = null;
  private isArchivedExpanded = false;
  /** Memoized snapshot of the rendered session list so per-token streaming
   * publishes do not wipe and rebuild rows between mousedown and mouseup. */
  private renderedListSignature = "";

  public constructor(init: {
    newChatButton: HTMLButtonElement;
    sessionList: HTMLElement;
    searchInput?: HTMLInputElement | null;
    onSelect: (id: string, messageID?: string | null) => void;
    onNewChat: () => void;
    onConversationMenu: (id: string) => void;
    onRename: (id: string, title: string) => void;
    onSearchQuery?: (query: string) => void;
  }) {
    this.newChatButton = init.newChatButton;
    this.sessionList = init.sessionList;
    this.searchInput = init.searchInput ?? null;
    this.onSelect = init.onSelect;
    this.onNewChat = init.onNewChat;
    this.onConversationMenu = init.onConversationMenu;
    this.onRename = init.onRename;
    this.onSearchQuery = init.onSearchQuery ?? null;
    this.newChatButton.addEventListener("click", () => {
      this.clearSearch();
      this.onNewChat();
    });
    this.wireSearchInput();
    this.sessionList.addEventListener("click", (event) => {
      if (event.target instanceof Element && event.target.closest(".sidebar__archived-toggle") !== null) {
        this.isArchivedExpanded = !this.isArchivedExpanded;
        this.render(this.latestState);
        return;
      }
      const sessionID = SidebarView.sessionIDAt(event.target);
      if (sessionID == null || sessionID === this.renamingSessionID) {
        return;
      }
      // The row's "more" button opens the same menu a right-click does, for
      // everyone who would never think to right-click a conversation.
      if (event.target instanceof Element && event.target.closest(".sidebar__session-more") !== null) {
        this.onConversationMenu(sessionID);
        return;
      }
      const matchButton = event.target instanceof Element ? event.target.closest<HTMLElement>("[data-message-id]") : null;
      const targetMessageID = matchButton?.dataset.messageId ?? null;
      this.onSelect(sessionID, targetMessageID);
    });
    this.sessionList.addEventListener("contextmenu", (event) => {
      const id = SidebarView.sessionIDAt(event.target);
      if (id == null || id === this.renamingSessionID) {
        return;
      }
      // The page's own menu replaces WebKit's text menu (Look Up, Translate)
      // on a conversation row; elsewhere the default menu stays.
      event.preventDefault();
      this.onConversationMenu(id);
    });
  }

  public render(state: { sessions: readonly SessionSummary[]; activeSessionID: string | null }): void {
    this.latestState = state;
    if (this.searchState !== null) {
      this.renderedListSignature = "";
      this.renderSearchMatches(this.searchState);
      return;
    }
    if (this.renamingSessionID != null && !state.sessions.some((session) => session.id === this.renamingSessionID)) {
      this.endRename();
    }
    const nextSignature = this.listRenderSignature(state);
    if (nextSignature === this.renderedListSignature && this.sessionList.childElementCount > 0) {
      return;
    }
    this.renderedListSignature = nextSignature;
    this.isRendering = true;
    this.sessionList.textContent = "";
    const { pinned, regular, archived } = partitionSessionsForSidebar(state.sessions);
    const showArchived =
      this.isArchivedExpanded || archived.some((session) => session.id === state.activeSessionID);

    if (pinned.length > 0) {
      this.appendGroupHeader("Pinned", "sidebar-group-pinned");
      pinned.forEach((session) => this.appendSessionRow(session, state.activeSessionID));
    }
    const dateGroups = groupSessionsByDate(regular);
    for (const dateGroup of dateGroups) {
      this.appendGroupHeader(dateGroup.label, "sidebar-date-group", dateGroup.key);
      dateGroup.sessions.forEach((session) => this.appendSessionRow(session, state.activeSessionID));
    }

    if (archived.length > 0) {
      this.appendArchivedHeader(archived.length, showArchived);
      if (showArchived) {
        archived.forEach((session) => this.appendSessionRow(session, state.activeSessionID));
      }
    }
    this.renameField?.focus();
    this.isRendering = false;
  }

  private listRenderSignature(state: { sessions: readonly SessionSummary[]; activeSessionID: string | null }): string {
    return JSON.stringify([
      new Date().toDateString(),
      state.activeSessionID,
      this.renamingSessionID,
      this.isArchivedExpanded,
      state.sessions.map((session) => [session.id, session.title, session.updatedAt, session.skill, session.pinned, session.archived]),
    ]);
  }

  private appendGroupHeader(label: string, testID: string, groupKey?: string): void {
    const header = document.createElement("li");
    header.setAttribute("role", "presentation");
    header.className = "sidebar__group-header";
    header.dataset.testid = testID;
    if (groupKey !== undefined) {
      header.dataset.groupKey = groupKey;
    }
    header.textContent = label;
    this.sessionList.appendChild(header);
  }

  private appendArchivedHeader(count: number, isExpanded: boolean): void {
    const header = document.createElement("li");
    header.setAttribute("role", "presentation");
    header.className = "sidebar__archived-header";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "sidebar__archived-toggle";
    toggle.dataset.testid = "sidebar-archived-toggle";
    toggle.setAttribute("aria-expanded", String(isExpanded));
    const chevron = document.createElement("span");
    chevron.className = "sidebar__archived-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.textContent = "▸";
    const label = document.createElement("span");
    label.textContent = "Archived";
    const countBadge = document.createElement("span");
    countBadge.className = "sidebar__archived-count";
    countBadge.textContent = String(count);
    toggle.append(chevron, label, countBadge);
    header.appendChild(toggle);
    this.sessionList.appendChild(header);
  }

  private appendSessionRow(session: SessionSummary, activeSessionID: string | null): void {
    const item = document.createElement("li");
    item.className = session.archived ? "sidebar__session-row sidebar__session-row--archived" : "sidebar__session-row";
    if (session.id === this.renamingSessionID && this.renameField != null) {
      item.appendChild(this.renameField);
    } else {
      item.append(SidebarView.sessionButton(session, session.id === activeSessionID), SidebarView.moreButton(session));
    }
    this.sessionList.appendChild(item);
  }

  /** Shows filtered conversation matches, or restores the full list for null. */
  public renderSearchResults(searchState: SidebarSearchState | null): void {
    this.searchState = searchState;
    this.renderedListSignature = "";
    if (searchState === null) {
      this.render(this.latestState);
      return;
    }
    this.renderSearchMatches(searchState);
  }

  /** Focuses and selects the sidebar search box for ⌘K. */
  public focusSearch(): void {
    this.searchInput?.focus();
    this.searchInput?.select();
  }

  /** Clears an active search filter and restores the full conversation list. */
  public clearSearch(): void {
    if (this.searchInput !== null && this.searchInput.value.length > 0) {
      this.searchInput.value = "";
      this.searchInput.parentElement?.classList.remove("sidebar__search--has-query");
    }
    if (this.searchState !== null) {
      this.searchState = null;
      this.onSearchQuery?.("");
      this.render(this.latestState);
    }
  }

  private wireSearchInput(): void {
    if (this.searchInput === null || this.onSearchQuery === null) {
      return;
    }
    const searchInput = this.searchInput;
    const onSearchQuery = this.onSearchQuery;
    const syncHasQuery = (): void => {
      searchInput.parentElement?.classList.toggle("sidebar__search--has-query", searchInput.value.length > 0);
    };
    searchInput.addEventListener("input", () => {
      syncHasQuery();
      onSearchQuery(searchInput.value);
    });
    searchInput.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") {
        return;
      }
      event.preventDefault();
      if (searchInput.value.length > 0) {
        searchInput.value = "";
        syncHasQuery();
        onSearchQuery("");
      } else {
        searchInput.blur();
      }
    });
  }

  private renderSearchMatches(searchState: SidebarSearchState): void {
    this.isRendering = true;
    this.sessionList.textContent = "";
    if (searchState.matches.length === 0) {
      const emptyItem = document.createElement("li");
      emptyItem.className = "sidebar__search-empty";
      emptyItem.dataset.testid = "sidebar-search-empty";
      emptyItem.textContent = searchState.isSearching ? "Searching…" : `No conversations match “${searchState.query}”.`;
      this.sessionList.appendChild(emptyItem);
      this.isRendering = false;
      return;
    }
    for (const match of searchState.matches) {
      const sessionRow = document.createElement("li");
      sessionRow.className = "sidebar__session-row";
      sessionRow.appendChild(SidebarView.searchMatchButton(match, searchState.query, match.id === this.latestState.activeSessionID));
      this.sessionList.appendChild(sessionRow);
    }
    this.isRendering = false;
  }

  /** Turns one row into a title field, its text selected for replacing.
   * Clears an active search first so the rename field mounts cleanly. */
  public beginRename(sessionID: string): void {
    if (this.searchState !== null) {
      this.clearSearch();
    }
    const renamedSession = this.latestState.sessions.find((session) => session.id === sessionID);
    if (renamedSession == null) {
      return;
    }
    const renameField = document.createElement("input");
    renameField.type = "text";
    renameField.className = "sidebar__session-rename";
    renameField.dataset.testid = "session-rename";
    renameField.dataset.sessionId = sessionID;
    renameField.setAttribute("aria-label", "Conversation name");
    renameField.value = renamedSession.title;
    renameField.addEventListener("keydown", (event) => this.handleRenameKey(event));
    renameField.addEventListener("blur", () => {
      if (!this.isRendering) {
        this.commitRename();
      }
    });
    this.renameField = renameField;
    this.renamingSessionID = sessionID;
    this.renderedListSignature = "";
    this.render(this.latestState);
    renameField.select();
  }

  private handleRenameKey(event: KeyboardEvent): void {
    if (event.key === "Enter") {
      event.preventDefault();
      this.commitRename();
    } else if (event.key === "Escape") {
      event.preventDefault();
      this.endRenameInPlace();
    }
  }

  private commitRename(): void {
    const renamedSessionID = this.renamingSessionID;
    const requestedTitle = this.renameField?.value ?? "";
    if (renamedSessionID == null) {
      return;
    }
    // Ended before reporting, so a second blur finds no edit in progress and
    // cannot report the same rename twice.
    this.endRenameInPlace();
    this.onRename(renamedSessionID, requestedTitle);
  }

  /** Puts the renamed row's button back in place of the field, touching no
   * other row. Rebuilding the whole list here would replace the row the user
   * just pressed (pressing another chat is what blurs the field), and the
   * click on it would then never arrive. */
  private endRenameInPlace(): void {
    const renameField = this.renameField;
    const renamedSessionID = this.renamingSessionID;
    this.endRename();
    this.renderedListSignature = "";
    const renamedSession = this.latestState.sessions.find((session) => session.id === renamedSessionID);
    if (renameField == null || renamedSession == null || renameField.parentElement == null) {
      this.render(this.latestState);
      return;
    }
    renameField.replaceWith(SidebarView.sessionButton(renamedSession, renamedSession.id === this.latestState.activeSessionID), SidebarView.moreButton(renamedSession));
  }

  private endRename(): void {
    this.renamingSessionID = null;
    this.renameField = null;
  }

  private static sessionIDAt(target: EventTarget | null): string | null {
    if (!(target instanceof Element)) {
      return null;
    }
    const item = target.closest<HTMLElement>("[data-session-id], [data-more-for-session-id]");
    const id = item?.dataset.sessionId ?? item?.dataset.moreForSessionId;
    return id != null && id.length > 0 ? id : null;
  }

  /** The row's "more" button: Rename, Export and Delete, the right-click
   * menu made visible. It shows while the pointer is over the row or the
   * keyboard is on it. */
  private static moreButton(session: SessionSummary): HTMLButtonElement {
    const displayedTitle = session.title.length > 0 ? session.title : UNTITLED_SESSION_LABEL;
    const moreButton = document.createElement("button");
    moreButton.type = "button";
    moreButton.className = "sidebar__session-more";
    moreButton.dataset.testid = "session-more";
    // Its own attribute: `data-session-id` marks the row's title button alone,
    // which is what the rest of the page looks a conversation up by.
    moreButton.dataset.moreForSessionId = session.id;
    moreButton.textContent = "⋯";
    moreButton.title = "Pin, archive, rename, export or delete";
    moreButton.setAttribute("aria-label", `More for ${displayedTitle}: pin, archive, rename, export or delete`);
    return moreButton;
  }

  private static sessionButton(session: SessionSummary, isActive: boolean): HTMLButtonElement {
    const displayedTitle = session.title.length > 0 ? session.title : UNTITLED_SESSION_LABEL;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sidebar__session-item";
    button.dataset.testid = "session-item";
    button.dataset.sessionId = session.id;
    button.title = displayedTitle;
    if (isActive) {
      button.classList.add("sidebar__session-item--active");
      button.setAttribute("aria-current", "true");
    }
    if (session.pinned && !session.archived) {
      const pinIcon = document.createElement("span");
      pinIcon.className = "sidebar__pin-icon";
      pinIcon.setAttribute("aria-hidden", "true");
      pinIcon.appendChild(createPinIcon());
      button.appendChild(pinIcon);
    }
    const title = document.createElement("span");
    title.className = "sidebar__session-title";
    title.textContent = displayedTitle;
    button.appendChild(title);
    const artifactBadge = sidebarArtifactBadge(session.skill);
    if (artifactBadge !== null) {
      const badge = document.createElement("span");
      badge.className = `sidebar__artifact-badge sidebar__artifact-badge--${artifactBadge.kind}`;
      badge.dataset.testid = "sidebar-artifact-badge";
      badge.textContent = artifactBadge.label;
      button.appendChild(badge);
    }
    return button;
  }

  private static searchMatchButton(match: SidebarSearchMatch, query: string, isActive: boolean): HTMLButtonElement {
    const displayedTitle = match.title.length > 0 ? match.title : UNTITLED_SESSION_LABEL;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sidebar__session-item sidebar__session-item--match";
    button.dataset.testid = "session-search-match";
    button.dataset.sessionId = match.id;
    if (match.messageID != null) {
      button.dataset.messageId = match.messageID;
    }
    button.title = displayedTitle;
    if (isActive) {
      button.classList.add("sidebar__session-item--active");
      button.setAttribute("aria-current", "true");
    }
    const titleRow = document.createElement("span");
    titleRow.className = "sidebar__search-title-row";
    const title = document.createElement("span");
    title.className = "sidebar__session-title";
    SidebarView.appendHighlightedText(title, displayedTitle, query);
    titleRow.appendChild(title);
    if (match.archived === true) {
      const archivedBadge = document.createElement("span");
      archivedBadge.className = "sidebar__search-badge";
      archivedBadge.dataset.testid = "sidebar-search-archived-badge";
      archivedBadge.textContent = "Archived";
      titleRow.appendChild(archivedBadge);
    }
    button.appendChild(titleRow);
    if (match.snippet != null && match.snippet !== displayedTitle) {
      const snippet = document.createElement("span");
      snippet.className = "sidebar__session-snippet";
      SidebarView.appendHighlightedText(snippet, match.snippet, query);
      button.appendChild(snippet);
    }
    return button;
  }

  private static appendHighlightedText(container: HTMLElement, text: string, query: string): void {
    const parts = ConversationSearch.highlightParts(text, query);
    if (parts === null) {
      container.textContent = text;
      return;
    }
    const mark = document.createElement("mark");
    mark.className = "sidebar__match-mark";
    mark.textContent = parts.match;
    container.append(parts.before, mark, parts.after);
  }
}
