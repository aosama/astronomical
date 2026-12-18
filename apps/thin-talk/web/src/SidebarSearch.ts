import { ConversationSearch } from "./ConversationSearch";
import type { SessionDocument } from "./SessionDocument";
import type { SessionSummary } from "./SessionSummary";

/** Newest conversations scanned when searching message bodies from the sidebar. */
const MAXIMUM_SEARCHED_CONVERSATIONS = 100;

/** One sidebar search result row, with optional excerpt and jump target. */
export interface SidebarSearchMatch {
  readonly id: string;
  readonly title: string;
  readonly updatedAt: string;
  readonly snippet: string | null;
  readonly messageID: string | null;
}

/** What the sidebar search publishes on every query or list update. */
export interface SidebarSearchState {
  readonly query: string;
  readonly matches: readonly SidebarSearchMatch[];
  readonly isSearching: boolean;
}

export interface SidebarSearchDependencies {
  listSessions(): readonly SessionSummary[];
  loadSession(id: string): Promise<SessionDocument | null>;
  currentSession(): SessionDocument | null;
  onResults(state: SidebarSearchState | null): void;
}

/**
 * Coordinates sidebar search: filters titles synchronously for instant feedback,
 * then scans message bodies using `ConversationSearch`, caching each loaded
 * document by `updatedAt` so repeated keystrokes stay within a frame.
 */
export class SidebarSearch {
  private readonly dependencies: SidebarSearchDependencies;
  private readonly cachedSessions = new Map<string, { updatedAt: string; document: SessionDocument }>();
  private latestQuery = "";
  private searchGeneration = 0;

  public constructor(dependencies: SidebarSearchDependencies) {
    this.dependencies = dependencies;
  }

  public get query(): string {
    return this.latestQuery;
  }

  public updateQuery(rawQuery: string): void {
    const query = rawQuery.trim();
    this.latestQuery = query;
    this.searchGeneration += 1;
    const activeGeneration = this.searchGeneration;
    if (query.length === 0) {
      this.dependencies.onResults(null);
      return;
    }
    const summaries = this.dependencies.listSessions().slice(0, MAXIMUM_SEARCHED_CONVERSATIONS);
    const matchesByID = new Map<string, SidebarSearchMatch>();
    const bodyCandidates: SessionSummary[] = [];
    for (const summary of summaries) {
      const titleSnippet = ConversationSearch.snippetAround(summary.title, query);
      if (titleSnippet != null) {
        matchesByID.set(summary.id, {
          id: summary.id,
          title: summary.title,
          updatedAt: summary.updatedAt,
          snippet: null,
          messageID: null,
        });
      }
      bodyCandidates.push(summary);
    }
    this.dependencies.onResults({ query, matches: [...matchesByID.values()], isSearching: bodyCandidates.length > 0 });
    void this.searchBodies(activeGeneration, query, bodyCandidates, matchesByID);
  }

  public clear(): void {
    this.updateQuery("");
  }

  private async searchBodies(
    activeGeneration: number,
    query: string,
    candidates: readonly SessionSummary[],
    matchesByID: Map<string, SidebarSearchMatch>,
  ): Promise<void> {
    for (const candidate of candidates) {
      if (activeGeneration !== this.searchGeneration) {
        return;
      }
      const conversation = await this.documentFor(candidate);
      if (activeGeneration !== this.searchGeneration) {
        return;
      }
      if (conversation == null) {
        continue;
      }
      const bodyMatch = ConversationSearch.firstMessageMatchWithID(conversation, query);
      if (bodyMatch != null) {
        matchesByID.set(candidate.id, {
          id: candidate.id,
          title: candidate.title,
          updatedAt: candidate.updatedAt,
          snippet: bodyMatch.snippet,
          messageID: bodyMatch.messageID,
        });
      }
    }
    if (activeGeneration !== this.searchGeneration) {
      return;
    }
    const orderedMatches = candidates
      .map((candidate) => matchesByID.get(candidate.id))
      .filter((match): match is SidebarSearchMatch => match !== undefined);
    this.dependencies.onResults({ query, matches: orderedMatches, isSearching: false });
  }

  /** Uses the live in-memory session when it is the active chat so newly sent
   * messages are searchable before the debounced save lands. */
  private async documentFor(summary: SessionSummary): Promise<SessionDocument | null> {
    const activeDocument = this.dependencies.currentSession();
    if (activeDocument != null && activeDocument.id === summary.id) {
      return activeDocument;
    }
    const cached = this.cachedSessions.get(summary.id);
    if (cached != null && cached.updatedAt === summary.updatedAt) {
      return cached.document;
    }
    const loaded = await this.dependencies.loadSession(summary.id).catch(() => null);
    if (loaded != null) {
      this.cachedSessions.set(summary.id, { updatedAt: summary.updatedAt, document: loaded });
    }
    return loaded;
  }
}
