import { ConversationSearch } from "../chat/ConversationSearch";
import type { SessionDocument } from "../chat/SessionDocument";
import type { SessionSummary } from "../chat/SessionSummary";

/** Newest conversations scanned when searching message bodies from the sidebar. */
const MAXIMUM_SEARCHED_CONVERSATIONS = 100;
/** Uncached sessions loaded in parallel per batch so first-time body search
 * stays responsive without saturating the native session bridge. */
const BODY_LOAD_BATCH_SIZE = 8;

/** One sidebar search result row, with optional excerpt and jump target. */
export interface SidebarSearchMatch {
  readonly id: string;
  readonly title: string;
  readonly updatedAt: string;
  readonly snippet: string | null;
  readonly messageID: string | null;
  readonly archived?: boolean;
}

/** What the sidebar search publishes on every query or list update. */
export interface SidebarSearchState {
  readonly query: string;
  readonly matches: readonly SidebarSearchMatch[];
  readonly isSearching: boolean;
}

export interface SidebarSearchDependencies {
  listSessions(): readonly SessionSummary[];
  loadSession(sessionID: string): Promise<SessionDocument | null>;
  currentSession(): SessionDocument | null;
  onResults(state: SidebarSearchState | null): void;
}

/**
 * Coordinates sidebar search: filters titles synchronously for instant feedback,
 * then scans message bodies in bounded batches using `ConversationSearch`,
 * caching each loaded document by `updatedAt` and pruning deleted sessions.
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
    const allSummaries = this.dependencies.listSessions();
    this.pruneDeletedCacheEntries(allSummaries);
    if (query.length === 0) {
      this.dependencies.onResults(null);
      return;
    }
    const summaries = allSummaries.slice(0, MAXIMUM_SEARCHED_CONVERSATIONS);
    const matchesByID = new Map<string, SidebarSearchMatch>();
    for (const summary of summaries) {
      const titleSnippet = ConversationSearch.snippetAround(summary.title, query);
      if (titleSnippet != null) {
        matchesByID.set(summary.id, {
          id: summary.id,
          title: summary.title,
          updatedAt: summary.updatedAt,
          snippet: null,
          messageID: null,
          archived: summary.archived,
        });
      }
    }
    this.dependencies.onResults({ query, matches: [...matchesByID.values()], isSearching: summaries.length > 0 });
    void this.searchBodies(activeGeneration, query, summaries, matchesByID);
  }

  /** Re-runs the current query after the session list changes (rename, delete,
   * or new reply) so search results never display stale or deleted entries. */
  public refresh(): void {
    if (this.latestQuery.length > 0) {
      this.updateQuery(this.latestQuery);
    }
  }

  public clear(): void {
    this.updateQuery("");
  }

  private pruneDeletedCacheEntries(liveSummaries: readonly SessionSummary[]): void {
    if (this.cachedSessions.size === 0) {
      return;
    }
    const liveIDs = new Set(liveSummaries.map((summary) => summary.id));
    for (const cachedSessionID of this.cachedSessions.keys()) {
      if (!liveIDs.has(cachedSessionID)) {
        this.cachedSessions.delete(cachedSessionID);
      }
    }
  }

  private async searchBodies(
    activeGeneration: number,
    query: string,
    candidates: readonly SessionSummary[],
    matchesByID: Map<string, SidebarSearchMatch>,
  ): Promise<void> {
    for (let batchStart = 0; batchStart < candidates.length; batchStart += BODY_LOAD_BATCH_SIZE) {
      if (activeGeneration !== this.searchGeneration) {
        return;
      }
      const batch = candidates.slice(batchStart, batchStart + BODY_LOAD_BATCH_SIZE);
      const loadedBatch = await Promise.all(batch.map((candidate) => this.documentFor(candidate)));
      if (activeGeneration !== this.searchGeneration) {
        return;
      }
      for (let offset = 0; offset < batch.length; offset += 1) {
        const candidate = batch[offset];
        const conversation = loadedBatch[offset];
        if (candidate === undefined || conversation == null) {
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
            archived: candidate.archived,
          });
        }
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
    const cachedEntry = this.cachedSessions.get(summary.id);
    if (cachedEntry != null && cachedEntry.updatedAt === summary.updatedAt) {
      return cachedEntry.document;
    }
    const loadedSession = await this.dependencies.loadSession(summary.id).catch(() => null);
    if (loadedSession != null) {
      this.cachedSessions.set(summary.id, { updatedAt: summary.updatedAt, document: loadedSession });
    }
    return loadedSession;
  }
}
