import type { ChatMessage } from "./ChatMessage";
import type { ConversationTuning } from "./ConversationTuning";
import type { CanvasDocument } from "../documents/CanvasDocument";
import type { SessionStore } from "./SessionStore";

export interface ChatSessionHost {
  readonly store: SessionStore;
  readonly currentMessages: () => readonly ChatMessage[];
  readonly currentGeneration: () => number;
  readonly bumpGeneration: () => number;
  readonly settleActiveStream: () => Promise<void>;
  readonly resetToFreshConversation: () => void;
  readonly applyOpenedSession: (document: {
    messages: ChatMessage[];
    tuning: ConversationTuning;
    documents: readonly CanvasDocument[];
  }) => void;
  readonly surfacePersistenceFailure: (fallbackMessage: string, error: unknown) => void;
  readonly publish: () => void;
}

/**
 * Coordinates conversation lifecycle transitions (restore, new, open, rename,
 * pin, archive, delete) on top of SessionStore while respecting active streams,
 * session generation guards, and persistence failure reporting.
 */
export class ChatSessionActions {
  private readonly host: ChatSessionHost;

  public constructor(host: ChatSessionHost) {
    this.host = host;
  }

  public async restoreMostRecentSession(): Promise<void> {
    await this.host.store.refreshList();
    const sessions = this.host.store.listSessions().filter((session) => !session.archived);
    sessions.sort((first, second) => second.updatedAt.localeCompare(first.updatedAt));
    const mostRecent = sessions[0];
    const document = mostRecent ? await this.host.store.open(mostRecent.id) : null;
    if (document) {
      this.host.applyOpenedSession(document);
    } else {
      this.host.resetToFreshConversation();
    }
  }

  public async newChat(): Promise<void> {
    await this.host.settleActiveStream();
    await this.host.store.saveNow().catch(() => undefined);
    this.host.resetToFreshConversation();
    this.host.publish();
  }

  public async openSession(id: string): Promise<void> {
    if (id === this.host.store.activeSessionID()) {
      return;
    }
    // Bump sessionGeneration upfront so any in-flight attachment persistence
    // or superseded openSession call aborts rather than racing the new load.
    const openGeneration = this.host.bumpGeneration();
    await this.host.settleActiveStream();
    await this.host.store.saveNow().catch(() => undefined);
    if (this.host.currentGeneration() !== openGeneration) {
      return;
    }
    const document = await this.host.store.open(id);
    if (this.host.currentGeneration() !== openGeneration) {
      return;
    }
    if (!document) {
      await this.host.store.refreshList().catch(() => undefined);
      this.host.publish();
      return;
    }
    await this.host.settleActiveStream();
    if (this.host.currentGeneration() !== openGeneration) {
      return;
    }
    this.host.applyOpenedSession(document);
    this.host.publish();
  }

  /** Renames one conversation. A blank or unchanged title keeps the old one,
   * so an accidental Enter on an emptied field never leaves a nameless chat. */
  public async renameSession(id: string, requestedTitle: string): Promise<void> {
    const newTitle = requestedTitle.trim();
    const currentTitle = this.host.store.listSessions().find((session) => session.id === id)?.title;
    if (newTitle.length === 0 || newTitle === currentTitle) {
      this.host.publish();
      return;
    }
    await this.host.store.rename(id, newTitle).catch(() => this.host.store.refreshList().catch(() => undefined));
    this.host.publish();
  }

  public async setSessionPinned(id: string, pinned: boolean): Promise<void> {
    try {
      await this.host.store.setConversationFlags(id, { pinned });
    } catch (error) {
      this.host.surfacePersistenceFailure("Could not update pinned status.", error);
      await this.host.store.refreshList().catch(() => undefined);
    }
    this.host.publish();
  }

  public async setSessionArchived(id: string, archived: boolean): Promise<void> {
    const isArchivingActive = archived && id === this.host.store.activeSessionID();
    if (isArchivingActive) {
      await this.host.settleActiveStream();
    }
    try {
      await this.host.store.setConversationFlags(id, { archived });
      if (isArchivingActive) {
        this.host.resetToFreshConversation();
      }
    } catch (error) {
      this.host.surfacePersistenceFailure("Could not update archive status.", error);
      await this.host.store.refreshList().catch(() => undefined);
    }
    this.host.publish();
  }

  /** Deletes one conversation; deleting the open one also clears the screen
   * and starts a fresh conversation, so later turns save to a new file. */
  public async deleteSession(id: string): Promise<void> {
    const isDeletingActiveSession = id === this.host.store.activeSessionID();
    if (isDeletingActiveSession) {
      await this.host.settleActiveStream();
      await this.host.store.flushPendingSave().catch(() => undefined);
    }
    try {
      await this.host.store.deleteWithImages(id, isDeletingActiveSession ? this.host.currentMessages() : null);
      if (isDeletingActiveSession) {
        this.host.resetToFreshConversation();
      }
    } catch (error) {
      this.host.surfacePersistenceFailure("Could not delete conversation.", error);
      await this.host.store.refreshList().catch(() => undefined);
    }
    this.host.publish();
  }
}
