import { SessionBridge } from "../bridge/SessionBridge";
import { SessionDocument } from "./SessionDocument";
import { SessionSummary } from "./SessionSummary";
import { ChatMessage } from "./ChatMessage";
import { collectGeneratedImageNames } from "./ConversationBranches";
import type { ConversationTuning } from "./ConversationTuning";
import type { CanvasDocument } from "../documents/CanvasDocument";

const AUTOSAVE_DEBOUNCE_MILLISECONDS = 500;

/**
 * Owns the session lifecycle on top of the file bridge: the sidebar's session
 * list, the active document, and autosaving.
 *
 * Saves are debounced while a stream is growing, and forced immediately at every
 * terminal point (turn end, failure, stop, session switch), so a crash loses at
 * most the debounce window and a finished turn is never lost. Only staged
 * changes are written: a conversation that was merely opened is never saved.
 */
export class SessionStore {
  private readonly bridge: SessionBridge;
  private sessions: SessionSummary[] = [];
  private activeDocument: SessionDocument | null = null;
  private saveTimer: number | null = null;
  private saveInFlight: Promise<void> | null = null;
  /** True when messages were staged since the last successful write. Saving
   * stamps the update time, and the sidebar is ordered by it, so a save with
   * nothing new would move a conversation to the top just for being viewed. */
  private hasUnsavedChanges = false;

  public constructor(bridge: SessionBridge) {
    this.bridge = bridge;
  }

  public listSessions(): readonly SessionSummary[] {
    return this.sessions;
  }

  public activeSessionID(): string | null {
    const activeDocument = this.activeDocument;
    return activeDocument != null ? activeDocument.id : null;
  }

  public activeTitle(): string {
    const activeDocument = this.activeDocument;
    return activeDocument != null ? activeDocument.title : "";
  }

  public async refreshList(): Promise<void> {
    this.sessions = await this.bridge.list();
  }

  /** Opens a saved conversation. A missing or unreadable file returns null
   * and leaves the current conversation active: the controller keeps it on
   * screen in that case, so the store must keep saving it too. */
  public async open(id: string): Promise<SessionDocument | null> {
    // A failed write of the conversation being left must not block opening
    // another one; the failure was already reported where the save started.
    await this.flushPendingSave().catch(() => undefined);
    const openedDocument = await this.bridge.load(id).catch(() => null);
    if (openedDocument != null) {
      this.activeDocument = openedDocument;
      this.hasUnsavedChanges = false;
    }
    return openedDocument;
  }

  /** Starts a fresh, unsaved conversation. The document is written only when
   * the first turn gives it content, so abandoned new chats leave no files. */
  public startNew(): SessionDocument {
    const now = new Date().toISOString();
    this.activeDocument = new SessionDocument({
      id: SessionStore.newIdentifier(),
      title: "",
      createdAt: now,
      updatedAt: now,
      messages: [],
    });
    this.hasUnsavedChanges = false;
    return this.activeDocument;
  }

  /** Schedules a debounced save of the active document; when the timer fires,
   * only messages staged by then are written. */
  public scheduleSave(): void {
    if (!this.activeDocument) {
      return;
    }
    if (this.saveTimer !== null) {
      window.clearTimeout(this.saveTimer);
    }
    this.saveTimer = window.setTimeout(() => {
      this.saveTimer = null;
      // Nobody awaits a debounced save; a failure stays marked and is
      // retried at the next save, so it must not surface as unhandled.
      void this.saveNow().catch(() => undefined);
    }, AUTOSAVE_DEBOUNCE_MILLISECONDS);
  }

  /** Copies the live conversation into the active document ahead of a save. The
   * copy matters: the save path rewrites message states for persistence, and it
   * must never mutate the log the streaming view is reading. */
  public stageMessages(messages: readonly ChatMessage[]): void {
    if (!this.activeDocument) {
      return;
    }
    this.activeDocument.messages = messages.map((message) => SessionStore.cloneMessageForStaging(message));
    this.hasUnsavedChanges = true;
  }

  private static cloneMessageForStaging(message: ChatMessage): ChatMessage {
    return new ChatMessage({
      id: message.id,
      role: message.role,
      content: message.content,
      reasoning: message.reasoning,
      state: message.state,
      // Steps and segments are immutable values, so a copy of each list is
      // enough to keep the save path from mutating the log.
      toolSteps: [...message.toolSteps],
      segments: [...message.segments],
      alternates: message.alternates.map((branch) => branch.map((branchMessage) => SessionStore.cloneMessageForStaging(branchMessage))),
      activeAlternateIndex: message.activeAlternateIndex,
      attachments: [...message.attachments],
      createdAt: message.createdAt,
      metrics: message.metrics,
    });
  }

  /** Copies the active conversation's canvas documents ahead of a save. */
  public stageDocuments(documents: readonly CanvasDocument[]): void {
    if (!this.activeDocument) {
      return;
    }
    this.activeDocument.documents = [...documents];
    this.hasUnsavedChanges = true;
  }

  /** Stages per-conversation tuning (instructions, temperature, reasoning effort). */
  public stageTuning(tuning: ConversationTuning): void {
    if (!this.activeDocument) {
      return;
    }
    this.activeDocument.tuning = { ...tuning };
    this.hasUnsavedChanges = true;
  }

  /** Saves the active document immediately when it has changes: stamps the
   * update time, derives the title from the first user message when the
   * session is still untitled, and refreshes the sidebar list. Every store
   * mutation (`saveNow`, `rename`, `setConversationFlags`, `delete`) shares one
   * serialized queue so writes never overlap out of order or resurrect deleted
   * conversations. */
  public async saveNow(): Promise<void> {
    if (this.saveTimer !== null) {
      window.clearTimeout(this.saveTimer);
      this.saveTimer = null;
    }
    const document = this.activeDocument;
    if (!document || !this.hasUnsavedChanges) {
      if (this.saveInFlight !== null) {
        await this.saveInFlight;
        // If the in-flight save failed and re-marked the active document dirty,
        // retry once so callers like `open()` / `flushPendingSave()` never
        // silently drop unsaved changes.
        if (this.activeDocument !== null && this.hasUnsavedChanges) {
          await this.saveNow();
        }
      }
      return;
    }
    // Cleared before queueing so changes staged while this write is in flight
    // mark the conversation again.
    this.hasUnsavedChanges = false;
    await this.enqueueWrite(async () => {
      document.updatedAt = new Date().toISOString();
      document.messages = SessionDocument.persistableMessages(document.messages);
      if (document.title.length === 0) {
        document.title = SessionDocument.titleFromFirstUserMessage(document.messages);
      }
      // Snapshot inside the serialized queue so we observe confirmed post-rename
      // and post-flag-update fields rather than stale or rolled-back state.
      const snapshotToWrite = SessionStore.cloneDocumentForPersistence(document);
      try {
        await this.bridge.save(snapshotToWrite);
      } catch (saveFailure) {
        if (this.activeDocument === document) {
          this.hasUnsavedChanges = true;
        }
        throw saveFailure;
      }
      await this.refreshList();
    });
  }

  private enqueueWrite<T>(work: () => Promise<T>): Promise<T> {
    const previousWrite = this.saveInFlight;
    let trackedWrite: Promise<void> | null = null;
    const runWork = async (): Promise<T> => {
      try {
        return await work();
      } finally {
        if (this.saveInFlight === trackedWrite) {
          this.saveInFlight = null;
        }
      }
    };
    const write = previousWrite === null ? runWork() : previousWrite.then(runWork);
    trackedWrite = write.then(
      () => undefined,
      () => undefined,
    );
    this.saveInFlight = trackedWrite;
    return write;
  }

  private static cloneDocumentForPersistence(document: SessionDocument): SessionDocument {
    return new SessionDocument({
      id: document.id,
      title: document.title,
      createdAt: document.createdAt,
      updatedAt: document.updatedAt,
      messages: SessionDocument.persistableMessages(
        document.messages.map((message) => SessionStore.cloneMessageForStaging(message)),
      ),
      documents: [...document.documents],
      pinned: document.pinned,
      archived: document.archived,
      tuning: { ...document.tuning },
    });
  }

  /** Writes staged changes, scheduled or not, and waits for any write in
   * flight; keyed on unsaved changes rather than the timer so a staged change
   * without a scheduled save is never dropped by a switch. */
  public async flushPendingSave(): Promise<void> {
    await this.saveNow();
  }

  /** Renames a saved conversation. Serialized behind any pending save, and
   * updates the open conversation's in-memory title only after the host write
   * succeeds so a concurrent save can never persist a failed rename. */
  public async rename(id: string, title: string): Promise<void> {
    if (this.activeDocument?.id === id) {
      await this.flushPendingSave().catch(() => undefined);
    }
    await this.enqueueWrite(async () => {
      await this.bridge.rename(id, title);
      if (this.activeDocument?.id === id) {
        this.activeDocument.title = title;
      }
      await this.refreshList();
    });
  }

  /** Updates pin/archive flags directly in the stored conversation file
   * without bumping `updatedAt`, so organizing conversations preserves their
   * chronological order. Applies flags to a cloned snapshot first and updates
   * in-memory flags only after the write succeeds so failed writes never leak. */
  public async setConversationFlags(
    id: string,
    update: { pinned?: boolean; archived?: boolean },
  ): Promise<void> {
    if (this.activeDocument?.id === id) {
      await this.flushPendingSave().catch(() => undefined);
    }
    await this.enqueueWrite(async () => {
      const currentActive = this.activeDocument?.id === id ? this.activeDocument : null;
      const targetDocument = currentActive ?? (await this.bridge.load(id));
      if (targetDocument === null) {
        await this.refreshList();
        return;
      }
      let nextPinned = targetDocument.pinned;
      let nextArchived = targetDocument.archived;
      if (update.archived !== undefined) {
        nextArchived = update.archived;
        if (update.archived) {
          nextPinned = false;
        }
      }
      if (update.pinned !== undefined) {
        nextPinned = update.pinned;
        if (update.pinned) {
          nextArchived = false;
        }
      }
      const snapshotToWrite = SessionStore.cloneDocumentForPersistence(targetDocument);
      snapshotToWrite.pinned = nextPinned;
      snapshotToWrite.archived = nextArchived;
      await this.bridge.save(snapshotToWrite);
      targetDocument.pinned = nextPinned;
      targetDocument.archived = nextArchived;
      await this.refreshList();
    });
  }

  public async delete(id: string): Promise<void> {
    if (this.activeDocument?.id === id) {
      if (this.saveTimer !== null) {
        window.clearTimeout(this.saveTimer);
        this.saveTimer = null;
      }
      this.hasUnsavedChanges = false;
    }
    await this.enqueueWrite(async () => {
      await this.bridge.delete(id);
      if (this.activeDocument?.id === id) {
        this.activeDocument = null;
        this.hasUnsavedChanges = false;
      }
      await this.refreshList();
    });
  }

  /** Deletes a conversation and cleans up any generated images referenced
   * across its active and archived branches. */
  public async deleteWithImages(id: string, activeMessages: readonly ChatMessage[] | null): Promise<void> {
    const messages =
      activeMessages ??
      (await this.bridge.load(id).then((document) => (document != null ? document.messages : [])).catch(() => []));
    const generatedImageNames = collectGeneratedImageNames(messages);
    await this.delete(id);
    if (generatedImageNames.length > 0) {
      await this.bridge.deleteGeneratedImages(generatedImageNames).catch(() => undefined);
    }
  }

  private static newIdentifier(): string {
    return crypto.randomUUID();
  }
}
