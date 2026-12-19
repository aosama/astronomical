import { CanvasDocument, MAXIMUM_DOCUMENT_REVISIONS, normalizeDocumentLanguage, normalizeDocumentTitle, parseDocumentKind } from "./CanvasDocument";
import type { CanvasDocumentKind, DocumentEditor } from "./CanvasDocument";

/** Whether the document pane shows rendered Markdown or raw editable Markdown. */
export type DocumentPaneMode = "preview" | "edit";

/** Immutable view snapshot published whenever documents or pane visibility change. */
export interface DocumentPaneSnapshot {
  readonly documents: readonly CanvasDocument[];
  readonly activeDocument: CanvasDocument | null;
  readonly isOpen: boolean;
  readonly mode: DocumentPaneMode;
}

export interface DocumentUpdatePatch {
  readonly documentID: string;
  readonly title?: string;
  readonly content?: string;
  readonly kind?: CanvasDocumentKind;
  readonly language?: string | null;
  readonly oldText?: string;
  readonly newText?: string;
  readonly editedBy?: DocumentEditor;
}

export interface DocumentStoreOptions {
  /** Called whenever persisted document data changes; `immediate` is true for
   * tool calls and explicit actions, false while the user types so saves stay debounced. */
  readonly onDocumentsChanged?: (documents: readonly CanvasDocument[], immediate: boolean) => void;
  /** Clock override for deterministic tests. */
  readonly now?: () => string;
  /** Identifier generator override for deterministic tests. */
  readonly createIdentifier?: () => string;
}

/**
 * Holds the active conversation's canvas documents and pane UI state (open/closed,
 * active selection, preview/edit mode). Keeps document mutations out of
 * `ChatController` and `DocumentPaneView` while notifying the controller whenever
 * durable session data changes.
 */
export class DocumentStore {
  private documents: CanvasDocument[] = [];
  private activeDocumentID: string | null = null;
  private isOpen = false;
  private mode: DocumentPaneMode = "preview";
  private unflushedUserEditDocumentID: string | null = null;
  private readonly listeners = new Set<(snapshot: DocumentPaneSnapshot) => void>();
  private readonly onDocumentsChanged: ((documents: readonly CanvasDocument[], immediate: boolean) => void) | null;
  private readonly now: () => string;
  private readonly createIdentifier: () => string;

  public constructor(options: DocumentStoreOptions = {}) {
    this.onDocumentsChanged = options.onDocumentsChanged ?? null;
    this.now = options.now ?? (() => new Date().toISOString());
    this.createIdentifier = options.createIdentifier ?? (() => crypto.randomUUID());
  }

  public subscribe(listener: (snapshot: DocumentPaneSnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public snapshot(): DocumentPaneSnapshot {
    const activeDocument = this.activeDocumentID != null ? this.findDocument(this.activeDocumentID) : null;
    return {
      documents: [...this.documents],
      activeDocument,
      isOpen: this.isOpen && activeDocument !== null,
      mode: this.mode,
    };
  }

  public listDocuments(): readonly CanvasDocument[] {
    return [...this.documents];
  }

  public findDocument(documentID: string): CanvasDocument | null {
    return this.documents.find((document) => document.id === documentID) ?? null;
  }

  /** Replaces the loaded documents when switching conversations or starting a new
   * chat. Does not emit `onDocumentsChanged` because nothing was edited yet. */
  public loadForSession(sessionDocuments: readonly CanvasDocument[]): void {
    this.documents = [...sessionDocuments];
    this.activeDocumentID = this.documents[this.documents.length - 1]?.id ?? null;
    // Start collapsed when switching sessions so the conversation remains the
    // focus until the user opens a document card or the pill.
    this.isOpen = false;
    this.mode = "preview";
    this.unflushedUserEditDocumentID = null;
    this.publish();
  }

  public createDocument(
    title: string,
    content: string,
    editedBy: DocumentEditor = "assistant",
    kind: CanvasDocumentKind = "markdown",
    language: string | null = null,
    initialMode: DocumentPaneMode = "preview",
  ): CanvasDocument {
    const timestamp = this.now();
    const createdDocument = new CanvasDocument({
      id: this.createIdentifier(),
      title,
      content,
      kind,
      language,
      createdAt: timestamp,
      updatedAt: timestamp,
      version: 1,
      lastEditedBy: editedBy,
    });
    this.documents.push(createdDocument);
    this.activeDocumentID = createdDocument.id;
    this.isOpen = true;
    this.mode = initialMode;
    this.notifyPersisted(true);
    this.publish();
    return createdDocument;
  }

  /** Updates an existing document's title and/or content (either full replacement
   * or an exact unique `oldText` -> `newText` substitution). Throws a descriptive
   * error when the document is missing or the patch is invalid/ambiguous. */
  public updateDocument(patch: DocumentUpdatePatch): CanvasDocument {
    const documentIndex = this.documents.findIndex((document) => document.id === patch.documentID);
    if (documentIndex === -1) {
      throw new Error(`No document found with id "${patch.documentID}".`);
    }
    const existingDocument = this.documents[documentIndex] as CanvasDocument;
    const nextContent = DocumentStore.resolveUpdatedContent(existingDocument.content, patch);
    const nextTitle = patch.title !== undefined ? normalizeDocumentTitle(patch.title) : existingDocument.title;
    const nextKind = patch.kind !== undefined ? parseDocumentKind(patch.kind) : existingDocument.kind;
    const nextLanguage = patch.language !== undefined ? normalizeDocumentLanguage(patch.language) : existingDocument.language;
    if (patch.title === undefined && nextContent === null && patch.kind === undefined && patch.language === undefined) {
      throw new Error("Provide content, both old_text and new_text, or a new title to update the document.");
    }
    const nextRevisions = [...existingDocument.revisions, existingDocument.toRevision()].slice(-MAXIMUM_DOCUMENT_REVISIONS);
    const updatedDocument = new CanvasDocument({
      id: existingDocument.id,
      title: nextTitle,
      content: nextContent ?? existingDocument.content,
      kind: nextKind,
      language: nextLanguage,
      createdAt: existingDocument.createdAt,
      updatedAt: this.now(),
      version: existingDocument.version + 1,
      lastEditedBy: patch.editedBy ?? "assistant",
      revisions: nextRevisions,
    });
    this.documents[documentIndex] = updatedDocument;
    this.activeDocumentID = updatedDocument.id;
    this.isOpen = true;
    this.notifyPersisted(true);
    this.publish();
    return updatedDocument;
  }

  /** Applies a user's live edit to the document without stealing focus or
   * forcing a mode switch. Persists via the debounced save path. */
  public editDocumentByUser(documentID: string, content: string): CanvasDocument | null {
    const documentIndex = this.documents.findIndex((document) => document.id === documentID);
    if (documentIndex === -1) {
      return null;
    }
    const existingDocument = this.documents[documentIndex] as CanvasDocument;
    if (existingDocument.content === content) {
      return existingDocument;
    }
    // Bump version and snapshot the prior revision once per continuous unsaved
    // edit burst on the same document so switching documents without blurring
    // still preserves the newly edited document's pre-edit revision.
    const isNewBurst = this.unflushedUserEditDocumentID !== documentID;
    const nextVersion = isNewBurst ? existingDocument.version + 1 : existingDocument.version;
    const nextRevisions = isNewBurst
      ? [...existingDocument.revisions, existingDocument.toRevision()].slice(-MAXIMUM_DOCUMENT_REVISIONS)
      : existingDocument.revisions;
    const updatedDocument = new CanvasDocument({
      id: existingDocument.id,
      title: existingDocument.title,
      content,
      kind: existingDocument.kind,
      language: existingDocument.language,
      createdAt: existingDocument.createdAt,
      updatedAt: this.now(),
      version: nextVersion,
      lastEditedBy: "user",
      revisions: nextRevisions,
    });
    this.documents[documentIndex] = updatedDocument;
    this.unflushedUserEditDocumentID = documentID;
    this.notifyPersisted(false);
    this.publish();
    return updatedDocument;
  }

  public renameDocument(documentID: string, requestedTitle: string): CanvasDocument | null {
    const documentIndex = this.documents.findIndex((document) => document.id === documentID);
    if (documentIndex === -1) {
      return null;
    }
    const existingDocument = this.documents[documentIndex] as CanvasDocument;
    const nextTitle = normalizeDocumentTitle(requestedTitle);
    if (nextTitle === existingDocument.title) {
      return existingDocument;
    }
    const nextRevisions = [...existingDocument.revisions, existingDocument.toRevision()].slice(-MAXIMUM_DOCUMENT_REVISIONS);
    const updatedDocument = new CanvasDocument({
      id: existingDocument.id,
      title: nextTitle,
      content: existingDocument.content,
      kind: existingDocument.kind,
      language: existingDocument.language,
      createdAt: existingDocument.createdAt,
      updatedAt: this.now(),
      version: existingDocument.version + 1,
      lastEditedBy: "user",
      revisions: nextRevisions,
    });
    this.documents[documentIndex] = updatedDocument;
    this.notifyPersisted(true);
    this.publish();
    return updatedDocument;
  }

  /** Restores an earlier saved revision as a new version so the restore itself
   * remains undoable. Returns null if the document or revision is missing. */
  public restoreRevision(documentID: string, targetVersion: number): CanvasDocument | null {
    const documentIndex = this.documents.findIndex((document) => document.id === documentID);
    if (documentIndex === -1) {
      return null;
    }
    const existingDocument = this.documents[documentIndex] as CanvasDocument;
    const revision = existingDocument.revisions.find((entry) => entry.version === targetVersion);
    if (!revision) {
      return null;
    }
    const nextRevisions = [...existingDocument.revisions, existingDocument.toRevision()].slice(-MAXIMUM_DOCUMENT_REVISIONS);
    const restoredDocument = new CanvasDocument({
      id: existingDocument.id,
      title: revision.title,
      content: revision.content,
      kind: revision.kind,
      language: revision.language,
      createdAt: existingDocument.createdAt,
      updatedAt: this.now(),
      version: existingDocument.version + 1,
      lastEditedBy: "user",
      revisions: nextRevisions,
    });
    this.documents[documentIndex] = restoredDocument;
    this.activeDocumentID = restoredDocument.id;
    this.isOpen = true;
    this.notifyPersisted(true);
    this.publish();
    return restoredDocument;
  }

  /** Deletes a document from the conversation, switching to another document if
   * one remains or closing the pane when empty. */
  public deleteDocument(documentID: string): boolean {
    const documentIndex = this.documents.findIndex((document) => document.id === documentID);
    if (documentIndex === -1) {
      return false;
    }
    this.documents.splice(documentIndex, 1);
    if (this.activeDocumentID === documentID) {
      const replacement = this.documents[Math.max(0, documentIndex - 1)] ?? null;
      this.activeDocumentID = replacement?.id ?? null;
      if (replacement === null) {
        this.isOpen = false;
      }
    }
    this.unflushedUserEditDocumentID = null;
    this.notifyPersisted(true);
    this.publish();
    return true;
  }

  /** Removes every document in the conversation, closes the pane, and returns the count removed. */
  public clearDocuments(): number {
    const removedCount = this.documents.length;
    if (removedCount === 0) {
      return 0;
    }
    this.documents = [];
    this.activeDocumentID = null;
    this.isOpen = false;
    this.unflushedUserEditDocumentID = null;
    this.notifyPersisted(true);
    this.publish();
    return removedCount;
  }

  /** Toggles the document pane; when the conversation has no documents yet,
   * opens a fresh blank Markdown document in edit mode so the button always works. */
  public togglePane(): void {
    if (this.isOpen) {
      this.closePane();
      return;
    }
    if (!this.openLatestDocument()) {
      this.createDocument("Untitled document", "", "user", "markdown", null, "edit");
    }
  }

  public openDocument(documentID: string): boolean {
    if (!this.findDocument(documentID)) {
      return false;
    }
    this.activeDocumentID = documentID;
    this.isOpen = true;
    this.publish();
    return true;
  }

  /** Reopens the document the person was most recently viewing in this session,
   * falling back to the newest document when none was active yet. */
  public openLatestDocument(): boolean {
    const latestID = this.activeDocumentID ?? this.documents[this.documents.length - 1]?.id ?? null;
    return latestID !== null ? this.openDocument(latestID) : false;
  }

  public closePane(): void {
    if (!this.isOpen) {
      return;
    }
    this.isOpen = false;
    this.publish();
  }

  public setMode(mode: DocumentPaneMode): void {
    if (this.mode === mode) {
      return;
    }
    this.mode = mode;
    this.publish();
  }

  /** Flushes any debounced edit (e.g. on editor blur) without bumping the version. */
  public flushEdits(): void {
    if (this.unflushedUserEditDocumentID !== null && this.documents.length > 0) {
      this.unflushedUserEditDocumentID = null;
      this.notifyPersisted(true);
    }
  }

  private static resolveUpdatedContent(existingContent: string, patch: DocumentUpdatePatch): string | null {
    const hasContentReplacement = patch.content !== undefined;
    const hasOldText = patch.oldText !== undefined;
    const hasNewText = patch.newText !== undefined;
    if (hasContentReplacement && (hasOldText || hasNewText)) {
      throw new Error("Provide either content or old_text/new_text, not both.");
    }
    if (hasOldText !== hasNewText) {
      throw new Error("Provide both old_text and new_text together for a targeted edit.");
    }
    if (hasContentReplacement) {
      return patch.content as string;
    }
    if (!hasOldText) {
      return null;
    }
    const targetText = patch.oldText as string;
    if (targetText.length === 0) {
      throw new Error("old_text must not be empty.");
    }
    const firstMatchIndex = existingContent.indexOf(targetText);
    if (firstMatchIndex === -1) {
      throw new Error("old_text was not found in the document. Call read_document first to check the latest content.");
    }
    const secondMatchIndex = existingContent.indexOf(targetText, firstMatchIndex + 1);
    if (secondMatchIndex !== -1) {
      throw new Error("old_text matched more than once in the document. Provide a longer, unique snippet.");
    }
    return existingContent.slice(0, firstMatchIndex) + (patch.newText as string) + existingContent.slice(firstMatchIndex + targetText.length);
  }

  private notifyPersisted(immediate: boolean): void {
    if (immediate) {
      this.unflushedUserEditDocumentID = null;
    }
    this.onDocumentsChanged?.([...this.documents], immediate);
  }

  private publish(): void {
    const currentSnapshot = this.snapshot();
    this.listeners.forEach((listener) => listener(currentSnapshot));
  }
}
