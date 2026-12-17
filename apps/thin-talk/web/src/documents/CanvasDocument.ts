/** Who most recently saved a change to a canvas document. */
export type DocumentEditor = "assistant" | "user";

/** Content kind stored in a canvas artifact/document. */
export type CanvasDocumentKind = "markdown" | "html" | "svg" | "code";

export const CANVAS_DOCUMENT_KINDS: readonly CanvasDocumentKind[] = ["markdown", "html", "svg", "code"];

/** Maximum number of prior versions retained per document to bound session JSON size. */
export const MAXIMUM_DOCUMENT_REVISIONS = 20;

export function parseDocumentKind(candidate: unknown): CanvasDocumentKind {
  if (candidate === "html" || candidate === "svg" || candidate === "code" || candidate === "markdown") {
    return candidate;
  }
  return "markdown";
}

export function normalizeDocumentLanguage(candidate: unknown): string | null {
  if (typeof candidate !== "string") {
    return null;
  }
  const trimmed = candidate.trim().toLowerCase().replace(/[^a-z0-9_+#-]/g, "");
  return trimmed.length > 0 ? trimmed.slice(0, 32) : null;
}

export interface CanvasDocumentRevision {
  readonly version: number;
  readonly title: string;
  readonly content: string;
  readonly kind: CanvasDocumentKind;
  readonly language: string | null;
  readonly savedAt: string;
  readonly editedBy: DocumentEditor;
}

/** Fallback title when a caller or older file supplies only whitespace. */
export const UNTITLED_DOCUMENT_TITLE = "Untitled document";

/** Hard ceiling on a document title so headers, switchers, and export names stay readable. */
export const MAXIMUM_DOCUMENT_TITLE_LENGTH = 160;

/** Case-insensitive UUID matching `crypto.randomUUID()` output. Checked on load
 * and on tool-step references so a damaged or crafted id never enters markup. */
const DOCUMENT_IDENTIFIER_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isDocumentIdentifier(candidate: string): boolean {
  return DOCUMENT_IDENTIFIER_PATTERN.test(candidate);
}

/** Normalizes a document title to a single line within the allowed length. */
export function normalizeDocumentTitle(rawTitle: string): string {
  const collapsedTitle = rawTitle.replace(/\s+/g, " ").trim();
  if (collapsedTitle.length === 0) {
    return UNTITLED_DOCUMENT_TITLE;
  }
  if (collapsedTitle.length <= MAXIMUM_DOCUMENT_TITLE_LENGTH) {
    return collapsedTitle;
  }
  return collapsedTitle.slice(0, MAXIMUM_DOCUMENT_TITLE_LENGTH).trimEnd();
}

/** Counts whitespace-delimited words in a Markdown document body. */
export function countDocumentWords(markdown: string): number {
  const trimmed = markdown.trim();
  return trimmed.length === 0 ? 0 : trimmed.split(/\s+/).length;
}

export interface CanvasDocumentInit {
  readonly id: string;
  readonly title: string;
  readonly content: string;
  readonly kind?: CanvasDocumentKind;
  readonly language?: string | null;
  readonly createdAt: string;
  readonly updatedAt: string;
  readonly version?: number;
  readonly lastEditedBy?: DocumentEditor;
  readonly revisions?: readonly CanvasDocumentRevision[];
}

export interface PlainCanvasDocument {
  readonly id: string;
  readonly title: string;
  readonly content: string;
  readonly kind: CanvasDocumentKind;
  readonly language: string | null;
  readonly createdAt: string;
  readonly updatedAt: string;
  readonly version: number;
  readonly lastEditedBy: DocumentEditor;
  readonly revisions: readonly CanvasDocumentRevision[];
}

/**
 * One long-form Markdown document owned by a conversation and displayed in the
 * right-hand canvas pane. Immutable value object so snapshots handed to views
 * and the session store can never be mutated out from under each other.
 */
export class CanvasDocument {
  public readonly id: string;
  public readonly title: string;
  public readonly content: string;
  public readonly kind: CanvasDocumentKind;
  public readonly language: string | null;
  public readonly createdAt: string;
  public readonly updatedAt: string;
  public readonly version: number;
  public readonly lastEditedBy: DocumentEditor;
  public readonly revisions: readonly CanvasDocumentRevision[];

  public constructor(init: CanvasDocumentInit) {
    this.id = init.id;
    this.title = normalizeDocumentTitle(init.title);
    this.content = init.content;
    this.kind = parseDocumentKind(init.kind);
    this.language = this.kind === "code" ? normalizeDocumentLanguage(init.language) : null;
    this.createdAt = init.createdAt;
    this.updatedAt = init.updatedAt;
    this.version = init.version != null && Number.isInteger(init.version) && init.version >= 1 ? init.version : 1;
    this.lastEditedBy = init.lastEditedBy === "user" ? "user" : "assistant";
    this.revisions = init.revisions != null ? init.revisions.slice(-MAXIMUM_DOCUMENT_REVISIONS) : [];
  }

  public toRevision(): CanvasDocumentRevision {
    return {
      version: this.version,
      title: this.title,
      content: this.content,
      kind: this.kind,
      language: this.language,
      savedAt: this.updatedAt,
      editedBy: this.lastEditedBy,
    };
  }

  public toPlain(): PlainCanvasDocument {
    return {
      id: this.id,
      title: this.title,
      content: this.content,
      kind: this.kind,
      language: this.language,
      createdAt: this.createdAt,
      updatedAt: this.updatedAt,
      version: this.version,
      lastEditedBy: this.lastEditedBy,
      revisions: [...this.revisions],
    };
  }

  /** Rebuilds a saved document, or returns null when its id or content is
   * missing/malformed so one damaged entry never prevents a conversation from opening. */
  public static fromPlain(plain: unknown): CanvasDocument | null {
    if (typeof plain !== "object" || plain === null) {
      return null;
    }
    const record = plain as Record<string, unknown>;
    const id = record["id"];
    if (typeof id !== "string" || !isDocumentIdentifier(id)) {
      return null;
    }
    const content = record["content"];
    if (typeof content !== "string") {
      return null;
    }
    const title = typeof record["title"] === "string" ? record["title"] : "";
    const kind = parseDocumentKind(record["kind"]);
    const language = normalizeDocumentLanguage(record["language"]);
    const createdAt = typeof record["createdAt"] === "string" ? record["createdAt"] : new Date(0).toISOString();
    const updatedAt = typeof record["updatedAt"] === "string" ? record["updatedAt"] : createdAt;
    const savedVersion = record["version"];
    const version = typeof savedVersion === "number" && Number.isInteger(savedVersion) && savedVersion >= 1 ? savedVersion : 1;
    const lastEditedBy: DocumentEditor = record["lastEditedBy"] === "user" ? "user" : "assistant";
    const revisions = CanvasDocument.revisionsFromPlain(record["revisions"]);
    return new CanvasDocument({ id, title, content, kind, language, createdAt, updatedAt, version, lastEditedBy, revisions });
  }

  private static revisionsFromPlain(rawRevisions: unknown): CanvasDocumentRevision[] {
    if (!Array.isArray(rawRevisions)) {
      return [];
    }
    const parsed: CanvasDocumentRevision[] = [];
    for (const rawRevision of rawRevisions) {
      if (typeof rawRevision !== "object" || rawRevision === null) {
        continue;
      }
      const entry = rawRevision as Record<string, unknown>;
      const version = entry["version"];
      const content = entry["content"];
      if (typeof version !== "number" || !Number.isInteger(version) || version < 1 || typeof content !== "string") {
        continue;
      }
      const kind = parseDocumentKind(entry["kind"]);
      parsed.push({
        version,
        title: typeof entry["title"] === "string" ? normalizeDocumentTitle(entry["title"]) : UNTITLED_DOCUMENT_TITLE,
        content,
        kind,
        language: kind === "code" ? normalizeDocumentLanguage(entry["language"]) : null,
        savedAt: typeof entry["savedAt"] === "string" ? entry["savedAt"] : new Date(0).toISOString(),
        editedBy: entry["editedBy"] === "user" ? "user" : "assistant",
      });
    }
    return parsed.slice(-MAXIMUM_DOCUMENT_REVISIONS);
  }
}
