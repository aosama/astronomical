/** Who most recently saved a change to a canvas document. */
export type DocumentEditor = "assistant" | "user";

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
  readonly createdAt: string;
  readonly updatedAt: string;
  readonly version?: number;
  readonly lastEditedBy?: DocumentEditor;
}

export interface PlainCanvasDocument {
  readonly id: string;
  readonly title: string;
  readonly content: string;
  readonly createdAt: string;
  readonly updatedAt: string;
  readonly version: number;
  readonly lastEditedBy: DocumentEditor;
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
  public readonly createdAt: string;
  public readonly updatedAt: string;
  public readonly version: number;
  public readonly lastEditedBy: DocumentEditor;

  public constructor(init: CanvasDocumentInit) {
    this.id = init.id;
    this.title = normalizeDocumentTitle(init.title);
    this.content = init.content;
    this.createdAt = init.createdAt;
    this.updatedAt = init.updatedAt;
    this.version = init.version != null && Number.isInteger(init.version) && init.version >= 1 ? init.version : 1;
    this.lastEditedBy = init.lastEditedBy === "user" ? "user" : "assistant";
  }

  public toPlain(): PlainCanvasDocument {
    return {
      id: this.id,
      title: this.title,
      content: this.content,
      createdAt: this.createdAt,
      updatedAt: this.updatedAt,
      version: this.version,
      lastEditedBy: this.lastEditedBy,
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
    const createdAt = typeof record["createdAt"] === "string" ? record["createdAt"] : new Date(0).toISOString();
    const updatedAt = typeof record["updatedAt"] === "string" ? record["updatedAt"] : createdAt;
    const savedVersion = record["version"];
    const version = typeof savedVersion === "number" && Number.isInteger(savedVersion) && savedVersion >= 1 ? savedVersion : 1;
    const lastEditedBy: DocumentEditor = record["lastEditedBy"] === "user" ? "user" : "assistant";
    return new CanvasDocument({ id, title, content, createdAt, updatedAt, version, lastEditedBy });
  }
}
