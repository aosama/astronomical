import { isGeneratedImageName } from "../agent/ToolStep";
import { TranscriptAttachment } from "../transcript/TranscriptAttachment";
import type { SessionBridge } from "../bridge/SessionBridge";

export type MessageAttachmentKind = "image" | "file";

/** Largest share of one attached file's text placed directly in the prompt.
 * About 12k tokens: enough for a typical paper, report or chapter, while
 * leaving room in the context of the small local models people run. Larger
 * files remain 100% readable via the `read` tool from their saved path. */
export const MAX_INLINE_ATTACHMENT_CHARACTERS = 48_000;

/** One unsent attachment waiting in the composer before the user clicks Send. */
export type PendingComposerAttachment =
  | {
      readonly id: string;
      readonly kind: "image";
      readonly label: string;
      readonly mimeType: "image/png" | "image/jpeg";
      readonly base64: string;
      readonly previewDataURL: string;
      readonly byteCount: number;
    }
  | {
      readonly id: string;
      readonly kind: "file";
      readonly label: string;
      /** Where the full text is copied in the work folder, or null when the
       * file is already complete inline or readable via `handedOverPath`. */
      readonly workFolderPath: string | null;
      /** Host-shortened path of a file handed over via the open panel (already
       * authorized for read-only access in `WorkFolderStore`). */
      readonly handedOverPath?: string | null;
      readonly textContent: string;
      readonly byteCount: number;
      /** True when `textContent` already holds only the start of the file. */
      readonly isTextTruncated?: boolean;
      /** True when truncation cut mid-line so continuation reads resume on the cut line. */
      readonly didCutMidLine?: boolean;
      /** Line count present in `textContent` when truncated, so `read` resumes
       * at `inlineLineCount + 1` without skipping or duplicating lines. */
      readonly inlineLineCount?: number | null;
      /** Total lines in the complete file when known. */
      readonly totalLineCount?: number | null;
    };

/** Line-aligned slice of a file's text for inline prompt embedding. */
export interface InlineTextSlice {
  readonly inlineText: string;
  readonly inlineLineCount: number;
  readonly totalLineCount: number;
  readonly totalCharacterCount: number;
  readonly isTruncated: boolean;
  /** True only when a long line forced cutting mid-line so continuation reads
   * must resume at `inlineLineCount` rather than skipping to `inlineLineCount + 1`. */
  readonly didCutMidLine?: boolean;
}

/** Slices `fullText` to fit within `maxCharacters`, snapping backward to a
 * newline boundary when one exists so inline excerpts never cut mid-line and
 * the next `read(offset=...)` line number is exact. */
export function sliceInlineTextAtLineBoundary(
  fullText: string,
  maxCharacters: number = MAX_INLINE_ATTACHMENT_CHARACTERS,
): InlineTextSlice {
  const totalLineCount = countLines(fullText);
  if (fullText.length <= maxCharacters) {
    return {
      inlineText: fullText,
      inlineLineCount: totalLineCount,
      totalLineCount,
      totalCharacterCount: fullText.length,
      isTruncated: false,
    };
  }
  const candidate = fullText.slice(0, maxCharacters);
  const lastNewlineIndex = candidate.lastIndexOf("\n");
  const minimumBoundaryIndex = Math.floor(maxCharacters * 0.5);
  const snappedToNewline = lastNewlineIndex >= minimumBoundaryIndex;
  const inlineText = snappedToNewline ? candidate.slice(0, lastNewlineIndex) : candidate;
  const baseSlice: InlineTextSlice = {
    inlineText,
    inlineLineCount: countLines(inlineText),
    totalLineCount,
    totalCharacterCount: fullText.length,
    isTruncated: true,
  };
  return snappedToNewline ? baseSlice : { ...baseSlice, didCutMidLine: true };
}

function countLines(text: string): number {
  if (text.length === 0) {
    return 0;
  }
  // Ignore a single trailing newline so `"a\nb\n"` counts as 2 lines rather than 3.
  const endIndex = text.charCodeAt(text.length - 1) === 10 ? text.length - 1 : text.length;
  if (endIndex === 0) {
    return 1;
  }
  let lineCount = 1;
  for (let charIndex = 0; charIndex < endIndex; charIndex += 1) {
    if (text.charCodeAt(charIndex) === 10) {
      lineCount += 1;
    }
  }
  return lineCount;
}

/**
 * One persisted user attachment saved on a ChatMessage.
 * Images point to a host-managed UUID file in GeneratedImageStore. Files carry
 * their text inline (so every model can answer about them without a tool
 * call) and, for long files, a readable path (`workFolderPath` or
 * `handedOverPath`) plus line counts so the model can read 100% of the file.
 */
export class MessageAttachment {
  public readonly id: string;
  public readonly kind: MessageAttachmentKind;
  public readonly label: string;
  public readonly storedImageName: string | null;
  public readonly mimeType: string | null;
  public readonly workFolderPath: string | null;
  public readonly handedOverPath: string | null;
  public readonly inlineText: string | null;
  public readonly isInlineTextTruncated: boolean;
  public readonly isInlineCutMidLine: boolean;
  public readonly inlineLineCount: number | null;
  public readonly totalLineCount: number | null;
  public readonly totalCharacterCount: number | null;

  public constructor(init: {
    id: string;
    kind: MessageAttachmentKind;
    label: string;
    storedImageName?: string | null;
    mimeType?: string | null;
    workFolderPath?: string | null;
    handedOverPath?: string | null;
    inlineText?: string | null;
    isInlineTextTruncated?: boolean;
    isInlineCutMidLine?: boolean;
    inlineLineCount?: number | null;
    totalLineCount?: number | null;
    totalCharacterCount?: number | null;
  }) {
    this.id = init.id;
    this.kind = init.kind;
    this.label = init.label;
    this.storedImageName = init.storedImageName ?? null;
    this.mimeType = init.mimeType ?? null;
    this.workFolderPath = init.workFolderPath ?? null;
    this.handedOverPath = init.handedOverPath ?? null;
    this.inlineText = init.inlineText ?? null;
    this.isInlineTextTruncated = init.isInlineTextTruncated === true;
    this.isInlineCutMidLine = init.isInlineCutMidLine === true;
    this.inlineLineCount = positiveIntegerOrNull(init.inlineLineCount);
    this.totalLineCount = positiveIntegerOrNull(init.totalLineCount);
    this.totalCharacterCount = positiveIntegerOrNull(init.totalCharacterCount);
  }

  public toPlain(): Record<string, unknown> {
    const plain: Record<string, unknown> = {
      id: this.id,
      kind: this.kind,
      label: this.label,
    };
    if (this.storedImageName !== null) {
      plain["storedImageName"] = this.storedImageName;
    }
    if (this.mimeType !== null) {
      plain["mimeType"] = this.mimeType;
    }
    if (this.workFolderPath !== null) {
      plain["workFolderPath"] = this.workFolderPath;
    }
    if (this.handedOverPath !== null) {
      plain["handedOverPath"] = this.handedOverPath;
    }
    if (this.inlineText !== null) {
      plain["inlineText"] = this.inlineText;
      if (this.isInlineTextTruncated) {
        plain["inlineTextTruncated"] = true;
        if (this.isInlineCutMidLine) {
          plain["inlineCutMidLine"] = true;
        }
      }
      if (this.inlineLineCount !== null) {
        plain["inlineLineCount"] = this.inlineLineCount;
      }
      if (this.totalLineCount !== null) {
        plain["totalLineCount"] = this.totalLineCount;
      }
      if (this.totalCharacterCount !== null) {
        plain["totalCharacterCount"] = this.totalCharacterCount;
      }
    }
    return plain;
  }

  public toTranscriptAttachment(): TranscriptAttachment {
    const assetURL =
      this.kind === "image" && this.storedImageName !== null
        ? `thintalk-asset://generated/${this.storedImageName}`
        : "";
    return new TranscriptAttachment({ id: this.id, assetURL, label: this.label });
  }

  public static fromPlain(rawAttachment: unknown): MessageAttachment | null {
    if (typeof rawAttachment !== "object" || rawAttachment === null) {
      return null;
    }
    const record = rawAttachment as Record<string, unknown>;
    const id = typeof record["id"] === "string" ? record["id"] : "";
    const label = typeof record["label"] === "string" ? record["label"] : "";
    const kind = record["kind"];
    if (id.length === 0 || label.length === 0) {
      return null;
    }
    if (kind === "image") {
      const storedImageName = typeof record["storedImageName"] === "string" ? record["storedImageName"] : "";
      if (!isGeneratedImageName(storedImageName)) {
        return null;
      }
      const mimeType = record["mimeType"] === "image/jpeg" ? "image/jpeg" : "image/png";
      return new MessageAttachment({ id, kind: "image", label, storedImageName, mimeType });
    }
    if (kind === "file") {
      return MessageAttachment.fileFromPlain(id, label, record);
    }
    return null;
  }

  /** A file entry is kept when it has readable inline text or a safe
   * work-folder path; one with neither could not be shown to a model. */
  private static fileFromPlain(id: string, label: string, record: Record<string, unknown>): MessageAttachment | null {
    const rawPath = typeof record["workFolderPath"] === "string" ? record["workFolderPath"] : "";
    const isSafeWorkFolderPath = rawPath.length > 0 && !rawPath.includes("..") && !rawPath.startsWith("/");
    const rawHandedOverPath = typeof record["handedOverPath"] === "string" ? record["handedOverPath"] : "";
    const isSafeHandedOverPath = rawHandedOverPath.length > 0 && !rawHandedOverPath.includes("..") && !/[\r\n\0]/.test(rawHandedOverPath);
    const inlineText = typeof record["inlineText"] === "string" && record["inlineText"].length > 0 ? record["inlineText"] : null;
    if (!isSafeWorkFolderPath && inlineText === null) {
      return null;
    }
    return new MessageAttachment({
      id,
      kind: "file",
      label,
      workFolderPath: isSafeWorkFolderPath ? rawPath : null,
      handedOverPath: isSafeHandedOverPath ? rawHandedOverPath : null,
      inlineText: inlineText === null ? null : inlineText.slice(0, MAX_INLINE_ATTACHMENT_CHARACTERS),
      isInlineTextTruncated: inlineText !== null && (record["inlineTextTruncated"] === true || inlineText.length > MAX_INLINE_ATTACHMENT_CHARACTERS),
      isInlineCutMidLine: record["inlineCutMidLine"] === true,
      inlineLineCount: positiveIntegerOrNull(record["inlineLineCount"]),
      totalLineCount: positiveIntegerOrNull(record["totalLineCount"]),
      totalCharacterCount: positiveIntegerOrNull(record["totalCharacterCount"]),
    });
  }
}

function positiveIntegerOrNull(candidate: unknown): number | null {
  return typeof candidate === "number" && Number.isInteger(candidate) && candidate > 0 ? candidate : null;
}

/** Formats attached files for the model's prompt: each file's text inside a
 * named block, so the model answers from the words themselves instead of
 * having to decide to call a tool (which small models often refuse to do).
 * For truncated files, gives the exact readable path, line progress, and
 * continuation offset so the model reads 100% of the file before summarizing. */
export function formatFileAttachmentPromptContext(
  attachments: readonly MessageAttachment[],
  options: { offersFileTools?: boolean } = {},
): string {
  const offersFileTools = options.offersFileTools !== false;
  const fileBlocks: string[] = [];
  const referenceOnlyPaths: string[] = [];
  for (const attachment of attachments) {
    if (attachment.kind !== "file") {
      continue;
    }
    if (attachment.inlineText !== null) {
      fileBlocks.push(inlineFileBlock(attachment, offersFileTools));
    } else if (attachment.workFolderPath !== null) {
      referenceOnlyPaths.push(attachment.workFolderPath);
    }
  }
  if (referenceOnlyPaths.length > 0) {
    const lines = referenceOnlyPaths.map((filePath) => `- ${filePath}`);
    fileBlocks.push(`[Attached files saved in the conversation work folder (use the read tool to inspect them):\n${lines.join("\n")}]`);
  }
  return fileBlocks.join("\n\n");
}

function inlineFileBlock(attachment: MessageAttachment, offersFileTools: boolean): string {
  const safeName = attachment.label.replace(/["<>\n\r]/g, "_");
  const truncationNote = attachment.isInlineTextTruncated ? incompleteFileNotice(attachment, offersFileTools) : "";
  return `<attached_file name="${safeName}">\n${attachment.inlineText ?? ""}${truncationNote}\n</attached_file>`;
}

function incompleteFileNotice(attachment: MessageAttachment, offersFileTools: boolean): string {
  const readablePath = attachment.workFolderPath ?? attachment.handedOverPath;
  const shownLines = attachment.inlineLineCount;
  const totalLines = attachment.totalLineCount;
  const hasLineRange = shownLines !== null && totalLines !== null && totalLines > shownLines;
  const progressPhrase = hasLineRange
    ? `Only lines 1-${shownLines} of ${totalLines} (${Math.max(1, Math.min(99, Math.round((shownLines / totalLines) * 100)))}%) are shown above — ${totalLines - shownLines} lines remain unread.`
    : "Only the beginning of this file is shown above; the rest of the file has not been read yet.";

  if (offersFileTools && readablePath !== null) {
    const nextOffset = hasLineRange ? (attachment.isInlineCutMidLine ? shownLines : shownLines + 1) : 1;
    const endTarget = hasLineRange ? `line ${totalLines}` : "the end of the file";
    return (
      `\n\n[INCOMPLETE FILE: ${progressPhrase} The complete file is readable at "${readablePath}". ` +
      `You MUST call read(path="${readablePath}", offset=${nextOffset}) and keep calling read with each returned offset until you reach ${endTarget} BEFORE summarizing, analyzing, or answering as if you read the whole file. Do NOT summarize only this excerpt.]`
    );
  }
  if (!offersFileTools) {
    return (
      `\n\n[INCOMPLETE FILE: ${progressPhrase} File tools are currently turned off in this turn, so you cannot read the rest. ` +
      `Be upfront that you only received this opening excerpt and ask the person to turn Tools on so you can read the complete file.]`
    );
  }
  return (
    `\n\n[INCOMPLETE FILE: ${progressPhrase} No full copy path is available for this attachment. ` +
    `Be upfront that you only received this opening excerpt and do not claim to have read the whole file.]`
  );
}

/** Persists unsent composer attachments: images into GeneratedImageStore, and
 * files as inline text plus, where the work folder accepts it, a full copy
 * the file tools can page through. A refused copy (a sandboxed build has no
 * work folder) never blocks sending: the inline text still reaches the model. */
export async function persistPendingAttachments(
  pendingAttachments: readonly PendingComposerAttachment[],
  bridge: SessionBridge,
  conversationID: string,
): Promise<MessageAttachment[]> {
  const persisted: MessageAttachment[] = [];
  const storedImageNames: string[] = [];
  try {
    for (const attachment of pendingAttachments) {
      if (attachment.kind === "image") {
        const stored = await bridge.storeGeneratedImage(attachment.base64);
        storedImageNames.push(stored.imageName);
        persisted.push(
          new MessageAttachment({
            id: attachment.id,
            kind: "image",
            label: attachment.label,
            storedImageName: stored.imageName,
            mimeType: attachment.mimeType,
          }),
        );
      } else {
        persisted.push(await persistFileAttachment(attachment, bridge, conversationID));
      }
    }
    return persisted;
  } catch (persistFailure) {
    if (storedImageNames.length > 0) {
      void bridge.deleteGeneratedImages(storedImageNames).catch(() => undefined);
    }
    throw persistFailure;
  }
}

async function persistFileAttachment(
  attachment: Extract<PendingComposerAttachment, { kind: "file" }>,
  bridge: SessionBridge,
  conversationID: string,
): Promise<MessageAttachment> {
  let savedWorkFolderPath: string | null = null;
  if (attachment.workFolderPath !== null) {
    const writeAnswer = await bridge
      .useWorkFolderTool("write", { path: attachment.workFolderPath, content: attachment.textContent }, conversationID, AbortSignal.timeout(15_000))
      .catch(() => ({}) as Record<string, string>);
    savedWorkFolderPath = writeAnswer["outcome"] === "done" ? attachment.workFolderPath : null;
  }
  const sliced = sliceInlineTextAtLineBoundary(attachment.textContent, MAX_INLINE_ATTACHMENT_CHARACTERS);
  const isTruncated = attachment.isTextTruncated === true || sliced.isTruncated;
  const inlineLineCount = sliced.isTruncated ? sliced.inlineLineCount : (attachment.inlineLineCount ?? sliced.inlineLineCount);
  const totalLineCount = attachment.totalLineCount ?? sliced.totalLineCount;
  return new MessageAttachment({
    id: attachment.id,
    kind: "file",
    label: attachment.label,
    workFolderPath: savedWorkFolderPath,
    handedOverPath: attachment.handedOverPath ?? null,
    inlineText: sliced.inlineText,
    isInlineTextTruncated: isTruncated,
    isInlineCutMidLine: sliced.didCutMidLine === true || attachment.didCutMidLine === true,
    inlineLineCount: isTruncated ? inlineLineCount : null,
    totalLineCount: isTruncated ? totalLineCount : null,
    totalCharacterCount: sliced.isTruncated ? sliced.totalCharacterCount : null,
  });
}
