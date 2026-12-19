import { isGeneratedImageName } from "./ToolStep";
import { TranscriptAttachment } from "./TranscriptAttachment";
import type { SessionBridge } from "./SessionBridge";

export type MessageAttachmentKind = "image" | "file";

/** Largest share of one attached file's text placed directly in the prompt.
 * About 12k tokens: enough for a typical paper, report or chapter, while
 * leaving room in the context of the small local models people run. */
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
       * file is only read (a handed-over file or an extracted document). */
      readonly workFolderPath: string | null;
      readonly textContent: string;
      readonly byteCount: number;
      /** True when `textContent` already holds only the start of the file. */
      readonly isTextTruncated?: boolean;
    };

/**
 * One persisted user attachment saved on a ChatMessage.
 * Images point to a host-managed UUID file in GeneratedImageStore. Files carry
 * their text inline (so every model can answer about them without a tool
 * call) and, when the work folder could take a copy, its relative path too.
 */
export class MessageAttachment {
  public readonly id: string;
  public readonly kind: MessageAttachmentKind;
  public readonly label: string;
  public readonly storedImageName: string | null;
  public readonly mimeType: string | null;
  public readonly workFolderPath: string | null;
  public readonly inlineText: string | null;
  public readonly isInlineTextTruncated: boolean;

  public constructor(init: {
    id: string;
    kind: MessageAttachmentKind;
    label: string;
    storedImageName?: string | null;
    mimeType?: string | null;
    workFolderPath?: string | null;
    inlineText?: string | null;
    isInlineTextTruncated?: boolean;
  }) {
    this.id = init.id;
    this.kind = init.kind;
    this.label = init.label;
    this.storedImageName = init.storedImageName ?? null;
    this.mimeType = init.mimeType ?? null;
    this.workFolderPath = init.workFolderPath ?? null;
    this.inlineText = init.inlineText ?? null;
    this.isInlineTextTruncated = init.isInlineTextTruncated === true;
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
    if (this.inlineText !== null) {
      plain["inlineText"] = this.inlineText;
      if (this.isInlineTextTruncated) {
        plain["inlineTextTruncated"] = true;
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
    const isSafePath = rawPath.length > 0 && !rawPath.includes("..") && !rawPath.startsWith("/");
    const inlineText = typeof record["inlineText"] === "string" && record["inlineText"].length > 0 ? record["inlineText"] : null;
    if (!isSafePath && inlineText === null) {
      return null;
    }
    return new MessageAttachment({
      id,
      kind: "file",
      label,
      workFolderPath: isSafePath ? rawPath : null,
      inlineText: inlineText === null ? null : inlineText.slice(0, MAX_INLINE_ATTACHMENT_CHARACTERS),
      isInlineTextTruncated: inlineText !== null && (record["inlineTextTruncated"] === true || inlineText.length > MAX_INLINE_ATTACHMENT_CHARACTERS),
    });
  }
}

/** Formats attached files for the model's prompt: each file's text inside a
 * named block, so the model answers from the words themselves instead of
 * having to decide to call a tool (which small models often refuse to do).
 * Files saved before inline text existed fall back to a work-folder reference. */
export function formatFileAttachmentPromptContext(attachments: readonly MessageAttachment[]): string {
  const fileBlocks: string[] = [];
  const referenceOnlyPaths: string[] = [];
  for (const attachment of attachments) {
    if (attachment.kind !== "file") {
      continue;
    }
    if (attachment.inlineText !== null) {
      fileBlocks.push(inlineFileBlock(attachment));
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

function inlineFileBlock(attachment: MessageAttachment): string {
  const safeName = attachment.label.replace(/["<>\n\r]/g, "_");
  const truncationNote = attachment.isInlineTextTruncated
    ? attachment.workFolderPath !== null
      ? `\n[Only the beginning of this file is shown. The full file is at ${attachment.workFolderPath} in the work folder.]`
      : "\n[Only the beginning of this file is shown.]"
    : "";
  return `<attached_file name="${safeName}">\n${attachment.inlineText ?? ""}${truncationNote}\n</attached_file>`;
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
  for (const attachment of pendingAttachments) {
    if (attachment.kind === "image") {
      const stored = await bridge.storeGeneratedImage(attachment.base64);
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
  return new MessageAttachment({
    id: attachment.id,
    kind: "file",
    label: attachment.label,
    workFolderPath: savedWorkFolderPath,
    inlineText: attachment.textContent.slice(0, MAX_INLINE_ATTACHMENT_CHARACTERS),
    isInlineTextTruncated: attachment.isTextTruncated === true || attachment.textContent.length > MAX_INLINE_ATTACHMENT_CHARACTERS,
  });
}
