import { isGeneratedImageName } from "./ToolStep";
import { TranscriptAttachment } from "./TranscriptAttachment";
import type { SessionBridge } from "./SessionBridge";

export type MessageAttachmentKind = "image" | "file";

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
      readonly workFolderPath: string;
      readonly textContent: string;
      readonly byteCount: number;
    };

/**
 * One persisted user attachment saved on a ChatMessage.
 * Images point to a host-managed UUID file in GeneratedImageStore; non-image
 * files point to a relative path written inside the conversation's sandboxed
 * work folder so existing file tools can read them.
 */
export class MessageAttachment {
  public readonly id: string;
  public readonly kind: MessageAttachmentKind;
  public readonly label: string;
  public readonly storedImageName: string | null;
  public readonly mimeType: string | null;
  public readonly workFolderPath: string | null;

  public constructor(init: {
    id: string;
    kind: MessageAttachmentKind;
    label: string;
    storedImageName?: string | null;
    mimeType?: string | null;
    workFolderPath?: string | null;
  }) {
    this.id = init.id;
    this.kind = init.kind;
    this.label = init.label;
    this.storedImageName = init.storedImageName ?? null;
    this.mimeType = init.mimeType ?? null;
    this.workFolderPath = init.workFolderPath ?? null;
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
      const workFolderPath = typeof record["workFolderPath"] === "string" ? record["workFolderPath"] : "";
      if (workFolderPath.length === 0 || workFolderPath.includes("..") || workFolderPath.startsWith("/")) {
        return null;
      }
      return new MessageAttachment({ id, kind: "file", label, workFolderPath });
    }
    return null;
  }
}

/** Formats attached work-folder files as a compact reference note appended to
 * the model's user prompt without cluttering the visible transcript bubble. */
export function formatFileAttachmentPromptContext(attachments: readonly MessageAttachment[]): string {
  const filePaths = attachments
    .filter((attachment) => attachment.kind === "file" && attachment.workFolderPath !== null)
    .map((attachment) => attachment.workFolderPath as string);
  if (filePaths.length === 0) {
    return "";
  }
  const lines = filePaths.map((filePath) => `- ${filePath}`);
  return `[Attached files saved in the conversation work folder (use the read tool to inspect them):\n${lines.join("\n")}]`;
}

/** Persists unsent composer attachments to host storage (images in
 * GeneratedImageStore, text files into the conversation's sandboxed work
 * folder) and returns the durable MessageAttachments. */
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
      await bridge.useWorkFolderTool(
        "write",
        { path: attachment.workFolderPath, content: attachment.textContent },
        conversationID,
        AbortSignal.timeout(15_000),
      );
      persisted.push(
        new MessageAttachment({
          id: attachment.id,
          kind: "file",
          label: attachment.label,
          workFolderPath: attachment.workFolderPath,
        }),
      );
    }
  }
  return persisted;
}
