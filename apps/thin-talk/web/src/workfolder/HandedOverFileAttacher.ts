import type { PendingComposerAttachment } from "../chat/MessageAttachment";
import type { SessionBridge } from "../bridge/SessionBridge";
import { fileNameOfPath, readHandedOverFile } from "./HandedOverFileReader";

/** Where an attached handed-over file lands: the message field's attachments. */
export interface HandedOverAttachmentTarget {
  attachFiles(files: readonly File[]): Promise<void>;
  attachReadFile(attachment: PendingComposerAttachment): boolean;
  showAttachmentNotice(message: string | null): void;
}

/**
 * Turns a file the person picked with the eye or paper button into an
 * attachment on the message being written: a photo becomes an image
 * attachment (with the usual vision-model checks), any other file its text.
 * The model then answers from what is attached, as it does for the
 * paperclip, instead of being handed a path it may refuse to open.
 */
export class HandedOverFileAttacher {
  private readonly bridge: SessionBridge;
  private readonly target: HandedOverAttachmentTarget;
  private readonly conversationID: () => string | null;

  public constructor(init: { bridge: SessionBridge; target: HandedOverAttachmentTarget; conversationID: () => string | null }) {
    this.bridge = init.bridge;
    this.target = init.target;
    this.conversationID = init.conversationID;
  }

  /** True when the file is now attached; false leaves the message unchanged
   * and tells the person why in the attachment notice. */
  public async attach(chosenPath: string): Promise<boolean> {
    const conversationID = this.conversationID() ?? "";
    const fileName = fileNameOfPath(chosenPath);
    this.target.showAttachmentNotice(`Reading \u201c${fileName}\u201d\u2026`);
    const content = await readHandedOverFile(this.bridge, conversationID, chosenPath).catch((error: unknown) => ({
      kind: "failed" as const,
      fileName,
      reason: error instanceof Error ? error.message : "the file could not be read",
    }));
    this.target.showAttachmentNotice(null);
    if (content.kind === "failed") {
      this.target.showAttachmentNotice(`Could not read \u201c${content.fileName}\u201d: ${content.reason}.`);
      return false;
    }
    if (content.kind === "image") {
      await this.target.attachFiles([HandedOverFileAttacher.imageFile(content.fileName, content.base64, content.mimeType)]);
      return true;
    }
    return this.target.attachReadFile({
      id: crypto.randomUUID(),
      kind: "file",
      label: content.fileName,
      workFolderPath: null,
      handedOverPath: chosenPath,
      textContent: content.text,
      byteCount: content.text.length,
      isTextTruncated: content.isTruncated,
      didCutMidLine: content.didCutMidLine,
      inlineLineCount: content.inlineLineCount,
      totalLineCount: content.totalLineCount,
    });
  }

  private static imageFile(fileName: string, base64: string, mimeType: string): File {
    const binaryImage = atob(base64);
    const imageBytes = new Uint8Array(binaryImage.length);
    for (let byteOffset = 0; byteOffset < binaryImage.length; byteOffset += 1) {
      imageBytes[byteOffset] = binaryImage.charCodeAt(byteOffset);
    }
    return new File([imageBytes], fileName, { type: mimeType });
  }
}
