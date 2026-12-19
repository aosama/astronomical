import type { PendingComposerAttachment } from "./MessageAttachment";

/**
 * One intent the composer reported: sending the draft (with optional
 * attachments), stopping the stream, retrying after a failure, selecting the
 * chat or image model, flipping the Tools switch, asking for the Models page,
 * or editing the last user message via ⌘↑.
 */
export class ComposerAction {
  public readonly kind:
    | "send"
    | "stop"
    | "retry"
    | "selectModel"
    | "selectImageModel"
    | "openModelPanel"
    | "setTools"
    | "openModelsPage"
    | "editLastUserMessage";
  public readonly detail: string;
  public readonly attachments: readonly PendingComposerAttachment[];

  public constructor(init: {
    kind:
      | "send"
      | "stop"
      | "retry"
      | "selectModel"
      | "selectImageModel"
      | "openModelPanel"
      | "setTools"
      | "openModelsPage"
      | "editLastUserMessage";
    detail?: string;
    attachments?: readonly PendingComposerAttachment[];
  }) {
    const configuredDetail: string | undefined = init.detail;
    this.kind = init.kind;
    this.detail = configuredDetail != null ? configuredDetail : "";
    this.attachments = init.attachments ?? [];
  }
}
