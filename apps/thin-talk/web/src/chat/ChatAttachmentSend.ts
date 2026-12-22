import { ChatFailure } from "./ChatFailure";
import { ChatFailureKind } from "./ChatFailureKind";
import { persistPendingAttachments } from "./MessageAttachment";
import type { MessageAttachment, PendingComposerAttachment } from "./MessageAttachment";
import type { SessionBridge } from "../bridge/SessionBridge";

export interface AttachmentSendContext {
  readonly bridge: SessionBridge;
  readonly activeSessionID: () => string | null;
  readonly currentGeneration: () => number;
  readonly canAcceptPersistedSend: (requiresVision: boolean) => boolean;
  readonly setPersisting: (persisting: boolean) => void;
  readonly setFailure: (failure: ChatFailure) => void;
  readonly sendPersistedTurn: (trimmed: string, attachments: MessageAttachment[]) => void;
  readonly publish: () => void;
}

/**
 * Persists pending composer attachments before dispatching a user turn, cleaning
 * up orphaned generated images if the conversation changes or becomes busy
 * before persistence finishes.
 */
export async function persistAndSendPendingAttachments(
  attachmentSendContext: AttachmentSendContext,
  trimmedMessageText: string,
  pendingAttachments: readonly PendingComposerAttachment[],
  onAccepted?: () => void,
): Promise<void> {
  const targetSessionID = attachmentSendContext.activeSessionID();
  const targetGeneration = attachmentSendContext.currentGeneration();
  const requiresVision = pendingAttachments.some((attachment) => attachment.kind === "image");
  attachmentSendContext.setPersisting(true);
  attachmentSendContext.publish();
  try {
    const persistedAttachments = await persistPendingAttachments(
      pendingAttachments,
      attachmentSendContext.bridge,
      targetSessionID ?? "",
    );
    const stillTargetsSameConversation =
      attachmentSendContext.currentGeneration() === targetGeneration &&
      attachmentSendContext.activeSessionID() === targetSessionID &&
      attachmentSendContext.canAcceptPersistedSend(requiresVision);
    if (!stillTargetsSameConversation) {
      const orphanedImageNames = persistedAttachments.flatMap((attachment) =>
        attachment.kind === "image" && attachment.storedImageName !== null ? [attachment.storedImageName] : [],
      );
      if (orphanedImageNames.length > 0) {
        void attachmentSendContext.bridge.deleteGeneratedImages(orphanedImageNames).catch(() => undefined);
      }
      return;
    }
    attachmentSendContext.setPersisting(false);
    onAccepted?.();
    attachmentSendContext.sendPersistedTurn(trimmedMessageText, persistedAttachments);
  } catch (error) {
    if (attachmentSendContext.currentGeneration() === targetGeneration) {
      attachmentSendContext.setFailure(
        new ChatFailure(
          ChatFailureKind.UNKNOWN,
          error instanceof Error ? error.message : "Could not save attachment.",
        ),
      );
    }
  } finally {
    attachmentSendContext.setPersisting(false);
    attachmentSendContext.publish();
  }
}
