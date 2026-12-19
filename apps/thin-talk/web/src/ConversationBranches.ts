import { ChatMessage } from "./ChatMessage";
import { ChatRole } from "./ChatRole";
import { ChatMessageState } from "./ChatMessageState";

/** Branch metadata carried by a newly created head message. */
export interface BranchSlotState {
  readonly alternates: ChatMessage[][];
  readonly activeAlternateIndex: number;
}

/** Strips top-level alternate slots from a message copy before storing it
 * inside a branch array, so sibling branches never nest copies of each other
 * while any nested branches on later messages in the slice stay intact. */
export function cloneWithoutTopAlternates(message: ChatMessage): ChatMessage {
  return new ChatMessage({
    id: message.id,
    role: message.role,
    content: message.content,
    reasoning: message.reasoning,
    state: message.state,
    toolSteps: message.toolSteps,
    segments: message.segments,
    attachments: message.attachments,
    createdAt: message.createdAt,
    metrics: message.metrics,
  });
}

/** Attaches alternate branch metadata onto a copy of a head message. */
function withBranchState(message: ChatMessage, branchState: BranchSlotState): ChatMessage {
  return new ChatMessage({
    id: message.id,
    role: message.role,
    content: message.content,
    reasoning: message.reasoning,
    state: message.state,
    toolSteps: message.toolSteps,
    segments: message.segments,
    alternates: branchState.alternates,
    activeAlternateIndex: branchState.activeAlternateIndex,
    attachments: message.attachments,
    createdAt: message.createdAt,
    metrics: message.metrics,
  });
}

/** Snapshots the active slice starting at `headIndex` into the head message's
 * alternate slots and allocates a new empty active slot at the end. */
function snapshotAndOpenNewBranch(messages: readonly ChatMessage[], headIndex: number): BranchSlotState {
  const headMessage = messages[headIndex]!;
  const savedSlice = [cloneWithoutTopAlternates(headMessage), ...messages.slice(headIndex + 1)];
  if (headMessage.alternates.length >= 2) {
    const updatedAlternates = headMessage.alternates.map((branch) => branch.slice());
    updatedAlternates[headMessage.activeAlternateIndex] = savedSlice;
    updatedAlternates.push([]);
    return { alternates: updatedAlternates, activeAlternateIndex: updatedAlternates.length - 1 };
  }
  return { alternates: [savedSlice, []], activeAlternateIndex: 1 };
}

/** Prepares the message list for regenerating the latest assistant answer:
 * archives that answer (and anything trailing it) into an alternate slot and
 * returns the truncated prefix plus the branch state for the new answer. */
export function prepareRegenerateBranch(
  messages: readonly ChatMessage[],
): { prefix: ChatMessage[]; branchState: BranchSlotState } | null {
  let latestAssistantIndex = -1;
  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    if (messages[messageIndex]?.role === ChatRole.ASSISTANT) {
      latestAssistantIndex = messageIndex;
      break;
    }
  }
  if (latestAssistantIndex <= 0) {
    return null;
  }
  const hasPrecedingUserMessage = messages
    .slice(0, latestAssistantIndex)
    .some((message) => message.role === ChatRole.USER && message.state === ChatMessageState.COMPLETE);
  if (!hasPrecedingUserMessage) {
    return null;
  }
  const branchState = snapshotAndOpenNewBranch(messages, latestAssistantIndex);
  return { prefix: messages.slice(0, latestAssistantIndex), branchState };
}

/** Prepares the message list for editing a user message: archives the old user
 * message and its full trailing conversation into an alternate slot, and puts
 * the edited user message in its place ready to stream a fresh branch. */
export function prepareEditUserBranch(
  messages: readonly ChatMessage[],
  targetMessageID: string,
  editedContent: string,
  newMessageID: string,
): ChatMessage[] | null {
  const trimmedContent = editedContent.trim();
  if (trimmedContent.length === 0) {
    return null;
  }
  const targetIndex = messages.findIndex((message) => message.id === targetMessageID);
  if (targetIndex < 0) {
    return null;
  }
  const targetMessage = messages[targetIndex];
  if (targetMessage == null || targetMessage.role !== ChatRole.USER || targetMessage.state === ChatMessageState.QUEUED) {
    return null;
  }
  if (trimmedContent === targetMessage.content) {
    return null;
  }
  const branchState = snapshotAndOpenNewBranch(messages, targetIndex);
  const editedMessage = new ChatMessage({
    id: newMessageID,
    role: ChatRole.USER,
    content: trimmedContent,
    state: ChatMessageState.COMPLETE,
    alternates: branchState.alternates,
    activeAlternateIndex: branchState.activeAlternateIndex,
    createdAt: new Date().toISOString(),
  });
  return [...messages.slice(0, targetIndex), editedMessage];
}

/** Switches a branched message to the previous (`-1`) or next (`+1`) alternate,
 * archiving the current slice starting at that message and restoring the chosen
 * branch's head and trailing messages. */
export function switchMessageBranch(
  messages: readonly ChatMessage[],
  targetMessageID: string,
  direction: -1 | 1,
): ChatMessage[] | null {
  const targetIndex = messages.findIndex((message) => message.id === targetMessageID);
  if (targetIndex < 0) {
    return null;
  }
  const targetMessage = messages[targetIndex];
  if (targetMessage == null || targetMessage.alternates.length < 2) {
    return null;
  }
  const nextAlternateIndex = targetMessage.activeAlternateIndex + direction;
  if (nextAlternateIndex < 0 || nextAlternateIndex >= targetMessage.alternates.length) {
    return null;
  }
  const nextSlice = targetMessage.alternates[nextAlternateIndex];
  if (!nextSlice || nextSlice.length === 0 || nextSlice[0] == null) {
    return null;
  }
  const currentSlice = [cloneWithoutTopAlternates(targetMessage), ...messages.slice(targetIndex + 1)];
  const updatedAlternates = targetMessage.alternates.map((branch) => branch.slice());
  updatedAlternates[targetMessage.activeAlternateIndex] = currentSlice;
  updatedAlternates[nextAlternateIndex] = [];
  const restoredHead = withBranchState(nextSlice[0], {
    alternates: updatedAlternates,
    activeAlternateIndex: nextAlternateIndex,
  });
  return [...messages.slice(0, targetIndex), restoredHead, ...nextSlice.slice(1)];
}

/** Restores the previous alternate when a regenerated assistant turn fails or
 * stops before producing any output, so a failed attempt never leaves an empty
 * ghost branch or discards the previous answer. */
export function restoreEmptyAlternateBranch(
  messages: readonly ChatMessage[],
  emptyMessageIndex: number,
): ChatMessage[] | null {
  const emptyMessage = messages[emptyMessageIndex];
  if (emptyMessage == null || emptyMessage.alternates.length < 2) {
    return null;
  }
  const remainingAlternates = emptyMessage.alternates.filter(
    (_, slotIndex) => slotIndex !== emptyMessage.activeAlternateIndex,
  );
  const restoredIndex = Math.max(0, Math.min(emptyMessage.activeAlternateIndex - 1, remainingAlternates.length - 1));
  const restoredSlice = remainingAlternates[restoredIndex];
  if (!restoredSlice || restoredSlice.length === 0 || restoredSlice[0] == null) {
    return null;
  }
  const nextHead =
    remainingAlternates.length >= 2
      ? withBranchState(restoredSlice[0], {
          alternates: remainingAlternates.map((branch, index) => (index === restoredIndex ? [] : branch)),
          activeAlternateIndex: restoredIndex,
        })
      : cloneWithoutTopAlternates(restoredSlice[0]);
  return [...messages.slice(0, emptyMessageIndex), nextHead, ...restoredSlice.slice(1)];
}

/** Collects generated image names from the active timeline and every archived
 * alternate branch so deleting a whole conversation leaves no orphaned files. */
export function collectGeneratedImageNames(messages: readonly ChatMessage[]): string[] {
  const imageNames = new Set<string>();
  const visit = (branchMessages: readonly ChatMessage[]): void => {
    for (const message of branchMessages) {
      for (const toolStep of message.toolSteps) {
        if (toolStep.generatedImageName != null) {
          imageNames.add(toolStep.generatedImageName);
        }
      }
      for (const attachment of message.attachments) {
        if (attachment.kind === "image" && attachment.storedImageName !== null) {
          imageNames.add(attachment.storedImageName);
        }
      }
      for (const alternateBranch of message.alternates) {
        if (alternateBranch.length > 0) {
          visit(alternateBranch);
        }
      }
    }
  };
  visit(messages);
  return [...imageNames];
}
