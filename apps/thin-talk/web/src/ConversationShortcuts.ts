import { ChatMessageState } from "./ChatMessageState";
import { ChatRole } from "./ChatRole";
import type { ChatSurfaceState } from "./ChatSurfaceState";
import { hasSpeakableText } from "./speech/SpeakableText";

export interface ConversationCommandAvailability {
  readonly isStreaming: boolean;
  readonly hasLastAnswer: boolean;
  readonly canSpeakLastAnswer: boolean;
  readonly canRegenerateLastAnswer: boolean;
  readonly canEditLastMessage: boolean;
  readonly hasActiveConversation: boolean;
}

/** Computes live menu-item enablement flags from the latest surface state so
 * macOS menus disable items that have nothing to act on. */
export function computeCommandAvailability(
  state: ChatSurfaceState,
  isComposerEmpty = true,
): ConversationCommandAvailability {
  const messages = state.transcript.messages;
  let lastAnswer = null;
  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const candidate = messages[messageIndex];
    if (candidate !== undefined && candidate.role === ChatRole.ASSISTANT) {
      lastAnswer = candidate;
      break;
    }
  }
  const isLastAnswerFinished =
    lastAnswer !== null && (lastAnswer.state === ChatMessageState.COMPLETE || lastAnswer.state === ChatMessageState.STOPPED);
  return {
    isStreaming: state.composer.isStreaming,
    hasLastAnswer: lastAnswer !== null,
    canSpeakLastAnswer:
      !state.composer.isStreaming && lastAnswer !== null && isLastAnswerFinished && hasSpeakableText(lastAnswer.markdown),
    canRegenerateLastAnswer: lastAnswer !== null && lastAnswer.canRegenerate,
    canEditLastMessage:
      isComposerEmpty &&
      !state.composer.isStreaming &&
      messages.some((message) => message.role === ChatRole.USER && message.canEdit),
    hasActiveConversation: state.activeSessionID !== null && messages.length > 0,
  };
}

export interface ConversationShortcutHandlers {
  readonly appRoot: HTMLElement;
  readonly isStreaming: () => boolean;
  readonly hasOpenOverlayOrPopover: () => boolean;
  readonly stopGenerating: () => void;
  readonly speakLastAnswer: () => void;
  readonly regenerateLastAnswer: () => void;
  readonly editLastMessage?: () => void;
}

function isInsideNonEmptyEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement) {
    return target.value.length > 0;
  }
  return target.isContentEditable;
}

function handleConversationShortcutKeyDown(event: KeyboardEvent, handlers: ConversationShortcutHandlers): void {
  if (event.defaultPrevented || !handlers.appRoot.isConnected || handlers.appRoot.querySelector("[inert]") !== null) {
    return;
  }
  const loweredKey = event.key.toLowerCase();
  const hasOnlyMeta = event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey;
  // Escape stops an active reply unless a popover, find bar, or inline editor owns Escape.
  if (
    event.key === "Escape" &&
    !event.metaKey &&
    !event.ctrlKey &&
    !event.altKey &&
    !event.shiftKey &&
    handlers.isStreaming() &&
    !handlers.hasOpenOverlayOrPopover()
  ) {
    event.preventDefault();
    handlers.stopGenerating();
    return;
  }
  if (hasOnlyMeta && event.key === ".") {
    if (handlers.isStreaming()) {
      event.preventDefault();
      handlers.stopGenerating();
    }
    return;
  }
  // On macOS, Option+S emits `ß` as `event.key`, so match either `code === "KeyS"` or key `"s"`.
  if (event.metaKey && event.altKey && !event.ctrlKey && !event.shiftKey && (event.code === "KeyS" || loweredKey === "s")) {
    if (!handlers.isStreaming()) {
      event.preventDefault();
      handlers.speakLastAnswer();
    }
    return;
  }
  if (hasOnlyMeta && loweredKey === "r") {
    if (!handlers.isStreaming() && !handlers.hasOpenOverlayOrPopover()) {
      event.preventDefault();
      handlers.regenerateLastAnswer();
    }
    return;
  }
  if (
    hasOnlyMeta &&
    event.key === "ArrowUp" &&
    handlers.editLastMessage !== undefined &&
    !handlers.isStreaming() &&
    !handlers.hasOpenOverlayOrPopover() &&
    !isInsideNonEmptyEditableTarget(event.target)
  ) {
    event.preventDefault();
    handlers.editLastMessage();
  }
}

/**
 * Installs global in-page keyboard shortcuts for common chat actions (#3240):
 * - Escape while streaming / ⌘. -> Stop generating
 * - ⌥⌘S -> Speak latest answer
 * - ⌘R -> Regenerate latest answer
 * - ⌘↑ (when not editing a non-empty draft) -> Edit latest user message
 * (⌘K search and ⌘F/⌘G/⇧⌘G find live in their dedicated controllers and are
 * also exposed in the native macOS menu bar.)
 */
export function installConversationShortcuts(
  targetDocument: Document,
  handlers: ConversationShortcutHandlers,
): () => void {
  const onKeyDown = (event: KeyboardEvent): void => handleConversationShortcutKeyDown(event, handlers);
  targetDocument.addEventListener("keydown", onKeyDown);
  return () => targetDocument.removeEventListener("keydown", onKeyDown);
}
