import type { ChatController } from "../chat/ChatController";
import type { ChatSurfaceState } from "../chat/ChatSurfaceState";
import { ChatRole } from "../chat/ChatRole";
import type { HostChannel } from "./HostChannel";
import type { HostCommandHandlers } from "./HostCommandRouter";
import type { TranscriptView } from "../transcript/TranscriptView";
import type { WindowChrome } from "../boot/WindowChrome";
import type { AstroCompanion } from "../astro/AstroCompanion";
import type { ExportLauncher } from "../export/ExportLauncher";

/** Everything the host commands act on, supplied by boot.ts. */
export interface HostCommandTargets {
  controller: ChatController;
  transcript: TranscriptView;
  composerField: HTMLTextAreaElement;
  host: HostChannel;
  windowChrome: WindowChrome;
  astro: AstroCompanion;
  exportLauncher: ExportLauncher;
  closeDocumentPane?: () => void;
  toggleDocumentPane?: () => void;
  findInConversation?: () => void;
  findNext?: () => void;
  findPrevious?: () => void;
  speakLastAnswer?: () => void;
  searchConversations?: () => void;
  editLastMessage?: () => void;
  openModelUpdates?: () => void;
}

/** The id of the newest assistant message, or null before the first answer. */
export function lastAssistantMessageID(state: ChatSurfaceState | null): string | null {
  if (state === null) {
    return null;
  }
  for (let messageIndex = state.transcript.messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const candidateMessage = state.transcript.messages[messageIndex];
    if (candidateMessage !== undefined && candidateMessage.role === ChatRole.ASSISTANT) {
      return candidateMessage.id;
    }
  }
  return null;
}

/**
 * Builds the menu and toolbar actions from the controller's published state.
 *
 * Each action does nothing when it has nothing to act on (no answer to copy, no
 * conversation to delete), so a menu item can never error on an empty window.
 */
export function hostCommandHandlers(targets: HostCommandTargets): HostCommandHandlers {
  let latestState: ChatSurfaceState | null = null;
  targets.controller.subscribe((publishedState) => {
    latestState = publishedState;
  });
  return {
    newChat: () => void targets.controller.newChat(),
    toggleSidebar: () => targets.windowChrome.toggleSidebar(),
    stopGenerating: () => void targets.controller.stop(),
    copyLastAnswer: () => {
      const answerMessageID = lastAssistantMessageID(latestState);
      if (answerMessageID !== null) {
        targets.host.postAction("copy", answerMessageID, targets.transcript.renderedText(answerMessageID));
      }
    },
    deleteConversation: () => {
      const activeSessionID = latestState?.activeSessionID ?? null;
      if (activeSessionID !== null) {
        void targets.controller.deleteSession(activeSessionID);
      }
    },
    exportConversation: () => void targets.exportLauncher.open({ kind: "wholeChat" }),
    focusComposer: () => targets.composerField.focus(),
    fillDraft: (draftText) => {
      // The input event is what tells the composer there is something to
      // send, as it does when a person types.
      targets.composerField.value = draftText;
      targets.composerField.dispatchEvent(new Event("input", { bubbles: true }));
    },
    selectChatModel: (modelID) => void targets.controller.chooseModelFromHost(modelID),
    openSettings: () => targets.astro.openSettings(),
    openModelUpdates: () => targets.openModelUpdates?.(),
    toggleAstro: () => targets.astro.toggleShown(),
    closeDocumentPane: () => targets.closeDocumentPane?.(),
    toggleDocumentPane: () => targets.toggleDocumentPane?.(),
    findInConversation: () => targets.findInConversation?.(),
    findNext: () => targets.findNext?.(),
    findPrevious: () => targets.findPrevious?.(),
    speakLastAnswer: () => targets.speakLastAnswer?.(),
    searchConversations: () => targets.searchConversations?.(),
    editLastMessage: () => targets.editLastMessage?.(),
    setTitlebarInset: (titlebarInsetPixels, toolbarTrailingInsetPixels) =>
      targets.windowChrome.applyTitlebarInset(titlebarInsetPixels, toolbarTrailingInsetPixels),
  };
}
