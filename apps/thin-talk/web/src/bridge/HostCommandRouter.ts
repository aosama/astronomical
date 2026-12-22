import { HostCommand, parseHostCommand, validChatModelID, validDraftText } from "./HostCommand";
import { validTitlebarInset, validToolbarTrailingInset } from "../boot/WindowChrome";

/** What each host command does; boot.ts supplies these from the controller and
 * views, so the router owns dispatch and nothing else. */
export interface HostCommandHandlers {
  newChat(): void;
  toggleSidebar(): void;
  stopGenerating(): void;
  copyLastAnswer(): void;
  deleteConversation(): void;
  exportConversation(): void;
  focusComposer(): void;
  openSettings(): void;
  openModelUpdates?(): void;
  toggleAstro(): void;
  closeDocumentPane?(): void;
  toggleDocumentPane?(): void;
  findInConversation?(): void;
  findNext?(): void;
  findPrevious?(): void;
  speakLastAnswer?(): void;
  searchConversations?(): void;
  editLastMessage?(): void;
  fillDraft(draftText: string): void;
  selectChatModel(modelID: string): void;
  setTitlebarInset(titlebarInsetPixels: number, toolbarTrailingInsetPixels?: number): void;
}

/**
 * Receives commands from the native menu bar and toolbar.
 *
 * The host calls `window.__thintalkCommands.run({name})`; `setTitlebarInset`
 * also carries `points`, `fillDraft` carries `text`, and `selectChatModel` carries `model`. The return value says whether the command was
 * understood, which the tests check; the host does not read it.
 */
export class HostCommandRouter {
  private readonly handlers: HostCommandHandlers;

  public constructor(handlers: HostCommandHandlers) {
    this.handlers = handlers;
  }

  public install(target: Window): void {
    target.__thintalkCommands = { run: (payload: unknown) => this.run(payload) };
  }

  public run(payload: unknown): boolean {
    const hostCommand = parseHostCommand(payload);
    if (hostCommand === null) {
      return false;
    }
    if (hostCommand === HostCommand.SET_TITLEBAR_INSET) {
      const commandRecord = payload as Record<string, unknown>;
      const titlebarInsetPixels = validTitlebarInset(commandRecord["points"]);
      if (titlebarInsetPixels === null) {
        return false;
      }
      const rawTrailingPoints = commandRecord["trailingPoints"];
      let trailingInsetPixels: number | undefined;
      if (rawTrailingPoints !== undefined) {
        const parsedTrailing = validToolbarTrailingInset(rawTrailingPoints);
        if (parsedTrailing === null) {
          return false;
        }
        trailingInsetPixels = parsedTrailing;
      }
      this.handlers.setTitlebarInset(titlebarInsetPixels, trailingInsetPixels);
      return true;
    }
    if (hostCommand === HostCommand.FILL_DRAFT) {
      const draftText = validDraftText((payload as Record<string, unknown>)["text"]);
      if (draftText === null) {
        return false;
      }
      this.handlers.fillDraft(draftText);
      return true;
    }
    if (hostCommand === HostCommand.SELECT_CHAT_MODEL) {
      const modelID = validChatModelID((payload as Record<string, unknown>)["model"]);
      if (modelID === null) {
        return false;
      }
      this.handlers.selectChatModel(modelID);
      return true;
    }
    this.dispatch(hostCommand);
    return true;
  }

  private dispatch(hostCommand: Exclude<HostCommand, HostCommand.SET_TITLEBAR_INSET | HostCommand.FILL_DRAFT | HostCommand.SELECT_CHAT_MODEL>): void {
    switch (hostCommand) {
      case HostCommand.NEW_CHAT:
        this.handlers.newChat();
        return;
      case HostCommand.TOGGLE_SIDEBAR:
        this.handlers.toggleSidebar();
        return;
      case HostCommand.STOP_GENERATING:
        this.handlers.stopGenerating();
        return;
      case HostCommand.COPY_LAST_ANSWER:
        this.handlers.copyLastAnswer();
        return;
      case HostCommand.DELETE_CONVERSATION:
        this.handlers.deleteConversation();
        return;
      case HostCommand.EXPORT_CONVERSATION:
        this.handlers.exportConversation();
        return;
      case HostCommand.FOCUS_COMPOSER:
        this.handlers.focusComposer();
        return;
      case HostCommand.OPEN_SETTINGS:
        this.handlers.openSettings();
        return;
      case HostCommand.OPEN_MODEL_UPDATES:
        this.handlers.openModelUpdates?.();
        return;
      case HostCommand.TOGGLE_ASTRO:
        this.handlers.toggleAstro();
        return;
      case HostCommand.CLOSE_DOCUMENT_PANE:
        this.handlers.closeDocumentPane?.();
        return;
      case HostCommand.TOGGLE_DOCUMENT_PANE:
        this.handlers.toggleDocumentPane?.();
        return;
      case HostCommand.FIND_IN_CONVERSATION:
        this.handlers.findInConversation?.();
        return;
      case HostCommand.FIND_NEXT:
        this.handlers.findNext?.();
        return;
      case HostCommand.FIND_PREVIOUS:
        this.handlers.findPrevious?.();
        return;
      case HostCommand.SPEAK_LAST_ANSWER:
        this.handlers.speakLastAnswer?.();
        return;
      case HostCommand.SEARCH_CONVERSATIONS:
        this.handlers.searchConversations?.();
        return;
      case HostCommand.EDIT_LAST_MESSAGE:
        this.handlers.editLastMessage?.();
        return;
    }
  }
}
