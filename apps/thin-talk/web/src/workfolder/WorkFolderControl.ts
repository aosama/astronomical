import type { SessionBridge } from "../bridge/SessionBridge";

/**
 * The folder button beside the message box: it names the folder this
 * conversation works in and opens the host's menu to choose one or show it
 * in Finder.
 *
 * The page never learns a folder's path, only its name, and it cannot set
 * one: the choice is made in the host's own folder picker.
 */
export class WorkFolderControl {
  private readonly button: HTMLButtonElement;
  private readonly label: HTMLElement;
  private readonly bridge: SessionBridge;
  private conversationID: string | null = null;

  public constructor(button: HTMLButtonElement, label: HTMLElement, bridge: SessionBridge) {
    this.button = button;
    this.label = label;
    this.bridge = bridge;
    this.button.addEventListener("click", () => void this.openMenu());
  }

  /** Follows the window to another conversation. */
  public showConversation(conversationID: string | null): void {
    if (conversationID === this.conversationID) {
      return;
    }
    this.conversationID = conversationID;
    void this.refresh();
  }

  /** Reads the folder again: a conversation without one is given one the
   * first time a tool needs it, during a reply, and its name should then
   * appear without the person having to look. */
  public async refresh(): Promise<void> {
    const shownConversationID = this.conversationID;
    if (shownConversationID === null) {
      this.button.hidden = true;
      return;
    }
    const folderState = await this.bridge.workFolderState(shownConversationID).catch(() => ({ available: "false" }) as Record<string, string>);
    // The person may have moved on while the host answered.
    if (shownConversationID === this.conversationID) {
      this.show(folderState);
    }
  }

  private async openMenu(): Promise<void> {
    const shownConversationID = this.conversationID;
    if (shownConversationID === null) {
      return;
    }
    const folderState = await this.bridge.showWorkFolderMenu(shownConversationID).catch(() => null);
    if (folderState !== null && shownConversationID === this.conversationID) {
      this.show(folderState);
    }
  }

  private show(folderState: Record<string, string>): void {
    this.button.hidden = folderState["available"] !== "true";
    const folderName = folderState["name"] ?? "";
    this.label.textContent = folderName;
    this.label.hidden = folderName === "";
    const explanation = folderName === "" ? "Work in a folder" : `Working in ${folderName}`;
    this.button.title = explanation;
    this.button.setAttribute("aria-label", explanation);
  }
}
