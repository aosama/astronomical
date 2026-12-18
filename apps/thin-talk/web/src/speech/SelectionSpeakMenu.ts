/**
 * Floating "Speak Selection" menu triggered by right-clicking highlighted text
 * inside the transcript. Dismisses on Escape, scroll, or outside click so it
 * never lingers over the conversation.
 */
export class SelectionSpeakMenu {
  private readonly transcript: HTMLElement;
  private readonly onSpeakSelection: (text: string) => void;
  private readonly menu: HTMLButtonElement;
  private selectedText = "";

  public constructor(transcript: HTMLElement, onSpeakSelection: (text: string) => void) {
    this.transcript = transcript;
    this.onSpeakSelection = onSpeakSelection;
    this.menu = document.createElement("button");
    this.menu.type = "button";
    this.menu.id = "selection-speak-button";
    this.menu.dataset.testid = "selection-speak-button";
    this.menu.className = "selection-speak-menu";
    this.menu.textContent = "Speak Selection";
    this.menu.hidden = true;
    document.body.appendChild(this.menu);

    this.menu.addEventListener("click", () => {
      const spokenText = this.selectedText;
      this.hide();
      if (spokenText.length > 0) {
        this.onSpeakSelection(spokenText);
      }
    });
    this.transcript.addEventListener("contextmenu", (event) => this.handleContextMenu(event));
    document.addEventListener("mousedown", (event) => {
      if (!this.menu.hidden && !this.menu.contains(event.target as Node)) {
        this.hide();
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !this.menu.hidden) {
        this.hide();
      }
    });
    this.transcript.addEventListener("scroll", () => this.hide(), { passive: true });
  }

  private handleContextMenu(event: MouseEvent): void {
    const selection = window.getSelection();
    const text = selection?.toString().trim() ?? "";
    if (text.length === 0 || selection === null || selection.rangeCount === 0) {
      return;
    }
    const anchorNode = selection.anchorNode;
    if (anchorNode === null || !this.transcript.contains(anchorNode)) {
      return;
    }
    event.preventDefault();
    this.selectedText = text;
    this.menu.hidden = false;
    const maxLeft = Math.max(8, window.innerWidth - 170);
    const maxTop = Math.max(8, window.innerHeight - 48);
    this.menu.style.left = `${Math.min(maxLeft, Math.max(8, event.clientX))}px`;
    this.menu.style.top = `${Math.min(maxTop, Math.max(8, event.clientY))}px`;
  }

  public hide(): void {
    this.selectedText = "";
    this.menu.hidden = true;
  }
}
