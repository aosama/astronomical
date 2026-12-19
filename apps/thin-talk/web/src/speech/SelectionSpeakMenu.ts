import { SpeakPhase } from "./SpeakPhase";
import type { SpeechState } from "./SpeechState";
import { SELECTION_SPEAK_MESSAGE_ID } from "./SpeechController";

const SELECTION_SPEAK_LABELS: Record<SpeakPhase, string> = {
  [SpeakPhase.RESTING]: "Speak selection",
  [SpeakPhase.PREPARING]: "Preparing…",
  [SpeakPhase.PLAYING]: "Pause",
  [SpeakPhase.PAUSED]: "Resume",
  [SpeakPhase.NO_VOICE]: "Get a voice…",
  [SpeakPhase.BUSY]: "Busy, try again",
  [SpeakPhase.FAILED]: "Couldn't speak",
};

/**
 * Floating "Speak selection" pill that appears cleanly beside highlighted text
 * inside `#transcript` without intercepting the native right-click menu.
 * While reading a selection, stays visible with Pause/Resume and Stop controls.
 */
export class SelectionSpeakMenu {
  private readonly transcript: HTMLElement;
  private readonly onSpeakSelection: (selectedText: string) => void;
  private readonly onToggleActiveSelection: () => void;
  private readonly onStopSelection: () => void;
  private readonly container: HTMLElement;
  private readonly primaryButton: HTMLButtonElement;
  private readonly stopButton: HTMLButtonElement;
  private selectedText = "";
  private activePhase: SpeakPhase = SpeakPhase.RESTING;
  private isGenerating = false;

  public constructor(init: {
    transcript: HTMLElement;
    onSpeakSelection: (selectedText: string) => void;
    onToggleActiveSelection: () => void;
    onStopSelection: () => void;
  }) {
    this.transcript = init.transcript;
    this.onSpeakSelection = init.onSpeakSelection;
    this.onToggleActiveSelection = init.onToggleActiveSelection;
    this.onStopSelection = init.onStopSelection;

    // Remove any leftover pill from a previous boot in the same document.
    document.getElementById("selection-speak-menu")?.remove();

    this.container = document.createElement("div");
    this.container.id = "selection-speak-menu";
    this.container.dataset.testid = "selection-speak-menu";
    this.container.className = "selection-speak-menu";
    this.container.setAttribute("role", "toolbar");
    this.container.setAttribute("aria-label", "Selection speech");
    this.container.hidden = true;

    this.primaryButton = document.createElement("button");
    this.primaryButton.type = "button";
    this.primaryButton.id = "selection-speak-button";
    this.primaryButton.dataset.testid = "selection-speak-button";
    this.primaryButton.className = "selection-speak-menu__button";
    this.primaryButton.textContent = SELECTION_SPEAK_LABELS[SpeakPhase.RESTING];

    this.stopButton = document.createElement("button");
    this.stopButton.type = "button";
    this.stopButton.id = "selection-speak-stop";
    this.stopButton.dataset.testid = "selection-speak-stop";
    this.stopButton.className = "selection-speak-menu__button selection-speak-menu__stop";
    this.stopButton.textContent = "Stop";
    this.stopButton.setAttribute("aria-label", "Stop speaking selection");
    this.stopButton.hidden = true;

    this.container.append(this.primaryButton, this.stopButton);
    // Mount inside #app so modal overlays (Settings, Get Started, Export)
    // apply `inert` to this floating toolbar along with the rest of the shell.
    const mountHost = this.transcript.closest("#app") ?? document.body;
    mountHost.appendChild(this.container);

    this.primaryButton.addEventListener("click", () => this.handlePrimaryClick());
    this.stopButton.addEventListener("click", () => this.onStopSelection());
    this.transcript.addEventListener("mouseup", this.handleSelectionChange);
    this.transcript.addEventListener("keyup", this.handleSelectionChange);
    this.transcript.addEventListener("scroll", this.handleScroll, { passive: true });
    document.addEventListener("mousedown", this.handleDocumentMouseDown);
    document.addEventListener("keydown", this.handleDocumentKeyDown);
  }

  public showSpeechState(speechState: SpeechState, isGenerating: boolean): void {
    this.isGenerating = isGenerating;
    const isThisSelection = speechState.messageID === SELECTION_SPEAK_MESSAGE_ID;
    this.activePhase = isThisSelection ? speechState.phase : SpeakPhase.RESTING;
    const isReadingActive = this.activePhase !== SpeakPhase.RESTING;
    this.primaryButton.textContent = SELECTION_SPEAK_LABELS[this.activePhase];
    this.primaryButton.dataset.speakPhase = this.activePhase;
    this.primaryButton.disabled = this.isGenerating && this.activePhase === SpeakPhase.RESTING;
    this.stopButton.hidden = this.activePhase !== SpeakPhase.PLAYING && this.activePhase !== SpeakPhase.PAUSED;
    if (isReadingActive) {
      this.container.hidden = false;
    } else if (this.selectedText.length === 0) {
      this.container.hidden = true;
    }
  }

  public hide(): void {
    this.selectedText = "";
    if (this.activePhase === SpeakPhase.RESTING) {
      this.container.hidden = true;
    }
  }

  public dispose(): void {
    this.transcript.removeEventListener("mouseup", this.handleSelectionChange);
    this.transcript.removeEventListener("keyup", this.handleSelectionChange);
    this.transcript.removeEventListener("scroll", this.handleScroll);
    document.removeEventListener("mousedown", this.handleDocumentMouseDown);
    document.removeEventListener("keydown", this.handleDocumentKeyDown);
    this.container.remove();
  }

  private handlePrimaryClick(): void {
    if (this.activePhase !== SpeakPhase.RESTING) {
      this.onToggleActiveSelection();
      return;
    }
    const spokenText = this.selectedText;
    if (spokenText.length > 0 && !this.isGenerating) {
      this.onSpeakSelection(spokenText);
    }
  }

  private readonly handleSelectionChange = (): void => {
    if (this.activePhase !== SpeakPhase.RESTING) {
      return;
    }
    const selection = window.getSelection();
    const selectedText = selection?.toString().trim() ?? "";
    if (selectedText.length === 0 || selection === null || selection.rangeCount === 0) {
      this.hide();
      return;
    }
    const anchorNode = selection.anchorNode;
    const focusNode = selection.focusNode;
    if (anchorNode === null || focusNode === null || !this.transcript.contains(anchorNode) || !this.transcript.contains(focusNode)) {
      this.hide();
      return;
    }
    const selectionRect = selection.getRangeAt(0).getBoundingClientRect();
    this.selectedText = selectedText;
    this.container.hidden = false;
    this.primaryButton.disabled = this.isGenerating;
    const maxLeft = Math.max(8, window.innerWidth - 190);
    const left = Math.min(maxLeft, Math.max(8, selectionRect.left + selectionRect.width / 2 - 70));
    const aboveTop = selectionRect.top - 42;
    const top = aboveTop >= 8 ? aboveTop : Math.min(Math.max(8, window.innerHeight - 48), selectionRect.bottom + 8);
    this.container.style.left = `${left}px`;
    this.container.style.top = `${top}px`;
  };

  private readonly handleScroll = (): void => {
    if (this.activePhase === SpeakPhase.RESTING) {
      this.hide();
    }
  };

  private readonly handleDocumentMouseDown = (event: MouseEvent): void => {
    if (!this.container.isConnected) {
      return;
    }
    if (!this.container.hidden && !this.container.contains(event.target as Node) && this.activePhase === SpeakPhase.RESTING) {
      this.hide();
    }
  };

  private readonly handleDocumentKeyDown = (event: KeyboardEvent): void => {
    if (event.defaultPrevented || !this.container.isConnected || this.container.closest("[inert]") !== null) {
      return;
    }
    if (event.key === "Escape" && !this.container.hidden && this.activePhase === SpeakPhase.RESTING) {
      event.preventDefault();
      event.stopImmediatePropagation();
      this.hide();
    }
  };
}
