import { makeElement } from "./AstroDom";
import { makeSection } from "./SettingsRows";

export interface GlobalInstructionsHost {
  currentGlobalInstructions(): string;
  setGlobalInstructions(instructions: string): void;
}

/**
 * The "Custom instructions" section in Settings: one global prompt applied to
 * every new or existing conversation unless overridden per conversation.
 */
export class SettingsInstructions {
  public readonly element: HTMLElement;
  private readonly textarea: HTMLTextAreaElement;
  private readonly host: GlobalInstructionsHost;
  private debounceTimer: number | null = null;

  public constructor(doc: Document, host: GlobalInstructionsHost) {
    this.host = host;
    this.element = makeSection(doc, "Custom instructions", "settings-instructions-group");

    const body = makeElement(doc, "div", "settings__instructions-body");
    const label = doc.createElement("label");
    label.htmlFor = "settings-custom-instructions";
    label.className = "visually-hidden";
    label.textContent = "Custom instructions for all conversations";

    const description = makeElement(
      doc,
      "p",
      "settings__instructions-note",
      "Added to the system prompt for every conversation. You can override this per conversation from the composer's sliders button.",
    );
    description.id = "settings-custom-instructions-note";

    this.textarea = doc.createElement("textarea");
    this.textarea.id = "settings-custom-instructions";
    this.textarea.dataset.testid = "settings-custom-instructions";
    this.textarea.className = "settings__instructions-input";
    this.textarea.setAttribute("aria-describedby", description.id);
    this.textarea.rows = 3;
    this.textarea.placeholder = "e.g. Keep answers concise, use TypeScript for code examples…";
    this.textarea.addEventListener("input", () => this.scheduleSave());
    this.textarea.addEventListener("change", () => this.flush());
    this.textarea.addEventListener("blur", () => this.flush());

    body.append(label, description, this.textarea);
    this.element.append(body);
    this.refresh();
  }

  public refresh(): void {
    const saved = this.host.currentGlobalInstructions();
    if (this.textarea.ownerDocument.activeElement !== this.textarea) {
      this.textarea.value = saved;
    }
  }

  /** Commits any unsaved typed instructions immediately (called on blur and
   * before Settings closes so Escape or close clicks never drop edits). */
  public flush(): void {
    if (this.debounceTimer !== null) {
      window.clearTimeout(this.debounceTimer);
      this.debounceTimer = null;
    }
    if (this.textarea.value !== this.host.currentGlobalInstructions()) {
      this.host.setGlobalInstructions(this.textarea.value);
    }
  }

  private scheduleSave(): void {
    if (this.debounceTimer !== null) {
      window.clearTimeout(this.debounceTimer);
    }
    this.debounceTimer = window.setTimeout(() => {
      this.debounceTimer = null;
      this.host.setGlobalInstructions(this.textarea.value);
    }, 250);
  }
}
