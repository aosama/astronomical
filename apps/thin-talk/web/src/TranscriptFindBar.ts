import {
  applyFindHighlights,
  clearFindHighlights,
  findTranscriptMatches,
  revealFindMatch,
} from "./TranscriptFindEngine";
import type { FindHighlightStrategy, FindMatch } from "./TranscriptFindEngine";

const ICON_SEARCH = `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.5" stroke="currentColor" stroke-width="1.5" fill="none"/><path d="M10.5 10.5L14 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`;
const ICON_UP = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 10l4-4 4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON_DOWN = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON_CLOSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;

const STREAM_RESCAN_DEBOUNCE_MS = 120;

export interface TranscriptFindBarOptions {
  readonly surfaceElement: HTMLElement;
  readonly transcriptElement: HTMLElement;
  readonly returnFocusTo?: HTMLElement | null;
  readonly highlightStrategy?: FindHighlightStrategy;
  /** Flushes any pending rAF transcript render before scanning a newly opened session. */
  readonly flushTranscriptBeforeSearch?: () => void;
}

/**
 * Floating in-conversation Find bar (⌘F / ⌘G / ⇧⌘G / Escape).
 *
 * Lives in `#surface` above `#transcript`, counts and highlights matches via
 * {@link findTranscriptMatches}, opens folded reasoning or tool disclosures
 * containing the active match, and keeps highlights up to date while an answer
 * streams without jumping the user's scroll position.
 */
export class TranscriptFindBar {
  public readonly element: HTMLElement;
  private readonly surfaceElement: HTMLElement;
  private readonly transcriptElement: HTMLElement;
  private readonly returnFocusTo: HTMLElement | null;
  private readonly highlightStrategy: FindHighlightStrategy;
  private readonly flushTranscriptBeforeSearch: (() => void) | null;
  private readonly input: HTMLInputElement;
  private readonly countLabel: HTMLElement;
  private readonly prevButton: HTMLButtonElement;
  private readonly nextButton: HTMLButtonElement;
  private readonly closeButton: HTMLButtonElement;
  private matches: FindMatch[] = [];
  private activeIndex = -1;
  private isOpen = false;
  private lastSessionID: string | null = null;
  private rescanTimer: number | null = null;
  private removeKeyDownListener: (() => void) | null = null;

  public constructor(options: TranscriptFindBarOptions) {
    this.surfaceElement = options.surfaceElement;
    this.transcriptElement = options.transcriptElement;
    this.returnFocusTo = options.returnFocusTo ?? null;
    this.highlightStrategy = options.highlightStrategy ?? "auto";
    this.flushTranscriptBeforeSearch = options.flushTranscriptBeforeSearch ?? null;

    this.element = document.createElement("div");
    this.element.id = "transcript-find-bar";
    this.element.dataset.testid = "transcript-find-bar";
    this.element.className = "transcript-find-bar";
    this.element.setAttribute("role", "search");
    this.element.setAttribute("aria-label", "Find in conversation");
    this.element.hidden = true;

    const searchIcon = document.createElement("span");
    searchIcon.className = "transcript-find-bar__icon";
    searchIcon.innerHTML = ICON_SEARCH;

    this.input = document.createElement("input");
    this.input.type = "search";
    this.input.id = "transcript-find-input";
    this.input.dataset.testid = "transcript-find-input";
    this.input.className = "transcript-find-bar__input";
    this.input.placeholder = "Find in conversation";
    this.input.setAttribute("aria-label", "Find in conversation");
    this.input.autocomplete = "off";
    this.input.spellcheck = false;

    this.countLabel = document.createElement("span");
    this.countLabel.dataset.testid = "transcript-find-count";
    this.countLabel.className = "transcript-find-bar__count";
    this.countLabel.setAttribute("aria-live", "polite");

    this.prevButton = this.makeIconButton("transcript-find-prev", "Previous match (⇧⌘G)", ICON_UP);
    this.nextButton = this.makeIconButton("transcript-find-next", "Next match (⌘G)", ICON_DOWN);
    this.closeButton = this.makeIconButton("transcript-find-close", "Close find (Esc)", ICON_CLOSE);

    this.element.append(searchIcon, this.input, this.countLabel, this.prevButton, this.nextButton, this.closeButton);
    options.surfaceElement.appendChild(this.element);

    this.wireEvents();
    this.syncControls();
  }

  public get openState(): boolean {
    return this.isOpen;
  }

  public get matchCount(): number {
    return this.matches.length;
  }

  public get currentMatchIndex(): number {
    return this.activeIndex;
  }

  /** Opens the Find bar, focuses and selects the query, and refreshes matches. */
  public open(): void {
    this.isOpen = true;
    this.element.hidden = false;
    this.surfaceElement.classList.add("surface--find-open");
    this.input.focus();
    this.input.select();
    if (this.input.value.trim().length > 0) {
      this.runSearch(true);
    }
  }

  /** Closes the Find bar and removes every highlight from the transcript. */
  public close(): void {
    if (!this.isOpen) {
      return;
    }
    this.cancelPendingRescan();
    this.isOpen = false;
    this.element.hidden = true;
    this.surfaceElement.classList.remove("surface--find-open");
    this.matches = [];
    this.activeIndex = -1;
    clearFindHighlights(this.transcriptElement);
    this.syncControls();
    this.returnFocusTo?.focus();
  }

  /** Advances to the next match (wrapping to the first), opening the bar if closed. */
  public stepNext(): void {
    if (!this.isOpen) {
      this.open();
      return;
    }
    this.step(1);
  }

  /** Moves to the previous match (wrapping to the last), opening the bar if closed. */
  public stepPrevious(): void {
    if (!this.isOpen) {
      this.open();
      return;
    }
    this.step(-1);
  }

  public dispose(): void {
    this.cancelPendingRescan();
    this.removeKeyDownListener?.();
    this.removeKeyDownListener = null;
  }

  /** Called when the transcript updates (during streaming or session switches)
   * so match counts and highlights stay fresh without stealing scroll or focus. */
  public onTranscriptUpdated(activeSessionID: string | null): void {
    const sessionChanged = activeSessionID !== this.lastSessionID;
    this.lastSessionID = activeSessionID;
    if (!this.isOpen || this.input.value.trim().length === 0) {
      return;
    }
    if (sessionChanged) {
      this.cancelPendingRescan();
      this.activeIndex = -1;
      this.flushTranscriptBeforeSearch?.();
      this.runSearch(false);
      return;
    }
    if (this.rescanTimer !== null) {
      window.clearTimeout(this.rescanTimer);
    }
    this.rescanTimer = window.setTimeout(() => {
      this.rescanTimer = null;
      if (this.isOpen) {
        this.runSearch(false);
      }
    }, STREAM_RESCAN_DEBOUNCE_MS);
  }

  private step(direction: 1 | -1): void {
    if (this.input.value.trim().length === 0) {
      return;
    }
    if (this.matches.length === 0) {
      this.runSearch(true);
      return;
    }
    // Re-collect fresh ranges before highlighting so mark-mode DOM splits never
    // reuse detached ranges across consecutive steps.
    clearFindHighlights(this.transcriptElement);
    this.matches = findTranscriptMatches(this.transcriptElement, this.input.value);
    if (this.matches.length === 0) {
      this.activeIndex = -1;
      this.syncControls();
      return;
    }
    const baseIndex = this.activeIndex < 0 ? (direction === 1 ? -1 : 0) : this.activeIndex;
    this.activeIndex = (baseIndex + direction + this.matches.length) % this.matches.length;
    this.highlightAndReveal(true);
    this.syncControls();
  }

  private runSearch(shouldReveal: boolean): void {
    clearFindHighlights(this.transcriptElement);
    const query = this.input.value;
    if (query.trim().length === 0) {
      this.matches = [];
      this.activeIndex = -1;
      this.syncControls();
      return;
    }
    this.matches = findTranscriptMatches(this.transcriptElement, query);
    if (this.matches.length === 0) {
      this.activeIndex = -1;
    } else if (this.activeIndex < 0 || this.activeIndex >= this.matches.length) {
      this.activeIndex = 0;
    }
    this.highlightAndReveal(shouldReveal);
    this.syncControls();
  }

  private highlightAndReveal(shouldReveal: boolean): void {
    if (this.matches.length === 0 || this.activeIndex < 0) {
      return;
    }
    const applied = applyFindHighlights(this.transcriptElement, this.matches, this.activeIndex, this.highlightStrategy);
    const activeMatch = this.matches[this.activeIndex];
    if (shouldReveal && activeMatch !== undefined) {
      revealFindMatch(activeMatch, applied.activeElement);
    }
  }

  private syncControls(): void {
    const hasQuery = this.input.value.trim().length > 0;
    const hasMatches = this.matches.length > 0;
    if (!hasQuery) {
      this.countLabel.textContent = "";
      this.countLabel.classList.remove("transcript-find-bar__count--empty");
    } else if (!hasMatches) {
      this.countLabel.textContent = "No matches";
      this.countLabel.classList.add("transcript-find-bar__count--empty");
    } else {
      this.countLabel.textContent = `${this.activeIndex + 1} of ${this.matches.length}`;
      this.countLabel.classList.remove("transcript-find-bar__count--empty");
    }
    this.prevButton.disabled = !hasMatches;
    this.nextButton.disabled = !hasMatches;
  }

  private cancelPendingRescan(): void {
    if (this.rescanTimer !== null) {
      window.clearTimeout(this.rescanTimer);
      this.rescanTimer = null;
    }
  }

  private makeIconButton(testID: string, label: string, iconMarkup: string): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.id = testID;
    button.dataset.testid = testID;
    button.className = "transcript-find-bar__button";
    button.setAttribute("aria-label", label);
    button.title = label;
    button.innerHTML = iconMarkup;
    return button;
  }

  private wireEvents(): void {
    this.input.addEventListener("input", () => {
      this.activeIndex = 0;
      this.runSearch(true);
    });
    this.input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.isComposing) {
        event.preventDefault();
        this.step(event.shiftKey ? -1 : 1);
      } else if (event.key === "Escape") {
        event.preventDefault();
        this.close();
      }
    });
    this.prevButton.addEventListener("click", () => this.step(-1));
    this.nextButton.addEventListener("click", () => this.step(1));
    this.closeButton.addEventListener("click", () => this.close());

    const onDocumentKeyDown = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || !this.surfaceElement.isConnected || this.surfaceElement.closest("[inert]") !== null) {
        return;
      }
      const loweredKey = event.key.toLowerCase();
      if (event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey && loweredKey === "f") {
        event.preventDefault();
        this.open();
        return;
      }
      if (this.isOpen && event.metaKey && !event.ctrlKey && !event.altKey && loweredKey === "g") {
        event.preventDefault();
        this.step(event.shiftKey ? -1 : 1);
        return;
      }
      if (this.isOpen && event.key === "Escape") {
        event.preventDefault();
        this.close();
      }
    };
    document.addEventListener("keydown", onDocumentKeyDown);
    this.removeKeyDownListener = () => document.removeEventListener("keydown", onDocumentKeyDown);
  }
}
