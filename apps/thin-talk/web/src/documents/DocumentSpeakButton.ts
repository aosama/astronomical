import { SpeakPhase } from "../speech/SpeakPhase";
import type { SpeechState } from "../speech/SpeechState";
import { documentSpeakMessageID } from "../speech/SpeechController";

const ICON_SPEAK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6.2h2.6L9 3.4v9.2L5.6 9.8H3z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round" fill="none"/><path d="M11.3 5.5a3.5 3.5 0 0 1 0 5M13 3.8a6 6 0 0 1 0 8.4" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" fill="none"/></svg>`;
const ICON_PAUSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor"/><rect x="9.2" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor"/></svg>`;
const ICON_RESUME = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.5l7.5 4.5L5 12.5z" fill="currentColor"/></svg>`;

const LABELS: Record<SpeakPhase, string> = {
  [SpeakPhase.RESTING]: "Speak document",
  [SpeakPhase.PREPARING]: "Preparing…",
  [SpeakPhase.PLAYING]: "Pause reading",
  [SpeakPhase.PAUSED]: "Resume reading",
  [SpeakPhase.NO_VOICE]: "Get a voice…",
  [SpeakPhase.BUSY]: "Busy, try again",
  [SpeakPhase.FAILED]: "Couldn't speak",
};

/** Toolbar Speak button for the open canvas document, keeping icon, label,
 * progress bar and disabled state aligned with SpeechController. */
export class DocumentSpeakButton {
  public readonly element: HTMLButtonElement;

  public constructor(onClick: () => void) {
    this.element = document.createElement("button");
    this.element.type = "button";
    this.element.id = "canvas-doc-speak";
    this.element.dataset.testid = "canvas-doc-speak";
    this.element.className = "canvas-pane__icon-btn";
    this.element.setAttribute("aria-label", LABELS[SpeakPhase.RESTING]);
    this.element.title = LABELS[SpeakPhase.RESTING];
    this.element.innerHTML = ICON_SPEAK;
    this.element.addEventListener("click", onClick);
  }

  public sync(documentID: string | null, speechState: SpeechState, isGenerating: boolean): void {
    const targetID = documentID !== null ? documentSpeakMessageID(documentID) : null;
    const isThisDocument = targetID !== null && speechState.messageID === targetID;
    const phase = isThisDocument ? speechState.phase : SpeakPhase.RESTING;
    const icon = phase === SpeakPhase.PLAYING ? ICON_PAUSE : phase === SpeakPhase.PAUSED ? ICON_RESUME : ICON_SPEAK;
    this.element.innerHTML = icon;
    this.element.dataset.speakPhase = phase;
    this.element.title = LABELS[phase];
    this.element.setAttribute("aria-label", LABELS[phase]);
    this.element.disabled = documentID === null || (isGenerating && phase === SpeakPhase.RESTING);
  }
}
