import { SpeakPhase } from "../speech/SpeakPhase";
import type { SpeechState } from "../speech/SpeechState";
import { documentSpeakMessageID } from "../speech/SpeechController";
import { hasSpeakableText } from "../speech/SpeakableText";
import type { CanvasDocument } from "./CanvasDocument";

const ICON_SPEAK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6.2h2.6L9 3.4v9.2L5.6 9.8H3z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round" fill="none"/><path d="M11.3 5.5a3.5 3.5 0 0 1 0 5M13 3.8a6 6 0 0 1 0 8.4" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" fill="none"/></svg>`;
const ICON_PAUSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor"/><rect x="9.2" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor"/></svg>`;
const ICON_RESUME = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.5l7.5 4.5L5 12.5z" fill="currentColor"/></svg>`;
const ICON_STOP = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="4" width="8" height="8" rx="1.4" fill="currentColor"/></svg>`;

const DOCUMENT_SPEAK_LABELS: Record<SpeakPhase, string> = {
  [SpeakPhase.RESTING]: "Speak document",
  [SpeakPhase.PREPARING]: "Preparing…",
  [SpeakPhase.PLAYING]: "Pause reading",
  [SpeakPhase.PAUSED]: "Resume reading",
  [SpeakPhase.NO_VOICE]: "Get a voice…",
  [SpeakPhase.BUSY]: "Busy, try again",
  [SpeakPhase.FAILED]: "Couldn't speak",
};

/** Extracts readable text from a canvas document: Markdown passes straight
 * through to the Markdown speech cleaner, HTML has scripts/styles/tags stripped,
 * and source code or SVG markup yields nothing to read aloud. */
export function speakableDocumentText(canvasDocument: CanvasDocument): string {
  if (canvasDocument.kind === "code" || canvasDocument.kind === "svg") {
    return "";
  }
  if (canvasDocument.kind === "html") {
    return canvasDocument.content
      .replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, " ")
      .replace(/<[^>]+>/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }
  return canvasDocument.content;
}

/** Toolbar Speak and inline Stop controls for the open canvas document,
 * keeping icon, label, progress bar, and disabled state synced with SpeechController. */
export class DocumentSpeakButton {
  public readonly container: HTMLElement;
  public readonly element: HTMLButtonElement;
  public readonly stopElement: HTMLButtonElement;

  public constructor(onToggleSpeak: () => void, onStopSpeak: () => void) {
    this.container = document.createElement("span");
    this.container.className = "canvas-pane__speak-group";

    this.element = document.createElement("button");
    this.element.type = "button";
    this.element.id = "canvas-doc-speak";
    this.element.dataset.testid = "canvas-doc-speak";
    this.element.className = "canvas-pane__icon-btn canvas-pane__speak-btn";
    this.element.setAttribute("aria-label", DOCUMENT_SPEAK_LABELS[SpeakPhase.RESTING]);
    this.element.title = DOCUMENT_SPEAK_LABELS[SpeakPhase.RESTING];
    this.element.innerHTML = ICON_SPEAK;
    this.element.addEventListener("click", onToggleSpeak);

    this.stopElement = document.createElement("button");
    this.stopElement.type = "button";
    this.stopElement.id = "canvas-doc-speak-stop";
    this.stopElement.dataset.testid = "canvas-doc-speak-stop";
    this.stopElement.className = "canvas-pane__icon-btn";
    this.stopElement.setAttribute("aria-label", "Stop reading document");
    this.stopElement.title = "Stop reading";
    this.stopElement.innerHTML = ICON_STOP;
    this.stopElement.hidden = true;
    this.stopElement.addEventListener("click", onStopSpeak);

    this.container.append(this.element, this.stopElement);
  }

  public sync(activeDocument: CanvasDocument | null, speechState: SpeechState | null, isGenerating: boolean): void {
    const targetID = activeDocument !== null ? documentSpeakMessageID(activeDocument.id) : null;
    const isThisDocument = targetID !== null && speechState !== null && speechState.messageID === targetID;
    const phase = isThisDocument ? speechState.phase : SpeakPhase.RESTING;
    const canSpeak = activeDocument !== null && hasSpeakableText(speakableDocumentText(activeDocument));
    const icon = phase === SpeakPhase.PLAYING ? ICON_PAUSE : phase === SpeakPhase.PAUSED ? ICON_RESUME : ICON_SPEAK;
    this.element.innerHTML = icon;
    this.element.dataset.speakPhase = phase;
    this.element.title = DOCUMENT_SPEAK_LABELS[phase];
    this.element.setAttribute("aria-label", DOCUMENT_SPEAK_LABELS[phase]);
    this.element.disabled = (!canSpeak && phase === SpeakPhase.RESTING) || (isGenerating && phase === SpeakPhase.RESTING);

    const pieceCount = isThisDocument ? (speechState.pieceCount ?? 0) : 0;
    const pieceIndex = isThisDocument ? (speechState.currentPieceIndex ?? 0) : 0;
    const showProgress = (phase === SpeakPhase.PLAYING || phase === SpeakPhase.PAUSED) && pieceCount > 0;
    if (showProgress) {
      const progressPercent = Math.min(100, Math.round(((pieceIndex + 1) / pieceCount) * 100));
      this.element.style.setProperty("--speak-progress", `${progressPercent}%`);
    } else {
      this.element.style.removeProperty("--speak-progress");
    }
    this.stopElement.hidden = phase !== SpeakPhase.PLAYING && phase !== SpeakPhase.PAUSED;
  }
}
