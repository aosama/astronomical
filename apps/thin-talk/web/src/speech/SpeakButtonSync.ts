import { SpeakPhase } from "./SpeakPhase";
import type { SpeechState } from "./SpeechState";

export const STOP_SPEAK_ACTION = "stop-speak-answer";

const SPEAK_LABELS: Record<SpeakPhase, string> = {
  [SpeakPhase.RESTING]: "Speak",
  [SpeakPhase.PREPARING]: "Preparing…",
  [SpeakPhase.PLAYING]: "Pause",
  [SpeakPhase.PAUSED]: "Resume",
  [SpeakPhase.NO_VOICE]: "Get a voice…",
  [SpeakPhase.BUSY]: "Busy, try again",
  [SpeakPhase.FAILED]: "Couldn't speak",
};

/** Keeps every reply's Speak button label, disabled state, progress bar, and
 * inline Stop button aligned with `SpeechState`. */
export function applySpeechToButtons(
  scope: ParentNode,
  speakActionName: string,
  speechState: SpeechState | null,
  isGenerating: boolean,
): void {
  for (const speakButton of scope.querySelectorAll<HTMLButtonElement>(`button[data-action="${speakActionName}"]`)) {
    const buttonMessageID = speakButton.closest<HTMLElement>("[data-message-id]")?.dataset.messageId;
    const isActiveReply = speechState !== null && speechState.messageID === buttonMessageID;
    const phase = isActiveReply ? speechState.phase : SpeakPhase.RESTING;
    speakButton.dataset.speakPhase = phase;
    speakButton.textContent =
      phase === SpeakPhase.RESTING && speakButton.dataset.restingLabel
        ? speakButton.dataset.restingLabel
        : SPEAK_LABELS[phase];
    speakButton.disabled = isGenerating && phase === SpeakPhase.RESTING;
    const pieceCount = isActiveReply ? (speechState.pieceCount ?? 0) : 0;
    const pieceIndex = isActiveReply ? (speechState.currentPieceIndex ?? 0) : 0;
    const showProgress = (phase === SpeakPhase.PLAYING || phase === SpeakPhase.PAUSED) && pieceCount > 0;
    if (showProgress) {
      const progressPercent = Math.min(100, Math.round(((pieceIndex + 1) / pieceCount) * 100));
      speakButton.style.setProperty("--speak-progress", `${progressPercent}%`);
    } else {
      speakButton.style.removeProperty("--speak-progress");
    }
    syncInlineStopButton(speakButton, phase === SpeakPhase.PLAYING || phase === SpeakPhase.PAUSED);
  }
}

function syncInlineStopButton(speakButton: HTMLButtonElement, isVisible: boolean): void {
  const nextSibling = speakButton.nextElementSibling;
  const existingStop = nextSibling?.getAttribute("data-action") === STOP_SPEAK_ACTION ? nextSibling : null;
  if (!isVisible) {
    existingStop?.remove();
    return;
  }
  if (existingStop !== null) {
    return;
  }
  const stopButton = document.createElement("button");
  stopButton.type = "button";
  stopButton.className = "message__action message__action--stop-speak";
  stopButton.dataset.action = STOP_SPEAK_ACTION;
  stopButton.textContent = "Stop";
  stopButton.setAttribute("aria-label", "Stop speaking");
  speakButton.insertAdjacentElement("afterend", stopButton);
}
