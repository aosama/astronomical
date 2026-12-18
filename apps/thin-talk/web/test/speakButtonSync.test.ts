import assert from "node:assert/strict";
import { test } from "node:test";
import { applySpeechToButtons, STOP_SPEAK_ACTION } from "../src/speech/SpeakButtonSync";
import { SpeakPhase } from "../src/speech/SpeakPhase";

function makeTranscriptDom(): HTMLElement {
  const root = document.createElement("div");
  root.innerHTML =
    `<article data-message-id="m1"><div class="message__actions"><button data-action="speak-answer">Speak</button></div></article>` +
    `<article data-message-id="m2"><div class="message__actions"><button data-action="speak-answer">Speak</button></div></article>`;
  return root;
}

test("should_sync_progress_inline_stop_and_disabled_state_across_replies", () => {
  const root = makeTranscriptDom();
  const [firstButton, secondButton] = [...root.querySelectorAll<HTMLButtonElement>('button[data-action="speak-answer"]')];
  assert.ok(firstButton && secondButton);

  // Positive: playing reply shows Pause, progress percentage, and inline Stop.
  applySpeechToButtons(root, "speak-answer", { messageID: "m1", phase: SpeakPhase.PLAYING, currentPieceIndex: 1, pieceCount: 4 }, false);
  assert.equal(firstButton.textContent, "Pause");
  assert.equal(firstButton.style.getPropertyValue("--speak-progress"), "50%");
  assert.equal(firstButton.nextElementSibling?.getAttribute("data-action"), STOP_SPEAK_ACTION);
  assert.equal(secondButton.textContent, "Speak");
  assert.equal(secondButton.nextElementSibling, null);

  // Edge: progress clamps at 100% and stays visible when paused.
  applySpeechToButtons(root, "speak-answer", { messageID: "m1", phase: SpeakPhase.PAUSED, currentPieceIndex: 5, pieceCount: 4 }, false);
  assert.equal(firstButton.textContent, "Resume");
  assert.equal(firstButton.style.getPropertyValue("--speak-progress"), "100%");
  assert.equal(firstButton.nextElementSibling?.getAttribute("data-action"), STOP_SPEAK_ACTION);

  // Negative: resting while generating disables buttons and clears progress & Stop.
  applySpeechToButtons(root, "speak-answer", { messageID: null, phase: SpeakPhase.RESTING }, true);
  assert.equal(firstButton.disabled, true);
  assert.equal(secondButton.disabled, true);
  assert.equal(firstButton.style.getPropertyValue("--speak-progress"), "");
  assert.equal(firstButton.nextElementSibling, null);
});
