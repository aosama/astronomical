import assert from "node:assert/strict";
import { test } from "node:test";
import { SelectionSpeakMenu } from "../src/speech/SelectionSpeakMenu";
import { SpeakPhase } from "../src/speech/SpeakPhase";
import { SELECTION_SPEAK_MESSAGE_ID } from "../src/speech/SpeechController";
import { installDom } from "./support/dom";

function mockSelection(text: string, node: Node | null): () => void {
  const originalGetSelection = window.getSelection;
  (window as unknown as { getSelection: () => unknown }).getSelection = () =>
    node === null
      ? { toString: () => "", rangeCount: 0, anchorNode: null, focusNode: null }
      : {
          toString: () => text,
          rangeCount: 1,
          anchorNode: node,
          focusNode: node,
          getRangeAt: () => ({ getBoundingClientRect: () => ({ left: 100, top: 120, width: 80, bottom: 140 }) }),
        };
  return () => {
    window.getSelection = originalGetSelection;
  };
}

test("should_show_floating_pill_on_transcript_selection_without_blocking_contextmenu", () => {
  const transcript = document.createElement("main");
  const paragraph = document.createElement("p");
  paragraph.textContent = "Hello from Verona.";
  transcript.appendChild(paragraph);
  const outside = document.createElement("div");
  outside.textContent = "Outside text";
  document.body.replaceChildren(transcript, outside);

  const spoken: string[] = [];
  let toggles = 0;
  let stops = 0;
  const menu = new SelectionSpeakMenu({
    transcript,
    onSpeakSelection: (selectedText) => spoken.push(selectedText),
    onToggleActiveSelection: () => { toggles += 1; },
    onStopSelection: () => { stops += 1; },
  });

  // Negative: selection outside transcript keeps pill hidden.
  let restoreSelection = mockSelection("Outside text", outside.firstChild);
  try {
    transcript.dispatchEvent(new window.MouseEvent("mouseup", { bubbles: true }));
    assert.equal(document.getElementById("selection-speak-menu")?.hidden, true);
  } finally {
    restoreSelection();
  }

  // Positive: selection inside transcript shows pill; right-click stays untouched.
  restoreSelection = mockSelection("Hello from Verona.", paragraph.firstChild);
  try {
    const contextEvent = new window.MouseEvent("contextmenu", { bubbles: true, cancelable: true });
    transcript.dispatchEvent(contextEvent);
    assert.equal(contextEvent.defaultPrevented, false, "native right-click menu must remain intact");

    transcript.dispatchEvent(new window.MouseEvent("mouseup", { bubbles: true }));
    assert.equal(document.getElementById("selection-speak-menu")?.hidden, false);
    document.getElementById("selection-speak-button")?.click();
    assert.deepEqual(spoken, ["Hello from Verona."]);

    // Active playback shows Pause/Stop and toggles cleanly.
    menu.showSpeechState({ messageID: SELECTION_SPEAK_MESSAGE_ID, phase: SpeakPhase.PLAYING }, false);
    assert.equal(document.getElementById("selection-speak-button")?.textContent, "Pause");
    assert.equal(document.getElementById("selection-speak-stop")?.hidden, false);
    document.getElementById("selection-speak-button")?.click();
    assert.equal(toggles, 1);
    document.getElementById("selection-speak-stop")?.click();
    assert.equal(stops, 1);

    // Disabled while generating.
    menu.showSpeechState({ messageID: null, phase: SpeakPhase.RESTING }, true);
    assert.equal((document.getElementById("selection-speak-button") as HTMLButtonElement).disabled, true);
  } finally {
    restoreSelection();
    menu.dispose();
  }
  assert.equal(document.getElementById("selection-speak-menu"), null);
});

test("should_mount_selection_speak_menu_inside_app_root_so_modal_overlays_make_it_inert", () => {
  installDom();
  const appRoot = document.getElementById("app")!;
  const transcript = document.getElementById("transcript")!;
  const menu = new SelectionSpeakMenu({
    transcript,
    onSpeakSelection: () => undefined,
    onToggleActiveSelection: () => undefined,
    onStopSelection: () => undefined,
  });
  const menuElement = document.getElementById("selection-speak-menu");
  assert.ok(menuElement !== null && appRoot.contains(menuElement), "selection speak menu mounts inside #app");
  menu.dispose();
});
