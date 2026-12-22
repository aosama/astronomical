import assert from "node:assert/strict";
import { test } from "node:test";
import { ComposerPopoverCoordinator, wireMenuKeyboardNavigation } from "../src/composer/ComposerPopoverCoordinator";
import { installConversationShortcuts } from "../src/chat/ConversationShortcuts";
import { installDom } from "./support/dom";

test("should_keep_composer_popovers_mutually_exclusive_and_consume_escape_without_stopping_stream", () => {
  installDom();
  const appRoot = document.getElementById("app")!;
  const composer = document.getElementById("composer")!;
  const firstAnchor = document.createElement("div");
  const firstTrigger = document.createElement("button");
  firstTrigger.type = "button";
  firstAnchor.appendChild(firstTrigger);

  const secondAnchor = document.createElement("div");
  const secondTrigger = document.createElement("button");
  secondTrigger.type = "button";
  secondAnchor.appendChild(secondTrigger);
  composer.append(firstAnchor, secondAnchor);

  let firstOpen = false;
  let secondOpen = false;
  const coordinator = new ComposerPopoverCoordinator(composer);
  coordinator.register({
    id: "first",
    anchorElement: firstAnchor,
    triggerElement: firstTrigger,
    isOpen: () => firstOpen,
    close: () => {
      firstOpen = false;
    },
  });
  coordinator.register({
    id: "second",
    anchorElement: secondAnchor,
    triggerElement: secondTrigger,
    isOpen: () => secondOpen,
    close: () => {
      secondOpen = false;
    },
  });

  let stopCount = 0;
  const disposeShortcuts = installConversationShortcuts(document, {
    appRoot,
    isStreaming: () => true,
    hasOpenOverlayOrPopover: () => coordinator.hasOpenPopover(),
    stopGenerating: () => {
      stopCount += 1;
    },
    speakLastAnswer: () => undefined,
  });

  // Positive: opening second closes first.
  coordinator.notifyOpening("first");
  firstOpen = true;
  coordinator.notifyOpening("second");
  secondOpen = true;
  assert.equal(firstOpen, false);
  assert.equal(secondOpen, true);

  // Critical regression: Escape closes the open popover, restores focus, and
  // calls preventDefault() so the later ConversationShortcuts listener does not
  // abort streaming.
  const escapeEvent = new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
  document.dispatchEvent(escapeEvent);
  assert.equal(secondOpen, false);
  assert.equal(escapeEvent.defaultPrevented, true);
  assert.equal(document.activeElement, secondTrigger);
  assert.equal(stopCount, 0, "closing a popover with Escape must never abort streaming");

  // Second Escape with no popover open now stops streaming as expected.
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  assert.equal(stopCount, 1);

  // Dispose removes document listeners cleanly.
  coordinator.dispose();
  disposeShortcuts();
  firstOpen = true;
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  assert.equal(firstOpen, true, "disposed coordinator no longer intercepts Escape");
});

test("should_navigate_menu_items_with_arrow_home_end_and_close_on_tab", () => {
  installDom();
  const trigger = document.createElement("button");
  const menu = document.createElement("ul");
  const itemOne = document.createElement("button");
  const itemDisabled = document.createElement("button");
  itemDisabled.disabled = true;
  const itemTwo = document.createElement("button");
  menu.append(itemOne, itemDisabled, itemTwo);
  document.body.append(trigger, menu);

  let isOpen = false;
  const dispose = wireMenuKeyboardNavigation(trigger, menu, {
    isOpen: () => isOpen,
    open: () => {
      isOpen = true;
    },
    close: () => {
      isOpen = false;
    },
  });

  trigger.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
  assert.equal(isOpen, true);
  assert.equal(document.activeElement, itemOne);

  menu.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
  assert.equal(document.activeElement, itemTwo, "disabled items are skipped");

  menu.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }));
  assert.equal(document.activeElement, itemOne);

  menu.dispatchEvent(new window.KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }));
  assert.equal(document.activeElement, itemTwo);

  menu.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
  assert.equal(isOpen, false);

  dispose();
});
