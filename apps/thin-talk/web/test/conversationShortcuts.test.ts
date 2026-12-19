import assert from "node:assert/strict";
import { test } from "node:test";
import { installConversationShortcuts } from "../src/ConversationShortcuts";
import { installDom, waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";

test("should_handle_escape_while_streaming_cmd_dot_option_cmd_s_and_cmd_r_shortcuts", () => {
  installDom();
  const appRoot = document.createElement("div");
  appRoot.id = "app";
  document.body.replaceChildren(appRoot);

  let streaming = false;
  let hasOverlay = false;
  const fired: string[] = [];
  const dispose = installConversationShortcuts(document, {
    appRoot,
    isStreaming: () => streaming,
    hasOpenOverlayOrPopover: () => hasOverlay,
    stopGenerating: () => fired.push("stop"),
    speakLastAnswer: () => fired.push("speak"),
    regenerateLastAnswer: () => fired.push("regenerate"),
    editLastMessage: () => fired.push("edit"),
  });

  try {
    // Negative: Escape while NOT streaming does nothing; ⌘. while NOT streaming does nothing.
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: ".", metaKey: true, cancelable: true }));
    assert.deepEqual(fired, []);

    // Edge: Escape while streaming with an open popover/find bar yields to that overlay.
    streaming = true;
    hasOverlay = true;
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
    assert.deepEqual(fired, []);

    // Positive: Escape while streaming with no overlay stops generating; ⌘. also stops generating.
    hasOverlay = false;
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: ".", metaKey: true, cancelable: true }));
    assert.deepEqual(fired, ["stop", "stop"]);

    // Edge: macOS Option+Command+S emits `ß` as key with `code: "KeyS"`.
    streaming = false;
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ß", code: "KeyS", metaKey: true, altKey: true, cancelable: true }));
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "r", metaKey: true, cancelable: true }));
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, cancelable: true }));
    assert.deepEqual(fired, ["stop", "stop", "speak", "regenerate", "edit"]);

    // Negative: Command+Up inside a non-empty textarea yields to native caret navigation.
    const draftBox = document.createElement("textarea");
    draftBox.value = "unsent draft";
    appRoot.appendChild(draftBox);
    draftBox.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, bubbles: true, cancelable: true }));
    assert.deepEqual(fired, ["stop", "stop", "speak", "regenerate", "edit"]);

    // Negative: inert overlay suppresses all global chat shortcuts.
    const inertNode = document.createElement("div");
    inertNode.setAttribute("inert", "");
    appRoot.appendChild(inertNode);
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "r", metaKey: true, cancelable: true }));
    assert.deepEqual(fired, ["stop", "stop", "speak", "regenerate", "edit"]);
  } finally {
    dispose();
  }
});

test("should_route_host_commands_for_search_edit_regenerate_and_report_command_availability", async () => {
  const journey = bootJourney(undefined, {
    chatReplySequence: [
      [
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Answer one." }, finish_reason: "stop" }] })}\n\n`,
        "data: [DONE]\n\n",
      ],
      [
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Answer two." }, finish_reason: "stop" }] })}\n\n`,
        "data: [DONE]\n\n",
      ],
    ],
  });
  await waitUntilReady();

  // Command availability starts disabled on an empty chat.
  const latestAvailability = (): Record<string, boolean> =>
    journey.host.receivedCommandAvailabilities.at(-1) ?? {};
  await waitFor(() => "canRegenerateLastAnswer" in latestAvailability(), "initial availability posted");
  assert.equal(latestAvailability()["canRegenerateLastAnswer"], false);
  assert.equal(latestAvailability()["canSpeakLastAnswer"], false);

  // Send a turn and verify availability enables Speak, Regenerate, Edit, and active conversation.
  sendUserMessage("Hello shortcuts");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn 1 finished");
  await waitFor(() => latestAvailability()["canRegenerateLastAnswer"] === true, "availability enabled after turn");
  assert.equal(latestAvailability()["canSpeakLastAnswer"], true);
  assert.equal(latestAvailability()["canEditLastMessage"], true);

  // Typing a draft disables Edit Last Message so ⌘↑ stays native caret navigation.
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "draft in progress";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(latestAvailability()["canEditLastMessage"], false);
  composerField.value = "";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(latestAvailability()["canEditLastMessage"], true);

  // Host command: searchConversations focuses #sidebar-search.
  assert.equal(window.__thintalkCommands?.run({ name: "searchConversations" }), true);
  assert.equal(document.activeElement?.id, "sidebar-search");

  // Host command: editLastMessage opens inline editor on the latest user message.
  assert.equal(window.__thintalkCommands?.run({ name: "editLastMessage" }), true);
  assert.ok(document.querySelector('[data-testid="message-editor"]'));
  document.querySelector<HTMLTextAreaElement>('[data-testid="message-edit-input"]')?.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }),
  );

  // Host command: regenerateLastAnswer streams alternate 2/2.
  assert.equal(window.__thintalkCommands?.run({ name: "regenerateLastAnswer" }), true);
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "2 / 2", "regenerated via host command");
});
