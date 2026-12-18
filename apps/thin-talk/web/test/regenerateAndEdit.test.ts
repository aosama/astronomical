import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatController } from "../src/ChatController";
import { ChatMessage } from "../src/ChatMessage";
import { ChatMessageState } from "../src/ChatMessageState";
import { ChatRole } from "../src/ChatRole";
import type { ChatStreamer } from "../src/ChatStreamer";
import {
  collectGeneratedImageNames,
  prepareEditUserBranch,
  prepareRegenerateBranch,
  restoreEmptyAlternateBranch,
  switchMessageBranch,
} from "../src/ConversationBranches";
import { ImageModelDirectory } from "../src/ImageModelDirectory";
import { ImageModelSelection } from "../src/ImageModelSelection";
import { SessionBridge } from "../src/SessionBridge";
import { SessionStore } from "../src/SessionStore";
import { ToolStep, ToolStepState } from "../src/ToolStep";
import { waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";

const SAMPLE_IMAGE_NAME = "11111111-2222-3333-4444-555555555555.png";

function sseReply(text: string): string[] {
  return [
    `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}`,
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
    "data: [DONE]",
  ];
}

function userMessage(id: string, content: string, state = ChatMessageState.COMPLETE): ChatMessage {
  return new ChatMessage({ id, role: ChatRole.USER, content, state });
}

function assistantMessage(id: string, content: string, imageName: string | null = null): ChatMessage {
  const toolSteps =
    imageName !== null
      ? [
          new ToolStep({
            toolCallID: `call-${id}`,
            toolName: "generate_image",
            label: "Generate image",
            argumentsJSON: "{}",
            resultText: "done",
            state: ToolStepState.SUCCEEDED,
            generatedImageName: imageName,
          }),
        ]
      : [];
  return new ChatMessage({ id, role: ChatRole.ASSISTANT, content, toolSteps });
}

test("should_create_switch_and_restore_branches_for_regenerate_and_edit", () => {
  // Negative: cannot regenerate without a preceding user turn and assistant turn.
  assert.equal(prepareRegenerateBranch([]), null);
  assert.equal(prepareRegenerateBranch([userMessage("u1", "Hello")]), null);
  assert.equal(prepareRegenerateBranch([assistantMessage("a1", "Orphan")]), null);

  // Positive: regenerating archives Answer 1 and opens slot 2/2.
  const initialMessages = [userMessage("u1", "First"), assistantMessage("a1", "Answer 1", SAMPLE_IMAGE_NAME)];
  const regenerated = prepareRegenerateBranch(initialMessages);
  assert.ok(regenerated);
  assert.equal(regenerated.prefix.length, 1);
  assert.equal(regenerated.branchState.alternates.length, 2);
  assert.equal(regenerated.branchState.activeAlternateIndex, 1);

  const afterRegenerate = [
    ...regenerated.prefix,
    new ChatMessage({
      id: "a2",
      role: ChatRole.ASSISTANT,
      content: "Answer 2",
      alternates: regenerated.branchState.alternates,
      activeAlternateIndex: regenerated.branchState.activeAlternateIndex,
    }),
  ];
  // Collect generated images across both active and archived branches.
  assert.deepEqual(collectGeneratedImageNames(afterRegenerate), [SAMPLE_IMAGE_NAME]);

  // Edge: switching past bounds returns null; switching -1 restores Answer 1.
  assert.equal(switchMessageBranch(afterRegenerate, "a2", 1), null);
  const switchedToFirst = switchMessageBranch(afterRegenerate, "a2", -1);
  assert.ok(switchedToFirst);
  assert.equal(switchedToFirst[1]?.content, "Answer 1");
  assert.equal(switchedToFirst[1]?.activeAlternateIndex, 0);
  assert.equal(switchMessageBranch(switchedToFirst, "a1", -1), null);

  // Edge: empty failed regenerate restores the previous answer cleanly.
  const emptyRegenerated = [
    ...regenerated.prefix,
    new ChatMessage({
      id: "a-empty",
      role: ChatRole.ASSISTANT,
      content: "",
      alternates: regenerated.branchState.alternates,
      activeAlternateIndex: regenerated.branchState.activeAlternateIndex,
    }),
  ];
  const restored = restoreEmptyAlternateBranch(emptyRegenerated, 1);
  assert.ok(restored);
  assert.equal(restored[1]?.id, "a1");
  assert.equal(restored[1]?.alternates.length, 0);

  // Negative edit cases: blank, unchanged, assistant ID, or queued message.
  assert.equal(prepareEditUserBranch(afterRegenerate, "u1", "   ", "u2"), null);
  assert.equal(prepareEditUserBranch(afterRegenerate, "u1", "First", "u2"), null);
  assert.equal(prepareEditUserBranch(afterRegenerate, "a2", "Other", "u2"), null);
  assert.equal(prepareEditUserBranch([userMessage("uq", "Wait", ChatMessageState.QUEUED)], "uq", "Now", "u2"), null);

  // Edge: editing the very first user message archives the entire old branch (including nested alternates).
  const edited = prepareEditUserBranch(afterRegenerate, "u1", "First edited", "u1-v2");
  assert.ok(edited);
  assert.equal(edited.length, 1);
  assert.equal(edited[0]?.content, "First edited");
  assert.equal(edited[0]?.alternates.length, 2);
  assert.equal(edited[0]?.activeAlternateIndex, 1);

  const restoredOldBranch = switchMessageBranch(edited, "u1-v2", -1);
  assert.ok(restoredOldBranch);
  assert.equal(restoredOldBranch.length, 2);
  assert.equal(restoredOldBranch[0]?.content, "First");
  assert.equal(restoredOldBranch[1]?.content, "Answer 2");
  assert.equal(restoredOldBranch[1]?.alternates.length, 2, "nested assistant alternates survive branch switch");
});

test("should_refuse_regenerate_edit_and_branch_switch_while_streaming", async () => {
  let streamCalls = 0;
  let releaseStream: (() => void) | null = null;
  const streamer: ChatStreamer = {
    stallTimeoutMilliseconds: 60_000,
    queueUserMessage: () => undefined,
    streamChat: async ({ onText }) => {
      streamCalls += 1;
      onText(`Turn ${streamCalls}`);
      if (streamCalls === 2) {
        await new Promise<void>((resolve) => {
          releaseStream = resolve;
        });
      }
    },
  };
  const fakeClient = {
    handshake: async () => undefined,
    fetchModels: async () => [{ id: "m1", supportsToolCalls: false, supportsVision: false, contextWindowTokens: 4096 }],
  };
  const bridge = new SessionBridge(async (request) => {
    if (request.op === "list") return { sessions: [] };
    if (request.op === "loadPrefs") return {};
    return {};
  });
  const controller = new ChatController({
    client: fakeClient as never,
    streamer,
    bridge,
    store: new SessionStore(bridge),
    imageModelDirectory: new ImageModelDirectory(fakeClient as never),
    imageModelSelection: new ImageModelSelection(),
  });
  let latestMessages: Array<{ id: string; canRegenerate: boolean; canEdit: boolean; canSwitchAlternates: boolean }> = [];
  controller.subscribe((surface) => {
    latestMessages = surface.transcript.messages.map((message) => ({
      id: message.id,
      canRegenerate: message.canRegenerate,
      canEdit: message.canEdit,
      canSwitchAlternates: message.canSwitchAlternates,
    }));
  });
  await controller.load();
  controller.send("Question one");
  await waitFor(() => latestMessages.some((message) => message.canRegenerate), "first turn ready");

  const userID = latestMessages[0]!.id;
  // Start turn 2 via regenerate; while gated in-flight, regenerate/edit/switch must all be refused.
  controller.regenerate();
  await waitFor(() => releaseStream !== null, "regenerate stream active");
  assert.equal(streamCalls, 2);
  assert.equal(latestMessages.some((message) => message.canRegenerate || message.canEdit || message.canSwitchAlternates), false);
  controller.regenerate();
  controller.editUserMessage(userID, "Changed mid-stream");
  controller.switchAlternate(latestMessages[1]!.id, -1);
  assert.equal(streamCalls, 2, "no extra turn starts while streaming");

  (releaseStream as () => void)();
  await waitFor(() => latestMessages.some((message) => message.canRegenerate), "regenerate settled");
  assert.equal(latestMessages[1]?.canSwitchAlternates, true);
});

test("should_regenerate_answer_switch_alternates_and_persist_across_reload", async () => {
  const journey = bootJourney(undefined, {
    chatReplySequence: [sseReply("Draft answer number 1."), sseReply("Draft answer number 2.")],
  });
  await waitUntilReady();

  sendUserMessage("Explain orbits briefly.");
  await waitFor(() => document.querySelector('[data-testid="action-regenerate"]') !== null, "first answer and Regenerate button");
  assert.match(document.querySelector("#transcript article.message--assistant")?.textContent ?? "", /Draft answer number 1/);
  assert.equal(document.querySelector('[data-testid="branch-switcher"]'), null);

  // Click Regenerate to produce alternate 2/2.
  document.querySelector<HTMLButtonElement>('[data-testid="action-regenerate"]')?.click();
  await waitFor(
    () => document.querySelector('[data-testid="branch-count"]')?.textContent === "2 / 2",
    "regenerated answer with 2 / 2 switcher",
  );
  assert.match(document.querySelector("#transcript article.message--assistant")?.textContent ?? "", /Draft answer number 2/);

  // Switch back to 1/2 and verify Answer 1 is restored.
  document.querySelector<HTMLButtonElement>('[data-testid="branch-prev"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "1 / 2", "switch to 1 / 2");
  assert.match(document.querySelector("#transcript article.message--assistant")?.textContent ?? "", /Draft answer number 1/);
  assert.equal(document.querySelector<HTMLButtonElement>('[data-testid="branch-prev"]')?.disabled, true);

  // Switch forward to 2/2 and reload from the same FakeSessionHost to confirm persistence.
  document.querySelector<HTMLButtonElement>('[data-testid="branch-next"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "2 / 2", "switch back to 2 / 2");

  bootJourney(journey);
  await waitUntilReady();
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "2 / 2", "reloaded switcher");
  assert.match(document.querySelector("#transcript article.message--assistant")?.textContent ?? "", /Draft answer number 2/);
  document.querySelector<HTMLButtonElement>('[data-testid="branch-prev"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "1 / 2", "reloaded alternate 1");
  assert.match(document.querySelector("#transcript article.message--assistant")?.textContent ?? "", /Draft answer number 1/);
});

test("should_edit_user_message_inline_support_command_up_and_restore_old_branch", async () => {
  bootJourney(undefined, {
    chatReplySequence: [
      sseReply("Reply 1 for original."),
      sseReply("Reply 2 for follow-up."),
      sseReply("Reply 3 for edited first question."),
    ],
  });
  await waitUntilReady();

  sendUserMessage("Original question");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn 1");
  sendUserMessage("Follow-up question");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "turn 2");

  // Command+Up in non-empty composer does NOT open inline editor.
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "unsent draft";
  composerField.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, cancelable: true }));
  assert.equal(document.querySelector('[data-testid="message-editor"]'), null);

  // Command+Up in empty composer opens editor on latest user message ("Follow-up question").
  composerField.value = "";
  composerField.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, cancelable: true }));
  const editInput = document.querySelector<HTMLTextAreaElement>('[data-testid="message-edit-input"]');
  assert.ok(editInput, "inline editor opens on Command+Up");
  assert.equal(editInput.value, "Follow-up question");
  const saveButton = document.querySelector<HTMLButtonElement>('[data-testid="message-edit-save"]')!;
  assert.equal(saveButton.disabled, true, "Save disabled while unchanged");

  // Escape cancels without changing history.
  editInput.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
  assert.equal(document.querySelector('[data-testid="message-editor"]'), null);

  // Click Edit on the FIRST user message, modify text, and Save & Send.
  const firstUserArticle = document.querySelectorAll<HTMLElement>("#transcript article.message--user")[0]!;
  firstUserArticle.querySelector<HTMLButtonElement>('[data-testid="action-edit"]')?.click();
  const firstEditInput = firstUserArticle.querySelector<HTMLTextAreaElement>('[data-testid="message-edit-input"]')!;
  assert.equal(firstEditInput.value, "Original question");
  firstEditInput.value = "Edited first question";
  firstEditInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  const firstSaveButton = firstUserArticle.querySelector<HTMLButtonElement>('[data-testid="message-edit-save"]')!;
  assert.equal(firstSaveButton.disabled, false);
  firstSaveButton.click();

  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "trailing follow-up replaced by edited branch");
  await waitFor(
    () => (document.querySelector("#transcript article.message--assistant")?.textContent ?? "").includes("Reply 3 for edited first question"),
    "edited branch reply streamed",
  );
  assert.equal(document.querySelector('[data-testid="branch-count"]')?.textContent, "2 / 2");

  // Switching the edited first user message back to 1/2 restores the entire original 4-message branch.
  document.querySelector<HTMLButtonElement>('[data-testid="branch-prev"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "original 4-message branch restored");
  assert.match(document.querySelectorAll("#transcript article.message--user")[0]?.textContent ?? "", /Original question/);
  assert.match(document.querySelectorAll("#transcript article.message--user")[1]?.textContent ?? "", /Follow-up question/);
});
