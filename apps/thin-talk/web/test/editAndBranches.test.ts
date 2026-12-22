import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatController } from "../src/chat/ChatController";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ChatRole } from "../src/chat/ChatRole";
import type { ChatStreamer } from "../src/chat/ChatStreamer";
import {
  collectGeneratedImageNames,
  prepareEditUserBranch,
  restoreEmptyAlternateBranch,
  switchMessageBranch,
} from "../src/chat/ConversationBranches";
import { ImageModelDirectory } from "../src/models/ImageModelDirectory";
import { ImageModelSelection } from "../src/models/ImageModelSelection";
import { SessionBridge } from "../src/bridge/SessionBridge";
import { SessionStore } from "../src/chat/SessionStore";
import { MessageAttachment } from "../src/chat/MessageAttachment";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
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

test("should_create_switch_and_restore_branches_for_edited_user_messages", () => {
  const initialMessages = [userMessage("u1", "First"), assistantMessage("a1", "Answer 1", SAMPLE_IMAGE_NAME)];

  // Negative edit cases: blank, unchanged, assistant ID, missing ID, or queued message.
  assert.equal(prepareEditUserBranch(initialMessages, "u1", "   ", "u2"), null);
  assert.equal(prepareEditUserBranch(initialMessages, "u1", "First", "u2"), null);
  assert.equal(prepareEditUserBranch(initialMessages, "a1", "Other", "u2"), null);
  assert.equal(prepareEditUserBranch(initialMessages, "missing", "Other", "u2"), null);
  assert.equal(prepareEditUserBranch([userMessage("uq", "Wait", ChatMessageState.QUEUED)], "uq", "Now", "u2"), null);

  // Positive: editing the first user message archives the entire old branch (including its generated image).
  const editedBranch = prepareEditUserBranch(initialMessages, "u1", "First edited", "u1-v2");
  assert.ok(editedBranch);
  assert.equal(editedBranch.length, 1);
  assert.equal(editedBranch[0]?.content, "First edited");
  assert.equal(editedBranch[0]?.alternates.length, 2);
  assert.equal(editedBranch[0]?.activeAlternateIndex, 1);

  const editedWithReply = [...editedBranch, assistantMessage("a2", "Answer 2")];
  assert.deepEqual(collectGeneratedImageNames(editedWithReply), [SAMPLE_IMAGE_NAME]);

  // Edge: switching past bounds returns null; switching -1 restores the archived branch cleanly.
  assert.equal(switchMessageBranch(editedWithReply, "u1-v2", 1), null);
  const restoredOriginalBranch = switchMessageBranch(editedWithReply, "u1-v2", -1);
  assert.ok(restoredOriginalBranch);
  assert.equal(restoredOriginalBranch.length, 2);
  assert.equal(restoredOriginalBranch[0]?.content, "First");
  assert.equal(restoredOriginalBranch[1]?.content, "Answer 1");
  assert.equal(restoredOriginalBranch[0]?.activeAlternateIndex, 0);
  assert.equal(switchMessageBranch(restoredOriginalBranch, "u1", -1), null);

  // Edge: empty branched placeholder still restores the previous alternate cleanly.
  const emptyBranchedMessage = [
    userMessage("u1", "First"),
    new ChatMessage({
      id: "a-empty",
      role: ChatRole.ASSISTANT,
      content: "",
      alternates: [[assistantMessage("a1", "Archived answer")], []],
      activeAlternateIndex: 1,
    }),
  ];
  const restored = restoreEmptyAlternateBranch(emptyBranchedMessage, 1);
  assert.ok(restored);
  assert.equal(restored[1]?.id, "a1");
  assert.equal(restored[1]?.alternates.length, 0);

  // Positive: editing a user message preserves its attached files and images.
  const attachment = new MessageAttachment({
    id: "att-1",
    kind: "file",
    label: "notes.txt",
    inlineText: "important notes",
  });
  const messageWithAttachment = new ChatMessage({
    id: "u-att",
    role: ChatRole.USER,
    content: "Summarize this",
    attachments: [attachment],
  });
  const editedWithAttachment = prepareEditUserBranch([messageWithAttachment], "u-att", "List key points", "u-att-v2");
  assert.ok(editedWithAttachment);
  assert.equal(editedWithAttachment[0]?.attachments.length, 1);
  assert.equal(editedWithAttachment[0]?.attachments[0]?.label, "notes.txt");
});

test("should_refuse_edit_and_branch_switch_while_streaming", async () => {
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
  let latestMessages: Array<{ id: string; canEdit: boolean; canSwitchAlternates: boolean }> = [];
  controller.subscribe((surface) => {
    latestMessages = surface.transcript.messages.map((message) => ({
      id: message.id,
      canEdit: message.canEdit,
      canSwitchAlternates: message.canSwitchAlternates,
    }));
  });
  await controller.load();
  controller.send("Question one");
  await waitFor(() => latestMessages.some((message) => message.canEdit), "first turn ready");

  const userID = latestMessages[0]!.id;
  // Start turn 2 via edit; while gated in-flight, edit and branch switch must both be refused.
  controller.editUserMessage(userID, "Question one revised");
  await waitFor(() => releaseStream !== null, "edited branch stream active");
  assert.equal(streamCalls, 2);
  assert.equal(latestMessages.some((message) => message.canEdit || message.canSwitchAlternates), false);
  controller.editUserMessage(latestMessages[0]!.id, "Changed mid-stream");
  controller.switchAlternate(latestMessages[0]!.id, -1);
  assert.equal(streamCalls, 2, "no extra turn starts while streaming");

  (releaseStream as () => void)();
  await waitFor(() => latestMessages.some((message) => message.canEdit), "edited branch settled");
  assert.equal(latestMessages[0]?.canSwitchAlternates, true);
});

test("should_edit_user_message_inline_persist_branches_and_never_render_regenerate_action", async () => {
  const journey = bootJourney(undefined, {
    chatReplySequence: [
      sseReply("Reply 1 for original."),
      sseReply("Reply 2 for follow-up."),
      sseReply("Reply 3 for edited first question."),
    ],
  });
  await waitUntilReady();

  sendUserMessage("Original question");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn 1");
  // Assistant action bar must never offer Regenerate.
  assert.equal(document.querySelector('[data-testid="action-regenerate"]'), null);

  sendUserMessage("Follow-up question");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "turn 2");

  // Command+Up in non-empty composer does NOT open inline editor.
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "unsent draft";
  composerField.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, bubbles: true, cancelable: true }));
  assert.equal(document.querySelector('[data-testid="message-editor"]'), null);

  // Command+Up in empty composer opens editor on latest user message ("Follow-up question").
  composerField.value = "";
  composerField.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowUp", metaKey: true, bubbles: true, cancelable: true }));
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
  assert.equal(document.querySelector('[data-testid="action-regenerate"]'), null);

  // Reload from the same FakeSessionHost to verify edited branches persist across reloads.
  bootJourney(journey);
  await waitUntilReady();
  await waitFor(() => document.querySelector('[data-testid="branch-count"]')?.textContent === "2 / 2", "reloaded switcher");

  // Switching the edited first user message back to 1/2 restores the entire original 4-message branch.
  document.querySelector<HTMLButtonElement>('[data-testid="branch-prev"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "original 4-message branch restored");
  assert.match(document.querySelectorAll("#transcript article.message--user")[0]?.textContent ?? "", /Original question/);
  assert.match(document.querySelectorAll("#transcript article.message--user")[1]?.textContent ?? "", /Follow-up question/);
});
