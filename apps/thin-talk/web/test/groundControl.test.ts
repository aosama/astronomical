import assert from "node:assert/strict";
import { test } from "node:test";
import { AgentTurnRunner } from "../src/agent/AgentTurnRunner";
import { AppConfig } from "../src/boot/AppConfig";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatModel } from "../src/models/ChatModel";
import { ChatRole } from "../src/chat/ChatRole";
import type { ChatStreamRequest } from "../src/chat/ChatStreamer";
import { CurrentTimeTool } from "../src/agent/CurrentTimeTool";
import { DaemonClient } from "../src/daemon/DaemonClient";
import { ToolCatalog } from "../src/agent/ToolCatalog";
import { AstroRole } from "../src/astro/AstroRole";
import type { AstronomicalGuideClient } from "../src/groundcontrol/AstronomicalGuideClient";
import { GROUND_CONTROL_MODEL_ID, GROUND_CONTROL_NAME, GroundControl } from "../src/groundcontrol/GroundControl";
import { ReadGuideTool } from "../src/groundcontrol/ReadGuideTool";
import { roleFor } from "../src/roles/ConversationRole";
import { DAEMON_BASE_URL, ScriptedChatFetch, chunkLine } from "./support/scriptedChatFetch";
import { GUIDE_FILES, guideAnswer, scriptedGuide } from "./support/scriptedGuide";

const HELPER_CONVERSATION_ID = "helper-conversation";

function installedModels(modelIDs: string[]): () => Promise<ChatModel[]> {
  return async () =>
    modelIDs.map((modelID) => new ChatModel({ id: modelID, name: modelID, inputModalities: ["text"], supportsToolCalls: true, contextWindowTokens: 262_144 }));
}

function groundControlFor(guide: AstronomicalGuideClient, installedModelIDs: string[] = [GROUND_CONTROL_MODEL_ID]): GroundControl {
  return new GroundControl({
    guide,
    toolCatalog: new ToolCatalog([new ReadGuideTool(guide)]),
    isHelperConversation: (conversationID) => conversationID === HELPER_CONVERSATION_ID,
    installedChatModels: installedModels(installedModelIDs),
  });
}

test("should_answer_only_its_own_conversation", () => {
  const groundControl = groundControlFor(scriptedGuide([]).guide);
  assert.equal(groundControl.answers(HELPER_CONVERSATION_ID), true);
  assert.equal(groundControl.answers("another-conversation"), false);
  assert.equal(groundControl.answers(null), false);
});

test("should_tell_the_model_its_role_and_the_guide_index_or_that_the_guide_is_missing", async () => {
  const withGuide = await groundControlFor(scriptedGuide([guideAnswer()]).guide).instructions();
  assert.match(withGuide, new RegExp(`^You are ${GROUND_CONTROL_NAME}`));
  assert.ok(withGuide.endsWith(GUIDE_FILES[0]?.text ?? "missing"));
  assert.match(withGuide, /read_astronomical_guide/);
  const withoutGuide = await groundControlFor(scriptedGuide([new Error("offline")]).guide).instructions();
  assert.match(withoutGuide, /The guide could not be read right now/);
});

function helperRunner(guide: AstronomicalGuideClient, installedModelIDs: string[] = [GROUND_CONTROL_MODEL_ID]): AgentTurnRunner {
  const client = new DaemonClient(new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" }));
  return new AgentTurnRunner(client, [groundControlFor(guide, installedModelIDs), new AstroRole(new ToolCatalog([new CurrentTimeTool()]))]);
}

function questionIn(conversationID: string | null): ChatStreamRequest {
  return {
    modelID: "fake-chat-model",
    messages: [new ChatMessage({ id: "user-1", role: ChatRole.USER, content: "Replies are slow." })],
    toolsEnabled: false,
    modelSupportsToolCalls: true,
    modelAcceptsImages: false,
    conversationID,
    onText: () => undefined,
    onReasoning: () => undefined,
    onToolStep: () => undefined,
    onQueuedMessageAnswered: () => undefined,
    contextWindowTokens: null,
    signal: new AbortController().signal,
  };
}

function sentToolNames(requestBody: Record<string, unknown> | undefined): string[] {
  const sentTools = (requestBody?.["tools"] ?? []) as Array<{ function: { name: string } }>;
  return sentTools.map((sentTool) => sentTool.function.name);
}

test("should_answer_the_helper_conversation_with_its_instructions_and_its_own_tools", async () => {
  const scriptedFetch = new ScriptedChatFetch([{ lines: [chunkLine({ content: "Let me look." }, "stop")] }]);
  scriptedFetch.install();
  await helperRunner(scriptedGuide([guideAnswer()]).guide).streamChat(questionIn(HELPER_CONVERSATION_ID));
  const sentMessages = scriptedFetch.requests[0]?.body["messages"] as Array<{ role: string; content: string }>;
  assert.equal(sentMessages[0]?.role, "system");
  assert.match(sentMessages[0]?.content ?? "", /You are Ground Control/);
  assert.equal(sentMessages[1]?.role, "user");
  // The person's tools switch is off in this request: the helper cannot do
  // its job without reading, so its own tools are sent regardless.
  assert.deepEqual(sentToolNames(scriptedFetch.requests[0]?.body), ["read_astronomical_guide"]);
  assert.equal(scriptedFetch.requests[0]?.body["temperature"], 0.6);
});

test("should_leave_every_other_conversation_to_astro_without_helper_tools", async () => {
  const scriptedFetch = new ScriptedChatFetch([{ lines: [chunkLine({ content: "Hello." }, "stop")] }]);
  scriptedFetch.install();
  const { guide, requestedURLs } = scriptedGuide([guideAnswer()]);
  await helperRunner(guide).streamChat({ ...questionIn("another-conversation"), toolsEnabled: true });
  const sentMessages = scriptedFetch.requests[0]?.body["messages"] as Array<{ role: string; content: string }>;
  assert.deepEqual(sentMessages.map((sentMessage) => sentMessage.role), ["system", "user"]);
  assert.match(sentMessages[0]?.content ?? "", /You are Astro/);
  assert.doesNotMatch(sentMessages[0]?.content ?? "", /Ground Control/);
  assert.deepEqual(sentToolNames(scriptedFetch.requests[0]?.body), ["get_current_time"]);
  assert.equal("temperature" in (scriptedFetch.requests[0]?.body ?? {}), false, "the person's own setting applies elsewhere");
  assert.deepEqual(requestedURLs, []);
});

test("should_answer_on_the_helper_model_whatever_model_the_person_chose", async () => {
  const scriptedFetch = new ScriptedChatFetch([{ lines: [chunkLine({ content: "All is well." }, "stop")] }]);
  scriptedFetch.install();
  await helperRunner(scriptedGuide([guideAnswer()]).guide).streamChat({ ...questionIn(HELPER_CONVERSATION_ID), modelSupportsToolCalls: false });
  assert.equal(scriptedFetch.requests[0]?.body["model"], GROUND_CONTROL_MODEL_ID);
  assert.deepEqual(sentToolNames(scriptedFetch.requests[0]?.body), ["read_astronomical_guide"]);
});

test("should_say_where_to_get_the_helper_model_and_send_nothing_when_it_is_missing", async () => {
  const scriptedFetch = new ScriptedChatFetch([]);
  scriptedFetch.install();
  const runner = helperRunner(scriptedGuide([guideAnswer()]).guide, ["some-other-model"]);
  await assert.rejects(runner.streamChat(questionIn(HELPER_CONVERSATION_ID)), /Ternary-Bonsai-2-9B-mlx-2bit model, which is not on this Mac yet.*Get more models/);
  assert.equal(scriptedFetch.requests.length, 0);
});

test("should_hand_the_first_role_that_answers_the_turn_and_fall_back_to_the_last", () => {
  const helperRole = groundControlFor(scriptedGuide([]).guide);
  const everydayRole = new AstroRole(new ToolCatalog([]));
  assert.equal(roleFor([helperRole, everydayRole], HELPER_CONVERSATION_ID), helperRole);
  assert.equal(roleFor([helperRole, everydayRole], "another-conversation"), everydayRole);
  assert.equal(roleFor([helperRole, everydayRole], null), everydayRole);
  assert.throws(() => roleFor([], "c1"), /no conversation role/);
});

test("should_set_up_a_helper_turn_on_its_own_model_steady_and_with_its_tools_always_on", async () => {
  const turnSetup = await groundControlFor(scriptedGuide([guideAnswer()]).guide).setUpTurn({ ...questionIn(HELPER_CONVERSATION_ID), modelID: "chosen-model" });
  assert.equal(turnSetup.request.modelID, GROUND_CONTROL_MODEL_ID);
  assert.equal(turnSetup.temperature, 0.6);
  assert.equal(turnSetup.toolsSwitchApplies, false);
  assert.match(turnSetup.instructions([]), /^You are Ground Control/);
});

test("should_set_up_an_astro_turn_as_the_person_chose_it", async () => {
  const askedRequest = questionIn("c1");
  const turnSetup = await new AstroRole(new ToolCatalog([])).setUpTurn(askedRequest);
  assert.equal(turnSetup.request, askedRequest);
  assert.equal(turnSetup.temperature, null);
  assert.equal(turnSetup.toolsSwitchApplies, true);
  assert.match(turnSetup.instructions([]), /^You are Astro/);
});
