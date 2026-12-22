import assert from "node:assert/strict";
import { test } from "node:test";
import { agentHistory } from "../src/agent/AgentHistoryReplay";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { daemonModel } from "../src/daemon/DaemonModelDescription";
import { DaemonStreamFunction } from "../src/daemon/DaemonStreamFunction";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { TurnSegment } from "../src/transcript/TurnSegment";
import type { Message } from "@earendil-works/pi-ai";

const MODEL = daemonModel("fake-chat-model");

function answerWithTimeStep(state: ToolStepState, answerText: string): ChatMessage {
  return new ChatMessage({
    id: "answer-1",
    role: ChatRole.ASSISTANT,
    content: answerText,
    toolSteps: [new ToolStep({
      toolCallID: "call-1",
      toolName: "get_current_time",
      label: "Current time",
      argumentsJSON: "{}",
      resultText: "Saturday, 2 PM",
      state,
    })],
  });
}

const QUESTION = new ChatMessage({ id: "question-1", role: ChatRole.USER, content: "What time is it?" });

test("should_replay_a_tool_answer_as_call_then_result_then_text", () => {
  const history = agentHistory([QUESTION, answerWithTimeStep(ToolStepState.SUCCEEDED, "It is 2 PM.")], MODEL, true);
  assert.deepEqual(history.map((agentMessage) => agentMessage.role), ["user", "assistant", "toolResult", "assistant"]);
  const toolCallMessage = history[1] as { content: { type: string; id?: string }[] };
  assert.equal(toolCallMessage.content[0]?.type, "toolCall");
  assert.equal(toolCallMessage.content[0]?.id, "call-1");
  const toolResult = history[2] as { isError: boolean; content: { text: string }[] };
  assert.equal(toolResult.isError, false);
  assert.equal(toolResult.content[0]?.text, "Saturday, 2 PM");
});

test("should_leave_tool_steps_out_when_the_turn_offers_no_tools", () => {
  const history = agentHistory([QUESTION, answerWithTimeStep(ToolStepState.SUCCEEDED, "It is 2 PM.")], MODEL, false);
  assert.deepEqual(history.map((agentMessage) => agentMessage.role), ["user", "assistant"]);
});

test("should_replay_an_unfinished_step_as_a_failed_call", () => {
  const history = agentHistory([QUESTION, answerWithTimeStep(ToolStepState.RUNNING, "")], MODEL, true);
  assert.deepEqual(history.map((agentMessage) => agentMessage.role), ["user", "assistant", "toolResult"]);
  const toolResult = history[2] as { isError: boolean; content: { text: string }[] };
  assert.equal(toolResult.isError, true);
  assert.match(toolResult.content[0]?.text ?? "", /stopped before it finished/);
});

test("should_replay_damaged_saved_arguments_as_none", () => {
  const damagedStep = answerWithTimeStep(ToolStepState.SUCCEEDED, "ok");
  damagedStep.toolSteps = [new ToolStep({ ...damagedStep.toolSteps[0]!, argumentsJSON: "{not json" })];
  const history = agentHistory([QUESTION, damagedStep], MODEL, true);
  const toolCallMessage = history[1] as { content: { arguments: unknown }[] };
  assert.deepEqual(toolCallMessage.content[0]?.arguments, {});
});

test("should_replay_interleaved_tool_round_text_verbatim_for_prompt_cache_prefix_stability", () => {
  const roundZeroStep = new ToolStep({
    toolCallID: "call-1",
    toolName: "read_file",
    label: "Read file",
    argumentsJSON: '{"path":"a.txt"}',
    resultText: "contents of a",
    state: ToolStepState.SUCCEEDED,
    roundIndex: 0,
  });
  const roundOneStep = new ToolStep({
    toolCallID: "call-2",
    toolName: "create_document",
    label: "Create document",
    argumentsJSON: '{"title":"Summary"}',
    resultText: "created",
    state: ToolStepState.SUCCEEDED,
    roundIndex: 1,
  });
  const multiRoundAnswer = new ChatMessage({
    id: "answer-multi",
    role: ChatRole.ASSISTANT,
    content: "Checking file.\n\nWriting summary.\n\nAll done!",
    toolSteps: [roundZeroStep, roundOneStep],
    segments: [
      TurnSegment.reasoning("let me inspect"),
      TurnSegment.text("Checking file."),
      TurnSegment.toolCall("call-1"),
      TurnSegment.reasoning("now create doc"),
      TurnSegment.text("\n\nWriting summary."),
      TurnSegment.toolCall("call-2"),
      TurnSegment.text("\n\nAll done!"),
    ],
  });

  const replayed = agentHistory([QUESTION, multiRoundAnswer], MODEL, true) as Message[];
  const wireMessages = DaemonStreamFunction.requestMessages(replayed);
  assert.deepEqual(wireMessages, [
    { role: "user", content: "What time is it?" },
    {
      role: "assistant",
      content: "Checking file.",
      tool_calls: [{ id: "call-1", type: "function", function: { name: "read_file", arguments: '{"path":"a.txt"}' } }],
    },
    { role: "tool", tool_call_id: "call-1", content: "contents of a" },
    {
      role: "assistant",
      content: "Writing summary.",
      tool_calls: [{ id: "call-2", type: "function", function: { name: "create_document", arguments: '{"title":"Summary"}' } }],
    },
    { role: "tool", tool_call_id: "call-2", content: "created" },
    { role: "assistant", content: "All done!" },
  ]);
});

test("should_not_strip_leading_newlines_when_no_text_preceded_earlier_tool_round", () => {
  const step = new ToolStep({
    toolCallID: "call-1",
    toolName: "get_current_time",
    label: "Current time",
    argumentsJSON: "{}",
    resultText: "2 PM",
    state: ToolStepState.SUCCEEDED,
    roundIndex: 0,
  });
  const answerWithNoPreToolText = new ChatMessage({
    id: "answer-2",
    role: ChatRole.ASSISTANT,
    content: "\n\nIt is 2 PM.",
    toolSteps: [step],
    segments: [TurnSegment.toolCall("call-1"), TurnSegment.text("\n\nIt is 2 PM.")],
  });

  const replayed = agentHistory([QUESTION, answerWithNoPreToolText], MODEL, true) as Message[];
  const wireMessages = DaemonStreamFunction.requestMessages(replayed);
  assert.equal(wireMessages[1]?.content, "");
  assert.equal(wireMessages[3]?.content, "\n\nIt is 2 PM.");
});
