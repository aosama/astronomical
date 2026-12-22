import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, ImageContent, JsonObject, Model, TextContent, ToolCall, ToolResultMessage } from "@earendil-works/pi-ai";
import type { ImageForModel } from "./ConversationTool";
import { ChatMessage } from "../chat/ChatMessage";
import { ChatRole } from "../chat/ChatRole";
import { emptyAssistantMessage } from "../daemon/DaemonModelDescription";
import { formatFileAttachmentPromptContext } from "../chat/MessageAttachment";
import { ToolStep, ToolStepState, UNFINISHED_TOOL_CALL_RESULT } from "./ToolStep";
import { TurnSegment, TurnSegmentKind } from "../transcript/TurnSegment";

/** Builds Pi user-message content combining typed text, work-folder file
 * references, and any recalled attached images. */
export function userMessageContentForModel(
  userMessage: ChatMessage,
  recalledImagesByName: ReadonlyMap<string, ImageForModel>,
  offersFileTools: boolean = true,
): string | (TextContent | ImageContent)[] {
  const fileContext = formatFileAttachmentPromptContext(userMessage.attachments, { offersFileTools });
  const fullText = [userMessage.content, fileContext].filter((part) => part.length > 0).join("\n\n");
  const attachedImages: ImageContent[] = [];
  for (const attachment of userMessage.attachments) {
    if (attachment.kind === "image" && attachment.storedImageName !== null) {
      const recalled = recalledImagesByName.get(attachment.storedImageName);
      if (recalled !== undefined) {
        attachedImages.push({ type: "image", data: recalled.base64, mimeType: recalled.mimeType });
      }
    }
  }
  if (attachedImages.length === 0) {
    return fullText;
  }
  return fullText.length > 0 ? [{ type: "text", text: fullText }, ...attachedImages] : attachedImages;
}

/**
 * Turns the saved conversation back into Pi's transcript for the next turn.
 *
 * An answer that used tools is replayed round by round: for each model
 * request that called tools, an assistant message with any text the model wrote
 * before those calls plus its tool calls, followed by one result per call, and
 * finally any trailing answer text. Reconstructing per-round text from saved
 * `segments` keeps the replayed prompt prefix byte-for-byte identical to the
 * live multi-tool turn so `astro_ssd_prompt_cache` keeps hitting on follow-ups.
 * Legacy turns saved without `segments` fall back to placing all text after the
 * last round. When the turn offers no tools (the switch is off, or the model
 * cannot call tools), earlier steps are left out: a model that sees tool calls
 * but has no tools declared may try to call them anyway.
 */
export function agentHistory(
  earlierMessages: readonly ChatMessage[],
  model: Model<Api>,
  replaysToolSteps: boolean,
  recalledImagesByName: ReadonlyMap<string, ImageForModel> = new Map(),
  offersFileTools: boolean = replaysToolSteps,
): AgentMessage[] {
  const history: AgentMessage[] = [];
  for (const earlierMessage of earlierMessages) {
    if (earlierMessage.role === ChatRole.USER) {
      history.push({
        role: "user",
        content: userMessageContentForModel(earlierMessage, recalledImagesByName, offersFileTools),
        timestamp: Date.now(),
      });
      continue;
    }
    if (replaysToolSteps && earlierMessage.toolSteps.length > 0) {
      history.push(...replayToolAssistantTurn(earlierMessage, model, recalledImagesByName));
      continue;
    }
    history.push(textMessage(earlierMessage.content, model));
  }
  return history;
}

function replayToolAssistantTurn(
  earlierMessage: ChatMessage,
  model: Model<Api>,
  recalledImagesByName: ReadonlyMap<string, ImageForModel>,
): AgentMessage[] {
  const rounds = stepsByRound(earlierMessage.toolSteps);
  const segmentedText = perRoundTextFromSegments(earlierMessage.segments, earlierMessage.toolSteps);
  if (segmentedText !== null) {
    return buildSegmentedToolHistory(rounds, segmentedText, model, recalledImagesByName);
  }
  const history: AgentMessage[] = [];
  for (const roundSteps of rounds) {
    history.push(toolCallMessage(roundSteps, model, ""));
    history.push(...roundSteps.map((toolStep) => toolResultMessage(toolStep, recalledImagesByName)));
  }
  if (earlierMessage.content.length > 0) {
    history.push(textMessage(earlierMessage.content, model));
  }
  return history;
}

interface SegmentedRoundText {
  readonly textByRoundIndex: ReadonlyMap<number, string>;
  readonly trailingText: string;
}

/** Splits an assistant turn's ordered segments back into the text emitted
 * before each tool round and any final text after the last round, stripping the
 * single synthetic `\n\n` paragraph break AgentTurnRunner adds when joining
 * text across rounds into the flat transcript string. */
function perRoundTextFromSegments(
  segments: readonly TurnSegment[],
  toolSteps: readonly ToolStep[],
): SegmentedRoundText | null {
  if (segments.length === 0) {
    return null;
  }
  const roundIndexByCallID = new Map(toolSteps.map((toolStep) => [toolStep.toolCallID, toolStep.roundIndex]));
  const textByRoundIndex = new Map<number, string>();
  let pendingText = "";
  let hasSeenTextBeforeTool = false;
  let sawAnyToolSegment = false;
  for (const segment of segments) {
    if (segment.kind === TurnSegmentKind.TEXT) {
      let chunkText = segment.text;
      if (sawAnyToolSegment && hasSeenTextBeforeTool && chunkText.startsWith("\n\n")) {
        chunkText = chunkText.slice(2);
      }
      pendingText += chunkText;
      if (pendingText.length > 0) {
        hasSeenTextBeforeTool = true;
      }
      continue;
    }
    if (segment.kind === TurnSegmentKind.TOOL && segment.toolCallID !== null) {
      const roundIndex = roundIndexByCallID.get(segment.toolCallID);
      if (roundIndex === undefined) {
        continue;
      }
      sawAnyToolSegment = true;
      if (pendingText.length > 0) {
        const existingRoundText = textByRoundIndex.get(roundIndex) ?? "";
        textByRoundIndex.set(roundIndex, existingRoundText + pendingText);
        pendingText = "";
      }
    }
  }
  if (!sawAnyToolSegment) {
    return null;
  }
  return { textByRoundIndex, trailingText: pendingText };
}

function buildSegmentedToolHistory(
  rounds: readonly ToolStep[][],
  segmentedText: SegmentedRoundText,
  model: Model<Api>,
  recalledImagesByName: ReadonlyMap<string, ImageForModel>,
): AgentMessage[] {
  const history: AgentMessage[] = [];
  for (const roundSteps of rounds) {
    const roundIndex = roundSteps[0]?.roundIndex ?? 0;
    const roundText = segmentedText.textByRoundIndex.get(roundIndex) ?? "";
    history.push(toolCallMessage(roundSteps, model, roundText));
    history.push(...roundSteps.map((toolStep) => toolResultMessage(toolStep, recalledImagesByName)));
  }
  if (segmentedText.trailingText.length > 0) {
    history.push(textMessage(segmentedText.trailingText, model));
  }
  return history;
}

/** Steps grouped by the round that asked for them, rounds in order. */
function stepsByRound(toolSteps: readonly ToolStep[]): ToolStep[][] {
  const roundIndexes = [...new Set(toolSteps.map((toolStep) => toolStep.roundIndex))].sort((left, right) => left - right);
  return roundIndexes.map((roundIndex) => toolSteps.filter((toolStep) => toolStep.roundIndex === roundIndex));
}

function textMessage(answerText: string, model: Model<Api>): AssistantMessage {
  const assistantMessage = emptyAssistantMessage(model);
  assistantMessage.content = [{ type: "text", text: answerText }];
  return assistantMessage;
}

function toolCallMessage(toolSteps: readonly ToolStep[], model: Model<Api>, leadingText: string): AssistantMessage {
  const assistantMessage = emptyAssistantMessage(model);
  const contentBlocks: AssistantMessage["content"] = [];
  if (leadingText.length > 0) {
    contentBlocks.push({ type: "text", text: leadingText });
  }
  for (const toolStep of toolSteps) {
    contentBlocks.push({
      type: "toolCall",
      id: toolStep.toolCallID,
      name: toolStep.toolName,
      arguments: savedArguments(toolStep.argumentsJSON),
    } as ToolCall);
  }
  assistantMessage.content = contentBlocks;
  assistantMessage.stopReason = "toolUse";
  return assistantMessage;
}

/** A step that never finished (the turn was stopped mid-call) is replayed as
 * a failed call, so the model does not assume it saw a result. A generated
 * image that was recalled for this turn goes back with its step, so a model
 * that can see still has the picture when asked about it later. */
function toolResultMessage(toolStep: ToolStep, recalledImagesByName: ReadonlyMap<string, ImageForModel>): ToolResultMessage {
  const isSuccessful = toolStep.state === ToolStepState.SUCCEEDED;
  const resultText = toolStep.state === ToolStepState.RUNNING ? UNFINISHED_TOOL_CALL_RESULT : toolStep.resultText;
  const resultContent: (TextContent | ImageContent)[] = [{ type: "text", text: resultText }];
  const recalledImage = toolStep.generatedImageName != null ? recalledImagesByName.get(toolStep.generatedImageName) : undefined;
  if (recalledImage != null) {
    resultContent.push({ type: "image", data: recalledImage.base64, mimeType: recalledImage.mimeType });
  }
  return {
    role: "toolResult",
    toolCallId: toolStep.toolCallID,
    toolName: toolStep.toolName,
    content: resultContent,
    isError: !isSuccessful,
    timestamp: Date.now(),
  };
}

function savedArguments(argumentsJSON: string): JsonObject {
  try {
    const decodedArguments: unknown = JSON.parse(argumentsJSON);
    if (typeof decodedArguments === "object" && decodedArguments !== null && !Array.isArray(decodedArguments)) {
      return decodedArguments as JsonObject;
    }
  } catch {
    // A damaged saved argument string replays as no arguments.
  }
  return {};
}
