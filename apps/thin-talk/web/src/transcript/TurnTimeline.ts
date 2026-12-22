import { TurnSegment, TurnSegmentKind } from "./TurnSegment";
import type { ToolStep } from "../agent/ToolStep";

/**
 * Builds and reads an assistant turn's ordered segments.
 *
 * The stream already arrives in order (reasoning, text and tool calls in the
 * sequence the model produced them), so building the timeline is only a
 * matter of starting a new segment whenever the kind of output changes.
 */

/** Adds streamed reasoning or text: it grows the last segment when that is
 * the same kind, and starts a new one otherwise. */
export function appendTurnText(segments: TurnSegment[], kind: TurnSegmentKind.REASONING | TurnSegmentKind.TEXT, delta: string): void {
  if (delta.length === 0) {
    return;
  }
  const lastIndex = segments.length - 1;
  const lastSegment = segments[lastIndex];
  if (lastSegment !== undefined && lastSegment.kind === kind) {
    segments[lastIndex] = lastSegment.extended(delta);
    return;
  }
  segments.push(kind === TurnSegmentKind.REASONING ? TurnSegment.reasoning(delta) : TurnSegment.text(delta));
}

/** Adds a tool call where it happened. A later report for the same call (its
 * result) adds nothing: the call keeps the place it started in. */
export function appendTurnToolCall(segments: TurnSegment[], toolCallID: string): void {
  if (segments.some((segment) => segment.kind === TurnSegmentKind.TOOL && segment.toolCallID === toolCallID)) {
    return;
  }
  segments.push(TurnSegment.toolCall(toolCallID));
}

/** What a turn needs for its timeline to be drawn. */
export interface TimelineSource {
  readonly segments: readonly TurnSegment[];
  readonly reasoning: string;
  readonly answerText: string;
  readonly toolSteps: readonly ToolStep[];
}

/**
 * The segments to draw, in order.
 *
 * A turn saved before segments existed has none, and is drawn as it always
 * was: reasoning, then the tool calls, then the answer. A tool step that no
 * segment names (which only a damaged file can produce) is still drawn, after
 * the rest, so a call is never silently hidden. Reasoning and text holding
 * nothing visible are left out.
 */
export function displayedSegments(source: TimelineSource): TurnSegment[] {
  if (source.segments.length === 0) {
    return legacySegments(source).filter((segment) => !segment.isBlank);
  }
  const knownToolCallIDs = new Set(source.toolSteps.map((toolStep) => toolStep.toolCallID));
  const validSegments = source.segments.filter(
    (segment) =>
      segment.kind !== TurnSegmentKind.TOOL ||
      (segment.toolCallID !== null && knownToolCallIDs.has(segment.toolCallID)),
  );
  const namedToolCallIDs = new Set(
    validSegments.filter((segment) => segment.kind === TurnSegmentKind.TOOL).map((segment) => segment.toolCallID),
  );
  const unnamedToolSegments = source.toolSteps
    .filter((toolStep) => !namedToolCallIDs.has(toolStep.toolCallID))
    .map((toolStep) => TurnSegment.toolCall(toolStep.toolCallID));
  return [...validSegments, ...unnamedToolSegments].filter((segment) => !segment.isBlank);
}

function legacySegments(source: TimelineSource): TurnSegment[] {
  return [
    TurnSegment.reasoning(source.reasoning),
    ...source.toolSteps.map((toolStep) => TurnSegment.toolCall(toolStep.toolCallID)),
    TurnSegment.text(source.answerText),
  ];
}
