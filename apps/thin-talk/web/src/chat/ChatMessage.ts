import { ChatRole } from "./ChatRole";
import { ChatMessageState } from "./ChatMessageState";
import { ToolStep } from "../agent/ToolStep";
import type { TurnSegment } from "../transcript/TurnSegment";
import type { MessageAttachment } from "./MessageAttachment";
import type { ReplyMetrics } from "./ReplyMetrics";

/**
 * One message the user typed or the assistant produced. Storage stays simple
 * (plain text, separate reasoning, and the tool steps of an assistant turn) so
 * richer modalities can be added later without rewriting the core model.
 * An assistant turn also keeps its segments, the same output in the order it
 * happened, which is what the transcript draws.
 */
export class ChatMessage {
  public readonly id: string;
  public role: ChatRole;
  public content: string;
  /** Model reasoning kept separate from the visible answer, so the surface can
   * render the thinking quietly instead of mixing it into the reply. */
  public reasoning: string;
  public state: ChatMessageState;
  /** The tools the assistant called while producing this answer, in call
   * order. Always empty for a user message. */
  public toolSteps: ToolStep[];
  /** The turn's reasoning, text and tool calls in the order they happened.
   * `content`, `reasoning` and `toolSteps` hold the same output by kind, for
   * replay, search and files read by older builds. Empty for a user message
   * and for a turn saved before segments existed. */
  public segments: TurnSegment[];
  /** Sibling conversation branches rooted at this message's position: inactive
   * branches hold `[headMessage, ...tailMessages]` while the active slot holds
   * `[]` because the live conversation list IS the active branch. Empty when
   * this message has never been edited into a branch. */
  public alternates: ChatMessage[][];
  /** Zero-based index into `alternates` of the currently active branch. */
  public activeAlternateIndex: number;
  /** Images and work-folder files attached to this user message. Empty for
   * assistant messages and plain text turns. */
  public attachments: MessageAttachment[];
  /** ISO 8601 creation timestamp recorded when the message was created, or
   * null for older saved messages that predated timestamps. */
  public createdAt: string | null;
  /** Real stream speed, timing, and token usage for assistant replies, or null. */
  public metrics: ReplyMetrics | null;

  public constructor(init: {
    id: string;
    role: ChatRole;
    content: string;
    reasoning?: string;
    state?: ChatMessageState;
    toolSteps?: ToolStep[];
    segments?: TurnSegment[];
    alternates?: ChatMessage[][];
    activeAlternateIndex?: number;
    attachments?: MessageAttachment[];
    createdAt?: string | null;
    metrics?: ReplyMetrics | null;
  }) {
    this.id = init.id;
    this.role = init.role;
    this.content = init.content;
    const configuredReasoning: string | undefined = init.reasoning;
    this.reasoning = configuredReasoning != null ? configuredReasoning : "";
    const configuredState: ChatMessageState | undefined = init.state;
    this.state = configuredState != null ? configuredState : ChatMessageState.COMPLETE;
    const configuredToolSteps: ToolStep[] | undefined = init.toolSteps;
    this.toolSteps = configuredToolSteps != null ? configuredToolSteps : [];
    this.segments = init.segments != null ? init.segments : [];
    this.alternates = init.alternates != null ? init.alternates : [];
    this.activeAlternateIndex = init.activeAlternateIndex ?? 0;
    this.attachments = init.attachments != null ? init.attachments : [];
    this.createdAt = init.createdAt ?? null;
    this.metrics = init.metrics ?? null;
  }
}
