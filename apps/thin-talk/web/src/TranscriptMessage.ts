import { ChatRole } from "./ChatRole";
import { ChatMessageState } from "./ChatMessageState";
import { TranscriptAttachment } from "./TranscriptAttachment";
import { ToolStep } from "./ToolStep";
import type { TurnSegment } from "./TurnSegment";
import type { ReplyMetrics } from "./ReplyMetrics";

/**
 * The view-model of one transcript message: exactly what the renderer needs to
 * draw one bubble, decoupled from the controller's ChatMessage so the rendering
 * contract stays stable while conversation state evolves.
 */
export class TranscriptMessage {
  public readonly id: string;
  public readonly role: ChatRole;
  public readonly markdown: string;
  public readonly reasoning: string;
  public readonly state: ChatMessageState;
  public readonly attachments: readonly TranscriptAttachment[];
  public readonly toolSteps: readonly ToolStep[];
  /** The turn's output in the order it happened; empty for a user message and
   * for a turn saved before segments existed (see displayedSegments). */
  public readonly segments: readonly TurnSegment[];
  /** Number of saved sibling branches rooted at this message (1 when unbranched). */
  public readonly alternateCount: number;
  /** Zero-based index of the currently shown branch. */
  public readonly activeAlternateIndex: number;
  /** True when the Regenerate hover action should be offered on this message. */
  public readonly canRegenerate: boolean;
  /** True when the inline Edit hover action should be offered on this message. */
  public readonly canEdit: boolean;
  /** True when alternate arrows are interactive (idle with 2+ branches). */
  public readonly canSwitchAlternates: boolean;
  /** ISO 8601 creation timestamp, or null for messages saved before timestamps existed. */
  public readonly createdAt: string | null;
  /** Real speed and timing metrics for a finished assistant answer, or null. */
  public readonly metrics: ReplyMetrics | null;

  public constructor(init: {
    id: string;
    role: ChatRole;
    markdown: string;
    reasoning: string;
    state: ChatMessageState;
    attachments?: readonly TranscriptAttachment[];
    toolSteps?: readonly ToolStep[];
    segments?: readonly TurnSegment[];
    alternateCount?: number;
    activeAlternateIndex?: number;
    canRegenerate?: boolean;
    canEdit?: boolean;
    canSwitchAlternates?: boolean;
    createdAt?: string | null;
    metrics?: ReplyMetrics | null;
  }) {
    this.id = init.id;
    this.role = init.role;
    this.markdown = init.markdown;
    this.reasoning = init.reasoning;
    this.state = init.state;
    const configuredAttachments: readonly TranscriptAttachment[] | undefined = init.attachments;
    this.attachments = configuredAttachments != null ? configuredAttachments : [];
    const configuredToolSteps: readonly ToolStep[] | undefined = init.toolSteps;
    this.toolSteps = configuredToolSteps != null ? configuredToolSteps : [];
    this.segments = init.segments != null ? init.segments : [];
    this.alternateCount = Math.max(1, init.alternateCount ?? 1);
    this.activeAlternateIndex = init.activeAlternateIndex ?? 0;
    this.canRegenerate = init.canRegenerate === true;
    this.canEdit = init.canEdit === true;
    this.canSwitchAlternates = init.canSwitchAlternates === true;
    this.createdAt = init.createdAt ?? null;
    this.metrics = init.metrics ?? null;
  }
}
