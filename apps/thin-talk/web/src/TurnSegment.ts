/** What one stretch of an assistant turn holds. */
export enum TurnSegmentKind {
  REASONING = "reasoning",
  TEXT = "text",
  TOOL = "tool",
}

/**
 * One stretch of an assistant turn, in the order it happened: some reasoning,
 * some visible text, or one tool call (named by its call id, since the call's
 * details live in the message's tool steps).
 *
 * A turn that thinks, calls a tool and thinks again is three segments, so the
 * transcript can draw the second thought after the tool call instead of
 * folding it into the first. Segments are values: growing one means replacing
 * it, so a snapshot handed to the views never changes under them.
 */
export class TurnSegment {
  public readonly kind: TurnSegmentKind;
  /** The reasoning or visible text; empty for a tool call. */
  public readonly text: string;
  /** The tool call this segment stands for; null for reasoning and text. */
  public readonly toolCallID: string | null;

  private constructor(kind: TurnSegmentKind, text: string, toolCallID: string | null) {
    this.kind = kind;
    this.text = text;
    this.toolCallID = toolCallID;
  }

  public static reasoning(text: string): TurnSegment {
    return new TurnSegment(TurnSegmentKind.REASONING, text, null);
  }

  public static text(text: string): TurnSegment {
    return new TurnSegment(TurnSegmentKind.TEXT, text, null);
  }

  public static toolCall(toolCallID: string): TurnSegment {
    return new TurnSegment(TurnSegmentKind.TOOL, "", toolCallID);
  }

  /** This segment with `delta` added to its text. */
  public extended(delta: string): TurnSegment {
    return new TurnSegment(this.kind, this.text + delta, this.toolCallID);
  }

  /** True for reasoning or text that holds nothing a reader could see. */
  public get isBlank(): boolean {
    return this.kind !== TurnSegmentKind.TOOL && this.text.trim().length === 0;
  }

  public toPlain(): unknown {
    if (this.kind === TurnSegmentKind.TOOL) {
      return { kind: this.kind, toolCallID: this.toolCallID };
    }
    return { kind: this.kind, text: this.text };
  }

  /** Rebuilds a saved segment, or null when the entry is damaged, so one bad
   * entry is dropped instead of failing the whole conversation. */
  public static fromPlain(rawSegment: unknown): TurnSegment | null {
    if (typeof rawSegment !== "object" || rawSegment === null) {
      return null;
    }
    const record = rawSegment as Record<string, unknown>;
    const kind = record["kind"];
    if (kind === TurnSegmentKind.TOOL) {
      const toolCallID = record["toolCallID"];
      return typeof toolCallID === "string" && toolCallID.length > 0 ? TurnSegment.toolCall(toolCallID) : null;
    }
    const text = record["text"];
    if (typeof text !== "string") {
      return null;
    }
    if (kind === TurnSegmentKind.REASONING) {
      return TurnSegment.reasoning(text);
    }
    if (kind === TurnSegmentKind.TEXT) {
      return TurnSegment.text(text);
    }
    return null;
  }
}
