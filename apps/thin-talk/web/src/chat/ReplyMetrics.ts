/**
 * Pure reply speed / timing metrics and context-usage helpers (#3236).
 *
 * Every figure comes strictly from the daemon's own `usage` payload and real
 * stream timestamps — never from character-count estimates.
 */

export interface StreamTokenUsage {
  readonly promptTokens: number;
  readonly completionTokens: number;
  readonly totalTokens: number;
}

export interface ReplyMetrics {
  readonly tokensPerSecond: number | null;
  readonly firstTokenSeconds: number | null;
  readonly thoughtSeconds: number | null;
  readonly promptTokens: number | null;
  readonly completionTokens: number | null;
  readonly totalTokens: number | null;
}

export interface ContextUsageSnapshot {
  readonly usedTokens: number;
  readonly windowTokens: number;
}

export const CONTEXT_WARNING_RATIO = 0.8;
export const CONTEXT_CRITICAL_RATIO = 0.95;
/** Floor for decode duration before reporting tok/s, avoiding inflated rates
 * on single-chunk or sub-millisecond rounds. */
const MINIMUM_DECODE_DURATION_MILLISECONDS = 5;

function roundTo(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function positiveNumberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function nonNegativeIntegerOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? Math.round(value) : null;
}

export function replyMetricsFromPlain(raw: unknown): ReplyMetrics | null {
  if (typeof raw !== "object" || raw === null) {
    return null;
  }
  const record = raw as Record<string, unknown>;
  const tokensPerSecond = positiveNumberOrNull(record["tokensPerSecond"]);
  const firstTokenSeconds = positiveNumberOrNull(record["firstTokenSeconds"]);
  const thoughtSeconds = positiveNumberOrNull(record["thoughtSeconds"]);
  const promptTokens = nonNegativeIntegerOrNull(record["promptTokens"]);
  const completionTokens = nonNegativeIntegerOrNull(record["completionTokens"]);
  const totalTokens = nonNegativeIntegerOrNull(record["totalTokens"]);
  if (
    tokensPerSecond === null &&
    firstTokenSeconds === null &&
    thoughtSeconds === null &&
    totalTokens === null
  ) {
    return null;
  }
  return { tokensPerSecond, firstTokenSeconds, thoughtSeconds, promptTokens, completionTokens, totalTokens };
}

export function replyMetricsToPlain(metrics: ReplyMetrics): Record<string, number> {
  const plain: Record<string, number> = {};
  if (metrics.tokensPerSecond !== null) plain["tokensPerSecond"] = metrics.tokensPerSecond;
  if (metrics.firstTokenSeconds !== null) plain["firstTokenSeconds"] = metrics.firstTokenSeconds;
  if (metrics.thoughtSeconds !== null) plain["thoughtSeconds"] = metrics.thoughtSeconds;
  if (metrics.promptTokens !== null) plain["promptTokens"] = metrics.promptTokens;
  if (metrics.completionTokens !== null) plain["completionTokens"] = metrics.completionTokens;
  if (metrics.totalTokens !== null) plain["totalTokens"] = metrics.totalTokens;
  return plain;
}

function formatDurationSeconds(seconds: number): string {
  if (seconds < 10) {
    return `${seconds.toFixed(1)} s`;
  }
  return `${Math.round(seconds)} s`;
}

/** Formats quiet hover metrics like `"93 tok/s · first word 0.4 s · thought 6 s"`.
 * Returns null when no displayable speed or timing figure exists. */
export function formatReplyMetrics(metrics: ReplyMetrics | null): string | null {
  if (metrics === null) {
    return null;
  }
  const parts: string[] = [];
  if (metrics.tokensPerSecond !== null && metrics.tokensPerSecond > 0) {
    const rate = metrics.tokensPerSecond >= 10 ? String(Math.round(metrics.tokensPerSecond)) : metrics.tokensPerSecond.toFixed(1);
    parts.push(`${rate} tok/s`);
  }
  if (metrics.firstTokenSeconds !== null && metrics.firstTokenSeconds > 0) {
    parts.push(`first word ${formatDurationSeconds(metrics.firstTokenSeconds)}`);
  }
  if (metrics.thoughtSeconds !== null && metrics.thoughtSeconds > 0) {
    parts.push(`thought ${formatDurationSeconds(metrics.thoughtSeconds)}`);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}

/** Classifies context fill ratio (`usedTokens / windowTokens`) for the composer ring. */
export function contextUsageLevel(usage: ContextUsageSnapshot): {
  readonly ratio: number;
  readonly percent: number;
  readonly severity: "normal" | "warning" | "critical";
} {
  const ratio = usage.windowTokens > 0 ? Math.max(0, Math.min(1, usage.usedTokens / usage.windowTokens)) : 0;
  const percent = Math.min(100, Math.round(ratio * 100));
  const severity =
    ratio >= CONTEXT_CRITICAL_RATIO ? "critical" : ratio >= CONTEXT_WARNING_RATIO ? "warning" : "normal";
  return { ratio, percent, severity };
}

/** Tracks real wall-clock stream timing and daemon token usage across one
 * assistant turn (which may span multiple model rounds around tool calls). */
export class TurnMetricsTracker {
  private readonly clockMs: () => number;
  private firstRequestStartMs: number | null = null;
  private firstOutputMs: number | null = null;
  private activeRoundFirstOutputMs: number | null = null;
  private activeReasoningStartMs: number | null = null;
  private accumulatedDecodeMs = 0;
  private accumulatedThoughtMs = 0;
  private accumulatedCompletionTokens = 0;
  private latestUsage: StreamTokenUsage | null = null;

  public constructor(clockMs: () => number = () => performance.now()) {
    this.clockMs = clockMs;
  }

  /** Clears accumulated timing and token counts when a steered queued user
   * message opens a fresh assistant answer inside the same agent loop. */
  public reset(): void {
    this.firstRequestStartMs = null;
    this.firstOutputMs = null;
    this.activeRoundFirstOutputMs = null;
    this.activeReasoningStartMs = null;
    this.accumulatedDecodeMs = 0;
    this.accumulatedThoughtMs = 0;
    this.accumulatedCompletionTokens = 0;
    this.latestUsage = null;
  }

  public startRound(): void {
    const now = this.clockMs();
    if (this.firstRequestStartMs === null) {
      this.firstRequestStartMs = now;
    }
    this.activeRoundFirstOutputMs = null;
    this.activeReasoningStartMs = null;
  }

  public noteReasoningDelta(): void {
    const now = this.clockMs();
    this.noteFirstOutput(now);
    if (this.activeReasoningStartMs === null) {
      this.activeReasoningStartMs = now;
    }
  }

  public noteTextDelta(): void {
    const now = this.clockMs();
    this.noteFirstOutput(now);
    this.closeReasoningInterval(now);
  }

  public noteUsage(usage: StreamTokenUsage): void {
    this.latestUsage = usage;
    this.accumulatedCompletionTokens += usage.completionTokens;
  }

  public endRound(): void {
    const now = this.clockMs();
    this.closeReasoningInterval(now);
    if (this.activeRoundFirstOutputMs !== null && now > this.activeRoundFirstOutputMs) {
      this.accumulatedDecodeMs += now - this.activeRoundFirstOutputMs;
    }
    this.activeRoundFirstOutputMs = null;
  }

  /** Builds the immutable ReplyMetrics summary, or null when no token ever
   * arrived (e.g. a turn stopped during prompt prefill). */
  public snapshot(): ReplyMetrics | null {
    if (this.firstOutputMs === null && this.latestUsage === null) {
      return null;
    }
    const firstTokenSeconds =
      this.firstRequestStartMs !== null && this.firstOutputMs !== null && this.firstOutputMs >= this.firstRequestStartMs
        ? roundTo(Math.max(0.05, (this.firstOutputMs - this.firstRequestStartMs) / 1000), 2)
        : null;
    const thoughtSeconds =
      this.accumulatedThoughtMs > 0 ? roundTo(Math.max(0.1, this.accumulatedThoughtMs / 1000), 2) : null;
    const tokensPerSecond =
      this.accumulatedCompletionTokens > 0 && this.accumulatedDecodeMs >= MINIMUM_DECODE_DURATION_MILLISECONDS
        ? roundTo(this.accumulatedCompletionTokens / (this.accumulatedDecodeMs / 1000), 1)
        : null;
    return {
      tokensPerSecond,
      firstTokenSeconds,
      thoughtSeconds,
      promptTokens: this.latestUsage?.promptTokens ?? null,
      completionTokens: this.accumulatedCompletionTokens > 0 ? this.accumulatedCompletionTokens : null,
      totalTokens: this.latestUsage?.totalTokens ?? null,
    };
  }

  private noteFirstOutput(now: number): void {
    if (this.firstOutputMs === null) {
      this.firstOutputMs = now;
    }
    if (this.activeRoundFirstOutputMs === null) {
      this.activeRoundFirstOutputMs = now;
    }
  }

  private closeReasoningInterval(now: number): void {
    if (this.activeReasoningStartMs !== null && now > this.activeReasoningStartMs) {
      this.accumulatedThoughtMs += now - this.activeReasoningStartMs;
    }
    this.activeReasoningStartMs = null;
  }
}
