import type { ConversationTool, ToolCallContext, ToolOutput } from "./ConversationTool";

/** Most tool rounds one assistant turn may run. A model that keeps calling
 * tools without answering is stuck, and each round costs a full model request.
 * Past the limit further calls are refused with TOOL_ROUND_LIMIT_REASON, so
 * the model is told to answer with what it has instead of the turn ending
 * silently. */
export const MAXIMUM_TOOL_ROUNDS_PER_TURN = 25;
/** What a refused call tells the model once the round limit is reached. */
export const TOOL_ROUND_LIMIT_REASON =
  "The tool limit for this answer has been reached. Do not call any more tools; answer with the information you already have.";
/** How long one tool may run before it is reported as failed, unless the
 * tool sets its own limit. */
export const TOOL_TIMEOUT_MILLISECONDS = 10_000;
/** The most result text one tool call hands back to the model, so a single
 * large result cannot crowd the conversation out of the context window. */
export const MAXIMUM_TOOL_RESULT_CHARACTERS = 16 * 1024;

/**
 * Runs one tool under the shared limits: it is stopped by the turn's own stop
 * signal or by the timeout, whichever comes first, and its result is capped.
 * Kept apart from the agent loop so the limits are tested on their own.
 */
export async function executeWithinLimits(
  tool: ConversationTool,
  toolArguments: Record<string, unknown>,
  turnSignal: AbortSignal,
  context: ToolCallContext,
  options: { timeoutMilliseconds?: number } = {},
): Promise<ToolOutput> {
  const timeoutMilliseconds =
    options.timeoutMilliseconds != null ? options.timeoutMilliseconds : tool.timeoutMilliseconds != null ? tool.timeoutMilliseconds : TOOL_TIMEOUT_MILLISECONDS;
  // A tool is never started after the user stopped the turn, even one that
  // would finish at once.
  if (turnSignal.aborted) {
    throw new Error(`${tool.label} was stopped`);
  }
  const timeoutSignal = AbortSignal.timeout(timeoutMilliseconds);
  const toolSignal = AbortSignal.any([turnSignal, timeoutSignal]);
  // Ends the abort watcher once the tool settles, so a finished tool leaves no
  // listener behind on the turn's signal.
  const watcherCleanup = new AbortController();
  try {
    const toolResult = await Promise.race([
      tool.execute(toolArguments, toolSignal, context),
      rejectWhenAborted(toolSignal, tool.label, timeoutSignal, watcherCleanup.signal),
    ]);
    const toolOutput: ToolOutput = typeof toolResult === "string" ? { text: toolResult } : toolResult;
    const maxResultCharacters = tool.maxResultCharacters ?? MAXIMUM_TOOL_RESULT_CHARACTERS;
    return { ...toolOutput, text: capToolResult(toolOutput.text, maxResultCharacters) };
  } finally {
    watcherCleanup.abort();
  }
}

/** Cuts a result to the cap and says so, so the model knows it saw a part. */
export function capToolResult(resultText: string, maxCharacters: number = MAXIMUM_TOOL_RESULT_CHARACTERS): string {
  if (resultText.length <= maxCharacters) {
    return resultText;
  }
  const omittedCharacterCount = resultText.length - maxCharacters;
  return `${resultText.slice(0, maxCharacters)}\n[result cut: ${omittedCharacterCount} more characters not shown]`;
}

/** A tool that ignores its signal must still not hold the turn open, so the
 * race rejects as soon as the signal fires. */
function rejectWhenAborted(
  toolSignal: AbortSignal,
  toolLabel: string,
  timeoutSignal: AbortSignal,
  watcherCleanupSignal: AbortSignal,
): Promise<never> {
  return new Promise<never>((_resolve, reject) => {
    const rejectWithReason = (): void => {
      const reason = timeoutSignal.aborted ? `${toolLabel} took too long and was stopped` : `${toolLabel} was stopped`;
      reject(new Error(reason));
    };
    if (toolSignal.aborted) {
      rejectWithReason();
      return;
    }
    toolSignal.addEventListener("abort", rejectWithReason, { once: true, signal: watcherCleanupSignal });
  });
}
