import type { ToolCallContext } from "./ConversationTool";
import { SessionBridge, type HostToolUse } from "./SessionBridge";
import { errorForUnfinishedToolUse } from "./roles/HostAnswer";

/**
 * Runs one use of a host tool and turns every way it can end without a
 * result into an error the agent loop reports to the model, in the words
 * every tool shares (`HostAnswer`).
 */
export async function runHostToolUse(
  bridge: SessionBridge,
  toolName: string,
  toolLabel: string,
  context: ToolCallContext,
  signal: AbortSignal,
): Promise<Exclude<HostToolUse, { outcome: "refused" | "nothingChosen" | "cancelled" | "unavailable" }>> {
  if (context.conversationID == null) {
    throw new Error(`"${toolLabel}" is not available because no conversation is open. Continue without it.`);
  }
  const hostToolUse = await bridge.useHostTool(toolName, context.conversationID, signal);
  const unfinished = errorForUnfinishedToolUse(toolLabel, hostToolUse.outcome === "unavailable" ? hostToolUse : { outcome: hostToolUse.outcome });
  if (unfinished !== null) {
    throw unfinished;
  }
  return hostToolUse as Exclude<HostToolUse, { outcome: "refused" | "nothingChosen" | "cancelled" | "unavailable" }>;
}
