import type { ConversationTool, ToolParametersSchema } from "../agent/ConversationTool";
import type { SessionBridge } from "../bridge/SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";

/** The tools the app can connect, as the host names them. The host keeps
 * its own list and refuses any other name; a contract test holds the two
 * together. */
const CONNECTABLE_TOOLS = ["opencode", "pi", "grok_cli"] as const;

/** The sheet waits for as long as the person takes; this bounds a call
 * nobody ever answers. */
const CONNECT_TOOL_TIMEOUT_MILLISECONDS = 10 * 60_000;

/**
 * Lets Ground Control connect a coding tool to Astronomical, or undo that.
 *
 * The model only names the tool. The app works out the change from its own
 * tested recipe, shows it to the person on a sheet, and writes it only when
 * they press Connect, keeping a copy of the file first. So the model cannot
 * choose what is written, and what it is told back is what really happened.
 */
export class CodingToolConnectionTool implements ConversationTool {
  public readonly name = "connect_coding_tool";
  public readonly label = "Connecting a coding tool";
  public readonly description =
    "Connects OpenCode, Pi or Grok CLI to Astronomical by changing that tool's settings file, checks whether a connection still matches the models Astronomical has, or undoes a connection. Connecting again refreshes the tool's list of models. For connect and undo the app shows the person the exact change and asks them first; nothing is written unless they agree. Call it instead of telling the person to edit a file, and report what it says.";
  public readonly parameters: ToolParametersSchema = {
    type: "object",
    properties: {
      tool: { type: "string", enum: [...CONNECTABLE_TOOLS], description: "The coding tool to connect." },
      action: {
        type: "string",
        enum: ["connect", "check", "undo"],
        description:
          '"check" only looks: is the tool connected, and does it list the same models Astronomical has now. "connect" connects it or refreshes its list. "undo" puts the tool\'s settings back; use it only when the person asks.',
      },
    },
    required: ["tool"],
    additionalProperties: false,
  };
  public readonly timeoutMilliseconds = CONNECT_TOOL_TIMEOUT_MILLISECONDS;
  public readonly needsUserAttention = true;
  private readonly bridge: SessionBridge;

  public constructor(bridge: SessionBridge) {
    this.bridge = bridge;
  }

  /** How each tool stands right now, one line a tool, changing nothing. */
  public async statusOfEveryTool(signal: AbortSignal): Promise<string[]> {
    const statusLines: string[] = [];
    for (const connectableTool of CONNECTABLE_TOOLS) {
      try {
        statusLines.push(`- ${await this.execute({ tool: connectableTool, action: "check" }, signal)}`);
      } catch (error) {
        statusLines.push(`- ${connectableTool}: ${error instanceof Error ? error.message : "could not be checked"}`);
      }
    }
    return statusLines;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal): Promise<string> {
    const requestedTool = toolArguments["tool"];
    if (typeof requestedTool !== "string" || !(CONNECTABLE_TOOLS as readonly string[]).includes(requestedTool)) {
      throw new Error(`Only these tools can be connected this way: ${CONNECTABLE_TOOLS.join(", ")}. For another tool, give the person the steps from the guide.`);
    }
    const requestedAction = toolArguments["action"];
    const action = requestedAction === "undo" || requestedAction === "check" ? requestedAction : "connect";
    return CodingToolConnectionTool.reportFor(await this.bridge.connectCodingTool(requestedTool, action, signal));
  }

  private static outOfDateReport(toolName: string, missingModels: string, staleModels: string): string {
    const differences = [
      missingModels !== "" ? `it does not list these models Astronomical has: ${missingModels}` : "",
      staleModels !== "" ? `it still lists these models Astronomical no longer has: ${staleModels}` : "",
    ].filter((difference) => difference !== "");
    const whatDiffers = differences.length > 0 ? differences.join("; and ") : "its address or details for Astronomical have changed";
    return `${toolName} is connected but out of date: ${whatDiffers}. Nothing was changed. Calling this tool with action "connect" refreshes it, after the person approves.`;
  }

  /** What the model is told, in words it can pass on. A refusal and a
   * failure are errors, so the transcript shows the step as not done. */
  private static reportFor(hostAnswer: Record<string, string>): string {
    const toolName = hostAnswer["tool"] ?? "The tool";
    const settingsFile = hostAnswer["file"] ?? "its settings file";
    switch (hostAnswer["outcome"]) {
      case "connected":
        return `${toolName} is connected: the person approved the change and it was written to ${settingsFile}. A copy of the file as it was is kept, so they can ask you to undo this. Tell them what to do next: ${hostAnswer["nextStep"] ?? ""}`;
      case "alreadyConnected":
        return `${toolName} was already connected, so nothing was changed. If it is not working, this is what the person does in the tool: ${hostAnswer["nextStep"] ?? ""}`;
      case "notConnected":
        return `${toolName} is not connected to Astronomical: ${settingsFile} does not mention it. Nothing was changed.`;
      case "upToDate":
        return `${toolName} is connected and lists the same models Astronomical has now. Nothing needs changing.`;
      case "outOfDate":
        return CodingToolConnectionTool.outOfDateReport(toolName, hostAnswer["missing"] ?? "", hostAnswer["stale"] ?? "");
      case "undone":
        return `${toolName}'s settings (${settingsFile}) are back as they were before Astronomical connected it.`;
      case "nothingToUndo":
        return `Astronomical has not connected ${toolName} from this app, so there is nothing to put back. Nothing was changed.`;
      default:
        throw (
          errorForUnfinishedToolUse(
            "Connecting a coding tool",
            { outcome: hostAnswer["outcome"], reason: hostAnswer["reason"] },
            `${toolName}'s settings were not changed; tell them they can ask to connect ${toolName} whenever they like.`,
          ) ?? // Its own failures ("notPossible") always say whether anything changed.
          new Error(hostAnswer["reason"] ?? "The tool could not be connected. Nothing was changed.")
        );
    }
  }
}
