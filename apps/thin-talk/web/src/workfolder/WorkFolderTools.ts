import type { ConversationTool, ToolCallContext, ToolOutput, ToolParametersSchema } from "../ConversationTool";
import type { SessionBridge } from "../SessionBridge";

/** A tool that asks may wait for the person as long as they take, and a
 * command may then run for minutes; this bounds a call nobody answers. */
const WORK_FOLDER_TOOL_TIMEOUT_MILLISECONDS = 20 * 60_000;

/** What the model is told about one work folder tool. */
interface WorkFolderToolDefinition {
  readonly name: string;
  /** The step's label in the transcript, in plain words. */
  readonly label: string;
  readonly description: string;
  readonly parameters: ToolParametersSchema;
  /** True when the host always asks before this tool, so the agent loop
   * never opens two sheets at once. */
  readonly alwaysAsks: boolean;
}

/**
 * The work folder tools as the model sees them.
 *
 * The names, descriptions and arguments are the Pi coding agent's (MIT
 * licence), with only the limits changed to this app's. That is deliberate:
 * small local models used these exact definitions correctly in trials and
 * failed with invented ones, and a model that has met these tools elsewhere
 * already knows them. `fetch` is this app's own.
 */
const WORK_FOLDER_TOOL_DEFINITIONS: readonly WorkFolderToolDefinition[] = [
  {
    name: "read",
    label: "Reading a file",
    description:
      "Read the contents of a file. Supports text files, images (jpg, png), PDF and Word documents. Images are sent as attachments. For text files, output is truncated to 2000 lines or 15KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Path to the file to read (relative or absolute)" },
        offset: { type: "number", description: "Line number to start reading from (1-indexed)" },
        limit: { type: "number", description: "Maximum number of lines to read" },
      },
      required: ["path"],
    },
    alwaysAsks: false,
  },
  {
    name: "write",
    label: "Writing a file",
    description: "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Path to the file to write (relative or absolute)" },
        content: { type: "string", description: "Content to write to the file" },
      },
      required: ["path", "content"],
    },
    alwaysAsks: false,
  },
  {
    name: "edit",
    label: "Editing a file",
    description:
      "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Path to the file to edit (relative or absolute)" },
        edits: {
          type: "array",
          description:
            "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead.",
          items: {
            type: "object",
            properties: {
              oldText: {
                type: "string",
                description:
                  "Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call.",
              },
              newText: { type: "string", description: "Replacement text for this targeted edit." },
            },
            required: ["oldText", "newText"],
          },
        },
      },
      required: ["path", "edits"],
    },
    alwaysAsks: false,
  },
  {
    name: "ls",
    label: "Listing a folder",
    description:
      "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Directory to list (default: current directory)" },
        limit: { type: "number", description: "Maximum number of entries to return (default: 500)" },
      },
    },
    alwaysAsks: false,
  },
  {
    name: "grep",
    label: "Searching files",
    description:
      "Search file contents for a pattern. Returns matching lines with file paths and line numbers. Output is truncated to 100 matches. Long lines are truncated.",
    parameters: {
      type: "object",
      properties: {
        pattern: { type: "string", description: "Search pattern (regex or literal string)" },
        path: { type: "string", description: "Directory or file to search (default: current directory)" },
        glob: {
          type: "string",
          description: "Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth",
        },
        ignoreCase: { type: "boolean", description: "Case-insensitive search (default: false)" },
        literal: { type: "boolean", description: "Treat pattern as literal string instead of regex (default: false)" },
        limit: { type: "number", description: "Maximum number of matches to return (default: 100)" },
      },
      required: ["pattern"],
    },
    alwaysAsks: false,
  },
  {
    name: "bash",
    label: "Running a command",
    description:
      "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to the last 15KB. The command cannot read from the keyboard, so do not run anything that waits for typed input. Optionally provide a timeout in seconds (default 120, at most 600).",
    parameters: {
      type: "object",
      properties: {
        command: { type: "string", description: "Shell command to execute" },
        timeout: { type: "number", description: "Timeout in seconds (optional)" },
      },
      required: ["command"],
    },
    alwaysAsks: true,
  },
  {
    name: "fetch",
    label: "Opening a web page",
    description:
      "Fetch one web page and return its readable text. Use it when the person gives a web address or asks about something a specific page would answer. It cannot search the web: you must give a full address starting with http:// or https://.",
    parameters: {
      type: "object",
      properties: { url: { type: "string", description: "The page's full address" } },
      required: ["url"],
    },
    alwaysAsks: true,
  },
];

/** The name that tells a turn it has the work folder tools. */
export const COMMAND_TOOL_NAME = "bash";

/**
 * One work folder tool. It hands the model's arguments to the host and
 * reports back what the host says happened. The host decides everything
 * that matters: where a path really is, whether the person is asked, and
 * what a command may reach.
 */
class WorkFolderTool implements ConversationTool {
  public readonly name: string;
  public readonly label: string;
  public readonly description: string;
  public readonly parameters: ToolParametersSchema;
  public readonly timeoutMilliseconds = WORK_FOLDER_TOOL_TIMEOUT_MILLISECONDS;
  public readonly needsUserAttention: boolean;
  private readonly bridge: SessionBridge;

  public constructor(definition: WorkFolderToolDefinition, bridge: SessionBridge) {
    this.name = definition.name;
    this.label = definition.label;
    this.description = definition.description;
    this.parameters = definition.parameters;
    this.needsUserAttention = definition.alwaysAsks;
    this.bridge = bridge;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput> {
    if (context.conversationID == null) {
      throw new Error(`"${this.name}" is not available because no conversation is open. Continue without it.`);
    }
    const hostAnswer = await this.bridge.useWorkFolderTool(this.name, toolArguments, context.conversationID, signal);
    switch (hostAnswer["outcome"]) {
      case "done":
        return WorkFolderTool.outputFrom(hostAnswer);
      case "refused":
        throw new Error(
          "The person did not allow this, so it did not happen. Do not try it again in this answer. Tell them what you wanted to do and why. Do not say or guess what the result would have been: you do not have it.",
        );
      case "cancelled":
        throw new Error("This was stopped.");
      case "unavailable":
        throw new Error(`This tool is not available right now (${hostAnswer["reason"] ?? "unknown"}). Continue without it.`);
      default:
        throw new Error(hostAnswer["reason"] ?? "The tool did not work.");
    }
  }

  private static outputFrom(hostAnswer: Record<string, string>): string | ToolOutput {
    const resultText = hostAnswer["text"] ?? "";
    const imageBase64 = hostAnswer["imageBase64"];
    const imageMimeType = hostAnswer["imageMimeType"];
    if (imageBase64 === undefined || imageMimeType === undefined) {
      return resultText;
    }
    return { text: resultText, imageForModel: { base64: imageBase64, mimeType: imageMimeType } };
  }
}

/** Every work folder tool, for the conversation's catalog. */
export function workFolderTools(bridge: SessionBridge): ConversationTool[] {
  return WORK_FOLDER_TOOL_DEFINITIONS.map((definition) => new WorkFolderTool(definition, bridge));
}
