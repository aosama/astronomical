import type { ConversationTool, InlineAttachedFile, ToolCallContext, ToolOutput, ToolParametersSchema } from "../agent/ConversationTool";
import type { SessionBridge } from "../bridge/SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";
import { ChooseFileTool } from "./ChooseFileTool";
import type { ImageDescriber } from "./ImageDescriber";
import { workFolderToolOutput } from "./WorkFolderToolOutput";

/** A tool that asks may wait for the person as long as they take, and a
 * command may then run for minutes; this bounds a call nobody answers. */
const WORK_FOLDER_TOOL_TIMEOUT_MILLISECONDS = 20 * 60_000;
/** Must exceed WorkFolderFileTools.maximumReturnedBytes (60 KB) plus
 * continuation footer overhead so ToolLimits never strips the offset note. */
const READ_TOOL_MAX_RESULT_CHARACTERS = 64 * 1024;

/** What the model is told about one work folder tool. */
interface WorkFolderToolDefinition {
  readonly name: string;
  /** The step's label in the transcript, in plain words. */
  readonly label: string;
  readonly description: string;
  readonly parameters: ToolParametersSchema;
}

/**
 * The work folder tools as the model sees them.
 *
 * The names, descriptions and arguments are the Pi coding agent's (MIT
 * licence), with only the limits changed to this app's. That is deliberate:
 * small local models used these exact definitions correctly in trials and
 * failed with invented ones, and a model that has met these tools elsewhere
 * already knows them. `fetch` and `choose_file` are this app's own.
 */
const WORK_FOLDER_TOOL_DEFINITIONS: readonly WorkFolderToolDefinition[] = [
  {
    name: "read",
    label: "Reading a file",
    description:
      "Read a file inside the work folder (or one handed over via choose_file). If an attached file's complete text is already shown inside an <attached_file> block in the user's message, answer directly from it without calling read unless an [INCOMPLETE FILE] notice gives a path and offset. Supports text files, images (jpg, png), PDF and Word documents (.docx, .doc, .rtf, .odt). PDF and Word documents come back as plain text: use this tool for them, never unzip them or install a library. Output is paged at 4000 lines or 60KB; whenever lines remain, keep calling read with the returned offset until you reach the final line before summarizing.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative path inside the work folder, or a path handed over by choose_file" },
        offset: { type: "number", description: "Line number to start reading from (1-indexed)" },
        limit: { type: "number", description: "Maximum number of lines to read" },
      },
      required: ["path"],
    },
  },
  {
    name: "write",
    label: "Writing a file",
    description: "Write a text file inside the work folder (creates or overwrites, creating parent directories). Paths outside the work folder, protected areas, .git, and self-running files are blocked. PDF, Word, RTF, OpenDocument, Pages, Excel and PowerPoint files cannot be changed: give the changed words in your reply.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative path inside the work folder" },
        content: { type: "string", description: "Content to write to the file" },
      },
      required: ["path", "content"],
    },
  },
  {
    name: "edit",
    label: "Editing a file",
    description:
      "Edit a single text file inside the work folder using exact text replacement. Paths outside the work folder, protected areas, .git, and self-running files are blocked. Every edits[].oldText must match a unique, non-overlapping region of the original file. Merge nearby changes into one edit. PDF, Word, RTF, OpenDocument, Pages, Excel and PowerPoint files cannot be changed: give the changed words in your reply.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Relative path inside the work folder" },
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
  },
  {
    name: "ls",
    label: "Listing a folder",
    description:
      "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. Includes dotfiles. Output is truncated to 500 entries.",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string", description: "Directory inside the work folder (default: '.')" },
        limit: { type: "number", description: "Maximum number of entries to return (default: 500)" },
      },
    },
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
        path: { type: "string", description: "Directory or file inside the work folder (default: '.')" },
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
  },
  {
    name: "bash",
    label: "Running a command",
    description:
      "Execute a sandboxed bash command in the work folder. Writes only to the work folder and temp folders; cannot read personal or protected folders, drive other apps, or reach the internet unless enabled in the folder menu. Output is truncated to the last 15KB and cannot read keyboard input. Timeout in seconds (default 120, max 600).",
    parameters: {
      type: "object",
      properties: {
        command: { type: "string", description: "Shell command to execute" },
        timeout: { type: "number", description: "Timeout in seconds (optional)" },
      },
      required: ["command"],
    },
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
  },
];

/** The name that tells a turn it has the work folder tools. */
export const COMMAND_TOOL_NAME = "bash";
/** The name of the file-reading tool. */
export const READ_FILE_TOOL_NAME = "read";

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
  public readonly maxResultCharacters: number | undefined;
  /** Every work folder tool runs on its own, never beside another: two
   * edits of one file in parallel each read the original and the later
   * write lost the earlier change, and any of them may ask on a sheet. */
  public readonly needsUserAttention = true;
  private readonly bridge: SessionBridge;
  private readonly imageDescriber: ImageDescriber;

  public constructor(definition: WorkFolderToolDefinition, bridge: SessionBridge, imageDescriber: ImageDescriber) {
    this.name = definition.name;
    this.label = definition.label;
    this.description = definition.description;
    this.parameters = definition.parameters;
    this.maxResultCharacters = definition.name === READ_FILE_TOOL_NAME ? READ_TOOL_MAX_RESULT_CHARACTERS : undefined;
    this.bridge = bridge;
    this.imageDescriber = imageDescriber;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput> {
    if (context.conversationID == null) {
      throw new Error(`"${this.name}" is not available because no conversation is open. Continue without it.`);
    }
    const requestedPath = typeof toolArguments["path"] === "string" ? toolArguments["path"] : "";
    const matchedAttachment =
      this.name === READ_FILE_TOOL_NAME ? findMatchingInlineAttachment(requestedPath, context.attachedFiles) : null;
    if (
      matchedAttachment !== null &&
      matchedAttachment.workFolderPath === null &&
      matchedAttachment.handedOverPath === null &&
      !matchedAttachment.isInlineTextTruncated
    ) {
      return formatInlineAttachmentPage(matchedAttachment, toolArguments);
    }
    const hostAnswer = await this.bridge.useWorkFolderTool(this.name, toolArguments, context.conversationID, signal);
    if (hostAnswer["outcome"] === "done") {
      const placeName = requestedPath.length > 0 ? requestedPath : "the file";
      return workFolderToolOutput(hostAnswer, { imageDescriber: this.imageDescriber, placeName, question: "" }, context, signal);
    }
    if (matchedAttachment !== null && hostAnswer["outcome"] === "failed") {
      return formatInlineAttachmentPage(matchedAttachment, toolArguments);
    }
    throw errorForUnfinishedToolUse(this.label, { outcome: hostAnswer["outcome"] ?? "failed", reason: hostAnswer["reason"] }) ?? new Error(`"${this.label}" did not work.`);
  }
}

function normalizeRequestedPath(rawPath: string): string {
  return rawPath.trim().replace(/^\.\//, "").replace(/^attachments\//, "");
}

function findMatchingInlineAttachment(
  requestedPath: string,
  attachedFiles: readonly InlineAttachedFile[] | undefined,
): InlineAttachedFile | null {
  const trimmedPath = requestedPath.trim();
  if (trimmedPath.length === 0 || attachedFiles === undefined || attachedFiles.length === 0) {
    return null;
  }
  const normalizedTarget = normalizeRequestedPath(trimmedPath);
  for (const attachment of attachedFiles) {
    const candidates = [
      attachment.label,
      attachment.workFolderPath ?? "",
      attachment.handedOverPath ?? "",
    ];
    if (
      candidates.some(
        (candidate) => candidate.length > 0 && (candidate === trimmedPath || normalizeRequestedPath(candidate) === normalizedTarget),
      )
    ) {
      return attachment;
    }
  }
  return null;
}

function formatInlineAttachmentPage(
  attachment: InlineAttachedFile,
  toolArguments: Record<string, unknown>,
): string {
  const lines = attachment.inlineText.split("\n");
  const rawOffset = typeof toolArguments["offset"] === "number" && Number.isFinite(toolArguments["offset"]) ? Math.floor(toolArguments["offset"]) : 1;
  const startLine = Math.max(1, rawOffset);
  const rawLimit = typeof toolArguments["limit"] === "number" && Number.isFinite(toolArguments["limit"]) ? Math.floor(toolArguments["limit"]) : lines.length;
  const effectiveLimit = rawLimit > 0 ? rawLimit : lines.length;
  const startIndex = startLine > lines.length ? 0 : startLine - 1;
  return lines.slice(startIndex, startIndex + effectiveLimit).join("\n");
}

/** Every work folder tool, for the conversation's catalog. */
export function workFolderTools(bridge: SessionBridge, imageDescriber: ImageDescriber): ConversationTool[] {
  const definedTools: ConversationTool[] = WORK_FOLDER_TOOL_DEFINITIONS.map((definition) => new WorkFolderTool(definition, bridge, imageDescriber));
  return [...definedTools, new ChooseFileTool(bridge, imageDescriber)];
}
