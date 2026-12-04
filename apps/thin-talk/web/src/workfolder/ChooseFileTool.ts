import type { ConversationTool, ToolCallContext, ToolOutput, ToolParametersSchema } from "../ConversationTool";
import type { SessionBridge } from "../SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";
import type { ImageDescriber } from "./ImageDescriber";
import { workFolderToolOutput } from "./WorkFolderToolOutput";

/** The person picks the file in the open panel, which takes as long as they
 * take, and a picture may then go to a vision model that has to load first. */
const CHOOSE_FILE_TOOL_TIMEOUT_MILLISECONDS = 10 * 60_000;

/**
 * Opens the open panel so the person can hand over a file of theirs, then
 * reads it as `read` would.
 *
 * The pick is the person's permission to read that file where it is
 * (`WorkFolderToolPolicy`), so reading it needs no sheet, and the result names
 * the file's place so Astro can read on, or change a text file with the
 * other file tools. A PDF or Word document is never changed: Astro sees only
 * its words, so writing them back would spoil it (`DocumentFormat` in the
 * host refuses), and the changed words go in the reply instead. One call
 * reads and names the place, so a small model needs only one step.
 */
export class ChooseFileTool implements ConversationTool {
  public readonly name = "choose_file";
  public readonly label = "Choosing a file";
  // The wording decides whether the panel opens at all. Told only that it
  // "asks the user to choose" a picture, the starter model (Ornith 9B, 4-bit)
  // answered "please choose an image" in words in 8 of 16 tries; told when to
  // use it and to call it straight away, it called the picker in 15 of 16.
  // The engine cannot force a tool call, so the description is the only lever.
  public readonly description =
    "Opens a panel so the person can choose a file on this Mac (a document, PDF, Word file, photo or any text file) and returns what it contains, as read does. Use it whenever the person wants you to read, summarise, look at or answer questions about a file or photo of theirs and has not given its place. Call it straight away: only this tool can open the panel, so never ask the person in words to choose or send the file first. The result gives the file's place, so you can read further, and change a text file with the other file tools; a PDF or Word document cannot be changed, so give the changed words in your reply.";
  public readonly parameters: ToolParametersSchema = {
    type: "object",
    properties: { question: { type: "string", description: "For a photo: what to find out about it; a general description when omitted." } },
  };
  public readonly timeoutMilliseconds = CHOOSE_FILE_TOOL_TIMEOUT_MILLISECONDS;
  public readonly needsUserAttention = true;
  private readonly bridge: SessionBridge;
  private readonly imageDescriber: ImageDescriber;

  public constructor(bridge: SessionBridge, imageDescriber: ImageDescriber) {
    this.bridge = bridge;
    this.imageDescriber = imageDescriber;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput> {
    if (context.conversationID == null) {
      throw new Error(`"${this.label}" is not available because no conversation is open. Continue without it.`);
    }
    const handOver = await this.bridge.chooseFileToHandOver(context.conversationID, "file", signal);
    const chosenPath = handOver["path"];
    if (handOver["outcome"] !== "chosen" || chosenPath === undefined) {
      throw errorForUnfinishedToolUse(this.label, { outcome: handOver["outcome"] ?? "failed", reason: handOver["reason"] }) ?? new Error(`"${this.label}" did not work.`);
    }
    const readAnswer = await this.bridge.useWorkFolderTool("read", { path: chosenPath }, context.conversationID, signal);
    if (readAnswer["outcome"] !== "done") {
      throw errorForUnfinishedToolUse(this.label, { outcome: readAnswer["outcome"] ?? "failed", reason: readAnswer["reason"] }) ?? new Error(`"${this.label}" did not work.`);
    }
    const question = typeof toolArguments["question"] === "string" ? toolArguments["question"] : "";
    const fileOutput = await workFolderToolOutput(readAnswer, { imageDescriber: this.imageDescriber, placeName: chosenPath, question }, context, signal);
    return ChooseFileTool.namingThePlace(chosenPath, fileOutput);
  }

  /** Puts the file's place before its contents, so the model can use it with
   * `read`, `edit` and `write`. */
  private static namingThePlace(chosenPath: string, fileOutput: string | ToolOutput): string | ToolOutput {
    const placeLine = `The person chose ${chosenPath}. Use that path to read further. A PDF or Word document cannot be changed: give any changed words in your reply.\n\n`;
    if (typeof fileOutput === "string") {
      return placeLine + fileOutput;
    }
    return { ...fileOutput, text: placeLine + fileOutput.text };
  }
}
