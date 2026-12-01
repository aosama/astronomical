import type { ChatStreamRequest } from "../ChatStreamer";
import type { ToolCatalog } from "../ToolCatalog";
import type { ConversationRole, TurnSetup } from "../roles/ConversationRole";
import { RULES_FOR_USING_TOOLS, introduction } from "../roles/SharedInstructions";
import { COMMAND_TOOL_NAME } from "../workfolder/WorkFolderTools";

/** What Astro can do without the work folder tools. Without a true
 * account a model judges its abilities by guessing from its tools, and
 * says yes to things it cannot do. */
const ABILITIES_WITHOUT_A_WORK_FOLDER = [
  "You can talk things through, explain, and write, including code for the person to copy and run themselves.",
  "You cannot run code, use a terminal, open web pages, or read or change files by yourself. When asked for something you cannot do, say so plainly and offer what you can do instead.",
].join("\n");

/** What is true instead when the turn has the work folder tools. */
const ABILITIES_WITH_A_WORK_FOLDER = [
  "This conversation has a work folder on this Mac. With your tools you can read, write and edit files there, search them, run commands, and open web pages. Relative paths are relative to the work folder.",
  "read opens Word and PDF documents as text, so use it for them.",
  "Do the work with your tools instead of describing it, check your work by running it when you can, and say plainly what you did.",
].join("\n");

/** What Astro is told, given the tools this turn offers. Kept short
 * because it is read again with every message. */
export function astroInstructions(offeredToolNames: readonly string[]): string {
  const opening = introduction("Astro", "assistant");
  if (offeredToolNames.length === 0) {
    return `${opening}\n${ABILITIES_WITHOUT_A_WORK_FOLDER}`;
  }
  const abilities = offeredToolNames.includes(COMMAND_TOOL_NAME) ? ABILITIES_WITH_A_WORK_FOLDER : ABILITIES_WITHOUT_A_WORK_FOLDER;
  return `${opening}\n${abilities}\n${RULES_FOR_USING_TOOLS}`;
}

/**
 * Astro, the everyday companion: it answers every conversation no other
 * role claims, on the model and with the tools the person chose.
 */
export class AstroRole implements ConversationRole {
  private readonly toolCatalog: ToolCatalog;

  public constructor(toolCatalog: ToolCatalog) {
    this.toolCatalog = toolCatalog;
  }

  public answers(): boolean {
    return true;
  }

  public async setUpTurn(askedRequest: ChatStreamRequest): Promise<TurnSetup> {
    return {
      request: askedRequest,
      temperature: null,
      toolCatalog: this.toolCatalog,
      toolsSwitchApplies: true,
      instructions: astroInstructions,
    };
  }
}
