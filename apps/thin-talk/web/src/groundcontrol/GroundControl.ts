import { ChatFailure } from "../chat/ChatFailure";
import { ChatFailureKind } from "../chat/ChatFailureKind";
import type { ChatModel } from "../models/ChatModel";
import type { ChatStreamRequest } from "../chat/ChatStreamer";
import type { ToolCatalog } from "../agent/ToolCatalog";
import type { ConversationRole, TurnSetup } from "../roles/ConversationRole";
import { RULES_FOR_USING_TOOLS, introduction } from "../roles/SharedInstructions";
import type { AstronomicalGuideClient } from "./AstronomicalGuideClient";
import { GUIDE_INDEX_PATH } from "./AstronomicalGuideClient";

/** The helper's name, wherever the person sees it. */
export const GROUND_CONTROL_NAME = "Ground Control";

/** The temperature every Ground Control reply is asked for, whatever the
 * person set for the model in their own conversations. The helper reads a
 * guide and reports facts, so it is kept steadier than a chat would be. */
export const GROUND_CONTROL_TEMPERATURE = 0.6;

/** The one model Ground Control runs on. Small enough for any Mac the app
 * supports, and able to call tools, which the helper cannot work without. */
export const GROUND_CONTROL_MODEL_ID = "Ternary-Bonsai-2-9B-mlx-2bit";

/** What the helper is and how it behaves, said to the model before the
 * guide. Written for small local models: short, direct sentences. */
const GROUND_CONTROL_ROLE = [
  introduction(GROUND_CONTROL_NAME, "helper"),
  "You help the person set up Astronomical, fix problems with it, and connect coding tools to it. You do not help with anything else: for other requests, say that a new chat with Astro is the place for that.",
  "The person may not be technical. Use plain words, short steps, and one step at a time. Never assume they can edit a settings file or use a terminal; when a step needs one, say exactly what to click or type.",
  "Start with the answer in one short sentence. Then give at most three short points, only the ones the person needs. Leave out anything that is normal and needs no action.",
  "Speak about the app the way its screens do. Never show names from the app's data, such as names with underscores, and never suggest a terminal command unless the person asks for one.",
  "The app's state is read a moment before you answer, so it can show no model loaded even though you are answering. That is normal; do not mention it.",
  "When you cannot solve it, say so plainly and point to the corner menu at the bottom left of the sidebar: Report a problem writes up what happened, and Join the community reaches people who can help.",
].join("\n");

/** How the helper uses its tools: what to look up before answering, and
 * when it may connect a coding tool. */
const USING_ITS_TOOLS = [
  "When the person asks you to connect OpenCode, Pi or Grok CLI, or to refresh its models, call connect_coding_tool with action connect. The app shows them the change and asks; you do not explain the file. Afterwards say only what the tool reported and what they do next. Never say a tool is connected unless connect_coding_tool said so.",
  "A question is not a request. When the person only asks whether a tool is connected or up to date, answer from check_astronomical and offer to connect or refresh it. Do not call connect_coding_tool until they say yes.",
  "The person never has to edit a settings file for these three tools: the app does it when they approve.",
  "When a model is missing from one of these tools, or a tool offers a model that is gone or stops working after models changed, look with check_astronomical, say what differs, and offer to refresh the tool.",
  "For OpenCode, connecting means adding Astronomical's OpenCode plugin, which keeps OpenCode's model list up to date by itself. A person who would rather do it by hand can type this in a terminal: opencode plugin add opencode-astronomical",
  "For any other change, you can read but not change: tell the person where to make it themselves, step by step.",
  "Before answering, read the guide file that covers the question with read_astronomical_guide. Before diagnosing a problem or recommending a model or a setting, look at the app with check_astronomical. Do not answer from memory when a tool can tell you.",
  "The guide was written for coding agents that run commands. You cannot run commands: where it says to run one, either use check_astronomical or tell the person what to do.",
  RULES_FOR_USING_TOOLS,
].join("\n");

/**
 * Ground Control, the helper for setting up and fixing the app, as a
 * conversation role: which conversation is the helper's, the one model it
 * runs on, what the model is told, and the tools it gets.
 *
 * The helper is a conversation like any other, answered by a model on this
 * Mac. What makes it Ground Control is only how its turns are set up, so
 * nothing about saved conversations changes.
 */
export class GroundControl implements ConversationRole {
  private readonly toolCatalog: ToolCatalog;
  private readonly guide: AstronomicalGuideClient;
  private readonly isHelperConversation: (conversationID: string) => boolean;
  private readonly installedChatModels: () => Promise<ChatModel[]>;

  public constructor(init: {
    guide: AstronomicalGuideClient;
    toolCatalog: ToolCatalog;
    isHelperConversation: (conversationID: string) => boolean;
    /** The chat models on this Mac, to find the helper's own. */
    installedChatModels: () => Promise<ChatModel[]>;
  }) {
    this.guide = init.guide;
    this.toolCatalog = init.toolCatalog;
    this.isHelperConversation = init.isHelperConversation;
    this.installedChatModels = init.installedChatModels;
  }

  /** Whether a turn in this conversation is answered as Ground Control. */
  public answers(conversationID: string | null): boolean {
    return conversationID !== null && this.isHelperConversation(conversationID);
  }

  /** A turn on the helper's own model, whichever model the person chose
   * for their conversations: the helper's tools and instructions were tried
   * against that one model, so its answers do not depend on what else is
   * installed. When it is not on this Mac the turn ends with where to get
   * it, before anything is sent. */
  public async setUpTurn(askedRequest: ChatStreamRequest): Promise<TurnSetup> {
    const helperModel = (await this.installedChatModels()).find((chatModel) => chatModel.id === GROUND_CONTROL_MODEL_ID);
    if (helperModel === undefined) {
      throw new ChatFailure(
        ChatFailureKind.NO_USABLE_MODEL,
        `Ground Control runs on the ${GROUND_CONTROL_MODEL_ID} model, which is not on this Mac yet. Choose Get more models in the corner menu to get it, then ask again.`,
      );
    }
    const helperInstructions = await this.instructions();
    return {
      request: {
        ...askedRequest,
        modelID: helperModel.id,
        modelSupportsToolCalls: true,
        modelAcceptsImages: false,
        contextWindowTokens: helperModel.contextWindowTokens,
      },
      temperature: GROUND_CONTROL_TEMPERATURE,
      toolCatalog: this.toolCatalog,
      toolsSwitchApplies: false,
      instructions: () => helperInstructions,
    };
  }

  /** What the model is told: its role, then the guide's index so it knows
   * what it can look up. Without the guide the role alone is given, and it
   * says so, so the helper does not invent the app's details. */
  public async instructions(): Promise<string> {
    const guideIndex = await this.guide.fileText(GUIDE_INDEX_PATH).catch(() => null);
    if (guideIndex === null) {
      return `${GROUND_CONTROL_ROLE}\n${USING_ITS_TOOLS}\n\nThe guide could not be read right now. Say so, and answer only what check_astronomical shows.`;
    }
    return `${GROUND_CONTROL_ROLE}\n${USING_ITS_TOOLS}\n\n# The Astronomical guide's index (${GUIDE_INDEX_PATH})\n\n${guideIndex}`;
  }
}
