import { ChatModel } from "../models/ChatModel";
import { DEFAULT_CONVERSATION_TUNING } from "../chat/ConversationTuning";
import type { ConversationTuning } from "../chat/ConversationTuning";
import { ImageModel } from "../models/ImageModel";
import type { ModelDescription } from "../models/ModelDescription";
import type { ContextUsageSnapshot } from "../chat/ReplyMetrics";
import { DEFAULT_DESK_MODE } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";

/** The failure banner's content, or null when no failure is showing. */
export interface ComposerFailure {
  /** What happened, in plain words. */
  message: string;
  nextAction: string;
  /** The engine's own sentence, for the banner's tooltip; null when the
   * message already is that sentence or the engine gave none. */
  detail: string | null;
}

/**
 * The state the composer, the model control, and the failure
 * banner render. The controller produces it; the composer only draws it and
 * reports intents back.
 */
export class ComposerState {
  public readonly isStreaming: boolean;
  public readonly acceptsInput: boolean;
  public readonly isReady: boolean;
  public readonly models: readonly ChatModel[];
  public readonly selectedModelID: string | null;
  /** The Tools switch as the user set it. */
  public readonly toolsEnabled: boolean;
  /** Whether the chosen model can call tools at all; the switch is shown
   * disabled when it cannot, so it never promises tools that will not run. */
  public readonly toolsAvailable: boolean;
  public readonly failure: ComposerFailure | null;
  /** The installed image models, in the order the model panel lists them. */
  public readonly imageModels: readonly ImageModel[];
  /** The image model that draws the next picture, or null with none installed. */
  public readonly selectedImageModelID: string | null;
  /** The Library's details for each installed model, by model id; empty until read. */
  public readonly modelDescriptions: ReadonlyMap<string, ModelDescription>;
  /** Per-conversation overrides (reasoning effort, temperature, instructions). */
  public readonly conversationTuning: ConversationTuning;
  /** True when Settings has non-empty global custom instructions. */
  public readonly hasGlobalInstructions: boolean;
  /** Latest real context-window usage from daemon token counts, or null. */
  public readonly contextUsage: ContextUsageSnapshot | null;
  /** Active workflow density mode for composer label formatting and popover cleanup. */
  public readonly deskMode: DeskMode;

  public constructor(init: {
    isStreaming: boolean;
    acceptsInput: boolean;
    isReady: boolean;
    models: readonly ChatModel[];
    selectedModelID: string | null;
    toolsEnabled?: boolean;
    toolsAvailable?: boolean;
    failure: ComposerFailure | null;
    imageModels?: readonly ImageModel[];
    selectedImageModelID?: string | null;
    modelDescriptions?: ReadonlyMap<string, ModelDescription>;
    conversationTuning?: ConversationTuning;
    hasGlobalInstructions?: boolean;
    contextUsage?: ContextUsageSnapshot | null;
    deskMode?: DeskMode;
  }) {
    this.isStreaming = init.isStreaming;
    this.acceptsInput = init.acceptsInput;
    this.isReady = init.isReady;
    this.models = init.models;
    this.selectedModelID = init.selectedModelID;
    this.toolsEnabled = init.toolsEnabled !== false;
    this.toolsAvailable = init.toolsAvailable === true;
    this.failure = init.failure;
    this.imageModels = init.imageModels != null ? init.imageModels : [];
    const configuredImageModelID: string | null | undefined = init.selectedImageModelID;
    this.selectedImageModelID = configuredImageModelID != null ? configuredImageModelID : null;
    this.modelDescriptions = init.modelDescriptions != null ? init.modelDescriptions : new Map();
    this.conversationTuning = init.conversationTuning != null ? init.conversationTuning : DEFAULT_CONVERSATION_TUNING;
    this.hasGlobalInstructions = init.hasGlobalInstructions === true;
    this.contextUsage = init.contextUsage ?? null;
    this.deskMode = init.deskMode ?? DEFAULT_DESK_MODE;
  }
}
