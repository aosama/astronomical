import type { TranscriptSnapshot } from "../transcript/TranscriptView";
import { TranscriptMessage } from "../transcript/TranscriptMessage";
import { ComposerState } from "../composer/ComposerState";
import { SessionSummary } from "./SessionSummary";
import type { ChatMessage } from "./ChatMessage";
import { ChatMessageState } from "./ChatMessageState";
import { ChatRole } from "./ChatRole";
import type { ChatModel } from "../models/ChatModel";
import type { ChatFailure } from "./ChatFailure";
import type { ImageModel } from "../models/ImageModel";
import type { ModelDescription } from "../models/ModelDescription";
import { loadNoticeAsksForAction, loadNoticeText } from "../models/LoadNotice";
import type { LoadPhase } from "../models/LoadNotice";
import type { ConversationTuning } from "./ConversationTuning";
import { DEFAULT_STYLE_THEME } from "../themes/StyleTheme";
import type { StyleTheme } from "../themes/StyleTheme";
import { DEFAULT_DESK_MODE } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";

/**
 * The complete surface state one controller refresh publishes: the transcript
 * half, the composer half, the sidebar's session list, and the chrome values.
 * Views render exactly this; they hold no conversation state of their own.
 */
export class ChatSurfaceState {
  public readonly transcript: TranscriptSnapshot;
  public readonly composer: ComposerState;
  public readonly sessions: readonly SessionSummary[];
  public readonly activeSessionID: string | null;
  /** The dragged sidebar width, or null for the stylesheet default. */
  public readonly sidebarWidthPixels: number | null;
  /** The dragged document canvas pane width, or null for the stylesheet default. */
  public readonly documentPaneWidthPixels: number | null;
  /** The chosen visual design language applied to the document root. */
  public readonly styleTheme: StyleTheme;
  /** The chosen workflow density mode applied to the document root. */
  public readonly deskMode: DeskMode;

  public constructor(init: {
    transcript: TranscriptSnapshot;
    composer: ComposerState;
    sessions: readonly SessionSummary[];
    activeSessionID: string | null;
    sidebarWidthPixels: number | null;
    documentPaneWidthPixels?: number | null;
    styleTheme?: StyleTheme;
    deskMode?: DeskMode;
  }) {
    this.transcript = init.transcript;
    this.composer = init.composer;
    this.sessions = init.sessions;
    this.activeSessionID = init.activeSessionID;
    this.sidebarWidthPixels = init.sidebarWidthPixels;
    this.documentPaneWidthPixels = init.documentPaneWidthPixels ?? null;
    this.styleTheme = init.styleTheme ?? DEFAULT_STYLE_THEME;
    this.deskMode = init.deskMode ?? DEFAULT_DESK_MODE;
  }
}

export interface ChatSurfaceSnapshotInputs {
  readonly messages: readonly ChatMessage[];
  readonly isStreaming: boolean;
  readonly isPersistingAttachments?: boolean;
  readonly assistantMessageID: string | null;
  readonly loadPhase: LoadPhase;
  readonly loadFailureMessage: string;
  readonly models: readonly ChatModel[];
  readonly selectedModel: ChatModel | undefined;
  readonly selectedModelID: string | null;
  readonly toolsEnabled: boolean;
  readonly imageModels: readonly ImageModel[];
  readonly selectedImageModelID: string | null;
  readonly modelDescriptions: ReadonlyMap<string, ModelDescription>;
  readonly failure: ChatFailure | null;
  readonly sessions: readonly SessionSummary[];
  readonly activeSessionID: string | null;
  readonly sidebarWidthPixels: number | null;
  readonly documentPaneWidthPixels: number | null;
  readonly conversationTuning?: ConversationTuning;
  readonly hasGlobalInstructions?: boolean;
  readonly styleTheme?: StyleTheme;
  readonly deskMode?: DeskMode;
}

/** Projects the controller's live fields into one immutable surface snapshot. */
export function buildChatSurfaceState(inputs: ChatSurfaceSnapshotInputs): ChatSurfaceState {
  const isBusy = inputs.isStreaming || inputs.isPersistingAttachments === true;
  const canRunTurn = !isBusy && inputs.loadPhase === "ready" && inputs.selectedModelID !== null;
  const transcriptMessages = inputs.messages.map((message) => {
    const state =
      inputs.isStreaming && message.id === inputs.assistantMessageID ? ChatMessageState.STREAMING : message.state;
    const alternateCount = message.alternates.length >= 2 ? message.alternates.length : 1;
    return new TranscriptMessage({
      id: message.id,
      role: message.role,
      markdown: message.content,
      reasoning: message.reasoning,
      state,
      attachments: message.attachments.map((attachment) => attachment.toTranscriptAttachment()),
      toolSteps: message.toolSteps,
      segments: message.segments,
      alternateCount,
      activeAlternateIndex: alternateCount >= 2 ? message.activeAlternateIndex : 0,
      canEdit: canRunTurn && message.role === ChatRole.USER && state !== ChatMessageState.QUEUED,
      canSwitchAlternates: !isBusy && alternateCount >= 2,
      createdAt: message.createdAt,
      metrics: message.metrics,
    });
  });
  let latestUsedTokens: number | null = null;
  for (let messageIndex = inputs.messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const candidateTotal = inputs.messages[messageIndex]?.metrics?.totalTokens;
    if (typeof candidateTotal === "number" && candidateTotal > 0) {
      latestUsedTokens = candidateTotal;
      break;
    }
  }
  const windowTokens = inputs.selectedModel?.contextWindowTokens ?? null;
  const contextUsage =
    latestUsedTokens !== null && windowTokens !== null && windowTokens > 0
      ? { usedTokens: latestUsedTokens, windowTokens }
      : null;
  const transcript: TranscriptSnapshot = {
    messages: transcriptMessages,
    notice: loadNoticeText(inputs.loadPhase, inputs.loadFailureMessage),
    noticeAsksForAction: loadNoticeAsksForAction(inputs.loadPhase, inputs.loadFailureMessage),
  };
  const composer = new ComposerState({
    isStreaming: inputs.isStreaming,
    acceptsInput: inputs.loadPhase !== "loading" && inputs.isPersistingAttachments !== true,
    isReady: inputs.loadPhase === "ready",
    models: inputs.models,
    selectedModelID: inputs.selectedModelID,
    toolsEnabled: inputs.toolsEnabled,
    toolsAvailable: inputs.selectedModel?.supportsToolCalls === true,
    imageModels: inputs.imageModels,
    selectedImageModelID: inputs.selectedImageModelID,
    modelDescriptions: inputs.modelDescriptions,
    conversationTuning: inputs.conversationTuning,
    hasGlobalInstructions: inputs.hasGlobalInstructions,
    contextUsage,
    deskMode: inputs.deskMode ?? DEFAULT_DESK_MODE,
    failure: inputs.failure
      ? {
          message: inputs.failure.headline,
          nextAction: inputs.failure.nextAction,
          detail: inputs.failure.reason !== inputs.failure.headline ? inputs.failure.reason : null,
        }
      : null,
  });
  return new ChatSurfaceState({
    transcript,
    composer,
    sessions: inputs.sessions,
    activeSessionID: inputs.activeSessionID,
    sidebarWidthPixels: inputs.sidebarWidthPixels,
    documentPaneWidthPixels: inputs.documentPaneWidthPixels,
    styleTheme: inputs.styleTheme ?? DEFAULT_STYLE_THEME,
    deskMode: inputs.deskMode ?? DEFAULT_DESK_MODE,
  });
}
