import { ChatFailure } from "./ChatFailure";
import { ChatFailureKind } from "./ChatFailureKind";
import type { ChatModelCatalog } from "../models/ChatModelCatalog";
import { ChatMessageState } from "./ChatMessageState";
import type { ChatPreferencesStore } from "./ChatPreferencesStore";
import type { ChatStreamer } from "./ChatStreamer";
import type { ConversationLog } from "./ConversationLog";
import { resolveReasoningEffort } from "./ConversationTuning";
import type { ConversationTuning } from "./ConversationTuning";
import type { SessionStore } from "./SessionStore";
import { StallWatchdog } from "./StallWatchdog";
import { ToolStep, ToolStepState } from "../agent/ToolStep";
import type { VoiceTurnHookState } from "../speech/VoiceTurnGuidance";

/** Extra time before a stall is reported once tools finish: the next model
 * request may first reload the chat model, which an image tool swaps out, and
 * a large model can take longer than the stall timeout to load. */
const MODEL_RELOAD_GRACE_MILLISECONDS = 120_000;

export interface ChatTurnStreamDependencies {
  readonly streamer: ChatStreamer;
  readonly catalog: ChatModelCatalog;
  readonly preferencesStore: ChatPreferencesStore;
  readonly store: SessionStore;
  readonly log: ConversationLog;
  readonly voiceTurnHook: VoiceTurnHookState;
  readonly currentTuning: () => ConversationTuning;
  readonly currentFailure: () => ChatFailure | null;
  readonly setFailure: (failure: ChatFailure | null) => void;
  readonly surfacePersistenceFailure: (fallbackMessage: string, error: unknown) => void;
  readonly autosave: () => void;
  readonly publish: () => void;
}

/**
 * Coordinates one active assistant turn stream: abort signal, stall watchdog,
 * tool-step pause/resume grace window, voice-mode turn callbacks, and queued
 * user-message continuation.
 */
export class ChatTurnStreamCoordinator {
  private readonly dependencies: ChatTurnStreamDependencies;
  private readonly watchdog: StallWatchdog;
  private readonly runningToolCallIDs = new Set<string>();
  private activeStreamAbort: AbortController | null = null;
  private activeStreamPromise: Promise<void> | null = null;
  private stopRequested = false;
  private stallFailure: ChatFailure | null = null;
  public isStreaming = false;

  public constructor(dependencies: ChatTurnStreamDependencies) {
    this.dependencies = dependencies;
    this.watchdog = new StallWatchdog(dependencies.streamer.stallTimeoutMilliseconds, () => this.handleStall());
  }

  public beginStreaming(): void {
    if (!this.dependencies.catalog.selectedModelID) {
      return;
    }
    // Open the assistant turn up-front: a visible placeholder prevents stacked
    // user turns from looking unanswered.
    this.dependencies.log.openAssistantTurn();
    this.startTurn();
  }

  public async stop(): Promise<void> {
    if (!this.isStreaming || !this.activeStreamAbort) {
      return;
    }
    this.stopRequested = true;
    this.activeStreamAbort.abort();
    await this.activeStreamPromise?.catch(() => undefined);
  }

  /** Aborts an in-flight stream and waits for its bookkeeping to finish, so a
   * session switch never races the stream's final save. */
  public async settleActiveStream(): Promise<void> {
    if (!this.activeStreamAbort) {
      return;
    }
    this.stopRequested = true;
    this.activeStreamAbort.abort();
    await this.activeStreamPromise?.catch(() => undefined);
  }

  /** Keeps the stall watchdog alive while `/v1/status` reports an active load. */
  public noteModelLoadingActivity(): void {
    if (this.isStreaming) {
      this.watchdog.activity();
    }
  }

  private startTurn(): void {
    const modelID = this.dependencies.catalog.selectedModelID;
    if (!modelID) {
      return;
    }
    this.isStreaming = true;
    this.stopRequested = false;
    this.stallFailure = null;
    this.dependencies.autosave();
    this.dependencies.publish();
    this.runningToolCallIDs.clear();
    this.watchdog.start();
    const streamAbort = new AbortController();
    this.activeStreamAbort = streamAbort;
    this.activeStreamPromise = this.runStream(streamAbort, modelID);
  }

  private async runStream(streamAbort: AbortController, modelID: string): Promise<void> {
    const activeVoiceTurn = this.dependencies.voiceTurnHook.activatePending();
    try {
      await this.invokeChatStreamer(streamAbort, modelID, activeVoiceTurn?.turnInstructions);
      this.watchdog.stop();
      this.markFinishedTurnState();
    } catch (error) {
      this.watchdog.stop();
      this.dependencies.setFailure(
        error instanceof ChatFailure
          ? error
          : new ChatFailure(ChatFailureKind.UNKNOWN, error instanceof Error ? error.message : String(error)),
      );
      this.dependencies.log.markAssistantTurn(ChatMessageState.FAILED);
    } finally {
      this.finalizeTurnBookkeeping();
    }
  }

  private async invokeChatStreamer(
    streamAbort: AbortController,
    modelID: string,
    turnInstructions: string | undefined,
  ): Promise<void> {
    const activeModel = this.dependencies.catalog.selectedModel();
    const tuning = this.dependencies.currentTuning();
    await this.dependencies.streamer.streamChat({
      modelID,
      conversationID: this.dependencies.store.activeSessionID(),
      messages: this.dependencies.log.requestMessages(),
      toolsEnabled: this.dependencies.preferencesStore.current.toolsEnabled,
      modelSupportsToolCalls: activeModel?.supportsToolCalls === true,
      modelAcceptsImages: activeModel?.supportsVision === true,
      contextWindowTokens: activeModel?.contextWindowTokens ?? null,
      reasoningEffort: resolveReasoningEffort(activeModel, tuning.reasoningEffort),
      temperature: tuning.temperature,
      globalInstructions: this.dependencies.preferencesStore.current.customInstructions,
      conversationInstructions: tuning.customInstructions,
      turnInstructions,
      onText: (delta) => {
        this.ingestDelta(delta, (text) => this.dependencies.log.applyTextDelta(text));
        this.dependencies.voiceTurnHook.forwardAssistantText(delta);
      },
      onReasoning: (delta) => this.ingestDelta(delta, (text) => this.dependencies.log.applyReasoningDelta(text)),
      onToolStep: (toolStep) => this.ingestToolStep(toolStep),
      onQueuedMessageAnswered: (queuedMessageID) => this.ingestQueuedMessageAnswer(queuedMessageID),
      onActivity: () => this.watchdog.activity(),
      onMetrics: (metrics) => this.dependencies.log.setAssistantMetrics(metrics),
      signal: streamAbort.signal,
    });
  }

  private markFinishedTurnState(): void {
    if (this.stallFailure) {
      this.dependencies.setFailure(this.stallFailure);
      this.stallFailure = null;
      this.dependencies.log.markAssistantTurn(ChatMessageState.FAILED);
    } else if (this.stopRequested) {
      this.dependencies.log.markAssistantTurn(ChatMessageState.STOPPED);
    } else {
      this.dependencies.log.markAssistantTurn(ChatMessageState.COMPLETE);
    }
  }

  private finalizeTurnBookkeeping(): void {
    const turnEndedNormally = !this.stopRequested && this.dependencies.currentFailure() == null;
    this.dependencies.log.removeEmptyAssistantTurn();
    this.isStreaming = false;
    this.dependencies.log.assistantMessageID = null;
    this.activeStreamAbort = null;
    this.activeStreamPromise = null;
    this.dependencies.voiceTurnHook.settleActive(turnEndedNormally);
    this.continueWithQueuedMessages(turnEndedNormally);
    this.dependencies.autosave();
    void this.dependencies.store
      .saveNow()
      .catch((saveError: unknown) => {
        this.dependencies.surfacePersistenceFailure("Could not save conversation.", saveError);
      })
      .then(() => this.dependencies.publish());
    this.dependencies.publish();
  }

  /** Answers the oldest message still queued once a turn ends normally; after
   * a stop or a failure, the queued messages are marked not sent instead, so
   * nothing goes out that the user may no longer want. */
  private continueWithQueuedMessages(turnEndedNormally: boolean): void {
    const queuedMessage = this.dependencies.log.firstQueuedUserTurn();
    if (queuedMessage == null) {
      return;
    }
    if (!turnEndedNormally || !this.dependencies.catalog.selectedModelID) {
      this.dependencies.log.markQueuedTurnsNotSent();
      return;
    }
    this.dependencies.log.beginAnsweringQueuedTurn(queuedMessage.id);
    this.startTurn();
    for (const laterQueuedMessage of this.dependencies.log.messages.filter(
      (message) => message.state === ChatMessageState.QUEUED,
    )) {
      this.dependencies.streamer.queueUserMessage(laterQueuedMessage.id, laterQueuedMessage.content);
    }
  }

  private ingestQueuedMessageAnswer(queuedMessageID: string): void {
    this.watchdog.activity();
    this.dependencies.voiceTurnHook.settleActive(true);
    this.dependencies.log.beginAnsweringQueuedTurn(queuedMessageID);
    this.dependencies.autosave();
    this.dependencies.publish();
  }

  private ingestToolStep(toolStep: ToolStep): void {
    this.watchdog.activity();
    if (toolStep.state === ToolStepState.RUNNING) {
      this.runningToolCallIDs.add(toolStep.toolCallID);
      this.watchdog.pause();
    } else if (this.runningToolCallIDs.delete(toolStep.toolCallID) && this.runningToolCallIDs.size === 0) {
      this.watchdog.resume(MODEL_RELOAD_GRACE_MILLISECONDS);
    }
    this.dependencies.log.applyToolStep(toolStep);
    this.dependencies.autosave();
    this.dependencies.publish();
  }

  private ingestDelta(delta: string, apply: (text: string) => void): void {
    this.watchdog.activity();
    apply(delta);
    this.dependencies.autosave();
    this.dependencies.publish();
  }

  private handleStall(): void {
    if (!this.isStreaming || !this.activeStreamAbort) {
      return;
    }
    this.stallFailure = new ChatFailure(ChatFailureKind.STALL);
    this.activeStreamAbort.abort();
  }
}
