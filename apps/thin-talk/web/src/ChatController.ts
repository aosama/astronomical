import type { ExportChoices } from "./export/ExportOptions";
import { ImageModelDirectory } from "./ImageModelDirectory";
import { ImageModelSelection } from "./ImageModelSelection";
import { DaemonClient } from "./DaemonClient";
import type { ChatStreamer } from "./ChatStreamer";
import { SessionBridge } from "./SessionBridge";
import { SessionStore } from "./SessionStore";
import { ChatModelCatalog } from "./ChatModelCatalog";
import { ChatPreferencesStore } from "./ChatPreferencesStore";
import { ConversationLog } from "./ConversationLog";
import { buildChatSurfaceState, ChatSurfaceState } from "./ChatSurfaceState";
import { ChatMessageState } from "./ChatMessageState";
import { ChatFailure } from "./ChatFailure";
import { ChatFailureKind } from "./ChatFailureKind";
import { StallWatchdog } from "./StallWatchdog";
import { ToolStep, ToolStepState } from "./ToolStep";
import { describeLoadFailure } from "./LoadNotice";
import { OtherCopyAnsweredError } from "./OtherCopyAnsweredError";
import type { LoadPhase } from "./LoadNotice";
import { StartUpAttempts } from "./StartUpAttempts";
import type { StartUpOutcome } from "./StartUpAttempts";
import type { CanvasDocument } from "./documents/CanvasDocument";
import type { DocumentStore } from "./documents/DocumentStore";
import type { VoiceChoice } from "./speech/VoiceChoice";
import {
  DEFAULT_CONVERSATION_TUNING,
  resolveReasoningEffort,
  sanitizeCustomInstructions,
  sanitizeTemperature,
} from "./ConversationTuning";
import type { ConversationTuning } from "./ConversationTuning";
import type { MessageAttachment, PendingComposerAttachment } from "./MessageAttachment";
import { persistAndSendPendingAttachments } from "./ChatAttachmentSend";
import { ChatSessionActions } from "./ChatSessionActions";
import { VoiceTurnHookState } from "./speech/VoiceTurnGuidance";
import type { VoiceTurnCallbacks } from "./speech/VoiceTurnGuidance";
import type { StyleTheme } from "./StyleTheme";
import type { DeskMode } from "./DeskMode";

/** Extra time before a stall is reported once tools finish: the next model
 * request may first reload the chat model, which an image tool swaps out, and
 * a large model can take longer than the stall timeout to load. */
const MODEL_RELOAD_GRACE_MILLISECONDS = 120_000;

/**
 * Owns the conversation: asks the turn streamer for each answer, keeps the
 * message history and the session lifecycle, and preserves the user's ask so a
 * failure always offers a recoverable next action. It only publishes state; the
 * daemon handshake and model list come from the client, each turn's wire and
 * agent loop live behind the streamer, and all drawing lives in the views.
 *
 * The surface is a pure function of the published ChatSurfaceState, so this
 * class decides what the conversation looks like and the views decide only how
 * it is drawn.
 */
export class ChatController {
  private readonly client: DaemonClient;
  private readonly streamer: ChatStreamer;
  private readonly bridge: SessionBridge;
  private readonly store: SessionStore;
  private readonly sessionActions: ChatSessionActions;
  private readonly documentStore: DocumentStore | null;
  private readonly log = new ConversationLog();
  private readonly listeners = new Set<(state: ChatSurfaceState) => void>();
  private readonly watchdog: StallWatchdog;
  private readonly preferencesStore: ChatPreferencesStore;
  private readonly catalog: ChatModelCatalog;
  private activeStreamAbort: AbortController | null = null;
  private activeStreamPromise: Promise<void> | null = null;
  private stopRequested = false;
  private stallFailure: ChatFailure | null = null;
  private loadPhase: LoadPhase = "idle";
  private loadFailureMessage = "";
  private readonly startUpAttempts = new StartUpAttempts(() => this.runLoadAttempt());
  private failure: ChatFailure | null = null;
  private isStreaming = false;
  private isPersistingAttachments = false;
  /** Incremented whenever the active conversation changes so async attachment
   * persistence never sends into a newly opened or reset conversation. */
  private sessionGeneration = 0;
  private conversationTuning: ConversationTuning = { ...DEFAULT_CONVERSATION_TUNING };
  /** Tool calls of the current turn that have started and not yet finished. */
  private readonly runningToolCallIDs = new Set<string>();
  /** Turn-scoped voice stream callbacks; never armed by typed sends. */
  private readonly voiceTurnHook = new VoiceTurnHookState();

  /** `imageModelSelection` is shared with the image tool: choosing here is what
   * the next picture is drawn with, and the tool's fresh list of installed
   * models redraws the composer's model panel through it. */
  public constructor(init: {
    client: DaemonClient;
    streamer: ChatStreamer;
    bridge: SessionBridge;
    store: SessionStore;
    imageModelDirectory: ImageModelDirectory;
    imageModelSelection: ImageModelSelection;
    documentStore?: DocumentStore;
  }) {
    this.client = init.client;
    this.streamer = init.streamer;
    this.bridge = init.bridge;
    this.preferencesStore = new ChatPreferencesStore(init.bridge);
    this.catalog = new ChatModelCatalog({
      client: init.client,
      preferencesStore: this.preferencesStore,
      imageModelDirectory: init.imageModelDirectory,
      imageModelSelection: init.imageModelSelection,
      onChange: () => this.publish(),
    });
    this.store = init.store;
    this.sessionActions = new ChatSessionActions({
      store: init.store,
      currentMessages: () => this.log.messages,
      currentGeneration: () => this.sessionGeneration,
      bumpGeneration: () => {
        this.sessionGeneration += 1;
        return this.sessionGeneration;
      },
      settleActiveStream: () => this.settleActiveStream(),
      resetToFreshConversation: () => this.resetToFreshConversation(),
      applyOpenedSession: (document) => this.applyOpenedSession(document),
      surfacePersistenceFailure: (fallbackMessage, error) => this.surfacePersistenceFailure(fallbackMessage, error),
      publish: () => this.publish(),
    });
    this.documentStore = init.documentStore ?? null;
    this.watchdog = new StallWatchdog(this.streamer.stallTimeoutMilliseconds, () => this.handleStall());
  }

  public subscribe(listener: (state: ChatSurfaceState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  // MARK: - Startup

  public async load(): Promise<void> {
    this.loadPhase = "loading";
    this.publish();
    await this.startUpAttempts.attempt();
  }

  /** One start-up attempt, paced by `startUpAttempts`: it reports whether
   * asking the engine again later could help. */
  private async runLoadAttempt(): Promise<StartUpOutcome> {
    const loadedPreferences = await this.preferencesStore.load();
    this.catalog.preferImageModel(loadedPreferences.imageModelID);
    try {
      await this.client.handshake();
      const loadedModels = await this.catalog.loadInitialChatModels();
      this.loadPhase = loadedModels.length === 0 ? "empty" : "ready";
    } catch (error) {
      this.loadPhase = "failed";
      this.loadFailureMessage = describeLoadFailure(error);
      this.publish();
      // Only what can change by itself is asked again: what the network or
      // the engine reported, and another copy holding the address, which the
      // person can quit. An engine whose answer makes no sense will answer
      // the same way every time, so asking again helps nobody.
      return error instanceof ChatFailure || error instanceof OtherCopyAnsweredError
        ? "worth-retrying"
        : "not-worth-retrying";
    }
    try {
      await this.sessionActions.restoreMostRecentSession();
    } catch {
      this.resetToFreshConversation();
    }
    this.publish();
    // Image models and plain model names only decorate the composer, so they
    // are read after chat is ready rather than delaying it.
    void this.refreshImageModels();
    return "started";
  }

  private resetToFreshConversation(): void {
    this.sessionGeneration += 1;
    this.store.startNew();
    this.log.reset();
    this.conversationTuning = { ...DEFAULT_CONVERSATION_TUNING };
    this.documentStore?.loadForSession([]);
    this.failure = null;
  }

  private applyOpenedSession(document: { messages: ChatController["log"]["messages"]; tuning: ConversationTuning; documents: readonly CanvasDocument[] }): void {
    this.sessionGeneration += 1;
    this.log.reset();
    this.log.messages = document.messages;
    this.conversationTuning = { ...document.tuning };
    this.documentStore?.loadForSession(document.documents);
    this.failure = null;
  }

  // MARK: - Sending

  /** Sends a message (with optional image/file attachments). While an answer
   * is still coming, plain text messages are queued instead; messages with
   * attachments persist their files before starting the turn. `onAccepted`
   * runs only once the send has actually been accepted into the active session,
   * so failed or superseded attachment sends never discard the draft. */
  public send(
    draft: string,
    pendingAttachments: readonly PendingComposerAttachment[] = [],
    onAccepted?: () => void,
  ): boolean {
    const trimmed = draft.trim();
    if (
      this.isPersistingAttachments ||
      (trimmed.length === 0 && pendingAttachments.length === 0) ||
      !this.catalog.selectedModelID ||
      this.loadPhase !== "ready"
    ) {
      return false;
    }
    if (pendingAttachments.length > 0) {
      if (this.isStreaming) {
        return false;
      }
      if (pendingAttachments.some((attachment) => attachment.kind === "image") && this.catalog.selectedModel()?.supportsVision !== true) {
        return false;
      }
      void this.persistAndSendWithAttachments(trimmed, pendingAttachments, onAccepted);
      return true;
    }
    if (this.isStreaming) {
      const queuedMessage = this.log.appendQueuedUserTurn(trimmed);
      this.streamer.queueUserMessage(queuedMessage.id, trimmed);
      onAccepted?.();
      this.autosave();
      this.publish();
      return true;
    }
    onAccepted?.();
    this.sendPersistedUserTurn(trimmed, []);
    return true;
  }

  /** Sends a spoken Voice Mode turn with turn-scoped guidance and live
   * assistant text callbacks. Typed `send()` turns never inherit these hooks. */
  public sendVoiceTurn(spokenText: string, callbacks: VoiceTurnCallbacks): boolean {
    const trimmed = spokenText.trim();
    if (
      this.isPersistingAttachments ||
      this.isStreaming ||
      trimmed.length === 0 ||
      !this.catalog.selectedModelID ||
      this.loadPhase !== "ready"
    ) {
      return false;
    }
    this.voiceTurnHook.armForNextTurn(callbacks);
    this.sendPersistedUserTurn(trimmed, []);
    return true;
  }

  private async persistAndSendWithAttachments(
    trimmed: string,
    pendingAttachments: readonly PendingComposerAttachment[],
    onAccepted?: () => void,
  ): Promise<void> {
    await persistAndSendPendingAttachments(
      {
        bridge: this.bridge,
        activeSessionID: () => this.store.activeSessionID(),
        currentGeneration: () => this.sessionGeneration,
        canAcceptPersistedSend: (requiresVision) => this.canAcceptPersistedAttachmentSend(requiresVision),
        setPersisting: (persisting) => { this.isPersistingAttachments = persisting; },
        setFailure: (failure) => { this.failure = failure; },
        sendPersistedTurn: (text, attachments) => this.sendPersistedUserTurn(text, attachments),
        publish: () => this.publish(),
      },
      trimmed,
      pendingAttachments,
      onAccepted,
    );
  }

  private canAcceptPersistedAttachmentSend(requiresVision: boolean): boolean {
    return (
      !this.isStreaming &&
      this.catalog.selectedModelID !== null &&
      (!requiresVision || this.catalog.selectedModel()?.supportsVision === true) &&
      this.loadPhase === "ready"
    );
  }

  private sendPersistedUserTurn(trimmed: string, attachments: MessageAttachment[]): void {
    this.failure = null;
    this.log.appendUserTurn(trimmed, attachments);
    this.beginStreaming();
  }

  /** Retries after a failure, keeping the exact ask the user typed. */
  public retry(): void {
    if (this.isStreaming || this.isPersistingAttachments || !this.catalog.selectedModelID || !this.log.lastUserTurn()) {
      return;
    }
    this.failure = null;
    this.beginStreaming();
  }

  /** Replaces a sent user message with edited text, archiving the previous
   * branch as an alternate and streaming a new answer from that point. */
  public editUserMessage(messageID: string, editedContent: string): void {
    if (this.isStreaming || this.isPersistingAttachments || !this.catalog.selectedModelID || this.loadPhase !== "ready") {
      return;
    }
    if (!this.log.beginEditUserTurn(messageID, editedContent)) {
      return;
    }
    this.failure = null;
    this.beginStreaming();
  }

  /** Switches a branched user or assistant message between saved alternates. */
  public switchAlternate(messageID: string, direction: -1 | 1): void {
    if (this.isStreaming || this.isPersistingAttachments || !this.log.switchAlternate(messageID, direction)) {
      return;
    }
    this.failure = null;
    this.autosave();
    void this.store.saveNow().catch(() => undefined).then(() => this.publish());
    this.publish();
  }

  public async stop(): Promise<void> {
    if (!this.isStreaming || !this.activeStreamAbort) {
      return;
    }
    this.stopRequested = true;
    this.activeStreamAbort.abort();
    await this.activeStreamPromise?.catch(() => undefined);
  }

  public async refreshChatModels(): Promise<void> {
    if (await this.relistChatModels()) {
      this.catalog.refreshDescriptions();
    }
  }

  public async refreshInstalledModels(): Promise<void> {
    if (this.loadPhase === "failed") {
      await this.startUpAttempts.attempt();
      return;
    }
    await Promise.all([this.relistChatModels(), this.refreshImageModels()]);
  }

  private async relistChatModels(): Promise<boolean> {
    if (this.loadPhase === "failed") {
      await this.startUpAttempts.attempt();
      return false;
    }
    if (this.loadPhase !== "ready" && this.loadPhase !== "empty") {
      return false;
    }
    if (!(await this.catalog.relistChatModels())) {
      return false;
    }
    this.loadPhase = this.catalog.models.length === 0 ? "empty" : "ready";
    this.publish();
    return true;
  }

  public async refreshImageModels(): Promise<void> { await this.catalog.refreshImageModels(); }

  // MARK: - Preferences

  public selectModel(modelID: string): void { this.catalog.selectModel(modelID); }

  public async chooseModelFromHost(modelID: string): Promise<void> {
    if (!this.catalog.models.some((model) => model.id === modelID)) {
      await this.refreshChatModels();
    }
    if (this.catalog.models.some((model) => model.id === modelID)) {
      this.catalog.selectModel(modelID);
    }
  }

  public selectImageModel(imageModelID: string): void { this.catalog.selectImageModel(imageModelID); }

  /** Turns tool use on or off for future turns. */
  public setToolsEnabled(toolsEnabled: boolean): void {
    if (this.preferencesStore.setToolsEnabled(toolsEnabled)) this.publish();
  }

  // MARK: - Sessions

  public async newChat(): Promise<void> { await this.sessionActions.newChat(); }
  public async openSession(id: string): Promise<void> { await this.sessionActions.openSession(id); }
  public setSidebarWidth(widthPixels: number | null): void { if (this.preferencesStore.setSidebarWidth(widthPixels)) this.publish(); }
  public setDocumentPaneWidth(widthPixels: number | null): void { if (this.preferencesStore.setDocumentPaneWidth(widthPixels)) this.publish(); }

  public saveDocuments(documents: readonly CanvasDocument[], immediate: boolean): void {
    this.store.stageDocuments(documents);
    if (immediate) {
      void this.store.saveNow().catch(() => undefined).then(() => this.publish());
      return;
    }
    this.store.scheduleSave();
  }

  public get exportChoices(): ExportChoices | null { return this.preferencesStore.current.exportChoices; }
  public setExportChoices(exportChoices: ExportChoices): void { this.preferencesStore.setExportChoices(exportChoices); }
  public get voiceChoice(): VoiceChoice | null { return this.preferencesStore.current.voiceChoice; }
  public setVoiceChoice(voiceChoice: VoiceChoice | null): void { this.preferencesStore.setVoiceChoice(voiceChoice); }
  public get globalInstructions(): string { return this.preferencesStore.current.customInstructions; }
  public setGlobalInstructions(instructions: string): void {
    if (this.preferencesStore.setCustomInstructions(instructions)) {
      this.publish();
    }
  }
  public get styleTheme(): StyleTheme { return this.preferencesStore.current.styleTheme; }
  public setStyleTheme(styleTheme: StyleTheme): void {
    if (this.preferencesStore.setStyleTheme(styleTheme)) {
      this.publish();
    }
  }
  public get deskMode(): DeskMode { return this.preferencesStore.current.deskMode; }
  public setDeskMode(deskMode: DeskMode): void {
    if (this.preferencesStore.setDeskMode(deskMode)) {
      this.publish();
    }
  }

  /** Sets the reasoning effort for this conversation (validated against the active model on send). */
  public setReasoningEffort(effort: string): void {
    const selectedModel = this.catalog.selectedModel();
    if (selectedModel === undefined || !selectedModel.reasoningEfforts.includes(effort)) {
      return;
    }
    this.updateConversationTuning({ ...this.conversationTuning, reasoningEffort: effort });
  }

  /** Sets a per-conversation temperature override, or null to restore the model default. */
  public setConversationTemperature(temperature: number | null): void {
    const cleaned = temperature === null ? null : sanitizeTemperature(temperature);
    this.updateConversationTuning({ ...this.conversationTuning, temperature: cleaned });
  }

  /** Sets per-conversation custom instructions (takes precedence over global instructions). */
  public setConversationInstructions(instructions: string): void {
    const cleaned = sanitizeCustomInstructions(instructions);
    this.updateConversationTuning({ ...this.conversationTuning, customInstructions: cleaned });
  }

  private updateConversationTuning(nextTuning: ConversationTuning): void {
    this.conversationTuning = nextTuning;
    if (this.log.messages.length > 0) {
      this.store.stageTuning(nextTuning);
      this.store.scheduleSave();
    }
    this.publish();
  }

  /** Renames one conversation. A blank or unchanged title keeps the old one,
   * so an accidental Enter on an emptied field never leaves a nameless chat. */
  public async renameSession(id: string, requestedTitle: string): Promise<void> { await this.sessionActions.renameSession(id, requestedTitle); }

  public sessionSummary(id: string): { pinned: boolean; archived: boolean } | null {
    const found = this.store.listSessions().find((session) => session.id === id);
    return found ? { pinned: found.pinned, archived: found.archived } : null;
  }

  public async setSessionPinned(id: string, pinned: boolean): Promise<void> { await this.sessionActions.setSessionPinned(id, pinned); }
  public async setSessionArchived(id: string, archived: boolean): Promise<void> { await this.sessionActions.setSessionArchived(id, archived); }

  /** Deletes one conversation; deleting the open one also clears the screen
   * and starts a fresh conversation, so later turns save to a new file. */
  public async deleteSession(id: string): Promise<void> { await this.sessionActions.deleteSession(id); }

  private surfacePersistenceFailure(fallbackMessage: string, error: unknown): void {
    if (this.failure !== null) {
      return;
    }
    const detail = error instanceof Error && error.message.length > 0 ? error.message : fallbackMessage;
    this.failure = new ChatFailure(ChatFailureKind.UNKNOWN, detail);
  }

  // MARK: - Streaming

  private beginStreaming(): void {
    if (!this.catalog.selectedModelID) {
      return;
    }
    // Open the assistant turn up-front: a visible placeholder prevents stacked
    // user turns from looking unanswered.
    this.log.openAssistantTurn();
    this.startTurn();
  }

  /** Answers the oldest message still queued once a turn ends normally; after
   * a stop or a failure, the queued messages are marked not sent instead, so
   * nothing goes out that the user may no longer want. */
  private continueWithQueuedMessages(turnEndedNormally: boolean): void {
    const queuedMessage = this.log.firstQueuedUserTurn();
    if (queuedMessage == null) {
      return;
    }
    if (!turnEndedNormally || !this.catalog.selectedModelID) {
      this.log.markQueuedTurnsNotSent();
      return;
    }
    this.log.beginAnsweringQueuedTurn(queuedMessage.id);
    this.startTurn();
    // The rest go to the new turn at once, oldest first, so they are answered
    // in the order they were sent rather than behind anything sent later.
    for (const laterQueuedMessage of this.log.messages.filter((message) => message.state === ChatMessageState.QUEUED)) {
      this.streamer.queueUserMessage(laterQueuedMessage.id, laterQueuedMessage.content);
    }
  }

  /** Starts streaming into the assistant turn the log has already opened. */
  private startTurn(): void {
    const modelID = this.catalog.selectedModelID;
    if (!modelID) {
      return;
    }
    this.isStreaming = true;
    this.stopRequested = false;
    this.stallFailure = null;
    this.autosave();
    this.publish();
    this.runningToolCallIDs.clear();
    this.watchdog.start();
    const streamAbort = new AbortController();
    this.activeStreamAbort = streamAbort;
    this.activeStreamPromise = this.runStream(streamAbort, modelID);
  }

  private async runStream(
    streamAbort: AbortController,
    modelID: string,
  ): Promise<void> {
    const activeVoiceTurn = this.voiceTurnHook.activatePending();
    try {
      const activeModel = this.catalog.selectedModel();
      await this.streamer.streamChat({
        modelID,
        conversationID: this.store.activeSessionID(),
        messages: this.log.requestMessages(),
        toolsEnabled: this.preferencesStore.current.toolsEnabled,
        modelSupportsToolCalls: activeModel?.supportsToolCalls === true,
        modelAcceptsImages: activeModel?.supportsVision === true,
        contextWindowTokens: activeModel?.contextWindowTokens ?? null,
        reasoningEffort: resolveReasoningEffort(activeModel, this.conversationTuning.reasoningEffort),
        temperature: this.conversationTuning.temperature,
        globalInstructions: this.preferencesStore.current.customInstructions,
        conversationInstructions: this.conversationTuning.customInstructions,
        turnInstructions: activeVoiceTurn?.turnInstructions,
        onText: (delta) => {
          this.ingestDelta(delta, (text) => this.log.applyTextDelta(text));
          this.voiceTurnHook.forwardAssistantText(delta);
        },
        onReasoning: (delta) => this.ingestDelta(delta, (text) => this.log.applyReasoningDelta(text)),
        onToolStep: (toolStep) => this.ingestToolStep(toolStep),
        onQueuedMessageAnswered: (queuedMessageID) => this.ingestQueuedMessageAnswer(queuedMessageID),
        onActivity: () => this.watchdog.activity(),
        onMetrics: (metrics) => this.log.setAssistantMetrics(metrics),
        signal: streamAbort.signal,
      });
      this.watchdog.stop();
      if (this.stallFailure) {
        this.failure = this.stallFailure;
        this.stallFailure = null;
        this.log.markAssistantTurn(ChatMessageState.FAILED);
      } else if (this.stopRequested) {
        this.log.markAssistantTurn(ChatMessageState.STOPPED);
      } else {
        this.log.markAssistantTurn(ChatMessageState.COMPLETE);
      }
    } catch (error) {
      this.watchdog.stop();
      this.failure =
        error instanceof ChatFailure
          ? error
          : new ChatFailure(ChatFailureKind.UNKNOWN, error instanceof Error ? error.message : String(error));
      this.log.markAssistantTurn(ChatMessageState.FAILED);
    } finally {
      const turnEndedNormally = !this.stopRequested && this.failure == null;
      this.log.removeEmptyAssistantTurn();
      this.isStreaming = false;
      this.log.assistantMessageID = null;
      this.activeStreamAbort = null;
      this.activeStreamPromise = null;
      this.voiceTurnHook.settleActive(turnEndedNormally);
      this.continueWithQueuedMessages(turnEndedNormally);
      this.autosave();
      void this.store
        .saveNow()
        .catch((saveError: unknown) => {
          this.surfacePersistenceFailure("Could not save conversation.", saveError);
        })
        .then(() => this.publish());
      this.publish();
    }
  }

  /** The running turn started on a queued message: the current answer is
   * finished and a new one opens under that message. */
  private ingestQueuedMessageAnswer(queuedMessageID: string): void {
    this.watchdog.activity();
    this.voiceTurnHook.settleActive(true);
    // The runner only reports ids it was handed for messages still queued,
    // so this always opens a new answer.
    this.log.beginAnsweringQueuedTurn(queuedMessageID);
    this.autosave();
    this.publish();
  }

  /** A tool step counts as activity, and stall detection pauses while any
   * tool runs (image generation can take longer than the stall timeout); the
   * row shows the moment the call starts. */
  private ingestToolStep(toolStep: ToolStep): void {
    this.watchdog.activity();
    if (toolStep.state === ToolStepState.RUNNING) {
      this.runningToolCallIDs.add(toolStep.toolCallID);
      this.watchdog.pause();
    } else if (this.runningToolCallIDs.delete(toolStep.toolCallID) && this.runningToolCallIDs.size === 0) {
      this.watchdog.resume(MODEL_RELOAD_GRACE_MILLISECONDS);
    }
    this.log.applyToolStep(toolStep);
    this.autosave();
    this.publish();
  }

  /** Keeps the stall watchdog alive while `/v1/status` reports an active load. */
  public noteModelLoadingActivity(): void {
    if (this.isStreaming) {
      this.watchdog.activity();
    }
  }

  private ingestDelta(delta: string, apply: (text: string) => void): void {
    this.watchdog.activity();
    apply(delta);
    this.autosave();
    this.publish();
  }

  /** A stall has no backend marker, so the watchdog aborts the stream and the
   * run records the stall as the turn's failure. */
  private handleStall(): void {
    if (!this.isStreaming || !this.activeStreamAbort) {
      return;
    }
    this.stallFailure = new ChatFailure(ChatFailureKind.STALL);
    this.activeStreamAbort.abort();
  }

  /** Aborts an in-flight stream and waits for its bookkeeping to finish, so a
   * session switch never races the stream's final save. */
  private async settleActiveStream(): Promise<void> {
    if (!this.activeStreamAbort) {
      return;
    }
    this.stopRequested = true;
    this.activeStreamAbort.abort();
    await this.activeStreamPromise?.catch(() => undefined);
  }

  private autosave(): void {
    this.store.stageMessages(this.log.messages);
    this.store.stageTuning(this.conversationTuning);
    this.store.scheduleSave();
  }

  // MARK: - Surface state

  private publish(): void {
    const state = buildChatSurfaceState({
      messages: this.log.messages,
      isStreaming: this.isStreaming,
      isPersistingAttachments: this.isPersistingAttachments,
      assistantMessageID: this.log.assistantMessageID,
      loadPhase: this.loadPhase,
      loadFailureMessage: this.loadFailureMessage,
      models: this.catalog.models,
      selectedModel: this.catalog.selectedModel(),
      selectedModelID: this.catalog.selectedModelID,
      toolsEnabled: this.preferencesStore.current.toolsEnabled,
      imageModels: this.catalog.imageModels,
      selectedImageModelID: this.catalog.selectedImageModelID(),
      modelDescriptions: this.catalog.descriptions,
      failure: this.failure,
      sessions: this.store.listSessions(),
      activeSessionID: this.store.activeSessionID(),
      sidebarWidthPixels: this.preferencesStore.current.sidebarWidthPixels,
      documentPaneWidthPixels: this.preferencesStore.current.documentPaneWidthPixels,
      conversationTuning: this.conversationTuning,
      hasGlobalInstructions: this.preferencesStore.current.customInstructions.length > 0,
      styleTheme: this.preferencesStore.current.styleTheme,
      deskMode: this.preferencesStore.current.deskMode,
    });
    this.listeners.forEach((listener) => listener(state));
  }
}
