import type { ConversationMenuChoice } from "./ConversationMenuChoice";
import type { ImageForModel } from "./ConversationTool";
import { SessionBridgeOp } from "./SessionBridgeOp";
import { SessionBridgeRequest } from "./SessionBridgeRequest";
import { SessionBridgeError, SessionBridgeTimeoutError } from "./SessionBridgeError";
import { SessionDocument } from "./SessionDocument";
import { SessionSummary } from "./SessionSummary";
import { SessionPreferences } from "./SessionPreferences";
import { parseConversationSkill } from "./ConversationSkill";
import { isGeneratedImageName } from "./ToolStep";
import type { CanvasSnapshotResult, ExportSaveOutcome, ExportSaveRequest, RenderedExportPreview } from "./export/ExportEnvironment";

/** Result of storing a generated image on the host. */
export interface StoredGeneratedImage {
  readonly imageName: string;
  /** Real file path on disk in non-sandboxed builds so the agent never has to
   * search the filesystem for an image it just generated; null when sandboxed. */
  readonly filePath: string | null;
}

interface PendingSessionCall {
  resolve: (payload: unknown) => void;
  reject: (error: Error) => void;
  timer: number;
}

/** How long a session call may run before the page gives up on the host. */
const CALL_TIMEOUT_MILLISECONDS = 10_000;
/** Storing a generated image carries megabytes of base64 across the bridge
 * and through a decode and a file write, so it gets more time than a session
 * file: giving up early would report a failed image the host still saves. */
const STORE_IMAGE_TIMEOUT_MILLISECONDS = 30_000;
/** Calls that wait for the user (an approval sheet, an open panel) can take
 * as long as the user takes; this only stops a call the host never answers
 * from waiting forever. */
const USER_CHOICE_TIMEOUT_MILLISECONDS = 10 * 60_000;
/** A work folder tool may wait for the person and then run a command to its
 * time limit, so it gets longer than a choice alone. */
const WORK_FOLDER_TOOL_TIMEOUT_MILLISECONDS = 20 * 60_000;

/** How one use of a host tool ended (see HostToolOutcome in Swift).
 * "unavailable" means the user was never asked; "refused" means they said no. */
export type HostToolUse =
  | { readonly outcome: "approved" }
  | { readonly outcome: "refused" | "cancelled" }
  | { readonly outcome: "unavailable"; readonly reason: string };

export type DictationStartResult =
  | { readonly outcome: "started" }
  | { readonly outcome: "permissionDenied" }
  | { readonly outcome: "unavailable"; readonly reason: string };

export type DictationStopResult =
  | {
      readonly outcome: "recorded";
      readonly audioBase64: string;
      readonly mimeType: string;
      readonly durationMs: number;
    }
  | { readonly outcome: "empty" };

export type VoiceSessionEvent =
  | { readonly type: "level"; readonly level: number }
  | { readonly type: "speechStarted" }
  | { readonly type: "bargeIn" }
  | {
      readonly type: "utterance";
      readonly audioBase64: string;
      readonly mimeType: string;
      readonly durationMilliseconds: number;
    }
  | { readonly type: "ended"; readonly reason: string };

/**
 * The typed client side of the session file bridge. Every durable read and write
 * goes through here as a promise: the page posts a `sessionCall` to the host and
 * the host answers by invoking `window.__thintalkBridge.resolve/reject` with the
 * call id. Installing that resolver is this class's contract with the host, so
 * it happens at construction.
 */
export class SessionBridge {
  private readonly post: (request: SessionBridgeRequest) => void;
  /** How long an ordinary call waits for the host before it is given up. */
  private readonly callTimeoutMilliseconds: number;
  private readonly pendingCalls = new Map<string, PendingSessionCall>();
  private readonly voiceEventListeners = new Set<(event: VoiceSessionEvent) => void>();
  private nextCallNumber = 0;
  private readonly pageInstanceTag = Math.random().toString(36).slice(2, 10);

  public constructor(post: (request: SessionBridgeRequest) => void, callTimeoutMilliseconds: number = CALL_TIMEOUT_MILLISECONDS) {
    this.post = post;
    this.callTimeoutMilliseconds = callTimeoutMilliseconds;
    window.__thintalkBridge = {
      resolve: (callId: string, payload: unknown) => this.resolveCall(callId, payload),
      reject: (callId: string, message: string) => this.rejectCall(callId, message),
    };
    window.__thintalkVoiceEvents = (rawEvent: unknown) => this.dispatchVoiceEvent(rawEvent);
  }

  /** Subscribes to live host-pushed Voice Mode events (`level`, `speechStarted`, `bargeIn`, `utterance`, `ended`). */
  public subscribeVoiceEvents(listener: (event: VoiceSessionEvent) => void): () => void {
    this.voiceEventListeners.add(listener);
    return () => {
      this.voiceEventListeners.delete(listener);
    };
  }

  public list(): Promise<SessionSummary[]> {
    return this.call(SessionBridgeOp.LIST, null).then((payload) =>
      SessionBridge.summariesFromPlain(payload),
    );
  }

  /** Loads one session, or null when the host has no file under that id. */
  public load(id: string): Promise<SessionDocument | null> {
    return this.call(SessionBridgeOp.LOAD, { id }).then((payload) =>
      payload === null ? null : SessionDocument.fromPlain(payload),
    );
  }

  public save(document: SessionDocument): Promise<void> {
    return this.call(SessionBridgeOp.SAVE, document.toPlain()).then(() => undefined);
  }

  public delete(id: string): Promise<void> {
    return this.call(SessionBridgeOp.DELETE, { id }).then(() => undefined);
  }

  public rename(id: string, title: string): Promise<void> {
    return this.call(SessionBridgeOp.RENAME, { id, title }).then(() => undefined);
  }

  public loadPrefs(): Promise<SessionPreferences> {
    return this.call(SessionBridgeOp.LOAD_PREFS, null).then((payload) =>
      SessionPreferences.fromPlain(payload),
    );
  }

  public savePrefs(preferences: SessionPreferences): Promise<void> {
    return this.call(SessionBridgeOp.SAVE_PREFS, preferences.toPlain()).then(() => undefined);
  }

  /** Astro's saved profile as stored, or null before the first save; the
   * astro module reads it, so the bridge stays free of Astro's rules. */
  public loadAstroProfile(): Promise<unknown> {
    return this.call(SessionBridgeOp.LOAD_ASTRO_PROFILE, null);
  }

  public saveAstroProfile(plainProfile: Record<string, unknown>): Promise<void> {
    return this.call(SessionBridgeOp.SAVE_ASTRO_PROFILE, plainProfile).then(() => undefined);
  }

  /** Hands a generated image (base64 PNG or JPEG) to the host to keep, and
   * returns the stored name (plus the file path when running unsandboxed). */
  public storeGeneratedImage(base64Image: string): Promise<StoredGeneratedImage> {
    return this.call(SessionBridgeOp.STORE_GENERATED_IMAGE, { base64: base64Image }, STORE_IMAGE_TIMEOUT_MILLISECONDS).then(
      (payload) => {
        const record = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>) : null;
        const imageName = record?.["imageName"];
        // A name the transcript would refuse to show must fail the tool here,
        // or the model is told the image was shown when it was not.
        if (typeof imageName !== "string" || !isGeneratedImageName(imageName)) {
          throw new Error("the host did not return a usable stored image name");
        }
        const rawPath = record?.["filePath"];
        const filePath = typeof rawPath === "string" && rawPath.length > 0 ? rawPath : null;
        return { imageName, filePath };
      },
    );
  }

  /** One use of a host tool: the approval sheet and, for the file tools, the
   * open panel, run by the host as a single call so the page cannot reach a
   * panel without the sheet. Stopping the turn cancels it on the host too,
   * which closes the sheet or panel. */
  public async useHostTool(toolName: string, conversationID: string, signal: AbortSignal): Promise<HostToolUse> {
    const hostAnswer = await this.cancellableCall(
      SessionBridgeOp.USE_HOST_TOOL,
      { toolName, conversationID },
      USER_CHOICE_TIMEOUT_MILLISECONDS,
      signal,
    );
    return SessionBridge.hostToolUseFromPlain(hostAnswer);
  }

  /** Asks the host to connect a coding tool or undo that. The host works out
   * the change, shows it to the person and writes it only on their yes; the
   * answer is the host's plain record of how it ended. */
  public async connectCodingTool(toolName: string, action: "connect" | "undo" | "check", signal: AbortSignal): Promise<Record<string, string>> {
    const hostAnswer = await this.cancellableCall(SessionBridgeOp.CONNECT_CODING_TOOL, { toolName, action }, USER_CHOICE_TIMEOUT_MILLISECONDS, signal);
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** One use of a work folder tool, as the host's plain record of how it
   * ended. Stopping the turn closes the host's sheet and ends its command. */
  public async useWorkFolderTool(
    toolName: string,
    toolArguments: Record<string, unknown>,
    conversationID: string,
    signal: AbortSignal,
  ): Promise<Record<string, string>> {
    const hostAnswer = await this.cancellableCall(
      SessionBridgeOp.USE_WORK_FOLDER_TOOL,
      { toolName, arguments: toolArguments, conversationID },
      WORK_FOLDER_TOOL_TIMEOUT_MILLISECONDS,
      signal,
    );
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** One use of an embedded-browser tool in the native side pane. Stopping the
   * turn cancels the active navigation. */
  public async useBrowserTool(
    toolName: string,
    toolArguments: Record<string, unknown>,
    conversationID: string,
    signal: AbortSignal,
  ): Promise<Record<string, string>> {
    const hostAnswer = await this.cancellableCall(
      SessionBridgeOp.USE_BROWSER_TOOL,
      { toolName, arguments: toolArguments, conversationID },
      USER_CHOICE_TIMEOUT_MILLISECONDS,
      signal,
    );
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** Shows or hides the native side browser pane without wiping its session. */
  public setBrowserPaneOpen(isOpen: boolean): Promise<void> {
    return this.call(SessionBridgeOp.SET_BROWSER_PANE_OPEN, { isOpen }).then(() => undefined);
  }

  /** Registers an HTML/SVG artifact with the isolated `thintalk-artifact://`
   * scheme handler and returns its token URL (retained until evicted from the
   * bounded cache so reloads work). */
  public async renderArtifact(content: string, kind: "html" | "svg"): Promise<string> {
    const payload = await this.call(SessionBridgeOp.RENDER_ARTIFACT, { content, kind });
    const fields = SessionBridge.textFieldsOf(payload);
    return fields["url"] ?? "";
  }

  /** Fetches a YouTube video's public caption transcript via the native host. */
  public async getYouTubeTranscript(toolArguments: Record<string, unknown>, signal: AbortSignal): Promise<Record<string, string>> {
    const hostAnswer = await this.cancellableCall(
      SessionBridgeOp.GET_YOUTUBE_TRANSCRIPT,
      { arguments: toolArguments },
      USER_CHOICE_TIMEOUT_MILLISECONDS,
      signal,
    );
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** The folder a conversation works in, as the page may know it. */
  public async workFolderState(conversationID: string): Promise<Record<string, string>> {
    return SessionBridge.textFieldsOf(await this.call(SessionBridgeOp.WORK_FOLDER_STATE, { conversationID }));
  }

  /** Shows the host's folder menu and answers with the folder afterwards.
   * It waits for a person, so it gets the user-choice timeout. */
  public async showWorkFolderMenu(conversationID: string): Promise<Record<string, string>> {
    return SessionBridge.textFieldsOf(await this.call(SessionBridgeOp.SHOW_WORK_FOLDER_MENU, { conversationID }, USER_CHOICE_TIMEOUT_MILLISECONDS));
  }

  /** Shows the host's open panel and hands the picked file over to the
   * conversation. The answer's `outcome` is `chosen` with the file's `path`
   * (shortened with `~`), `nothingChosen`, `cancelled` once `signal` stops
   * it, or `unavailable` with a `reason`. It waits for a person, so it gets
   * the user-choice timeout. */
  public async chooseFileToHandOver(conversationID: string, kind: "file" | "picture", signal?: AbortSignal): Promise<Record<string, string>> {
    const payload = { conversationID, kind };
    const hostAnswer = signal === undefined
      ? await this.call(SessionBridgeOp.CHOOSE_FILE_TO_HAND_OVER, payload, USER_CHOICE_TIMEOUT_MILLISECONDS)
      : await this.cancellableCall(SessionBridgeOp.CHOOSE_FILE_TO_HAND_OVER, payload, USER_CHOICE_TIMEOUT_MILLISECONDS, signal);
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** A host answer's text fields; anything else in it is dropped. */
  private static textFieldsOf(hostAnswer: unknown): Record<string, string> {
    const textFields: Record<string, string> = {};
    for (const [fieldName, fieldValue] of Object.entries(typeof hostAnswer === "object" && hostAnswer !== null ? hostAnswer : {})) {
      if (typeof fieldValue === "string") {
        textFields[fieldName] = fieldValue;
      }
    }
    return textFields;
  }

  private static hostToolUseFromPlain(hostAnswer: unknown): HostToolUse {
    const record = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    switch (record["outcome"]) {
      case "approved":
      case "refused":
      case "cancelled":
        return { outcome: record["outcome"] };
      case "unavailable":
        return { outcome: "unavailable", reason: typeof record["reason"] === "string" ? record["reason"] : "unknown" };
      default:
        throw new Error("the host returned an unknown tool outcome");
    }
  }

  /** Shows the native right-click menu for one sidebar conversation and
   * returns what the user picked; a delete has already been confirmed. The
   * menu waits for a person, so it gets the user-choice timeout. */
  public async showConversationMenu(
    conversationID: string,
    state?: { pinned?: boolean; archived?: boolean },
  ): Promise<ConversationMenuChoice> {
    const payload = {
      conversationID,
      ...(state?.pinned === true ? { pinned: true } : {}),
      ...(state?.archived === true ? { archived: true } : {}),
    };
    const hostAnswer = await this.call(SessionBridgeOp.SHOW_CONVERSATION_MENU, payload, USER_CHOICE_TIMEOUT_MILLISECONDS);
    const menuChoice = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>)["choice"] : null;
    if (
      menuChoice === "pin" ||
      menuChoice === "unpin" ||
      menuChoice === "archive" ||
      menuChoice === "unarchive" ||
      menuChoice === "rename" ||
      menuChoice === "export" ||
      menuChoice === "delete"
    ) {
      return menuChoice;
    }
    return "dismissed";
  }

  /** Hands an exported file to the host, which asks where to save it and,
   * for a PDF, prints the page there. It waits for a person, so it gets the
   * user-choice timeout. The answer is the saved file's name, never its path. */
  public async saveExport(saveRequest: ExportSaveRequest): Promise<ExportSaveOutcome> {
    const hostAnswer = await this.call(SessionBridgeOp.SAVE_EXPORT, { ...saveRequest }, USER_CHOICE_TIMEOUT_MILLISECONDS);
    const answerRecord = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    if (answerRecord["outcome"] === "saved" && typeof answerRecord["fileName"] === "string") {
      return { outcome: "saved", fileName: answerRecord["fileName"] };
    }
    if (answerRecord["outcome"] === "cancelled") {
      return { outcome: "cancelled" };
    }
    throw new Error("the host returned an unknown save outcome");
  }

  /** Opens the native macOS Print sheet (with live print preview) for a PDF
   * export request at its chosen paper size. */
  public async printExport(printRequest: ExportSaveRequest): Promise<"printed" | "cancelled"> {
    const hostAnswer = await this.call(SessionBridgeOp.PRINT_EXPORT, { ...printRequest }, USER_CHOICE_TIMEOUT_MILLISECONDS);
    const answerRecord = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    if (answerRecord["outcome"] === "printed") {
      return "printed";
    }
    if (answerRecord["outcome"] === "cancelled") {
      return "cancelled";
    }
    throw new Error("the host returned an unknown print outcome");
  }

  /** Renders a PDF export into discrete page images via native PDFKit so the
   * export preview shows the exact printed pages and page breaks. Pass a 1-based
   * `page` to rasterize only that page while still receiving the total count. */
  public async renderExportPreview(previewRequest: ExportSaveRequest, page?: number): Promise<RenderedExportPreview | null> {
    const payload = page !== undefined ? { ...previewRequest, page } : { ...previewRequest };
    const hostAnswer = await this.call(SessionBridgeOp.RENDER_EXPORT_PREVIEW, payload, STORE_IMAGE_TIMEOUT_MILLISECONDS);
    if (hostAnswer === null || typeof hostAnswer !== "object") {
      return null;
    }
    const answerRecord = hostAnswer as Record<string, unknown>;
    const pageCount = answerRecord["pageCount"];
    const pages = answerRecord["pages"];
    if (typeof pageCount !== "number" || !Array.isArray(pages) || !pages.every((entry) => typeof entry === "string")) {
      return null;
    }
    const rawPageLabels = answerRecord["pageLabels"];
    const pageLabels =
      Array.isArray(rawPageLabels) && rawPageLabels.every((entry) => typeof entry === "string")
        ? rawPageLabels
        : undefined;
    const rawBookletSummary = answerRecord["bookletSummary"];
    const bookletSummary =
      typeof rawBookletSummary === "object" && rawBookletSummary !== null && !Array.isArray(rawBookletSummary)
        ? (rawBookletSummary as RenderedExportPreview["bookletSummary"])
        : undefined;
    return {
      pageCount,
      pages,
      ...(pageLabels !== undefined ? { pageLabels } : {}),
      ...(bookletSummary !== undefined ? { bookletSummary } : {}),
    };
  }

  /** Captures a raster JPEG snapshot of a visible rect (DOM top-left points)
   * inside the native web view so the agent can visually inspect rendered UI. */
  public async captureCanvasRect(rect: {
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
    readonly maxWidthPixels?: number;
  }): Promise<CanvasSnapshotResult | null> {
    const hostAnswer = await this.call(SessionBridgeOp.CAPTURE_CANVAS_RECT, { ...rect }, STORE_IMAGE_TIMEOUT_MILLISECONDS);
    if (hostAnswer === null || typeof hostAnswer !== "object") {
      return null;
    }
    const snapshotRecord = hostAnswer as Record<string, unknown>;
    const base64 = snapshotRecord["base64"];
    const mimeType = snapshotRecord["mimeType"];
    const width = snapshotRecord["width"];
    const height = snapshotRecord["height"];
    if (typeof base64 !== "string" || typeof mimeType !== "string" || typeof width !== "number" || typeof height !== "number") {
      return null;
    }
    return { base64, mimeType, width, height };
  }

  /** Reads a generated image back, so a model that can see is shown it again
   * on a later turn. Null when the image is gone or its name is not one the
   * app stores. */
  public async loadGeneratedImage(imageName: string): Promise<ImageForModel | null> {
    if (!isGeneratedImageName(imageName)) {
      return null;
    }
    const hostAnswer = await this.call(SessionBridgeOp.LOAD_GENERATED_IMAGE, { imageName }, STORE_IMAGE_TIMEOUT_MILLISECONDS);
    const imageRecord = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    const base64 = imageRecord["base64"];
    const mimeType = imageRecord["mimeType"];
    return typeof base64 === "string" && typeof mimeType === "string" ? { base64, mimeType } : null;
  }

  /** Deletes generated images by their stored names, as when the
   * conversation that showed them is deleted. */
  public deleteGeneratedImages(imageNames: readonly string[]): Promise<void> {
    return this.call(SessionBridgeOp.DELETE_GENERATED_IMAGES, { imageNames: [...imageNames] }).then(() => undefined);
  }

  /** Starts recording from the Mac's microphone. Uses the user-choice timeout
   * because the first press shows macOS's microphone permission dialog. */
  public async startDictation(): Promise<DictationStartResult> {
    const hostAnswer = await this.call(SessionBridgeOp.START_DICTATION, null, USER_CHOICE_TIMEOUT_MILLISECONDS);
    const startReplyFields = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    if (startReplyFields["outcome"] === "started") {
      return { outcome: "started" };
    }
    if (startReplyFields["outcome"] === "permissionDenied") {
      return { outcome: "permissionDenied" };
    }
    return {
      outcome: "unavailable",
      reason: typeof startReplyFields["reason"] === "string" && startReplyFields["reason"].length > 0
        ? startReplyFields["reason"]
        : "Microphone dictation is not available right now.",
    };
  }

  /** Stops the active dictation recording and returns the encoded WAV clip, or
   * `{ outcome: "empty" }` when the clip was silent or too brief. */
  public async stopDictation(): Promise<DictationStopResult> {
    const hostAnswer = await this.call(SessionBridgeOp.STOP_DICTATION, null, STORE_IMAGE_TIMEOUT_MILLISECONDS);
    const stopReplyFields = typeof hostAnswer === "object" && hostAnswer !== null ? (hostAnswer as Record<string, unknown>) : {};
    if (stopReplyFields["outcome"] === "recorded" && typeof stopReplyFields["audioBase64"] === "string" && stopReplyFields["audioBase64"].length > 0) {
      return {
        outcome: "recorded",
        audioBase64: stopReplyFields["audioBase64"],
        mimeType: typeof stopReplyFields["mimeType"] === "string" ? stopReplyFields["mimeType"] : "audio/wav",
        durationMs: typeof stopReplyFields["durationMs"] === "number" ? stopReplyFields["durationMs"] : 0,
      };
    }
    return { outcome: "empty" };
  }

  /** Cancels an active dictation recording without returning audio. */
  public cancelDictation(): Promise<void> {
    return this.call(SessionBridgeOp.CANCEL_DICTATION, null).then(() => undefined);
  }

  /** Opens macOS System Settings directly to Privacy & Security -> Microphone. */
  public openMicrophoneSettings(): Promise<void> {
    return this.call(SessionBridgeOp.OPEN_MICROPHONE_SETTINGS, null).then(() => undefined);
  }

  /** Starts continuous hands-free Voice Mode capture (requesting mic permission on first use). */
  public async voiceSessionStart(): Promise<DictationStartResult> {
    const hostAnswer = await this.call(SessionBridgeOp.VOICE_SESSION_START, null, USER_CHOICE_TIMEOUT_MILLISECONDS);
    const startReplyFields = SessionBridge.textFieldsOf(hostAnswer);
    if (startReplyFields["outcome"] === "started") {
      return { outcome: "started" };
    }
    if (startReplyFields["outcome"] === "permissionDenied") {
      return { outcome: "permissionDenied" };
    }
    const unavailableReason =
      typeof startReplyFields["reason"] === "string" && startReplyFields["reason"].length > 0
        ? startReplyFields["reason"]
        : "Could not start voice conversation.";
    return { outcome: "unavailable", reason: unavailableReason };
  }

  /** Stops the active continuous Voice Mode session. */
  public voiceSessionStop(): Promise<void> {
    return this.call(SessionBridgeOp.VOICE_SESSION_STOP, null).then(() => undefined);
  }

  /** Sets mute state on the active Voice Mode microphone session. */
  public voiceSessionSetMuted(muted: boolean): Promise<void> {
    return this.call(SessionBridgeOp.VOICE_SESSION_SET_MUTED, { muted }).then(() => undefined);
  }

  /** Tells native VAD whether assistant TTS audio is playing so barge-in thresholds activate. */
  public voiceSessionSetAssistantSpeaking(speaking: boolean): Promise<void> {
    return this.call(SessionBridgeOp.VOICE_SESSION_SET_ASSISTANT_SPEAKING, { speaking }).then(() => undefined);
  }

  /** Immediately flushes the in-progress spoken utterance (`Send now`). */
  public voiceSessionCommitUtterance(): Promise<void> {
    return this.call(SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE, null).then(() => undefined);
  }

  private dispatchVoiceEvent(rawEvent: unknown): void {
    const parsedEvent = SessionBridge.parseVoiceEvent(rawEvent);
    if (parsedEvent === null) {
      return;
    }
    for (const listener of this.voiceEventListeners) {
      listener(parsedEvent);
    }
  }

  private static parseVoiceEvent(rawEvent: unknown): VoiceSessionEvent | null {
    if (typeof rawEvent !== "object" || rawEvent === null) {
      return null;
    }
    const voiceEventRecord = rawEvent as Record<string, unknown>;
    switch (voiceEventRecord["type"]) {
      case "level":
        return typeof voiceEventRecord["level"] === "number" && Number.isFinite(voiceEventRecord["level"])
          ? { type: "level", level: Math.max(0, Math.min(1, voiceEventRecord["level"])) }
          : null;
      case "speechStarted":
        return { type: "speechStarted" };
      case "bargeIn":
        return { type: "bargeIn" };
      case "utterance":
        if (typeof voiceEventRecord["audioBase64"] !== "string" || voiceEventRecord["audioBase64"].length === 0) {
          return null;
        }
        return {
          type: "utterance",
          audioBase64: voiceEventRecord["audioBase64"],
          mimeType: typeof voiceEventRecord["mimeType"] === "string" ? voiceEventRecord["mimeType"] : "audio/wav",
          durationMilliseconds:
            typeof voiceEventRecord["durationMilliseconds"] === "number"
              ? voiceEventRecord["durationMilliseconds"]
              : 0,
        };
      case "ended":
        return {
          type: "ended",
          reason: typeof voiceEventRecord["reason"] === "string" ? voiceEventRecord["reason"] : "ended",
        };
      default:
        return null;
    }
  }

  /** Asks the host to read the words out of an attached PDF, Word, RTF or
   * OpenDocument file. The answer is `done` with `text`, or `failed` with a
   * `reason` written for the person. */
  public async extractDocumentText(fileName: string, base64: string): Promise<Record<string, string>> {
    const hostAnswer = await this.call(SessionBridgeOp.EXTRACT_DOCUMENT_TEXT, { fileName, base64 }, STORE_IMAGE_TIMEOUT_MILLISECONDS);
    return SessionBridge.textFieldsOf(hostAnswer);
  }

  /** A call that the turn's stop signal can end: it rejects at once on the
   * page and asks the host to cancel the same call. */
  private cancellableCall(op: SessionBridgeOp, payload: unknown, timeoutMilliseconds: number, signal: AbortSignal): Promise<unknown> {
    if (signal.aborted) {
      return Promise.reject(new Error(`${op} was stopped`));
    }
    const callId = this.nextCallID();
    const answer = this.call(op, payload, timeoutMilliseconds, callId);
    return new Promise<unknown>((resolve, reject) => {
      const cancelOnHost = (): void => {
        this.settlePendingCall(callId);
        void this.call(SessionBridgeOp.CANCEL_HOST_TOOL_CALL, { callId }).catch(() => undefined);
        reject(new Error(`${op} was stopped`));
      };
      signal.addEventListener("abort", cancelOnHost, { once: true });
      answer
        .then(resolve, (failure: unknown) => {
          // A call the page gave up on (its time ran out) is ended on the
          // host too, so a command or a sheet does not carry on unseen.
          void this.call(SessionBridgeOp.CANCEL_HOST_TOOL_CALL, { callId }).catch(() => undefined);
          reject(failure);
        })
        .finally(() => signal.removeEventListener("abort", cancelOnHost));
    });
  }

  /** Call ids carry a value unique to this page, so a late answer meant for a
   * page that has since reloaded cannot settle one of this page's calls. */
  private nextCallID(): string {
    this.nextCallNumber += 1;
    return `call-${this.pageInstanceTag}-${this.nextCallNumber}`;
  }

  private settlePendingCall(callId: string): void {
    const pendingCall = this.pendingCalls.get(callId);
    if (pendingCall != null) {
      window.clearTimeout(pendingCall.timer);
      this.pendingCalls.delete(callId);
    }
  }

  private call(
    op: SessionBridgeOp,
    payload: unknown,
    timeoutMilliseconds: number = this.callTimeoutMilliseconds,
    callId: string = this.nextCallID(),
  ): Promise<unknown> {
    return new Promise<unknown>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pendingCalls.delete(callId);
        reject(new SessionBridgeTimeoutError(op, timeoutMilliseconds));
      }, timeoutMilliseconds);
      this.pendingCalls.set(callId, { resolve, reject, timer });
      this.post(new SessionBridgeRequest({ callId, op, payload }));
    });
  }

  private resolveCall(callId: string, payload: unknown): void {
    const pendingCall = this.pendingCalls.get(callId);
    if (!pendingCall) {
      return;
    }
    this.pendingCalls.delete(callId);
    window.clearTimeout(pendingCall.timer);
    pendingCall.resolve(payload);
  }

  private rejectCall(callId: string, message: string): void {
    const pendingCall = this.pendingCalls.get(callId);
    if (!pendingCall) {
      return;
    }
    this.pendingCalls.delete(callId);
    window.clearTimeout(pendingCall.timer);
    pendingCall.reject(new SessionBridgeError(message));
  }

  private static summariesFromPlain(payload: unknown): SessionSummary[] {
    if (!Array.isArray(payload)) {
      throw new SessionBridgeError("the session list reply is not an array");
    }
    return payload.map((rawSummary) => {
      if (typeof rawSummary !== "object" || rawSummary === null) {
        throw new SessionBridgeError("a session list entry is not an object");
      }
      const record = rawSummary as Record<string, unknown>;
      if (typeof record["id"] !== "string" || typeof record["updatedAt"] !== "string") {
        throw new SessionBridgeError("a session list entry is missing its id or timestamp");
      }
      const title = typeof record["title"] === "string" ? record["title"] : "";
      return new SessionSummary({
        id: record["id"],
        title,
        updatedAt: record["updatedAt"],
        skill: parseConversationSkill(record["skill"]),
        pinned: record["pinned"] === true,
        archived: record["archived"] === true,
      });
    });
  }
}
