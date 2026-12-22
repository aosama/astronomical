import { SessionBridgeOp } from "../../src/bridge/SessionBridgeOp";
import type { SessionBridgeRequest } from "../../src/bridge/SessionBridgeRequest";

/** The name the fake host gives every stored generated image. */
export const FAKE_STORED_IMAGE_NAME = "0f3c2a51-7d7e-4c55-9e1a-2b8d4f6a9c10.png";

/**
 * An in-memory stand-in for the Swift session host. It answers `sessionCall`
 * envelopes exactly the way SessionFileStore does — same plain shapes, same
 * newest-first ordering, same null-for-missing semantics — so a test boot
 * exercises the real bridge, store, and controller against a faithful double.
 */
export class FakeSessionHost {
  private readonly files = new Map<string, Record<string, unknown> & { title: string; updatedAt: string; messages: unknown[]; skill?: string }>();
  private preferences: unknown = null;
  /** Astro's saved profile, or null before the first save, like astro-profile.json. */
  public astroProfile: unknown = null;
  /** While true, saving Astro's profile fails the way a full or read-only
   * disk would, and the stored profile stays as it was. */
  public failsAstroProfileSaves = false;
  private nextIdentifier = 1;
  public readonly receivedRequests: SessionBridgeRequest[] = [];
  /** Every `action` envelope the page posted (copy, openExternal), in order. */
  public readonly receivedActions: Record<string, unknown>[] = [];
  /** Every `commandAvailability` snapshot the page reported, in order. */
  public readonly receivedCommandAvailabilities: Record<string, boolean>[] = [];
  /** Generated images the page asked the host to delete, by stored name. */
  public readonly deletedGeneratedImageNames: string[] = [];
  /** How the fake approval sheet answers. */
  public toolApprovalAnswer = true;
  /** What the fake open panels return; null is a cancelled panel. */
  /** What the right-click menu answers, as the native menu would after the
   * user picks (a "delete" counts as already confirmed). */
  /** Images the host can read back by name, as the app's image store would. */
  public readonly storedImagesByName = new Map<string, { base64: string; mimeType: string }>();
  public conversationMenuChoice:
    | "pin"
    | "unpin"
    | "archive"
    | "unarchive"
    | "rename"
    | "export"
    | "delete"
    | "dismissed" = "dismissed";
  /** How the fake save panel answers an export; "fails" is a write that
   * failed after the person chose where to save. */
  public exportSaveAnswer: { outcome: "saved"; fileName: string } | { outcome: "cancelled" } | "fails" = { outcome: "saved", fileName: "Exported.pdf" };
  /** Every file the page asked the host to save, as it sent it. */
  public readonly receivedExports: Record<string, unknown>[] = [];
  /** The file the person picks in the handover panel, and what `read`
   * finds there (text, or a picture's bytes); null is a cancelled panel. */
  public handedOverFile: { path: string; text: string; imageBase64?: string; imageMimeType?: string } | null = null;
  /** What `extractDocumentText` answers for an attached PDF or Word file. */
  public extractedDocumentAnswer: Record<string, string> = { outcome: "done", text: "Extracted document words." };
  /** The `outcome` the fake gives a work-folder `write`: a sandboxed build
   * has no work folder and answers `unavailable`. */
  public workFolderWriteOutcome = "unavailable";

  public constructor(
    private readonly resolveCall: (callId: string, payload: unknown) => void,
    private readonly rejectCall: (callId: string, message: string) => void,
  ) {}

  /** Installs the fake WKWebView message handler onto the live window. */
  public install(): void {
    window.webkit = {
      messageHandlers: {
        thintalk: {
          postMessage: (payload: unknown) => this.receive(payload),
        },
      },
    };
  }

  private receive(payload: unknown): void {
    if (typeof payload !== "object" || payload === null) {
      return;
    }
    const record = payload as Record<string, unknown>;
    if (record["kind"] === "action") {
      this.receivedActions.push(record);
      return;
    }
    if (record["kind"] === "commandAvailability") {
      const availability = record["availability"];
      if (typeof availability === "object" && availability !== null) {
        this.receivedCommandAvailabilities.push(availability as Record<string, boolean>);
      }
      return;
    }
    if (record["kind"] !== "sessionCall") {
      return;
    }
    const request = record as unknown as SessionBridgeRequest;
    this.receivedRequests.push(request);
    try {
      const reply = this.perform(request.op, request.payload);
      queueMicrotask(() => this.resolveCall(request.callId, reply));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      queueMicrotask(() => this.rejectCall(request.callId, message));
    }
  }

  private readonly sessionCallHandlers: Record<SessionBridgeOp, (payload: unknown) => unknown> = {
    [SessionBridgeOp.LIST]: () => this.list(),
    [SessionBridgeOp.LOAD]: (payload) => this.load(this.stringField(payload, "id")),
    [SessionBridgeOp.SAVE]: (payload) => {
      this.save(payload);
      return null;
    },
    [SessionBridgeOp.DELETE]: (payload) => {
      this.files.delete(this.stringField(payload, "id"));
      return null;
    },
    [SessionBridgeOp.RENAME]: (payload) => {
      this.rename(this.stringField(payload, "id"), this.stringField(payload, "title"));
      return null;
    },
    [SessionBridgeOp.LOAD_PREFS]: () => this.preferences,
    [SessionBridgeOp.SAVE_PREFS]: (payload) => {
      this.preferences = payload;
      return null;
    },
    [SessionBridgeOp.LOAD_ASTRO_PROFILE]: () => this.astroProfile,
    [SessionBridgeOp.SAVE_ASTRO_PROFILE]: (payload) => {
      if (this.failsAstroProfileSaves) {
        throw new Error("the disk refused astro-profile.json");
      }
      this.astroProfile = payload;
      return null;
    },
    [SessionBridgeOp.STORE_GENERATED_IMAGE]: (payload) => this.storeGeneratedImage(payload),
    [SessionBridgeOp.LOAD_GENERATED_IMAGE]: (payload) =>
      this.storedImagesByName.get(this.stringField(payload, "imageName")) ?? null,
    [SessionBridgeOp.DELETE_GENERATED_IMAGES]: (payload) => this.deleteGeneratedImages(payload),
    [SessionBridgeOp.USE_HOST_TOOL]: (payload) => this.useHostTool(payload),
    [SessionBridgeOp.CANCEL_HOST_TOOL_CALL]: () => null,
    [SessionBridgeOp.CONNECT_CODING_TOOL]: () => ({
      outcome: "unavailable",
      reason: "the fake host does not connect coding tools",
    }),
    [SessionBridgeOp.USE_WORK_FOLDER_TOOL]: (payload) => this.useWorkFolderTool(payload),
    [SessionBridgeOp.WORK_FOLDER_STATE]: () => ({ outcome: "unavailable" }),
    [SessionBridgeOp.SHOW_WORK_FOLDER_MENU]: () => ({ outcome: "unavailable" }),
    [SessionBridgeOp.CHOOSE_FILE_TO_HAND_OVER]: () =>
      this.handedOverFile != null ? { outcome: "chosen", path: this.handedOverFile.path } : { outcome: "nothingChosen" },
    [SessionBridgeOp.SHOW_CONVERSATION_MENU]: () => ({ choice: this.conversationMenuChoice }),
    [SessionBridgeOp.SAVE_EXPORT]: (payload) => this.saveExport(payload),
    [SessionBridgeOp.PRINT_EXPORT]: () => ({ outcome: "cancelled" }),
    [SessionBridgeOp.RENDER_EXPORT_PREVIEW]: () => null,
    [SessionBridgeOp.CAPTURE_CANVAS_RECT]: () => null,
    [SessionBridgeOp.USE_BROWSER_TOOL]: () => ({
      outcome: "unavailable",
      reason: "the fake host does not run an embedded browser",
    }),
    [SessionBridgeOp.SET_BROWSER_PANE_OPEN]: () => null,
    [SessionBridgeOp.RENDER_ARTIFACT]: () => ({ url: "" }),
    [SessionBridgeOp.GET_YOUTUBE_TRANSCRIPT]: () => ({
      outcome: "unavailable",
      reason: "the fake host does not fetch YouTube transcripts",
    }),
    [SessionBridgeOp.START_DICTATION]: () => ({
      outcome: "unavailable",
      reason: "the fake host has no microphone",
    }),
    [SessionBridgeOp.STOP_DICTATION]: () => ({ outcome: "empty" }),
    [SessionBridgeOp.CANCEL_DICTATION]: () => null,
    [SessionBridgeOp.OPEN_MICROPHONE_SETTINGS]: () => null,
    [SessionBridgeOp.VOICE_SESSION_START]: () => ({
      outcome: "unavailable",
      reason: "the fake host has no microphone",
    }),
    [SessionBridgeOp.VOICE_SESSION_STOP]: () => null,
    [SessionBridgeOp.VOICE_SESSION_SET_MUTED]: () => null,
    [SessionBridgeOp.VOICE_SESSION_SET_ASSISTANT_SPEAKING]: () => null,
    [SessionBridgeOp.VOICE_SESSION_COMMIT_UTTERANCE]: () => null,
    [SessionBridgeOp.VOICE_SESSION_PLAY_AUDIO]: () => ({ scheduled: false }),
    [SessionBridgeOp.VOICE_SESSION_STOP_AUDIO]: () => null,
    [SessionBridgeOp.EXTRACT_DOCUMENT_TEXT]: () => this.extractedDocumentAnswer,
  };

  /** Executes one bridge op through the exhaustive handler table; exposed for contract tests. */
  public performOp(op: string, payload: unknown): unknown {
    if (!Object.prototype.hasOwnProperty.call(this.sessionCallHandlers, op)) {
      throw new Error(`fake host does not know op "${op}"`);
    }
    const operationHandler = this.sessionCallHandlers[op as SessionBridgeOp];
    return operationHandler(payload);
  }

  private perform(op: string, payload: unknown): unknown {
    return this.performOp(op, payload);
  }

  private storeGeneratedImage(payload: unknown): { imageName: string } {
    // Kept so a later turn can read the image back, as the app's store does.
    const storedBase64 = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>)["base64"] : null;
    if (typeof storedBase64 === "string") {
      this.storedImagesByName.set(FAKE_STORED_IMAGE_NAME, { base64: storedBase64, mimeType: "image/png" });
    }
    return { imageName: FAKE_STORED_IMAGE_NAME };
  }

  private deleteGeneratedImages(payload: unknown): null {
    const imageNames = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>)["imageNames"] : null;
    this.deletedGeneratedImageNames.push(
      ...(Array.isArray(imageNames) ? imageNames.filter((name): name is string => typeof name === "string") : []),
    );
    return null;
  }

  private saveExport(payload: unknown): unknown {
    this.receivedExports.push(payload as Record<string, unknown>);
    if (this.exportSaveAnswer === "fails") {
      throw new Error("saveExport failed: the disk is full");
    }
    return this.exportSaveAnswer;
  }

  /** Answers like ThinTalkToolHost: the sheet's answer. */
  private useHostTool(payload: unknown): unknown {
    if (!this.toolApprovalAnswer) {
      return { outcome: "refused" };
    }
    const toolName = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>)["toolName"] : null;
    return toolName === "search_conversations" ? { outcome: "approved" } : { outcome: "unavailable", reason: "this tool is not available in this conversation" };
  }

  /** Answers `read` of the handed-over file, as WorkFolderToolHost does
   * without a sheet; anything else is a tool this fake does not run. */
  private useWorkFolderTool(payload: unknown): unknown {
    const toolUse = typeof payload === "object" && payload !== null ? (payload as Record<string, unknown>) : {};
    const readPath = (toolUse["arguments"] as Record<string, unknown> | undefined)?.["path"];
    if (toolUse["toolName"] === "read" && this.handedOverFile != null && readPath === this.handedOverFile.path) {
      if (this.handedOverFile.imageBase64 !== undefined) {
        return { outcome: "done", text: "The picture is attached.", imageBase64: this.handedOverFile.imageBase64, imageMimeType: this.handedOverFile.imageMimeType ?? "image/png" };
      }
      return { outcome: "done", text: this.handedOverFile.text };
    }
    if (toolUse["toolName"] === "write") {
      return { outcome: this.workFolderWriteOutcome, reason: "the fake host keeps no work folder" };
    }
    return { outcome: "unavailable", reason: "the fake host runs only read of the handed-over file" };
  }

  private list(): unknown[] {
    const summaries = [...this.files.entries()].map(([id, file]) => ({
      id,
      title: file.title,
      updatedAt: file.updatedAt,
      ...(file.skill !== undefined ? { skill: file.skill } : {}),
      ...(file["pinned"] === true && file["archived"] !== true ? { pinned: true } : {}),
      ...(file["archived"] === true ? { archived: true } : {}),
    }));
    summaries.sort((first, second) => second.updatedAt.localeCompare(first.updatedAt));
    return summaries;
  }

  private load(id: string): unknown {
    const file = this.files.get(id);
    if (!file) {
      return null;
    }
    return { ...file, id };
  }

  private save(payload: unknown): void {
    if (typeof payload !== "object" || payload === null) {
      throw new Error("save payload must be an object");
    }
    const record = payload as Record<string, unknown>;
    const id = this.stringField(payload, "id");
    this.files.set(id, {
      ...record,
      title: typeof record["title"] === "string" ? record["title"] : "",
      updatedAt: typeof record["updatedAt"] === "string" ? record["updatedAt"] : "",
      messages: Array.isArray(record["messages"]) ? record["messages"] : [],
      ...(typeof record["skill"] === "string" ? { skill: record["skill"] } : {}),
    });
  }

  private rename(id: string, title: string): void {
    const file = this.files.get(id);
    if (file) {
      file.title = title;
    }
  }

  private stringField(payload: unknown, key: string): string {
    if (typeof payload !== "object" || payload === null) {
      throw new Error(`payload for "${key}" must be an object`);
    }
    const value = (payload as Record<string, unknown>)[key];
    if (typeof value !== "string") {
      throw new Error(`payload field "${key}" must be a string`);
    }
    return value;
  }

  /** Seeds a session file directly, as if a previous run had written it. */
  public seedSession(
    id: string,
    title: string,
    updatedAt: string,
    messages: unknown[],
    options?: { pinned?: boolean; archived?: boolean },
  ): void {
    this.files.set(id, {
      title,
      updatedAt,
      messages,
      ...(options?.pinned === true && options?.archived !== true ? { pinned: true } : {}),
      ...(options?.archived === true ? { archived: true } : {}),
    });
  }

  public seedPreferences(preferences: unknown): void {
    this.preferences = preferences;
  }

  public fileCount(): number {
    return this.files.size;
  }

  public nextSessionIdentifier(): string {
    return `seeded-${this.nextIdentifier++}`;
  }
}
