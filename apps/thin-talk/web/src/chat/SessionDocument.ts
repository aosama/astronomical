import { ChatMessage } from "./ChatMessage";
import { ChatRole } from "./ChatRole";
import { ChatMessageState } from "./ChatMessageState";
import { ToolStep } from "../agent/ToolStep";
import { TurnSegment } from "../transcript/TurnSegment";
import { MessageAttachment } from "./MessageAttachment";
import { parseValidTimestamp } from "../transcript/MessageTimestamp";
import { replyMetricsFromPlain, replyMetricsToPlain } from "./ReplyMetrics";
import { DEFAULT_CONVERSATION_TUNING, tuningFromPlain } from "./ConversationTuning";
import type { ConversationTuning } from "./ConversationTuning";
import { ConversationSkill, dominantSkill } from "../agent/ConversationSkill";
import { CanvasDocument } from "../documents/CanvasDocument";

/** The schema version this client writes. Bump when the document shape changes.
 * Version 2 adds `toolSteps` to assistant messages; a version 1 file has none
 * and loads unchanged. Version 3 adds `documents` (long-form canvas documents);
 * version 1 and 2 files have none and load unchanged. Version 4 adds
 * `segments` to assistant messages (the turn's output in the order it
 * happened); earlier files have none and draw in the old order. Version 5 adds
 * optional `alternates` and `activeAlternateIndex` on edited (or previously
 * branched) messages; earlier files have none and load unchanged, and older builds still
 * read the active top-level `messages`. Version 6 adds optional `attachments`
 * (images and work-folder files) on user messages and optional per-conversation
 * tuning fields (`customInstructions`, `temperature`, `reasoningEffort`).
 * Version 7 adds optional `inlineText` and `inlineTextTruncated` on file
 * attachments (the words a model is given), and lets a file attachment omit
 * `workFolderPath`; version 6 files load unchanged, and a version 6 build
 * keeps any file attachment that still has a work-folder path. */
export const SESSION_SCHEMA_VERSION = 7;

/** Bounds nested alternate-branch recursion when reading a saved file so a
 * malformed or hostile document cannot exhaust the call stack. */
const MAX_ALTERNATE_DEPTH = 16;

/** The longest title derived from a first user message. */
const MAX_TITLE_LENGTH = 48;

/**
 * One persisted conversation: the document the session bridge stores on disk.
 * Dates are ISO 8601 strings so the JSON round trip stays lossless across the
 * bridge and the Swift file store.
 */
export class SessionDocument {
  public schemaVersion: number;
  public id: string;
  public title: string;
  public createdAt: string;
  public updatedAt: string;
  public messages: ChatMessage[];
  public documents: CanvasDocument[];
  /** Per-conversation overrides (custom instructions, temperature, reasoning effort). */
  public tuning: ConversationTuning;
  public pinned: boolean;
  public archived: boolean;

  public constructor(init: {
    id: string;
    title: string;
    createdAt: string;
    updatedAt: string;
    messages: ChatMessage[];
    documents?: CanvasDocument[];
    tuning?: ConversationTuning;
    pinned?: boolean;
    archived?: boolean;
    schemaVersion?: number;
  }) {
    const configuredSchemaVersion: number | undefined = init.schemaVersion;
    this.schemaVersion =
      configuredSchemaVersion != null ? configuredSchemaVersion : SESSION_SCHEMA_VERSION;
    this.id = init.id;
    this.title = init.title;
    this.createdAt = init.createdAt;
    this.updatedAt = init.updatedAt;
    this.messages = init.messages;
    this.documents = init.documents != null ? [...init.documents] : [];
    this.tuning = init.tuning != null ? { ...init.tuning } : { ...DEFAULT_CONVERSATION_TUNING };
    this.archived = init.archived === true;
    this.pinned = this.archived ? false : init.pinned === true;
  }

  /** Prepares messages for writing: an empty streaming placeholder is dropped
   * and a partial answer caught mid-stream is downgraded to stopped, so a
   * reloaded session never shows a blank bubble or a phantom spinner. */
  public static persistableMessages(messages: readonly ChatMessage[]): ChatMessage[] {
    const persistable: ChatMessage[] = [];
    messages.forEach((message) => {
      const hasContent =
        message.content.length > 0 ||
        message.reasoning.length > 0 ||
        message.toolSteps.length > 0 ||
        message.attachments.length > 0;
      if (message.state === ChatMessageState.STREAMING) {
        if (!hasContent) {
          return;
        }
        persistable.push(
          new ChatMessage({
            id: message.id,
            role: message.role,
            content: message.content,
            reasoning: message.reasoning,
            state: ChatMessageState.STOPPED,
            toolSteps: message.toolSteps,
            segments: message.segments,
            alternates: message.alternates,
            activeAlternateIndex: message.activeAlternateIndex,
            attachments: message.attachments,
            createdAt: message.createdAt,
            metrics: message.metrics,
          }),
        );
        return;
      }
      if (!hasContent && message.state === ChatMessageState.COMPLETE) {
        return;
      }
      persistable.push(message);
    });
    return persistable;
  }

  /** Conversational lead-ins stripped from auto-derived sidebar titles when
   * substantial content follows, so the sidebar reads like a clean notebook
   * instead of repeating "can you create a...". */
  private static readonly AUTO_TITLE_LEAD_IN_PATTERN =
    /^(?:(?:hey|hi)\s+astro[,!]?\s+|(?:can|could|would)\s+you\s+(?:please\s+)?(?:help\s+me\s+)?|please\s+(?:help\s+me\s+)?|help\s+me\s+|i\s+(?:want|need)\s+you\s+to\s+)/i;

  /** Derives a scannable notebook title from the first user message. */
  public static titleFromFirstUserMessage(messages: ChatMessage[]): string {
    const firstUserMessage = messages.find((message) => message.role === ChatRole.USER);
    const source = firstUserMessage ? firstUserMessage.content : "";
    const collapsed = source.replace(/\s+/g, " ").trim();
    const cleaned = SessionDocument.cleanAutoTitle(collapsed);
    if (cleaned.length <= MAX_TITLE_LENGTH) {
      return cleaned;
    }
    return `${cleaned.slice(0, MAX_TITLE_LENGTH)}…`;
  }

  private static cleanAutoTitle(collapsed: string): string {
    if (collapsed.length === 0) {
      return "";
    }
    const stripped = collapsed.replace(SessionDocument.AUTO_TITLE_LEAD_IN_PATTERN, "").trim();
    const candidate = stripped.length >= 6 ? stripped : collapsed;
    const firstCharacter = Array.from(candidate)[0];
    if (firstCharacter !== undefined && firstCharacter === firstCharacter.toLowerCase() && firstCharacter !== firstCharacter.toUpperCase()) {
      return firstCharacter.toUpperCase() + candidate.slice(firstCharacter.length);
    }
    return candidate;
  }

  public toPlain(): unknown {
    return {
      schemaVersion: this.schemaVersion,
      id: this.id,
      title: this.title,
      createdAt: this.createdAt,
      updatedAt: this.updatedAt,
      // Derived on every save so the sidebar can colour the chat by its main
      // skill without the host or the list ever reading the messages.
      skill: this.mainSkill(),
      messages: this.messages.map((message) => SessionDocument.messageToPlain(message)),
      documents: this.documents.map((canvasDocument) => canvasDocument.toPlain()),
      ...(this.tuning.customInstructions.length > 0 ? { customInstructions: this.tuning.customInstructions } : {}),
      ...(this.tuning.temperature !== null ? { temperature: this.tuning.temperature } : {}),
      ...(this.tuning.reasoningEffort !== null ? { reasoningEffort: this.tuning.reasoningEffort } : {}),
      ...(this.pinned && !this.archived ? { pinned: true } : {}),
      ...(this.archived ? { archived: true } : {}),
    };
  }

  /** `segments` and `alternates` are written only when present, so ordinary
   * turns and older files keep the exact shape they had. */
  private static messageToPlain(message: ChatMessage, depth = 0): Record<string, unknown> {
    const plainMessage: Record<string, unknown> = {
      id: message.id,
      role: message.role,
      content: message.content,
      reasoning: message.reasoning,
      state: message.state,
      toolSteps: message.toolSteps.map((toolStep) => toolStep.toPlain()),
    };
    if (message.segments.length > 0) {
      plainMessage["segments"] = message.segments.map((segment) => segment.toPlain());
    }
    if (message.alternates.length >= 2 && depth < MAX_ALTERNATE_DEPTH) {
      plainMessage["alternates"] = message.alternates.map((branch) =>
        branch.map((branchMessage) => SessionDocument.messageToPlain(branchMessage, depth + 1)),
      );
      plainMessage["activeAlternateIndex"] = message.activeAlternateIndex;
    }
    if (message.attachments.length > 0) {
      plainMessage["attachments"] = message.attachments.map((attachment) => attachment.toPlain());
    }
    if (message.createdAt !== null) {
      plainMessage["createdAt"] = message.createdAt;
    }
    if (message.metrics !== null) {
      const plainMetrics = replyMetricsToPlain(message.metrics);
      if (Object.keys(plainMetrics).length > 0) {
        plainMessage["metrics"] = plainMetrics;
      }
    }
    return plainMessage;
  }

  private mainSkill(): string {
    if (this.documents.length > 0) {
      return ConversationSkill.DOCUMENT;
    }
    const answers = this.messages
      .filter((message) => message.role === ChatRole.ASSISTANT)
      .map((message) => ({ markdown: message.content, toolNames: message.toolSteps.map((toolStep) => toolStep.toolName) }));
    return dominantSkill(answers);
  }

  /** Rebuilds a document from bridge JSON, validating every field so a corrupt
   * or foreign file fails loudly instead of poisoning the conversation. */
  public static fromPlain(plain: unknown): SessionDocument {
    if (typeof plain !== "object" || plain === null) {
      throw new Error("session document is not an object");
    }
    const record = plain as Record<string, unknown>;
    const id = record["id"];
    if (typeof id !== "string" || id.length === 0) {
      throw new Error("session document has no id");
    }
    const title = typeof record["title"] === "string" ? record["title"] : "";
    const createdAt = typeof record["createdAt"] === "string" ? record["createdAt"] : new Date(0).toISOString();
    const updatedAt = typeof record["updatedAt"] === "string" ? record["updatedAt"] : createdAt;
    const rawMessages = Array.isArray(record["messages"]) ? record["messages"] : [];
    const messages = rawMessages.map((rawMessage) => SessionDocument.messageFromPlain(rawMessage));
    const documents = SessionDocument.documentsFromPlain(record["documents"]);
    const tuning = tuningFromPlain(record);
    const archived = record["archived"] === true;
    const pinned = archived ? false : record["pinned"] === true;
    return new SessionDocument({ id, title, createdAt, updatedAt, messages, documents, tuning, pinned, archived });
  }

  /** Canvas documents saved with the conversation; absent in v1/v2 files. A
   * damaged entry is dropped on its own so the rest of the chat still opens. */
  private static documentsFromPlain(rawDocuments: unknown): CanvasDocument[] {
    if (!Array.isArray(rawDocuments)) {
      return [];
    }
    return rawDocuments
      .map((rawDocument) => CanvasDocument.fromPlain(rawDocument))
      .filter((canvasDocument): canvasDocument is CanvasDocument => canvasDocument !== null);
  }

  private static messageFromPlain(rawMessage: unknown, depth = 0): ChatMessage {
    if (typeof rawMessage !== "object" || rawMessage === null) {
      throw new Error("session message is not an object");
    }
    const record = rawMessage as Record<string, unknown>;
    const id = typeof record["id"] === "string" ? record["id"] : "";
    if (id.length === 0) {
      throw new Error("session message has no id");
    }
    const role = record["role"] === ChatRole.USER ? ChatRole.USER : ChatRole.ASSISTANT;
    const content = typeof record["content"] === "string" ? record["content"] : "";
    const reasoning = typeof record["reasoning"] === "string" ? record["reasoning"] : "";
    const state = SessionDocument.stateFromPlain(record["state"]);
    const toolSteps = SessionDocument.toolStepsFromPlain(record["toolSteps"]);
    const segments = SessionDocument.segmentsFromPlain(record["segments"]);
    const { alternates, activeAlternateIndex } = SessionDocument.alternatesFromPlain(
      record["alternates"],
      record["activeAlternateIndex"],
      depth,
    );
    const attachments = SessionDocument.attachmentsFromPlain(record["attachments"]);
    const createdAt = parseValidTimestamp(record["createdAt"]);
    const metrics = replyMetricsFromPlain(record["metrics"]);
    return new ChatMessage({
      id,
      role,
      content,
      reasoning,
      state,
      toolSteps,
      segments,
      alternates,
      activeAlternateIndex,
      attachments,
      createdAt,
      metrics,
    });
  }

  /** User attachments saved on a message; absent before version 6. Damaged
   * entries are dropped individually so the rest of the chat still opens. */
  private static attachmentsFromPlain(rawAttachments: unknown): MessageAttachment[] {
    if (!Array.isArray(rawAttachments)) {
      return [];
    }
    return rawAttachments
      .map((rawAttachment) => MessageAttachment.fromPlain(rawAttachment))
      .filter((attachment): attachment is MessageAttachment => attachment !== null);
  }

  /** Saved sibling branches rooted at one message; absent before version 5.
   * Damaged branches are dropped individually so the active chat still opens. */
  private static alternatesFromPlain(
    rawAlternates: unknown,
    rawActiveIndex: unknown,
    depth: number,
  ): { alternates: ChatMessage[][]; activeAlternateIndex: number } {
    if (!Array.isArray(rawAlternates) || rawAlternates.length < 2 || depth >= MAX_ALTERNATE_DEPTH) {
      return { alternates: [], activeAlternateIndex: 0 };
    }
    const requestedActiveIndex =
      typeof rawActiveIndex === "number" && Number.isInteger(rawActiveIndex) ? rawActiveIndex : -1;
    const validBranches: ChatMessage[][] = [];
    let resolvedActiveIndex = -1;
    for (let rawIndex = 0; rawIndex < rawAlternates.length; rawIndex += 1) {
      const rawBranch = rawAlternates[rawIndex];
      if (!Array.isArray(rawBranch)) {
        continue;
      }
      if (rawIndex === requestedActiveIndex) {
        resolvedActiveIndex = validBranches.length;
        validBranches.push([]);
        continue;
      }
      const parsedBranch: ChatMessage[] = [];
      for (const rawBranchMessage of rawBranch) {
        try {
          parsedBranch.push(SessionDocument.messageFromPlain(rawBranchMessage, depth + 1));
        } catch {
          // Drop malformed branch messages rather than failing the whole session.
        }
      }
      if (parsedBranch.length > 0) {
        validBranches.push(parsedBranch);
      }
    }
    if (resolvedActiveIndex < 0 || validBranches.length < 2) {
      return { alternates: [], activeAlternateIndex: 0 };
    }
    return { alternates: validBranches, activeAlternateIndex: resolvedActiveIndex };
  }

  /** A turn's segments; absent before version 4. A damaged entry is dropped
   * on its own, as for tool steps. */
  private static segmentsFromPlain(rawSegments: unknown): TurnSegment[] {
    if (!Array.isArray(rawSegments)) {
      return [];
    }
    return rawSegments
      .map((rawSegment) => TurnSegment.fromPlain(rawSegment))
      .filter((segment): segment is TurnSegment => segment !== null);
  }

  /** Tool steps saved with a message; absent in version 1 files. A damaged
   * step is dropped on its own so the rest of the conversation still opens. */
  private static toolStepsFromPlain(rawToolSteps: unknown): ToolStep[] {
    if (!Array.isArray(rawToolSteps)) {
      return [];
    }
    return rawToolSteps
      .map((rawToolStep) => ToolStep.fromPlain(rawToolStep))
      .filter((toolStep): toolStep is ToolStep => toolStep !== null);
  }

  private static stateFromPlain(rawState: unknown): ChatMessageState {
    if (rawState === ChatMessageState.STREAMING) return ChatMessageState.STREAMING;
    if (rawState === ChatMessageState.STOPPED) return ChatMessageState.STOPPED;
    if (rawState === ChatMessageState.FAILED) return ChatMessageState.FAILED;
    // A message still queued when the conversation was saved was never
    // answered; it reloads as not sent rather than as an ordinary message.
    if (rawState === ChatMessageState.QUEUED) return ChatMessageState.FAILED;
    return ChatMessageState.COMPLETE;
  }
}
