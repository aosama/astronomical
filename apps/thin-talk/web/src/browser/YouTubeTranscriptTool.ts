import type { ConversationTool, ToolCallContext, ToolOutput, ToolParametersSchema } from "../agent/ConversationTool";
import type { SessionBridge } from "../bridge/SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";

export const YOUTUBE_TRANSCRIPT_TOOL_NAME = "get_youtube_transcript";

const TRANSCRIPT_TIMEOUT_MILLISECONDS = 60_000;
/** Must exceed YouTubeTranscriptRequest.maxMaxCharacters (120,000) plus header
 * and continuation footer overhead so ToolLimits never strips the footer. */
const TRANSCRIPT_MAX_RESULT_CHARACTERS = 140_000;
const MIN_AUTO_CHUNK_CHARACTERS = 16_000;
const MAX_AUTO_CHUNK_CHARACTERS = 100_000;
/** Share of a model's context window (in characters, ~4 chars/token) used as
 * the default single-call transcript budget when max_characters is omitted. */
const CONTEXT_CHARACTERS_PER_TOKEN_SHARE = 1.6;

const TRANSCRIPT_PARAMETERS: ToolParametersSchema = {
  type: "object",
  properties: {
    url_or_id: {
      type: "string",
      description: "Full YouTube video URL (youtube.com/watch?v=..., youtu.be/..., shorts, embed, live) or 11-character video ID.",
    },
    language: {
      type: "string",
      description: "Optional BCP-47 language code (e.g. \"en\", \"en-US\", \"ar\", \"es\"). Defaults to the best manual or original-language track.",
    },
    include_timestamps: {
      type: "boolean",
      description: "Prefix each caption line with [MM:SS] timestamps. Defaults to false for cleaner reading.",
    },
    offset_characters: {
      type: "integer",
      description: "Character offset into the transcript body to continue reading when a previous call reported Status: INCOMPLETE.",
    },
    max_characters: {
      type: "integer",
      description: "Maximum transcript characters to return in one call (default 100000, range 1000-120000).",
    },
  },
  required: ["url_or_id"],
  additionalProperties: false,
};

/**
 * Fetches a YouTube video's public transcript through the sandboxed native
 * Swift fetcher (no external CLIs, Python, or third-party dependencies).
 */
export class YouTubeTranscriptTool implements ConversationTool {
  public readonly name = YOUTUBE_TRANSCRIPT_TOOL_NAME;
  public readonly label = "Read YouTube transcript";
  public readonly description =
    "Download the public caption transcript and basic metadata (title, channel, duration) of a YouTube video. Prefer this over opening YouTube in the browser or fetching the watch page. Check the returned Status header: if Status is INCOMPLETE, you MUST call this tool again with the returned offset_characters until Status is COMPLETE (100% read) before summarizing or answering.";
  public readonly parameters = TRANSCRIPT_PARAMETERS;
  public readonly timeoutMilliseconds = TRANSCRIPT_TIMEOUT_MILLISECONDS;
  public readonly maxResultCharacters = TRANSCRIPT_MAX_RESULT_CHARACTERS;
  private readonly bridge: SessionBridge;

  public constructor(bridge: SessionBridge) {
    this.bridge = bridge;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput> {
    const resolvedArguments = YouTubeTranscriptTool.withDefaultChunkBudget(toolArguments, context.contextWindowTokens ?? null);
    const hostAnswer = await this.bridge.getYouTubeTranscript(resolvedArguments, signal);
    if (hostAnswer["outcome"] === "done") {
      const text = hostAnswer["text"] ?? "";
      return hostAnswer["ranUnsuccessfully"] === "true" ? { text, ranUnsuccessfully: true } : text;
    }
    throw (
      errorForUnfinishedToolUse(this.label, { outcome: hostAnswer["outcome"] ?? "failed", reason: hostAnswer["reason"] }) ??
      new Error(`"${this.label}" did not work.`)
    );
  }

  /** Scales the default single-call transcript slice to the active model's
   * context window so small-context models do not overflow while large-context
   * models receive almost every video completely in one call. */
  private static withDefaultChunkBudget(
    toolArguments: Record<string, unknown>,
    contextWindowTokens: number | null,
  ): Record<string, unknown> {
    if (toolArguments["max_characters"] !== undefined || contextWindowTokens === null || contextWindowTokens <= 0) {
      return toolArguments;
    }
    const scaledMaxCharacters = Math.min(
      MAX_AUTO_CHUNK_CHARACTERS,
      Math.max(MIN_AUTO_CHUNK_CHARACTERS, Math.floor(contextWindowTokens * CONTEXT_CHARACTERS_PER_TOKEN_SHARE)),
    );
    return { ...toolArguments, max_characters: scaledMaxCharacters };
  }
}
