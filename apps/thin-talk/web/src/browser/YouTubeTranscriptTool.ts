import type { ConversationTool, ToolCallContext, ToolOutput, ToolParametersSchema } from "../ConversationTool";
import type { SessionBridge } from "../SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";

export const YOUTUBE_TRANSCRIPT_TOOL_NAME = "get_youtube_transcript";

const TRANSCRIPT_TIMEOUT_MILLISECONDS = 60_000;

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
      description: "Character offset into the transcript body to continue reading when a previous call was truncated.",
    },
    max_characters: {
      type: "integer",
      description: "Maximum transcript characters to return in one call (default 24000, range 1000-60000).",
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
    "Download the public caption transcript and basic metadata (title, channel, duration) of a YouTube video. Prefer this over opening YouTube in the browser or fetching the watch page. If the result is truncated, call again with offset_characters to read the entire transcript before summarizing.";
  public readonly parameters = TRANSCRIPT_PARAMETERS;
  public readonly timeoutMilliseconds = TRANSCRIPT_TIMEOUT_MILLISECONDS;
  private readonly bridge: SessionBridge;

  public constructor(bridge: SessionBridge) {
    this.bridge = bridge;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, _context: ToolCallContext): Promise<string | ToolOutput> {
    const hostAnswer = await this.bridge.getYouTubeTranscript(toolArguments, signal);
    if (hostAnswer["outcome"] === "done") {
      const text = hostAnswer["text"] ?? "";
      return hostAnswer["ranUnsuccessfully"] === "true" ? { text, ranUnsuccessfully: true } : text;
    }
    throw (
      errorForUnfinishedToolUse(this.label, { outcome: hostAnswer["outcome"] ?? "failed", reason: hostAnswer["reason"] }) ??
      new Error(`"${this.label}" did not work.`)
    );
  }
}
