import type { ConversationTool, ToolCallContext, ToolOutput, ToolParametersSchema } from "../agent/ConversationTool";
import type { SessionBridge } from "../bridge/SessionBridge";
import { errorForUnfinishedToolUse } from "../roles/HostAnswer";

export const BROWSER_OPEN_TOOL_NAME = "browser_open";

const BROWSER_TOOL_TIMEOUT_MILLISECONDS = 10 * 60_000;
/** Must exceed BrowserToolRequest.maxReadMaxCharacters (24,000) plus page
 * metadata so ToolLimits never silently chops browser_read output at 16 KB. */
const BROWSER_READ_MAX_RESULT_CHARACTERS = 28 * 1024;

interface BrowserToolDefinition {
  readonly name: string;
  readonly label: string;
  readonly description: string;
  readonly parameters: ToolParametersSchema;
}

const BROWSER_TOOL_DEFINITIONS: readonly BrowserToolDefinition[] = [
  {
    name: BROWSER_OPEN_TOOL_NAME,
    label: "Open web page",
    description:
      "Open any live public http:// or https:// URL in the visible side browser pane and return its readable text and interactive element refs (e.g. e1, e2). Use this for live news, current facts, or searching the web (e.g. https://apnews.com, https://www.bbc.com/news, or https://duckduckgo.com/?q=...).",
    parameters: {
      type: "object",
      properties: { url: { type: "string", description: "Full http:// or https:// URL to open." } },
      required: ["url"],
      additionalProperties: false,
    },
  },
  {
    name: "browser_read",
    label: "Read web page",
    description: "Read the current side browser page's title, URL, scroll position, interactive element refs, and visible text.",
    parameters: {
      type: "object",
      properties: { max_characters: { type: "number", description: "Maximum text characters to return (1000–24000, default 12000)." } },
      additionalProperties: false,
    },
  },
  {
    name: "browser_click",
    label: "Click on web page",
    description: "Click an interactive element in the side browser using its ref from browser_read (such as e1).",
    parameters: {
      type: "object",
      properties: { ref: { type: "string", description: "Element ref returned by browser_read (e.g. e1)." } },
      required: ["ref"],
      additionalProperties: false,
    },
  },
  {
    name: "browser_type",
    label: "Type on web page",
    description: "Type text into an input, textarea, or editable element in the side browser using its ref from browser_read.",
    parameters: {
      type: "object",
      properties: {
        ref: { type: "string", description: "Element ref returned by browser_read." },
        text: { type: "string", description: "Text to enter." },
        press_enter: { type: "boolean", description: "Whether to press Enter / submit after typing." },
      },
      required: ["ref", "text"],
      additionalProperties: false,
    },
  },
  {
    name: "browser_scroll",
    label: "Scroll web page",
    description: "Scroll the side browser page up or down.",
    parameters: {
      type: "object",
      properties: {
        direction: { type: "string", enum: ["up", "down"], description: "Scroll direction (default down)." },
        amount_pixels: { type: "number", description: "Distance in pixels (100–4000, default 600)." },
      },
      additionalProperties: false,
    },
  },
  {
    name: "browser_back",
    label: "Go back",
    description: "Navigate back to the previous page in the side browser and return its readable text.",
    parameters: { type: "object", properties: {}, additionalProperties: false },
  },
];

class EmbeddedBrowserTool implements ConversationTool {
  public readonly name: string;
  public readonly label: string;
  public readonly description: string;
  public readonly parameters: ToolParametersSchema;
  public readonly timeoutMilliseconds = BROWSER_TOOL_TIMEOUT_MILLISECONDS;
  public readonly maxResultCharacters: number | undefined;
  /** Browser calls run sequentially so actions do not race on one page. */
  public readonly needsUserAttention = true;
  private readonly bridge: SessionBridge;

  public constructor(definition: BrowserToolDefinition, bridge: SessionBridge) {
    this.name = definition.name;
    this.label = definition.label;
    this.description = definition.description;
    this.parameters = definition.parameters;
    this.maxResultCharacters = definition.name === "browser_read" ? BROWSER_READ_MAX_RESULT_CHARACTERS : undefined;
    this.bridge = bridge;
  }

  public async execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput> {
    if (context.conversationID == null) {
      throw new Error(`"${this.name}" is not available because no conversation is open. Continue without it.`);
    }
    const hostAnswer = await this.bridge.useBrowserTool(this.name, toolArguments, context.conversationID, signal);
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

/** The six embedded-browser tools offered to the conversation model. */
export function browserTools(bridge: SessionBridge): ConversationTool[] {
  return BROWSER_TOOL_DEFINITIONS.map((definition) => new EmbeddedBrowserTool(definition, bridge));
}
