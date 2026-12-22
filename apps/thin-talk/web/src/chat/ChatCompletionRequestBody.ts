/** One tool call an assistant message made, as the daemon receives it back. */
export interface ChatCompletionRequestToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

/** One part of a message that mixes text and images, in the OpenAI format the
 * daemon accepts; an image travels inline as a data URL. */
export type ChatCompletionContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

/** One message as the daemon's chat completion endpoint receives it. */
export type ChatCompletionRequestMessage =
  | { role: "system"; content: string }
  | { role: "user"; content: string | ChatCompletionContentPart[] }
  | { role: "assistant"; content: string; tool_calls?: ChatCompletionRequestToolCall[] }
  | { role: "tool"; tool_call_id: string; content: string };

/** One tool the model may call, in the OpenAI function format. */
export interface ChatCompletionRequestTool {
  type: "function";
  function: { name: string; description: string; parameters: unknown };
}

/**
 * The streaming chat completion request Thin Talk sends. It carries no
 * `thinking_budget`: the model thinks as long as it needs, bounded only by its
 * output limit, because a capped model can stop mid-thought and answer
 * worse. `tools` is present only when the turn offers tools, so a plain turn
 * carries no declarations.
 */
export interface ChatCompletionRequestBody {
  model: string;
  stream: true;
  messages: ChatCompletionRequestMessage[];
  tools?: ChatCompletionRequestTool[];
  /** Left out for ordinary conversations, so the temperature the person set
   * for the model applies; sent only by a turn that needs its own. */
  temperature?: number;
  /** Sent only for models that advertise `reasoning_efforts` (e.g. off, low,
   * high, xhigh); omitted for models without effort levels. */
  reasoning_effort?: string;
  /** Asks the daemon to include token usage in the closing stream chunk. */
  stream_options?: { include_usage: boolean };
}
