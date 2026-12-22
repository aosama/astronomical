import { getCurrentTools, type Api, type AssistantMessage, type Message, type Model, type SimpleStreamOptions, type ImageContent, type TextContent, type TranscriptContext } from "@earendil-works/pi-ai";
import { AssistantMessageEventStream } from "@earendil-works/pi-ai/utils/event-stream";
import { AssistantEventAssembler } from "../agent/AssistantEventAssembler";
import type {
  ChatCompletionContentPart,
  ChatCompletionRequestBody,
  ChatCompletionRequestMessage,
  ChatCompletionRequestTool,
} from "../chat/ChatCompletionRequestBody";
import { ChatFailure } from "../chat/ChatFailure";
import { ChatFailureKind } from "../chat/ChatFailureKind";
import { DaemonClient } from "./DaemonClient";
import type { TurnMetricsTracker } from "../chat/ReplyMetrics";

/**
 * Pi's stream function for one turn, written over DaemonClient instead of
 * Pi's OpenAI adapter. The adapter bundles the OpenAI SDK (about 275 KB
 * minified), adds request headers the daemon's CORS rule rejects, and refuses
 * to send without an API key; going through DaemonClient keeps the request to
 * the fields the daemon reads and the wire code in one tested place.
 *
 * Pi only sees an event stream that ends in `error`, so the classified
 * ChatFailure behind an error is kept here for the turn runner to rethrow,
 * preserving the failure kinds the conversation already knows how to explain.
 */
export class DaemonStreamFunction {
  private readonly client: DaemonClient;
  private readonly turnLifetimeSignal: AbortSignal;
  private readonly temperature: number | null;
  private readonly reasoningEffort: string | null;
  private readonly onActivity: (() => void) | undefined;
  private readonly metricsTracker: TurnMetricsTracker | null;
  private failure: ChatFailure | null = null;

  /** `turnLifetimeSignal` fires when the turn that owns this function ends,
   * so a daemon request can never outlive its turn even when Pi stops
   * listening without aborting the request itself. */
  public constructor(
    client: DaemonClient,
    turnLifetimeSignal: AbortSignal,
    temperature: number | null = null,
    onActivity?: () => void,
    reasoningEffort: string | null = null,
    metricsTracker: TurnMetricsTracker | null = null,
  ) {
    this.client = client;
    this.turnLifetimeSignal = turnLifetimeSignal;
    this.temperature = temperature;
    this.reasoningEffort = reasoningEffort;
    this.onActivity = onActivity;
    this.metricsTracker = metricsTracker;
  }

  /** The classified failure behind the most recent `error` event, if any. */
  public get lastFailure(): ChatFailure | null {
    return this.failure;
  }

  /** Matches Pi's `StreamFn`: returns the event stream at once and fills it as
   * the daemon answers. */
  public stream(model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions): AssistantMessageEventStream {
    const eventStream = new AssistantMessageEventStream();
    const runSignal: AbortSignal | undefined = options?.signal;
    const requestSignal = runSignal != null ? AbortSignal.any([runSignal, this.turnLifetimeSignal]) : this.turnLifetimeSignal;
    void this.run(eventStream, model, context, requestSignal);
    return eventStream;
  }

  private async run(
    eventStream: AssistantMessageEventStream,
    model: Model<Api>,
    context: TranscriptContext,
    requestSignal: AbortSignal,
  ): Promise<void> {
    const assembler = new AssistantEventAssembler(eventStream, model);
    assembler.start();
    this.metricsTracker?.startRound();
    try {
      const requestBody: ChatCompletionRequestBody = {
        model: model.id,
        stream: true,
        messages: DaemonStreamFunction.requestMessages(context.messages),
        stream_options: { include_usage: true },
      };
      const requestTools = DaemonStreamFunction.requestTools(context.messages);
      if (requestTools.length > 0) {
        requestBody.tools = requestTools;
      }
      if (this.temperature !== null) {
        requestBody.temperature = this.temperature;
      }
      if (this.reasoningEffort !== null) {
        requestBody.reasoning_effort = this.reasoningEffort;
      }
      await this.client.streamChatCompletion(
        requestBody,
        requestSignal,
        (chunk) => {
          if (chunk.reasoningDelta.length > 0) {
            this.metricsTracker?.noteReasoningDelta();
          }
          if (chunk.textDelta.length > 0) {
            this.metricsTracker?.noteTextDelta();
          }
          if (chunk.usage !== null) {
            this.metricsTracker?.noteUsage(chunk.usage);
          }
          assembler.apply(chunk);
        },
        this.onActivity,
      );
      this.metricsTracker?.endRound();
      if (requestSignal.aborted) {
        assembler.fail("aborted", "Stopped by the user.");
        return;
      }
      assembler.finish();
    } catch (error) {
      this.metricsTracker?.endRound();
      const failure =
        error instanceof ChatFailure
          ? error
          : new ChatFailure(ChatFailureKind.UNKNOWN, error instanceof Error ? error.message : String(error));
      this.failure = failure;
      assembler.fail("error", failure.message);
    }
  }

  /** Pi's transcript in the daemon's message shape. Reasoning is not sent
   * back: the daemon's chat templates drop earlier turns' thinking anyway, and
   * re-sending it would only spend context. */
  public static requestMessages(transcript: readonly Message[]): ChatCompletionRequestMessage[] {
    const requestMessages: ChatCompletionRequestMessage[] = [];
    // A tool message carries text only in the OpenAI format, so images that
    // tools returned follow as one user message. It goes after the whole run
    // of tool results, because every tool message must directly follow the
    // assistant message that called it.
    let pendingResultImages: ChatCompletionContentPart[] = [];
    const flushResultImages = (): void => {
      if (pendingResultImages.length > 0) {
        requestMessages.push({ role: "user", content: [{ type: "text", text: "The images the tools returned:" }, ...pendingResultImages] });
        pendingResultImages = [];
      }
    };
    for (const transcriptMessage of transcript) {
      if (transcriptMessage.role !== "toolResult") {
        flushResultImages();
      }
      switch (transcriptMessage.role) {
        case "system": {
          const instructions = DaemonStreamFunction.plainText(transcriptMessage.content);
          if (instructions.length > 0) {
            requestMessages.push({ role: "system", content: instructions });
          }
          break;
        }
        case "user":
          requestMessages.push(DaemonStreamFunction.userRequestMessage(transcriptMessage.content));
          break;
        case "assistant":
          requestMessages.push(DaemonStreamFunction.assistantRequestMessage(transcriptMessage));
          break;
        case "toolResult": {
          requestMessages.push({
            role: "tool",
            tool_call_id: transcriptMessage.toolCallId,
            content: DaemonStreamFunction.plainText(transcriptMessage.content),
          });
          pendingResultImages.push(...DaemonStreamFunction.imageParts(transcriptMessage.content));
          break;
        }
      }
    }
    flushResultImages();
    return requestMessages;
  }

  /** The tools the transcript currently declares, in the OpenAI function
   * format. Pi keeps tool declarations in the transcript's system messages. */
  public static requestTools(transcript: readonly Message[]): ChatCompletionRequestTool[] {
    return getCurrentTools(transcript).map((declaredTool) => ({
      type: "function",
      function: { name: declaredTool.name, description: declaredTool.description, parameters: declaredTool.parameters },
    }));
  }

  private static assistantRequestMessage(assistantMessage: AssistantMessage): ChatCompletionRequestMessage {
    const toolCalls = assistantMessage.content.flatMap((contentBlock) =>
      contentBlock.type === "toolCall"
        ? [{
          id: contentBlock.id,
          type: "function" as const,
          function: { name: contentBlock.name, arguments: JSON.stringify(contentBlock.arguments) },
        }]
        : [],
    );
    const content = DaemonStreamFunction.plainText(assistantMessage.content);
    return toolCalls.length > 0 ? { role: "assistant", content, tool_calls: toolCalls } : { role: "assistant", content };
  }

  private static userRequestMessage(content: string | readonly { type: string }[]): ChatCompletionRequestMessage {
    const images = typeof content === "string" ? [] : DaemonStreamFunction.imageParts(content);
    const text = DaemonStreamFunction.plainText(content);
    if (images.length === 0) {
      return { role: "user", content: text };
    }
    return { role: "user", content: text.length > 0 ? [{ type: "text", text }, ...images] : images };
  }

  /** The images in a message's content as inline data URLs. */
  private static imageParts(content: string | readonly { type: string }[]): ChatCompletionContentPart[] {
    if (typeof content === "string") {
      return [];
    }
    return content.flatMap((contentBlock): ChatCompletionContentPart[] => {
      if (contentBlock.type !== "image") {
        return [];
      }
      const imageBlock = contentBlock as ImageContent;
      return [{ type: "image_url", image_url: { url: `data:${imageBlock.mimeType};base64,${imageBlock.data}` } }];
    });
  }

  private static plainText(content: string | readonly { type: string }[]): string {
    if (typeof content === "string") {
      return content;
    }
    let joinedText = "";
    for (const contentBlock of content) {
      if (contentBlock.type === "text") {
        joinedText += (contentBlock as TextContent).text;
      }
    }
    return joinedText;
  }
}
