/** A JSON Schema object describing a tool's arguments, as the model sees it. */
export type ToolParametersSchema = {
  type: "object";
  properties: Record<string, unknown>;
  required?: string[];
  additionalProperties?: boolean;
};

/** An image put in front of a model that can see, as base64 with its type. */
export interface ImageForModel {
  readonly base64: string;
  readonly mimeType: string;
}

/** What a tool hands back: the text the model reads; for the image tool the
 * stored name of the image it generated, which the answer shows; and, when
 * the chat model can see images, the image itself for the model to look at. */
export interface ToolOutput {
  readonly text: string;
  readonly generatedImageName?: string;
  /** The id of the model that made `generatedImageName`, shown on the call's
   * row so the person can see which model drew the picture. */
  readonly generatedImageModelName?: string;
  /** The canvas document created or updated by this tool call, rendered as a
   * clickable card in the transcript. */
  readonly documentID?: string;
  readonly documentTitle?: string;
  readonly imageForModel?: ImageForModel;
  /** The tool did its job, but what it ran did not succeed: a command that
   * exited with an error. The model still reads the whole text, which is
   * what lets it fix the problem, so this is not a thrown error; the
   * transcript only marks the step as failed for the person. */
  readonly ranUnsuccessfully?: boolean;
}

/** Snapshot of one attached file whose extracted text is already held in the
 * conversation, allowing the `read` tool to serve it seamlessly if a small
 * model reflexively calls `read` on an inline-only attachment. */
export interface InlineAttachedFile {
  readonly label: string;
  readonly workFolderPath: string | null;
  readonly handedOverPath: string | null;
  readonly inlineText: string;
  readonly isInlineTextTruncated: boolean;
}

/** What a tool knows about the turn that called it. */
export interface ToolCallContext {
  /** The conversation being answered, or null when none is open; approvals
   * for tools that touch the Mac are remembered per conversation. */
  readonly conversationID: string | null;
  /** The chat model answering the turn. */
  readonly modelID: string;
  /** The selected model's context window in tokens, when the daemon reports it. */
  readonly contextWindowTokens?: number | null;
  /** Attached files carrying inline text in the active conversation, newest first. */
  readonly attachedFiles?: readonly InlineAttachedFile[];
}

/**
 * One capability the model may call while answering. Tools are plain objects
 * in Thin Talk's own terms; the turn runner adapts them to the agent loop and
 * applies the shared limits (timeout, result cap), so a tool only does its job
 * and stays testable without the loop.
 */
export interface ConversationTool {
  /** The name the model calls; lowercase with underscores. */
  readonly name: string;
  /** The short label the transcript shows for a step ("Current time"). */
  readonly label: string;
  /** What the tool does, written for the model deciding whether to call it. */
  readonly description: string;
  readonly parameters: ToolParametersSchema;
  /** How long one call may run; the shared default applies when absent. A
   * tool that waits on the daemon (image generation) needs longer. */
  readonly timeoutMilliseconds?: number;
  /** Maximum characters of text this tool's result may return before shared
   * capping kicks in. Paginated reading tools (files, transcripts, web pages)
   * set this above their own page size so continuation footers are never cut. */
  readonly maxResultCharacters?: number;
  /** Set for a tool that asks the user something (an approval sheet, an open
   * panel). The loop then runs such calls one after another, never two
   * sheets at once. */
  readonly needsUserAttention?: boolean;
  /** Runs the tool with validated arguments and returns the text the model
   * reads, or a ToolOutput when it also produced an image. Throwing reports a
   * failed step to the model. The signal fires on a user stop or a timeout. */
  execute(toolArguments: Record<string, unknown>, signal: AbortSignal, context: ToolCallContext): Promise<string | ToolOutput>;
}
