/**
 * A discovered chat-capable Library model the user can send messages to. The
 * daemon models an OpenAI-compatible model list; vision models advertise an
 * "image" input modality, so attachment can be offered only when the model
 * supports it.
 */
export class ChatModel {
  public readonly id: string;
  public readonly name: string;
  public readonly inputModalities: readonly string[];
  /** Whether the daemon says this model can call tools. */
  public readonly supportsToolCalls: boolean;
  /** The model's context window in tokens, or null when unknown. */
  public readonly contextWindowTokens: number | null;
  /** Advertised reasoning effort levels, or empty when unsupported. */
  public readonly reasoningEfforts: readonly string[];
  /** Advertised default reasoning effort when `reasoningEfforts` is non-empty. */
  public readonly defaultReasoningEffort: string | null;

  public constructor(init: {
    id: string;
    name: string;
    inputModalities: readonly string[];
    supportsToolCalls?: boolean;
    contextWindowTokens?: number | null;
    reasoningEfforts?: readonly string[];
    defaultReasoningEffort?: string | null;
  }) {
    this.id = init.id;
    this.name = init.name;
    this.inputModalities = init.inputModalities;
    this.supportsToolCalls = init.supportsToolCalls === true;
    const configuredContextWindow: number | null | undefined = init.contextWindowTokens;
    this.contextWindowTokens = configuredContextWindow != null ? configuredContextWindow : null;
    this.reasoningEfforts = init.reasoningEfforts != null ? [...init.reasoningEfforts] : [];
    const configuredDefault = init.defaultReasoningEffort ?? null;
    this.defaultReasoningEffort =
      this.reasoningEfforts.length > 0
        ? configuredDefault !== null && this.reasoningEfforts.includes(configuredDefault)
          ? configuredDefault
          : this.reasoningEfforts[0] ?? null
        : null;
  }

  /** Whether the loaded model can accept images. */
  public get supportsVision(): boolean {
    return this.inputModalities.includes("image");
  }
}
