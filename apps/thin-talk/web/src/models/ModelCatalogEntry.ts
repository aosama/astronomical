/**
 * One decoded raw model entry from `/v1/models`. The daemon publishes input
 * modalities, the endpoints each model supports and whether it can call tools,
 * so a chat app can keep only the models that can receive chat requests and
 * offer tools only to models that can use them.
 */
export class ModelCatalogEntry {
  public readonly id: string;
  public readonly inputModalities: readonly string[];
  public readonly supportedEndpoints: readonly string[] | null;
  public readonly supportsToolCalls: boolean;
  /** Whether the model makes images (an image-generation model). */
  public readonly generatesImages: boolean;
  /** The model's context window in tokens, or null when the daemon does not
   * say; conversations are trimmed to fit only when it is known. */
  public readonly contextWindowTokens: number | null;
  /** Advertised reasoning_effort levels (e.g. off, low, high, xhigh); empty
   * when the model does not support selectable reasoning effort. */
  public readonly reasoningEfforts: readonly string[];
  /** Advertised default reasoning effort when `reasoningEfforts` is non-empty. */
  public readonly defaultReasoningEffort: string | null;

  public constructor(init: {
    id: string;
    inputModalities: readonly string[];
    supportedEndpoints: readonly string[] | null;
    supportsToolCalls?: boolean;
    generatesImages?: boolean;
    contextWindowTokens?: number | null;
    reasoningEfforts?: readonly string[];
    defaultReasoningEffort?: string | null;
  }) {
    this.id = init.id;
    this.inputModalities = init.inputModalities;
    this.supportedEndpoints = init.supportedEndpoints;
    this.supportsToolCalls = init.supportsToolCalls === true;
    this.generatesImages = init.generatesImages === true;
    const configuredContextWindow: number | null | undefined = init.contextWindowTokens;
    this.contextWindowTokens = configuredContextWindow != null ? configuredContextWindow : null;
    this.reasoningEfforts = init.reasoningEfforts != null ? [...init.reasoningEfforts] : [];
    const configuredDefaultEffort = init.defaultReasoningEffort ?? null;
    this.defaultReasoningEffort =
      this.reasoningEfforts.length > 0
        ? configuredDefaultEffort !== null && this.reasoningEfforts.includes(configuredDefaultEffort)
          ? configuredDefaultEffort
          : this.reasoningEfforts[0] ?? null
        : null;
  }

  /** Whether the model can be sent an image in a chat request. */
  public get acceptsImages(): boolean {
    return this.supportsChat && this.inputModalities.includes("image");
  }

  public get supportsChat(): boolean {
    const keepsText = this.inputModalities.length === 0 || this.inputModalities.includes("text");
    const keepsChat = this.supportedEndpoints === null || this.supportedEndpoints.some((endpoint) => endpoint.includes("chat"));
    return keepsText && keepsChat;
  }

  public static fromPlain(plain: unknown): ModelCatalogEntry | null {
    if (typeof plain !== "object" || plain === null) {
      return null;
    }
    const record = plain as Record<string, unknown>;
    if (typeof record["id"] !== "string") {
      return null;
    }
    const inputModalities = Array.isArray(record["input_modalities"])
      ? record["input_modalities"].filter((modality): modality is string => typeof modality === "string")
      : [];
    const supportedEndpoints = Array.isArray(record["supported_endpoints"])
      ? record["supported_endpoints"].filter((endpoint): endpoint is string => typeof endpoint === "string")
      : null;
    // Only an explicit `true` counts: a model that does not say it can call
    // tools is offered none, so it never sees declarations it cannot follow.
    const supportsToolCalls = record["supports_tool_calls"] === true;
    const generatesImages = supportedEndpoints !== null && supportedEndpoints.includes("/v1/images/generations");
    const rawContextWindow = record["context_window"];
    const contextWindowTokens =
      typeof rawContextWindow === "number" && Number.isInteger(rawContextWindow) && rawContextWindow > 0 ? rawContextWindow : null;
    const reasoningEfforts = Array.isArray(record["reasoning_efforts"])
      ? record["reasoning_efforts"]
          .filter((effort): effort is string => typeof effort === "string" && effort.trim().length > 0)
          .map((effort) => effort.trim())
      : [];
    const rawDefaultEffort = record["default_reasoning_effort"];
    const defaultReasoningEffort =
      typeof rawDefaultEffort === "string" && reasoningEfforts.includes(rawDefaultEffort.trim())
        ? rawDefaultEffort.trim()
        : reasoningEfforts[0] ?? null;
    return new ModelCatalogEntry({
      id: record["id"],
      inputModalities,
      supportedEndpoints,
      supportsToolCalls,
      generatesImages,
      contextWindowTokens,
      reasoningEfforts,
      defaultReasoningEffort,
    });
  }
}
