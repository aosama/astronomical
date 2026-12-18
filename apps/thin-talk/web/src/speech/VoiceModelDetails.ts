/** One installed voice model, as the engine's model list describes it. */
export interface VoiceModelDetails {
  readonly id: string;
  /** The names a request's `voice` accepts, in the engine's order. */
  readonly voices: readonly string[];
  /** The voice a request without `voice` is spoken in. */
  readonly defaultVoice: string;
  /** Whether the model can read at a speed other than its natural pace. */
  readonly supportsSpeed: boolean;
}

const SPEECH_ENDPOINT_PATH = "/v1/audio/speech";

/**
 * The voice models in a `GET /v1/models` answer: every model that serves the
 * speech endpoint. A model that lists no voices is still a voice model (the
 * engine picks its voice), so it is kept with an empty list. Anything else in
 * the answer, or an answer that is not a model list, yields no models.
 */
export function voiceModelDetailsFrom(modelList: unknown): VoiceModelDetails[] {
  const listedModels = typeof modelList === "object" && modelList !== null ? (modelList as Record<string, unknown>)["data"] : null;
  if (!Array.isArray(listedModels)) {
    return [];
  }
  const voiceModels: VoiceModelDetails[] = [];
  for (const listedModel of listedModels as unknown[]) {
    const modelRecord = typeof listedModel === "object" && listedModel !== null ? (listedModel as Record<string, unknown>) : {};
    const supportedEndpoints = modelRecord["supported_endpoints"];
    const modelID = modelRecord["id"];
    if (!Array.isArray(supportedEndpoints) || !supportedEndpoints.includes(SPEECH_ENDPOINT_PATH) || typeof modelID !== "string") {
      continue;
    }
    const advertisedVoices = Array.isArray(modelRecord["voices"]) ? (modelRecord["voices"] as unknown[]) : [];
    const voices = advertisedVoices.filter((voiceName): voiceName is string => typeof voiceName === "string" && voiceName.length > 0);
    const advertisedDefault = modelRecord["default_voice"];
    const defaultVoice = typeof advertisedDefault === "string" && voices.includes(advertisedDefault) ? advertisedDefault : (voices[0] ?? "");
    voiceModels.push({ id: modelID, voices, defaultVoice, supportsSpeed: modelRecord["supports_speed"] === true });
  }
  return voiceModels;
}
