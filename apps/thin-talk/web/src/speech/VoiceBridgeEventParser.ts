export type VoiceSessionEvent =
  | { readonly type: "level"; readonly level: number }
  | { readonly type: "speechStarted" }
  | { readonly type: "bargeIn" }
  | {
      readonly type: "utterance";
      readonly audioBase64: string;
      readonly mimeType: string;
      readonly durationMilliseconds: number;
    }
  | { readonly type: "speechAudioFinished"; readonly generation: number }
  | { readonly type: "speechAudioInterrupted"; readonly generation: number }
  | { readonly type: "ended"; readonly reason: string };

/** Parses one untrusted host-pushed JSON event from `window.__thintalkVoiceEvents`. */
export function parseVoiceSessionEvent(rawEvent: unknown): VoiceSessionEvent | null {
  if (typeof rawEvent !== "object" || rawEvent === null) {
    return null;
  }
  const voiceEventRecord = rawEvent as Record<string, unknown>;
  switch (voiceEventRecord["type"]) {
    case "level":
      return typeof voiceEventRecord["level"] === "number" && Number.isFinite(voiceEventRecord["level"])
        ? { type: "level", level: Math.max(0, Math.min(1, voiceEventRecord["level"])) }
        : null;
    case "speechStarted":
      return { type: "speechStarted" };
    case "bargeIn":
      return { type: "bargeIn" };
    case "utterance":
      if (typeof voiceEventRecord["audioBase64"] !== "string" || voiceEventRecord["audioBase64"].length === 0) {
        return null;
      }
      return {
        type: "utterance",
        audioBase64: voiceEventRecord["audioBase64"],
        mimeType: typeof voiceEventRecord["mimeType"] === "string" ? voiceEventRecord["mimeType"] : "audio/wav",
        durationMilliseconds:
          typeof voiceEventRecord["durationMilliseconds"] === "number"
            ? voiceEventRecord["durationMilliseconds"]
            : 0,
      };
    case "speechAudioFinished":
      return typeof voiceEventRecord["generation"] === "number" && Number.isFinite(voiceEventRecord["generation"])
        ? { type: "speechAudioFinished", generation: voiceEventRecord["generation"] }
        : null;
    case "speechAudioInterrupted":
      return typeof voiceEventRecord["generation"] === "number" && Number.isFinite(voiceEventRecord["generation"])
        ? { type: "speechAudioInterrupted", generation: voiceEventRecord["generation"] }
        : null;
    case "ended":
      return {
        type: "ended",
        reason: typeof voiceEventRecord["reason"] === "string" ? voiceEventRecord["reason"] : "ended",
      };
    default:
      return null;
  }
}
