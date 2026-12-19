/** Default small on-device speech-recognition model offered when none is installed. */
export const DEFAULT_DICTATION_HUGGINGFACE_ID = "openai/whisper-base";
export const DEFAULT_DICTATION_MODEL_LABEL = "Whisper Base (279 MB)";

export type TranscriptionFailureKind = "no_model" | "busy" | "failed";

export class TranscriptionFetchFailure extends Error {
  public readonly kind: TranscriptionFailureKind;

  public constructor(kind: TranscriptionFailureKind, message: string) {
    super(message);
    this.name = "TranscriptionFetchFailure";
    this.kind = kind;
  }
}

/**
 * Calls the daemon's OpenAI-compatible `POST /v1/audio/transcriptions` endpoint
 * with a `multipart/form-data` WAV upload and queries `/v1/models` for installed
 * speech-recognition capability.
 */
export class TranscriptionClient {
  private readonly daemonBaseURL: string;

  public constructor(daemonBaseURL: string) {
    this.daemonBaseURL = daemonBaseURL;
  }

  /** True when `/v1/models` lists at least one model supporting `/v1/audio/transcriptions`. */
  public async hasInstalledTranscriptionModel(signal?: AbortSignal): Promise<boolean> {
    const modelsReply = await fetch(`${this.daemonBaseURL}/v1/models`, { signal });
    if (!modelsReply.ok) {
      throw new Error(`the engine answered ${modelsReply.status}`);
    }
    const modelsDocument: unknown = await modelsReply.json();
    const modelEntries =
      typeof modelsDocument === "object" && modelsDocument !== null && Array.isArray((modelsDocument as Record<string, unknown>)["data"])
        ? ((modelsDocument as Record<string, unknown>)["data"] as unknown[])
        : [];
    return modelEntries.some((modelEntry) => {
      if (typeof modelEntry !== "object" || modelEntry === null) {
        return false;
      }
      const endpoints = (modelEntry as Record<string, unknown>)["supported_endpoints"];
      return Array.isArray(endpoints) && endpoints.includes("/v1/audio/transcriptions");
    });
  }

  /** Posts base64-encoded WAV bytes to `POST /v1/audio/transcriptions` and returns trimmed text. */
  public async transcribeWavBase64(audioBase64: string, signal?: AbortSignal): Promise<string> {
    const wavBytes = decodeBase64Bytes(audioBase64);
    const wavBlob = new Blob([wavBytes], { type: "audio/wav" });
    const formData = new FormData();
    formData.append("file", wavBlob, "dictation.wav");
    formData.append("response_format", "json");

    let transcriptionReply: Response;
    try {
      transcriptionReply = await fetch(`${this.daemonBaseURL}/v1/audio/transcriptions`, {
        method: "POST",
        body: formData,
        signal,
      });
    } catch (networkError) {
      if (signal?.aborted === true) {
        throw networkError;
      }
      throw new TranscriptionFetchFailure(
        "failed",
        "Could not reach Astronomical's local engine to transcribe your recording.",
      );
    }

    if (!transcriptionReply.ok) {
      throw await TranscriptionClient.classifyFailure(transcriptionReply);
    }

    const transcriptionPayload: unknown = await transcriptionReply.json();
    const rawText =
      typeof transcriptionPayload === "object" && transcriptionPayload !== null
        ? (transcriptionPayload as Record<string, unknown>)["text"]
        : "";
    return typeof rawText === "string" ? rawText.trim() : "";
  }

  private static async classifyFailure(failedReply: Response): Promise<TranscriptionFetchFailure> {
    const { code, message } = await TranscriptionClient.readErrorBody(failedReply);
    if (code === "transcription_model_not_installed" || code === "model_not_found") {
      return new TranscriptionFetchFailure(
        "no_model",
        "Install a speech recognition model to dictate in Thin Talk.",
      );
    }
    if (failedReply.status === 429 || failedReply.status === 503 || code === "engine_busy") {
      return new TranscriptionFetchFailure(
        "busy",
        "The engine is busy right now. Try dictating again in a moment.",
      );
    }
    return new TranscriptionFetchFailure(
      "failed",
      message.length > 0 ? message : `Transcription failed (HTTP ${failedReply.status}).`,
    );
  }

  private static async readErrorBody(failedReply: Response): Promise<{ code: string; message: string }> {
    try {
      const errorDocument: unknown = await failedReply.json();
      const errorRecord =
        typeof errorDocument === "object" && errorDocument !== null
          ? (errorDocument as Record<string, unknown>)["error"]
          : null;
      if (typeof errorRecord === "object" && errorRecord !== null) {
        const typedErrorFields = errorRecord as Record<string, unknown>;
        return {
          code: typeof typedErrorFields["code"] === "string" ? typedErrorFields["code"] : "",
          message: typeof typedErrorFields["message"] === "string" ? typedErrorFields["message"] : "",
        };
      }
    } catch {
      // Ignore malformed error payloads and fall back to HTTP status.
    }
    return { code: "", message: "" };
  }
}

function decodeBase64Bytes(base64Audio: string): Uint8Array<ArrayBuffer> {
  const binaryString = atob(base64Audio);
  const wavArrayBuffer = new ArrayBuffer(binaryString.length);
  const decodedWavBytes = new Uint8Array(wavArrayBuffer);
  for (let byteOffset = 0; byteOffset < binaryString.length; byteOffset += 1) {
    decodedWavBytes[byteOffset] = binaryString.charCodeAt(byteOffset);
  }
  return decodedWavBytes;
}
