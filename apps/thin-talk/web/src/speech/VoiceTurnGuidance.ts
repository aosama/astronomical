/** Turn-scoped voice callbacks bound to one streamed assistant reply only. */
export interface VoiceTurnCallbacks {
  readonly turnInstructions: string;
  readonly onAssistantTextDelta: (delta: string) => void;
  readonly onTurnSettled: (completedNormally: boolean) => void;
}

/** Tracks one turn-scoped voice stream hook so typed turns never inherit
 * voice guidance and every voice turn settles at most once. */
export class VoiceTurnHookState {
  private pending: VoiceTurnCallbacks | null = null;
  private active: VoiceTurnCallbacks | null = null;

  public armForNextTurn(callbacks: VoiceTurnCallbacks): void {
    const displacedPending = this.pending;
    this.settleActive(false);
    displacedPending?.onTurnSettled(false);
    this.pending = callbacks;
  }

  public activatePending(): VoiceTurnCallbacks | null {
    this.active = this.pending;
    this.pending = null;
    return this.active;
  }

  public forwardAssistantText(delta: string): void {
    this.active?.onAssistantTextDelta(delta);
  }

  public settleActive(completedNormally: boolean): void {
    const callbacks = this.active;
    this.active = null;
    this.pending = null;
    callbacks?.onTurnSettled(completedNormally);
  }
}

/** Canonical catalog ID and user-facing label for the default local TTS voice model. */
export const DEFAULT_VOICE_HUGGINGFACE_ID = "mlx-community/Kokoro-82M-bf16";
export const DEFAULT_VOICE_MODEL_LABEL = "Kokoro Voice";

/**
 * Turn-scoped instruction injected only on Voice Mode turns (never persisted
 * into conversation custom instructions or applied to typed turns).
 *
 * Keeps spoken replies direct and listener-friendly while letting the model
 * retain full reasoning, tool calling, and rich visual Canvas/Markdown output.
 */
export const VOICE_TURN_GUIDANCE = [
  "The user is speaking to you in live Voice Mode and your prose reply will be read aloud with text-to-speech.",
  "Respond in natural, concise spoken prose (typically 2 to 4 sentences) unless the user asks for depth.",
  "Do not recite raw URLs, file paths, JSON, markdown punctuation, or code syntax aloud.",
  "When code, tables, structured data, or long documents are helpful, put them in a Markdown block or Document Canvas and briefly summarize the result in plain spoken words.",
  "Use your reasoning and tools normally before answering.",
].join(" ");
