/** The speeds Speak offers, slowest first. Four steps cover what people ask
 * for (a little slower to follow along, a little faster to skim) without a
 * slider whose odd in-between values a voice model may render poorly. */
export const SPEECH_SPEEDS: readonly number[] = [0.75, 1, 1.25, 1.5];

/** The voice's own pace; a request at this speed leaves `speed` out. */
export const NATURAL_SPEECH_SPEED = 1;

/**
 * The voice the person chose for Speak: which voice model reads, in which of
 * its voices, and how fast. Saved with the chat window's preferences and sent
 * with every piece of a reading, so one reply never changes voice partway.
 * No choice at all (null) leaves the engine to pick its default voice.
 */
export class VoiceChoice {
  public readonly voiceModelID: string;
  public readonly voiceName: string;
  public readonly speed: number;

  /** A speed Speak does not offer falls back to the natural pace, so a
   * hand-edited or older preference can never send an odd value. */
  public constructor(init: { voiceModelID: string; voiceName: string; speed?: number }) {
    this.voiceModelID = init.voiceModelID;
    this.voiceName = init.voiceName;
    const requestedSpeed = init.speed ?? NATURAL_SPEECH_SPEED;
    this.speed = SPEECH_SPEEDS.includes(requestedSpeed) ? requestedSpeed : NATURAL_SPEECH_SPEED;
  }

  public withSpeed(speed: number): VoiceChoice {
    return new VoiceChoice({ voiceModelID: this.voiceModelID, voiceName: this.voiceName, speed });
  }

  public toPlain(): { voiceModelID: string; voiceName: string; speed: number } {
    return { voiceModelID: this.voiceModelID, voiceName: this.voiceName, speed: this.speed };
  }

  /** A saved choice, or null when nothing usable was saved. */
  public static fromPlain(plain: unknown): VoiceChoice | null {
    if (typeof plain !== "object" || plain === null) {
      return null;
    }
    const record = plain as Record<string, unknown>;
    const voiceModelID = record["voiceModelID"];
    const voiceName = record["voiceName"];
    if (typeof voiceModelID !== "string" || voiceModelID.length === 0 || typeof voiceName !== "string" || voiceName.length === 0) {
      return null;
    }
    const speed = typeof record["speed"] === "number" ? record["speed"] : NATURAL_SPEECH_SPEED;
    return new VoiceChoice({ voiceModelID, voiceName, speed });
  }
}
