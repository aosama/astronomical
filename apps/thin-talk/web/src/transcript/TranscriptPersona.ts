/**
 * Who the conversation is with, as the transcript draws it: plain Thin Talk
 * ("You" and "Assistant"), or Astro with the person's name.
 * The Focus switch moves between the two without touching the conversation.
 */
export class TranscriptPersona {
  public readonly isAstroShown: boolean;
  public readonly nickname: string;
  /** Who answers in this conversation when it is not Astro: "Ground
   * Control" in the helper's conversation, null everywhere else. */
  public readonly helperName: string | null;

  public constructor(init: { isAstroShown: boolean; nickname: string; helperName?: string | null }) {
    this.isAstroShown = init.isAstroShown;
    this.nickname = init.nickname;
    this.helperName = init.helperName ?? null;
  }

  public static classic(): TranscriptPersona {
    return new TranscriptPersona({ isAstroShown: false, nickname: "" });
  }

  /** A stable string for render signatures: a changed persona redraws every
   * message, an unchanged one redraws none. */
  public signature(): string {
    return JSON.stringify([this.isAstroShown, this.nickname, this.helperName]);
  }
}
