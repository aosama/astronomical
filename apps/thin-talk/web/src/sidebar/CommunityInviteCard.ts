import { makeElement } from "../astro/AstroDom";
import { DISCORD_INVITE_URL } from "../daemon/ProjectLinks";

/** What the window shows at one moment, as far as the invitation cares. */
export interface ReplyMoment {
  isStreaming: boolean;
  isFailureShown: boolean;
  /** Whether the newest message is a reply from the model with words in it. */
  newestIsWrittenReply: boolean;
}

/** Whether a reply has just finished well: the model was writing a moment
 * ago, has stopped, nothing failed, and its reply has words in it. A reply
 * that was stopped empty, or that failed, is not a moment to celebrate. */
export function replyJustFinished(wasStreaming: boolean, moment: ReplyMoment): boolean {
  return wasStreaming && !moment.isStreaming && !moment.isFailureShown && moment.newestIsWrittenReply;
}

/**
 * Invites the person to the community, once.
 *
 * It appears after the first reply that finishes, when the app has just
 * worked and there is a reason to care, never at first launch. Either
 * answer is remembered and the card does not return; the Help menu keeps the
 * same link for later. Joining opens the person's own browser, so the app
 * still contacts nobody.
 */
export class CommunityInviteCard {
  private readonly cardElement: HTMLElement;
  private readonly openExternal: (address: string) => void;
  private readonly hasAnswered: () => boolean;
  private readonly recordAnswered: () => void;
  private readonly isCrowded: () => boolean;

  public constructor(init: {
    document: Document;
    placeAfter: HTMLElement;
    openExternal: (address: string) => void;
    hasAnswered: () => boolean;
    recordAnswered: () => void;
    /** True while something more pressing is on show, such as a problem
     * report: the invitation waits for a later reply. */
    isCrowded?: () => boolean;
  }) {
    this.openExternal = init.openExternal;
    this.hasAnswered = init.hasAnswered;
    this.recordAnswered = init.recordAnswered;
    this.isCrowded = init.isCrowded ?? (() => false);
    this.cardElement = makeElement(init.document, "aside", "problem-report");
    this.cardElement.dataset.testid = "community-invite";
    this.cardElement.hidden = true;
    init.placeAfter.after(this.cardElement);
  }

  public get element(): HTMLElement {
    return this.cardElement;
  }

  /** Call when a reply has finished without a failure. */
  public replyFinished(): void {
    if (this.hasAnswered() || !this.cardElement.hidden || this.isCrowded()) {
      return;
    }
    const document = this.cardElement.ownerDocument;
    const notNowButton = this.button("Not now", "community-invite-decline", "problem-report__decline", () => this.answer(false));
    const joinButton = this.button("Join Discord", "community-invite-join", "problem-report__send", () => this.answer(true));
    const buttonRow = makeElement(document, "div", "problem-report__actions");
    buttonRow.append(notNowButton, joinButton);
    this.cardElement.replaceChildren(
      makeElement(document, "p", "problem-report__heading", "Questions or ideas?"),
      makeElement(document, "p", "problem-report__explanation", "Join the Astronomical community on Discord to ask for help and see what's new. You'll find this link again in the Help menu."),
      buttonRow,
    );
    this.cardElement.hidden = false;
  }

  private button(label: string, testID: string, className: string, onPress: () => void): HTMLButtonElement {
    const button = makeElement(this.cardElement.ownerDocument, "button", className, label);
    button.type = "button";
    button.dataset.testid = testID;
    button.addEventListener("click", onPress);
    return button;
  }

  private answer(isJoining: boolean): void {
    this.recordAnswered();
    if (isJoining) {
      this.openExternal(DISCORD_INVITE_URL);
    }
    this.cardElement.hidden = true;
    this.cardElement.replaceChildren();
  }
}
