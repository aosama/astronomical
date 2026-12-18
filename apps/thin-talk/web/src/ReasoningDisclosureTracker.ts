import { REASONING_ACTIVE_ATTRIBUTE } from "./ReasoningDisclosure";

/**
 * Tracks per-disclosure expand/collapse intent across morphdom patches so a
 * reader's manual choice survives streaming updates, folds each thought away
 * once when the model moves on, and prunes state when messages leave the view.
 */
export class ReasoningDisclosureTracker {
  private readonly openByDisclosureID = new Map<string, boolean>();
  private readonly terminalCollapseApplied = new Set<string>();
  private readonly withToggleListener = new WeakSet<HTMLDetailsElement>();
  private suppressRecording = false;

  private readonly handleToggle = (event: Event): void => {
    if (this.suppressRecording) {
      return;
    }
    const target = event.target;
    if (!(target instanceof HTMLDetailsElement) || target.id.length === 0) {
      return;
    }
    this.openByDisclosureID.set(target.id, target.open);
  };

  /** Runs a DOM mutation while suppressing toggle recording, then reconciles
   * every reasoning disclosure inside `article`. */
  public duringMutation(article: HTMLElement, mutate: () => void): void {
    this.suppressRecording = true;
    try {
      mutate();
      this.reconcile(article);
    } finally {
      this.suppressRecording = false;
    }
  }

  /** Drops stored disclosure state for a message removed from the transcript. */
  public pruneMessage(messageID: string): void {
    const exactID = `reasoning:${messageID}`;
    const prefix = `${exactID}:`;
    for (const disclosureID of this.openByDisclosureID.keys()) {
      if (disclosureID === exactID || disclosureID.startsWith(prefix)) {
        this.openByDisclosureID.delete(disclosureID);
      }
    }
    for (const disclosureID of this.terminalCollapseApplied) {
      if (disclosureID === exactID || disclosureID.startsWith(prefix)) {
        this.terminalCollapseApplied.delete(disclosureID);
      }
    }
  }

  private reconcile(article: HTMLElement): void {
    for (const disclosure of article.querySelectorAll<HTMLDetailsElement>("details.reasoning")) {
      if (disclosure.id.length === 0) {
        continue;
      }
      if (!this.withToggleListener.has(disclosure)) {
        disclosure.addEventListener("toggle", this.handleToggle);
        this.withToggleListener.add(disclosure);
      }
      this.reconcileOne(disclosure);
    }
  }

  private reconcileOne(disclosure: HTMLDetailsElement): void {
    const disclosureID = disclosure.id;
    const isBeingWritten = disclosure.getAttribute(REASONING_ACTIVE_ATTRIBUTE) === "true";
    if (!isBeingWritten && !this.terminalCollapseApplied.has(disclosureID)) {
      this.terminalCollapseApplied.add(disclosureID);
      this.openByDisclosureID.delete(disclosureID);
      if (disclosure.open) {
        disclosure.open = false;
      }
      return;
    }
    const recordedPreference = this.openByDisclosureID.get(disclosureID);
    const desiredOpen = recordedPreference != null ? recordedPreference : isBeingWritten;
    if (disclosure.open !== desiredOpen) {
      disclosure.open = desiredOpen;
    }
  }
}
