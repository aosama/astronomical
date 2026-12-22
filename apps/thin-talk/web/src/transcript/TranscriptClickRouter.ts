import {
  BRANCH_NEXT_ACTION,
  BRANCH_PREV_ACTION,
  COPY_CODE_ACTION,
  COPY_IMAGE_ACTION,
  EDIT_MESSAGE_ACTION,
  EXPORT_ANSWER_ACTION,
  OPEN_DOCUMENT_ACTION,
  SAVE_IMAGE_ACTION,
  SPEAK_ANSWER_ACTION,
} from "./Renderer";
import { STOP_SPEAK_ACTION } from "../speech/SpeakButtonSync";
import { PRINT_BOOKLET_ACTION, STARTER_PROMPT_ACTION } from "./CraftRibbon";
import { TranscriptAction } from "./TranscriptAction";

/** Long enough to read, short enough that a second copy is not held up. */
const COPIED_CONFIRMATION_MILLISECONDS = 1500;

export interface TranscriptClickHandlers {
  readonly onAction: (action: TranscriptAction) => void;
  readonly onEditMessage: (messageID: string) => void;
}

const copiedResetTimers = new WeakMap<Element, ReturnType<typeof setTimeout>>();

/** Shows a brief "Copied" confirmation on a copy button. Rapid repeat clicks
 * clear and restart the timer instead of letting the first timer revert early. */
function confirmCopied(copyButton: Element): void {
  const existingTimer = copiedResetTimers.get(copyButton);
  if (existingTimer !== undefined) {
    clearTimeout(existingTimer);
  }
  const restingLabel = copyButton.getAttribute("data-resting-label") ?? copyButton.textContent ?? "Copy";
  copyButton.setAttribute("data-resting-label", restingLabel);
  copyButton.textContent = "Copied";
  const resetTimer = setTimeout(() => {
    copiedResetTimers.delete(copyButton);
    copyButton.textContent = restingLabel;
  }, COPIED_CONFIRMATION_MILLISECONDS);
  copiedResetTimers.set(copyButton, resetTimer);
}

/** Routes delegated clicks inside the transcript inner container to actions,
 * inline editing, or external link opening. */
export function dispatchTranscriptClick(event: MouseEvent, handlers: TranscriptClickHandlers): void {
  const target = event.target;
  if (!(target instanceof Element)) {
    return;
  }
  const actionButton = target.closest("button[data-action]");
  if (actionButton) {
    dispatchActionButton(actionButton, handlers);
    return;
  }
  const anchor = target.closest("a[href]");
  if (anchor) {
    event.preventDefault();
    const hrefDetail = anchor.getAttribute("href") ?? "";
    handlers.onAction(new TranscriptAction({ kind: "openExternal", messageID: "", detail: hrefDetail }));
  }
}

function dispatchActionButton(actionButton: Element, handlers: TranscriptClickHandlers): void {
  const article = actionButton.closest("[data-message-id]");
  const messageID = article instanceof HTMLElement ? article.dataset.messageId ?? "" : "";
  const kind = actionButton.getAttribute("data-action");
  if (kind === "copy") {
    handlers.onAction(new TranscriptAction({ kind: "copy", messageID, detail: "" }));
    confirmCopied(actionButton);
  } else if (kind === SAVE_IMAGE_ACTION || kind === COPY_IMAGE_ACTION) {
    const storedImageName = actionButton.getAttribute("data-image-name") ?? "";
    handlers.onAction(
      new TranscriptAction({ kind: kind === SAVE_IMAGE_ACTION ? "saveImage" : "copyImage", messageID: "", detail: storedImageName }),
    );
    if (kind === COPY_IMAGE_ACTION) {
      confirmCopied(actionButton);
    }
  } else if (kind === EXPORT_ANSWER_ACTION) {
    handlers.onAction(new TranscriptAction({ kind: "exportAnswer", messageID, detail: "" }));
  } else if (kind === SPEAK_ANSWER_ACTION) {
    handlers.onAction(new TranscriptAction({ kind: "speakAnswer", messageID, detail: "" }));
  } else if (kind === STOP_SPEAK_ACTION) {
    handlers.onAction(new TranscriptAction({ kind: "stopSpeakAnswer", messageID: "", detail: "" }));
  } else if (kind === EDIT_MESSAGE_ACTION && messageID.length > 0) {
    handlers.onEditMessage(messageID);
  } else if (kind === BRANCH_PREV_ACTION || kind === BRANCH_NEXT_ACTION) {
    handlers.onAction(new TranscriptAction({ kind: "switchAlternate", messageID, detail: kind === BRANCH_PREV_ACTION ? "-1" : "1" }));
  } else if (kind === OPEN_DOCUMENT_ACTION || kind === PRINT_BOOKLET_ACTION) {
    const documentID = actionButton.getAttribute("data-document-id") ?? "";
    if (documentID.length > 0) {
      handlers.onAction(
        new TranscriptAction({
          kind: kind === PRINT_BOOKLET_ACTION ? "printBooklet" : "openDocument",
          messageID: "",
          detail: documentID,
        }),
      );
    }
  } else if (kind === STARTER_PROMPT_ACTION) {
    const prompt = actionButton.getAttribute("data-prompt") ?? "";
    if (prompt.length > 0) {
      handlers.onAction(new TranscriptAction({ kind: "starterPrompt", messageID: "", detail: prompt }));
    }
  } else if (kind === COPY_CODE_ACTION) {
    const copiedCode = actionButton.closest(".code-block")?.querySelector("pre > code")?.textContent ?? "";
    handlers.onAction(new TranscriptAction({ kind: "copy", messageID: "", detail: copiedCode }));
    confirmCopied(actionButton);
  }
}
