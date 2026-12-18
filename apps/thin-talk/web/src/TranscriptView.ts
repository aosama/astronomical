import {
  CODE_BLOCK_TOOLS_CLASS,
  COPY_CODE_ACTION,
  COPY_IMAGE_ACTION,
  EXPORT_ANSWER_ACTION,
  OPEN_DOCUMENT_ACTION,
  Renderer,
  SAVE_IMAGE_ACTION,
  SPEAK_ANSWER_ACTION,
} from "./Renderer";
import { TranscriptMessage } from "./TranscriptMessage";
import { TranscriptAction } from "./TranscriptAction";
import { ChatRole } from "./ChatRole";
import { ChatMessageState } from "./ChatMessageState";
import { ReasoningDisclosureTracker } from "./ReasoningDisclosureTracker";
import type { TranscriptPersona } from "./TranscriptPersona";
import { applySpeechToButtons, STOP_SPEAK_ACTION } from "./speech/SpeakButtonSync";
import type { SpeechState } from "./speech/SpeechState";
import { isWithinFollowThreshold, preferredScrollBehavior } from "./JumpToLatestButton";
import morphdom from "morphdom";

/** Long enough to read, short enough that a second copy is not held up. */
const COPIED_CONFIRMATION_MILLISECONDS = 1500;
/** Brief spotlight on a message jumped to from sidebar search. */
const MESSAGE_HIGHLIGHT_MILLISECONDS = 2200;

/** The transcript half of one surface refresh. */
export interface TranscriptSnapshot {
  messages: readonly TranscriptMessage[];
  notice: string | null;
  /** True when the notice tells the person to do something before the
   * window can work (quit another copy), so it is drawn to be read. Other
   * notices describe a wait that ends by itself and stay quiet. */
  noticeAsksForAction?: boolean;
}

/**
 * Conversation transcript layer.
 *
 * This class turns each message into a DOM article, reports interactions back,
 * and owns nothing else. The rendering rules themselves live in Renderer.
 *
 * Two properties matter for a streaming conversation:
 *
 * 1. Only the message that changed is patched, so a growing answer never
 *    re-renders the conversation and finished blocks keep their DOM identity.
 * 2. Failures are reported rather than swallowed, because a canvas that renders
 *    nothing while throwing nothing is indistinguishable from a broken model.
 */
export class TranscriptView {
  private readonly transcript: HTMLElement;
  private readonly emptyState: HTMLElement;
  private readonly emptyStateNotice: HTMLElement | null;
  private readonly renderer: Renderer;
  private readonly onAction: (action: TranscriptAction) => void;
  private readonly onError: (detail: string) => void;
  private readonly inner: HTMLElement;
  private readonly articlesByMessageID = new Map<string, HTMLElement>();
  private readonly disclosures = new ReasoningDisclosureTracker();
  // Last-rendered content signature per message: unchanged bubbles skip the
  // markdown parse and DOM diff entirely.
  private readonly renderedSignatures = new Map<string, string>();
  private pendingMessages: TranscriptMessage[] = [];
  private flushRequested = false;
  private followScroll = true;
  /** True while a programmatic jump-to-latest smooth scroll is animating down,
   * so intermediate scroll events do not flash the button back on. */
  private isJumpingToLatest = false;
  private onFollowChange: ((isAway: boolean) => void) | null = null;
  // The last snapshot drawn, so a persona change can redraw the conversation
  // without waiting for the controller to publish again.
  private latestSnapshot: TranscriptSnapshot | null = null;
  // The newest answer: only its Astro animates, so a long chat stays calm.
  private latestAssistantMessageID: string | null = null;
  private latestSpeechState: SpeechState | null = null;
  private latestSpeechBlocked = false;
  private pendingScrollMessageID: string | null = null;
  private highlightedArticle: HTMLElement | null = null;
  private highlightTimer: ReturnType<typeof setTimeout> | null = null;

  public constructor(init: {
    transcript: HTMLElement;
    emptyState: HTMLElement;
    renderer: Renderer;
    onAction: (action: TranscriptAction) => void;
    onError: (detail: string) => void;
  }) {
    this.transcript = init.transcript;
    this.emptyState = init.emptyState;
    this.emptyStateNotice = init.emptyState.querySelector("#empty-state-notice");
    this.renderer = init.renderer;
    this.onAction = init.onAction;
    this.onError = init.onError;
    this.inner = document.createElement("div");
    this.inner.className = "transcript__inner";
    this.transcript.appendChild(this.inner);
    this.transcript.addEventListener("scroll", () => {
      if (this.isJumpingToLatest) {
        if (this.shouldFollowScroll()) {
          this.isJumpingToLatest = false;
          this.followScroll = true;
          this.onFollowChange?.(false);
        }
        return;
      }
      this.followScroll = this.shouldFollowScroll();
      this.onFollowChange?.(!this.followScroll);
    });
    const cancelJumpOnUserScroll = (): void => {
      this.isJumpingToLatest = false;
    };
    this.transcript.addEventListener("wheel", cancelJumpOnUserScroll, { passive: true });
    this.transcript.addEventListener("pointerdown", cancelJumpOnUserScroll, { passive: true });
    this.inner.addEventListener("click", (event) => this.handleClick(event));
  }

  /** Renders one snapshot: removes articles the snapshot no longer carries,
   * patches the rest, and updates the empty state. */
  public render(snapshot: TranscriptSnapshot): void {
    this.latestSnapshot = snapshot;
    this.markLatestAssistantMessage(snapshot);
    const incomingIDs = new Set(snapshot.messages.map((message) => message.id));
    for (const [messageID, article] of this.articlesByMessageID) {
      if (!incomingIDs.has(messageID)) {
        this.inner.removeChild(article);
        this.articlesByMessageID.delete(messageID);
        this.renderedSignatures.delete(messageID);
        this.disclosures.pruneMessage(messageID);
      }
    }
    if (snapshot.messages.length === 0) {
      this.isJumpingToLatest = false;
      this.followScroll = true;
      this.onFollowChange?.(false);
    }
    for (const message of snapshot.messages) {
      if (this.messageNeedsRender(message)) {
        this.pendingMessages.push(message);
      }
    }
    this.emptyState.hidden = snapshot.messages.length > 0;
    if (this.emptyStateNotice) {
      if (snapshot.messages.length > 0) {
        this.emptyStateNotice.textContent = "";
      } else {
        const configuredNotice: string | null = snapshot.notice;
        this.emptyStateNotice.textContent = configuredNotice != null ? configuredNotice : "";
      }
      const asksForAction = snapshot.messages.length === 0 && snapshot.notice != null && snapshot.noticeAsksForAction === true;
      this.emptyStateNotice.classList.toggle("empty-state__notice--asks", asksForAction);
    }
    this.scheduleFlush();
  }

  /** Switches between classic Thin Talk and Astro. The persona is part of every
   * message's signature, so the redraw below repaints each message once. */
  public setPersona(persona: TranscriptPersona): void {
    this.renderer.setPersona(persona);
    if (this.latestSnapshot !== null) {
      this.render(this.latestSnapshot);
    }
  }

  private markLatestAssistantMessage(snapshot: TranscriptSnapshot): void {
    const assistantMessages = snapshot.messages.filter((message) => message.role === ChatRole.ASSISTANT);
    const newestAssistantMessage = assistantMessages[assistantMessages.length - 1];
    const newestAssistantMessageID = newestAssistantMessage !== undefined ? newestAssistantMessage.id : null;
    if (newestAssistantMessageID === this.latestAssistantMessageID) {
      return;
    }
    const previousLatestID = this.latestAssistantMessageID;
    if (previousLatestID !== null) {
      this.articlesByMessageID.get(previousLatestID)?.classList.remove("message--latest");
    }
    this.latestAssistantMessageID = newestAssistantMessageID;
    if (newestAssistantMessageID !== null) {
      this.articlesByMessageID.get(newestAssistantMessageID)?.classList.add("message--latest");
    }
  }

  /**
   * A message re-renders only when something the renderer reads — the
   * persona (classic or Astro), role, content, reasoning, state, attachments,
   * tool steps or segments — changed since it was last drawn. Every value Renderer.messageHtml consumes must appear here: a
   * missing field would let a changed message keep its stale node.
   *
   * Without this gate every published snapshot re-ran the markdown parse and
   * the DOM diff for every earlier message in the conversation, so one
   * streamed delta cost work proportional to the whole transcript's length.
   * The signature comparison is the cheap equality that keeps an unchanged
   * bubble on its already-rendered node.
   */
  private messageNeedsRender(message: TranscriptMessage): boolean {
    const signature = this.messageSignature(message);
    if (this.renderedSignatures.get(message.id) === signature) {
      return false;
    }
    this.renderedSignatures.set(message.id, signature);
    return true;
  }

  /** JSON encoding keeps the signature unambiguous for any content: a plain
   * delimiter could collide with message text containing that delimiter and
   * silently skip a needed re-render. */
  private messageSignature(message: TranscriptMessage): string {
    return JSON.stringify([
      this.renderer.currentPersona.signature(),
      message.role,
      message.markdown,
      message.reasoning,
      message.state,
      message.attachments.map((attachment) => [attachment.id, attachment.assetURL, attachment.label]),
      message.toolSteps.map((toolStep) => [
        toolStep.toolCallID,
        toolStep.label,
        toolStep.argumentsJSON,
        toolStep.resultText,
        toolStep.state,
        toolStep.generatedImageName,
        toolStep.generatedImageModelName,
        toolStep.documentID,
        toolStep.documentTitle,
      ]),
      message.segments.map((segment) => [segment.kind, segment.text, segment.toolCallID]),
    ]);
  }

  /** Who the conversation is drawn as, so an export can name the assistant
   * the way the window does. */
  public get persona(): TranscriptPersona {
    return this.renderer.currentPersona;
  }

  /** The messages last drawn, in conversation order. */
  public latestMessages(): readonly TranscriptMessage[] {
    return this.latestSnapshot?.messages ?? [];
  }

  /** A detached copy of one message's rendered answer, with its code
   * highlighted, its maths drawn and its diagrams in place, for an export to
   * reshape without touching the transcript. A turn that wrote text between
   * tool calls has several answer bodies; they are joined, in order, into one.
   * Null for a message not drawn. */
  public renderedBodyClone(messageID: string): HTMLElement | null {
    const answerBodies = this.answerBodiesOf(messageID);
    const [firstAnswerBody] = answerBodies;
    if (firstAnswerBody === undefined) {
      return null;
    }
    const joinedBody = firstAnswerBody.cloneNode(true) as HTMLElement;
    for (const laterAnswerBody of answerBodies.slice(1)) {
      for (const childNode of [...laterAnswerBody.childNodes]) {
        joinedBody.appendChild(childNode.cloneNode(true));
      }
    }
    return joinedBody;
  }

  /** Every answer body of a drawn message, in the order they appear. */
  private answerBodiesOf(messageID: string): HTMLElement[] {
    const article = this.articlesByMessageID.get(messageID);
    return article != null ? [...article.querySelectorAll<HTMLElement>(".markdown-body")] : [];
  }

  /** Draws any messages still waiting for the next frame, so a reader that
   * runs right after a conversation opens finds them drawn. */
  public flushPendingRender(): void {
    this.flushPending();
  }

  /** The drawn article for a message, for the message picker to mark. */
  public messageArticle(messageID: string): HTMLElement | null {
    return this.articlesByMessageID.get(messageID) ?? null;
  }

  public messageCount(): number {
    return this.articlesByMessageID.size;
  }

  public renderedText(messageID: string): string {
    // Copy carries the rendered answer text only. The bubble also holds the
    // role label, the state label, the collapsible reasoning, the tool rows
    // and the action buttons; reading the whole article's text would paste
    // that chrome into the clipboard alongside the reply. A turn that wrote
    // text between tool calls has several answer bodies: each is trimmed and
    // they are joined as paragraphs, in order. A single body is copied exactly
    // as it renders, as it always was.
    const answerTexts = this.answerBodiesOf(messageID).map((answerBody) => TranscriptView.answerBodyText(answerBody));
    if (answerTexts.length <= 1) {
      return answerTexts[0] ?? "";
    }
    return answerTexts
      .map((answerText) => answerText.trim())
      .filter((answerText) => answerText.length > 0)
      .join("\n\n");
  }

  /** One answer body's text without its code blocks' tools: a code block's
   * language and Copy button sit inside the body, and reading the body as it
   * stands pasted "pythonCopy" after every script. */
  private static answerBodyText(answerBody: Element): string {
    const copiedBody = answerBody.cloneNode(true) as Element;
    copiedBody.querySelectorAll(`.${CODE_BLOCK_TOOLS_CLASS}`).forEach((codeBlockTools) => codeBlockTools.remove());
    const answerText = copiedBody.textContent;
    return answerText != null ? answerText : "";
  }

  public diagnostics(): Record<string, unknown> {
    return {
      readyState: document.readyState,
      messages: this.articlesByMessageID.size,
      transcriptChildren: this.inner.children.length,
      pendingMessages: this.pendingMessages.length,
    };
  }

  // MARK: - Scheduling

  /**
   * Batches pending messages into one flush.
   *
   * A frame is the natural unit of visible work, but a frame is not guaranteed: an
   * occluded window and an offscreen web view both pause `requestAnimationFrame`,
   * which would leave a streamed answer unrendered until the window came back. The
   * timer is the floor that keeps progress moving, and whichever wins performs the
   * single flush.
   */
  private scheduleFlush(): void {
    if (this.flushRequested) {
      return;
    }
    this.flushRequested = true;
    window.requestAnimationFrame(() => this.flushPending());
    window.setTimeout(() => this.flushPending(), 16);
  }

  private flushPending(): void {
    if (!this.flushRequested) {
      return;
    }
    this.flushRequested = false;
    const batch = this.pendingMessages;
    this.pendingMessages = [];
    const wasFollowing = this.followScroll;
    batch.forEach((message) => {
      try {
        this.applyMessage(message);
      } catch (error) {
        this.onError(`render: ${error instanceof Error ? error.message : String(error)}`);
        this.renderPlainTextFallback(message);
      }
    });
    // A turn the local user just sent always pulls the transcript back to the
    // newest content. The decision is made here, from the batch itself, rather
    // than from followScroll, because the reader's scroll event from being
    // dragged up can land between the snapshot and this flush and reset it.
    // A redrawn reply brings its button back to resting; only the replies of
    // this batch need their buttons set again.
    for (const redrawnMessage of batch) {
      const redrawnArticle = this.articlesByMessageID.get(redrawnMessage.id);
      if (redrawnArticle !== undefined) {
        this.applySpeechToButtons(redrawnArticle);
      }
    }
    if (this.pendingScrollMessageID !== null) {
      const targetID = this.pendingScrollMessageID;
      this.pendingScrollMessageID = null;
      if (this.revealMessageIfPresent(targetID)) {
        return;
      }
    }
    const followNow = wasFollowing || batch.some((message) => message.role === ChatRole.USER);
    if (followNow) {
      this.scrollToBottom();
      this.followScroll = true;
      this.onFollowChange?.(false);
    } else {
      this.onFollowChange?.(!this.shouldFollowScroll());
    }
  }

  /** Scrolls to one message bubble and briefly highlights it. If the bubble
   * has not flushed yet (such as immediately after opening another session),
   * remembers it until the next flush renders it. */
  public scrollToMessage(messageID: string): void {
    if (this.revealMessageIfPresent(messageID)) {
      this.pendingScrollMessageID = null;
      return;
    }
    this.pendingScrollMessageID = messageID;
  }

  private revealMessageIfPresent(messageID: string): boolean {
    const targetArticle = this.articlesByMessageID.get(messageID);
    if (targetArticle === undefined) {
      return false;
    }
    this.isJumpingToLatest = false;
    this.followScroll = false;
    if (typeof targetArticle.scrollIntoView === "function") {
      targetArticle.scrollIntoView({ block: "center", behavior: preferredScrollBehavior() });
    }
    this.onFollowChange?.(!this.shouldFollowScroll());
    if (this.highlightTimer !== null) {
      clearTimeout(this.highlightTimer);
    }
    this.highlightedArticle?.classList.remove("message--highlighted");
    this.highlightedArticle = targetArticle;
    targetArticle.classList.add("message--highlighted");
    this.highlightTimer = setTimeout(() => {
      targetArticle.classList.remove("message--highlighted");
      if (this.highlightedArticle === targetArticle) {
        this.highlightedArticle = null;
      }
      this.highlightTimer = null;
    }, MESSAGE_HIGHLIGHT_MILLISECONDS);
    return true;
  }

  /** Shows each reply's Speak button the way the speech controller says.
   * Applied by attribute and text after every draw too, because a redraw of a
   * reply's markup brings its button back to resting. `isGenerating` greys the
   * buttons while an answer is being written: the engine holds one model, so
   * it cannot speak until the answer is finished. */
  public showSpeech(speechState: SpeechState, isGenerating: boolean): void {
    // The controller publishes on every streamed token; the buttons change
    // only when the speech state or the generating flag does.
    if (this.latestSpeechState === speechState && this.latestSpeechBlocked === isGenerating) {
      return;
    }
    this.latestSpeechState = speechState;
    this.latestSpeechBlocked = isGenerating;
    this.applySpeechToButtons(this.inner);
  }

  private applySpeechToButtons(scope: ParentNode): void {
    applySpeechToButtons(scope, SPEAK_ANSWER_ACTION, this.latestSpeechState, this.latestSpeechBlocked);
  }

  public observeFollowState(listener: (isAway: boolean) => void): void {
    this.onFollowChange = listener;
    listener(!this.shouldFollowScroll());
  }

  public jumpToLatest(): void {
    this.followScroll = true;
    const behavior = preferredScrollBehavior();
    this.isJumpingToLatest = behavior === "smooth" && !this.shouldFollowScroll();
    if (typeof this.transcript.scrollTo === "function") {
      this.transcript.scrollTo({ top: this.transcript.scrollHeight, behavior });
    } else {
      this.scrollToBottom();
    }
    this.onFollowChange?.(false);
  }

  private shouldFollowScroll(): boolean {
    return isWithinFollowThreshold(this.transcript);
  }

  private scrollToBottom(): void {
    this.transcript.scrollTop = this.transcript.scrollHeight;
  }

  // MARK: - Messages

  /**
   * The stable identifier for one bubble: `message:<role>:<message id>`, keyed
   * on the message's own id, never on its position, so an automation agent
   * locates the same bubble identically across snapshots and streaming
   * re-renders. The id attribute mirrors the data-testid so the accessibility
   * tree (which exposes the DOM id) and selector-based agents agree.
   */
  private static bubbleStableIdentifier(message: TranscriptMessage): string {
    const roleToken = message.role === ChatRole.USER ? "user" : "assistant";
    return `message:${roleToken}:${message.id}`;
  }

  private markBubbleStableIdentifier(article: HTMLElement, message: TranscriptMessage): void {
    const bubbleIdentifier = TranscriptView.bubbleStableIdentifier(message);
    article.dataset.testid = bubbleIdentifier;
    article.id = bubbleIdentifier;
  }

  private applyMessage(message: TranscriptMessage): void {
    if (!message.id) {
      return;
    }
    // A turn the local user just sent always pulls the transcript back to the
    // newest content; only model output respects the reader's scroll position.
    if (message.role === ChatRole.USER) {
      this.followScroll = true;
    }
    let article = this.articlesByMessageID.get(message.id);
    if (!article) {
      article = document.createElement("article");
      article.dataset.messageId = message.id;
      this.markBubbleStableIdentifier(article, message);
      this.inner.appendChild(article);
      this.articlesByMessageID.set(message.id, article);
    }
    article.className = `message message--${message.role === ChatRole.USER ? "user" : "assistant"}`;
    article.classList.toggle("message--latest", message.id === this.latestAssistantMessageID);
    const probe = document.createElement("div");
    probe.className = "message__probe";
    probe.innerHTML = this.renderer.messageHtml(message);
    this.renderer.labelCodeBlocks(probe);
    this.renderer.stampExpensiveKeys(probe);
    // Every DOM mutation below — morphdom attribute sync included — can fire
    // `toggle`, and none of those mutations carry reader intent.
    const targetArticle = article;
    this.disclosures.duringMutation(targetArticle, () => {
      morphdom(targetArticle, probe, {
        childrenOnly: true,
        getNodeKey: (node) => this.renderer.nodeKey(node),
        onBeforeElUpdated: (fromElement: Element, toElement: Element) => {
          TranscriptView.keepToolStepOpenState(fromElement, toElement);
          return this.renderer.beforeElUpdated(fromElement, toElement);
        },
      });
    });
    this.renderer.highlightCodeBlocks(article);
    // Diagrams render once for finished messages; streamed ones show code until
    // the fence closes, exactly like code highlighting does.
    if (message.state === ChatMessageState.COMPLETE || message.state === ChatMessageState.STOPPED) {
      this.renderer.renderDiagrams(article);
    }
  }

  /** A tool-step row arrives collapsed from the template on every patch; the
   * reader's expand or collapse is carried over so it survives streaming. */
  private static keepToolStepOpenState(fromElement: Element, toElement: Element): void {
    if (fromElement instanceof HTMLDetailsElement && toElement instanceof HTMLDetailsElement && fromElement.classList.contains("tool-step")) {
      toElement.open = fromElement.open;
    }
  }

  /**
   * The one thing this layer can always do without the rendering pipeline: show
   * the answer as plain text so a reader is never left with a blank pane.
   */
  private renderPlainTextFallback(message: TranscriptMessage): void {
    if (!message.id || this.articlesByMessageID.has(message.id)) {
      return;
    }
    const article = document.createElement("article");
    article.className = `message message--${message.role === ChatRole.USER ? "user" : "assistant"}`;
    article.dataset.messageId = message.id;
    this.markBubbleStableIdentifier(article, message);
    const body = document.createElement("div");
    body.className = "message__answer markdown-body";
    body.textContent = message.markdown;
    article.appendChild(body);
    this.inner.appendChild(article);
    this.articlesByMessageID.set(message.id, article);
  }

  // MARK: - Interaction

  /** Says "Copied" on the button for a moment. The pasteboard is the host's,
   * so nothing else on the page shows that the click did anything. */
  private static confirmCopied(copyButton: Element): void {
    const restingLabel = copyButton.getAttribute("data-resting-label") ?? copyButton.textContent ?? "Copy";
    copyButton.setAttribute("data-resting-label", restingLabel);
    copyButton.textContent = "Copied";
    setTimeout(() => {
      copyButton.textContent = restingLabel;
    }, COPIED_CONFIRMATION_MILLISECONDS);
  }

  private handleClick(event: MouseEvent): void {
    const target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    const actionButton = target.closest("button[data-action]");
    if (actionButton) {
      const article = actionButton.closest("[data-message-id]");
      const kind = actionButton.getAttribute("data-action");
      if (kind === "copy") {
        let messageID = "";
        if (article instanceof HTMLElement) {
          const storedMessageID: string | undefined = article.dataset.messageId;
          messageID = storedMessageID != null ? storedMessageID : "";
        }
        this.onAction(new TranscriptAction({ kind: "copy", messageID, detail: "" }));
        TranscriptView.confirmCopied(actionButton);
      }
      if (kind === SAVE_IMAGE_ACTION || kind === COPY_IMAGE_ACTION) {
        const storedImageName = actionButton.getAttribute("data-image-name") ?? "";
        this.onAction(
          new TranscriptAction({ kind: kind === SAVE_IMAGE_ACTION ? "saveImage" : "copyImage", messageID: "", detail: storedImageName }),
        );
        if (kind === COPY_IMAGE_ACTION) {
          TranscriptView.confirmCopied(actionButton);
        }
      }
      if (kind === EXPORT_ANSWER_ACTION) {
        let answerMessageID = "";
        if (article instanceof HTMLElement && article.dataset.messageId != null) {
          answerMessageID = article.dataset.messageId;
        }
        this.onAction(new TranscriptAction({ kind: "exportAnswer", messageID: answerMessageID, detail: "" }));
      }
      if (kind === SPEAK_ANSWER_ACTION) {
        const speakingMessageID = article instanceof HTMLElement ? article.dataset.messageId : undefined;
        this.onAction(new TranscriptAction({ kind: "speakAnswer", messageID: speakingMessageID ?? "", detail: "" }));
      }
      if (kind === STOP_SPEAK_ACTION) {
        this.onAction(new TranscriptAction({ kind: "stopSpeakAnswer", messageID: "", detail: "" }));
      }
      if (kind === OPEN_DOCUMENT_ACTION) {
        const documentID = actionButton.getAttribute("data-document-id") ?? "";
        if (documentID.length > 0) {
          this.onAction(new TranscriptAction({ kind: "openDocument", messageID: "", detail: documentID }));
        }
      }
      if (kind === COPY_CODE_ACTION) {
        const copiedCode = actionButton.closest(".code-block")?.querySelector("pre > code")?.textContent ?? "";
        this.onAction(new TranscriptAction({ kind: "copy", messageID: "", detail: copiedCode }));
        TranscriptView.confirmCopied(actionButton);
      }
      return;
    }
    const anchor = target.closest("a[href]");
    if (anchor) {
      event.preventDefault();
      const storedHref: string | null = anchor.getAttribute("href");
      const hrefDetail: string = storedHref != null ? storedHref : "";
      this.onAction(
        new TranscriptAction({ kind: "openExternal", messageID: "", detail: hrefDetail }),
      );
    }
  }
}
