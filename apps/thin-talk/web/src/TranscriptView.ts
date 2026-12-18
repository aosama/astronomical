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
import { REASONING_ACTIVE_ATTRIBUTE } from "./ReasoningDisclosure";
import type { TranscriptPersona } from "./TranscriptPersona";
import { SpeakPhase } from "./speech/SpeakPhase";
import type { SpeechState } from "./speech/SpeechState";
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
  // Reader intent per reasoning block (keyed by the block's id, since a turn
  // that thinks between tool calls has several): an explicit expand/collapse
  // wins over the renderer's default for that block.
  private readonly reasoningOpenByDisclosureID = new Map<string, boolean>();
  // Reasoning blocks whose one-time terminal collapse has been applied. A
  // block folds away exactly once, when the model moves on from it; after
  // that the reader may reopen it and the choice must stick through later
  // re-renders.
  private readonly terminalCollapseAppliedByDisclosureID = new Set<string>();
  // Disclosure elements already carrying the toggle listener; morphdom keeps a
  // patched element's identity, so one install per element is enough, and the
  // set simply misses nodes a patch has replaced.
  private readonly disclosuresWithToggleListener = new WeakSet<HTMLDetailsElement>();
  // True while applyMessage is mutating disclosures programmatically: morphdom
  // attribute sync and the reconciliation itself fire `toggle` events that must
  // never be mistaken for the reader's own expand/collapse choice.
  private suppressReasoningRecording = false;
  // Last-rendered content signature per message: unchanged bubbles skip the
  // markdown parse and DOM diff entirely.
  private readonly renderedSignatures = new Map<string, string>();
  private pendingMessages: TranscriptMessage[] = [];
  private flushRequested = false;
  private followScroll = true;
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
      this.followScroll = this.shouldFollowScroll();
    });
    this.inner.addEventListener("click", (event) => this.handleClick(event));
  }

  /**
   * The one handler per disclosure element (attached when reconciled): `toggle`
   * does not bubble, and delegating from an ancestor container is unreliable
   * across engines, so the listener lives on the element itself. Recording the
   * reader's choice here — rather than a click handler on the summary — also
   * covers keyboard activation.
   */
  private handleDisclosureToggle = (event: Event): void => {
    if (this.suppressReasoningRecording) {
      return;
    }
    const target = event.target;
    if (!(target instanceof HTMLDetailsElement) || target.id.length === 0) {
      return;
    }
    this.reasoningOpenByDisclosureID.set(target.id, target.open);
  };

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
      }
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
    if (this.pendingScrollMessageID !== null && this.revealMessageIfPresent(this.pendingScrollMessageID)) {
      this.pendingScrollMessageID = null;
      return;
    }
    const followNow = wasFollowing || batch.some((message) => message.role === ChatRole.USER);
    if (followNow) {
      this.scrollToBottom();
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
    this.followScroll = false;
    if (typeof targetArticle.scrollIntoView === "function") {
      targetArticle.scrollIntoView({ block: "center", behavior: "smooth" });
    }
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
    const speechState = this.latestSpeechState;
    for (const speakButton of scope.querySelectorAll<HTMLButtonElement>(`button[data-action="${SPEAK_ANSWER_ACTION}"]`)) {
      const buttonMessageID = speakButton.closest<HTMLElement>("[data-message-id]")?.dataset.messageId;
      const isActiveReply = speechState !== null && speechState.messageID === buttonMessageID;
      const phase = isActiveReply ? speechState.phase : SpeakPhase.RESTING;
      speakButton.dataset.speakPhase = phase;
      speakButton.textContent = TranscriptView.speakLabels[phase];
      speakButton.disabled = this.latestSpeechBlocked && phase === SpeakPhase.RESTING;
      const pieceCount = isActiveReply ? (speechState.pieceCount ?? 0) : 0;
      const pieceIndex = isActiveReply ? (speechState.currentPieceIndex ?? 0) : 0;
      const showProgress = (phase === SpeakPhase.PLAYING || phase === SpeakPhase.PAUSED) && pieceCount > 0;
      if (showProgress) {
        const progressPercent = Math.min(100, Math.round(((pieceIndex + 1) / pieceCount) * 100));
        speakButton.style.setProperty("--speak-progress", `${progressPercent}%`);
      } else {
        speakButton.style.removeProperty("--speak-progress");
      }
      this.syncInlineStopButton(speakButton, phase === SpeakPhase.PLAYING || phase === SpeakPhase.PAUSED);
    }
  }

  private syncInlineStopButton(speakButton: HTMLButtonElement, isVisible: boolean): void {
    const nextSibling = speakButton.nextElementSibling;
    const existingStop = nextSibling?.getAttribute("data-action") === "stop-speak-answer" ? nextSibling : null;
    if (!isVisible) {
      existingStop?.remove();
      return;
    }
    if (existingStop !== null) {
      return;
    }
    const stopButton = document.createElement("button");
    stopButton.type = "button";
    stopButton.className = "message__action message__action--stop-speak";
    stopButton.dataset.action = "stop-speak-answer";
    stopButton.textContent = "Stop";
    stopButton.setAttribute("aria-label", "Stop speaking");
    speakButton.insertAdjacentElement("afterend", stopButton);
  }

  private static readonly speakLabels: Record<SpeakPhase, string> = {
    [SpeakPhase.RESTING]: "Speak",
    [SpeakPhase.PREPARING]: "Preparing…",
    [SpeakPhase.PLAYING]: "Pause",
    [SpeakPhase.PAUSED]: "Resume",
    [SpeakPhase.NO_VOICE]: "Get a voice…",
    [SpeakPhase.BUSY]: "Busy, try again",
    [SpeakPhase.FAILED]: "Couldn't speak",
  };

  private shouldFollowScroll(): boolean {
    return this.transcript.scrollHeight - this.transcript.scrollTop - this.transcript.clientHeight < 120;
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
    this.suppressReasoningRecording = true;
    try {
      morphdom(article, probe, {
        childrenOnly: true,
        getNodeKey: (node) => this.renderer.nodeKey(node),
        onBeforeElUpdated: (fromElement: Element, toElement: Element) => {
          TranscriptView.keepToolStepOpenState(fromElement, toElement);
          return this.renderer.beforeElUpdated(fromElement, toElement);
        },
      });
      this.reconcileReasoningDisclosures(article);
    } finally {
      this.suppressReasoningRecording = false;
    }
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
   * Re-applies the disclosure state morphdom would otherwise undo: the fresh
   * template always arrives with its own default (`open` while being written,
   * collapsed afterwards), so without this step every streamed patch resets the
   * element and a manual expansion survives exactly one frame. Rules, for each
   * reasoning block of the turn, in order:
   *
   * 1. While the block is being written, the reader's recorded choice wins;
   *    absent one, it starts open so the reasoning is visible as it arrives.
   * 2. The first render after the model moves on from the block (to a tool
   *    call, to text, or to the end of the turn) folds it away exactly once,
   *    and clears any choice recorded while it was being written.
   * 3. After that one-time collapse the reader may reopen the block and the
   *    choice sticks through every later re-render.
   */
  private reconcileReasoningDisclosures(article: HTMLElement): void {
    for (const disclosure of article.querySelectorAll<HTMLDetailsElement>("details.reasoning")) {
      if (disclosure.id.length === 0) {
        continue;
      }
      if (!this.disclosuresWithToggleListener.has(disclosure)) {
        disclosure.addEventListener("toggle", this.handleDisclosureToggle);
        this.disclosuresWithToggleListener.add(disclosure);
      }
      this.reconcileReasoningDisclosure(disclosure);
    }
  }

  private reconcileReasoningDisclosure(disclosure: HTMLDetailsElement): void {
    const disclosureID = disclosure.id;
    const isBeingWritten = disclosure.getAttribute(REASONING_ACTIVE_ATTRIBUTE) === "true";
    if (!isBeingWritten && !this.terminalCollapseAppliedByDisclosureID.has(disclosureID)) {
      this.terminalCollapseAppliedByDisclosureID.add(disclosureID);
      this.reasoningOpenByDisclosureID.delete(disclosureID);
      if (disclosure.open) {
        disclosure.open = false;
      }
      return;
    }
    const recordedPreference: boolean | undefined = this.reasoningOpenByDisclosureID.get(disclosureID);
    const desiredOpen: boolean = recordedPreference != null ? recordedPreference : isBeingWritten;
    if (disclosure.open !== desiredOpen) {
      disclosure.open = desiredOpen;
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
      if (kind === "stop-speak-answer") {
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
