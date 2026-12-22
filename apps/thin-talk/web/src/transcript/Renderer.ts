import { marked } from "marked";
import { syntaxHighlighter } from "./SyntaxHighlighter";
import { TrustBoundary } from "./TrustBoundary";
import { MathPipeline } from "./MathPipeline";
import type { MathSpan } from "./MathPipeline";
import { DiagramPipeline } from "./DiagramPipeline";
import { ContentKey } from "./ContentKey";
import { TranscriptMessage } from "./TranscriptMessage";
import type { TranscriptAttachment } from "./TranscriptAttachment";
import { ChatRole } from "../chat/ChatRole";
import { ChatMessageState } from "../chat/ChatMessageState";
import { reasoningDisclosureIdentifier, REASONING_ACTIVE_ATTRIBUTE } from "./ReasoningDisclosure";
import { ToolStep, ToolStepState } from "../agent/ToolStep";
import { TurnSegmentKind } from "./TurnSegment";
import { displayedSegments } from "./TurnTimeline";
import { TranscriptPersona } from "./TranscriptPersona";
import { ClassicMessageChrome } from "./MessageChrome";
import type { MessageChrome } from "./MessageChrome";
import { AstroMessageChrome } from "../astro/AstroMessageChrome";
import { hasSpeakableText } from "../speech/SpeakableText";
import { formatMessageFullTimestamp, formatMessageTimestamp } from "./MessageTimestamp";
import { formatReplyMetrics } from "../chat/ReplyMetrics";
import { DEFAULT_DESK_MODE } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";
import {
  PRINT_BOOKLET_ACTION,
  readingCornerFollowUpChipsHtml,
  summarizeToolSteps,
} from "./CraftRibbon";

/** The `data-action` of a code block's Copy button, read by the transcript. */
export const COPY_CODE_ACTION = "copy-code";
/** The `data-action`s of the two buttons under a generated picture. */
export const SAVE_IMAGE_ACTION = "save-image";
export const COPY_IMAGE_ACTION = "copy-image";
/** The class of the strip holding a code block's language and Copy button. It
 * is page chrome, so copying an answer leaves it out. */
export const CODE_BLOCK_TOOLS_CLASS = "code-block__tools";
/** The `data-action` of an answer's Export button. */
export const EXPORT_ANSWER_ACTION = "export-answer";
/** The `data-action` of an answer's Speak button. */
export const SPEAK_ANSWER_ACTION = "speak-answer";
/** The `data-action` of a clickable canvas-document card inside an answer. */
export const OPEN_DOCUMENT_ACTION = "open-document";
/** The `data-action`s for editing a user message and switching saved branches. */
export const EDIT_MESSAGE_ACTION = "edit-message";
export const BRANCH_PREV_ACTION = "branch-prev";
export const BRANCH_NEXT_ACTION = "branch-next";

/** The classes of a checklist item's box, drawn by the stylesheet. */
export const TASK_BOX_CLASS = "task-box";
export const DONE_TASK_BOX_CLASS = "task-box--done";

/**
 * A checklist item's box as the transcript draws it. Markdown's own output
 * is a form checkbox, which the sanitiser reduced to a bare input: the chat
 * showed an empty text field in front of every item and lost every tick. A
 * span keeps form controls out of model output altogether, and the title
 * says in words what the picture shows.
 */
function taskBoxHtml(isDone: boolean): string {
  return isDone
    ? `<span class="${TASK_BOX_CLASS} ${DONE_TASK_BOX_CLASS}" title="Done"></span>`
    : `<span class="${TASK_BOX_CLASS}" title="Not done"></span>`;
}

/** The longest prompt excerpt used in an image's text alternative; a screen
 * reader reads the whole attribute, and prompts can run to paragraphs. */
const MAXIMUM_IMAGE_DESCRIPTION_PROMPT_CHARACTERS = 250;

/** The image's text alternative: it says the image was generated and what was
 * asked for, since nothing describes what was actually drawn. */
export function generatedImageDescription(argumentsJSON: string): string {
  let prompt: unknown = null;
  try {
    const decodedArguments: unknown = JSON.parse(argumentsJSON);
    prompt = typeof decodedArguments === "object" && decodedArguments !== null ? (decodedArguments as Record<string, unknown>)["prompt"] : null;
  } catch {
    prompt = null;
  }
  if (typeof prompt !== "string" || prompt.trim().length === 0) {
    return "Generated image";
  }
  const trimmedPrompt = prompt.trim();
  const promptExcerpt =
    trimmedPrompt.length > MAXIMUM_IMAGE_DESCRIPTION_PROMPT_CHARACTERS
      ? `${trimmedPrompt.slice(0, MAXIMUM_IMAGE_DESCRIPTION_PROMPT_CHARACTERS)}…`
      : trimmedPrompt;
  return `Generated image: ${promptExcerpt}`;
}

/** The stable id of one tool-step row, keyed on the message and the call so
 * the transcript and automation agents find the same row across patches. */
export function toolStepIdentifier(messageID: string, toolCallID: string): string {
  return `tool-step:${messageID}:${toolCallID}`;
}

/**
 * Answer composition for the conversation canvas.
 *
 * This class answers one question: given a message payload, what HTML may the
 * transcript insert? It composes that HTML from four collaborators — the trust
 * boundary, the maths pipeline, the diagram pipeline, and the content keys that
 * let finished blocks survive diffing — and owns the expensive-block rules for
 * code. It never parses conversation state or talks to the Swift bridge.
 */
export class Renderer {
  private readonly trust: TrustBoundary;
  private readonly math: MathPipeline;
  private readonly diagrams: DiagramPipeline;
  private persona = TranscriptPersona.classic();
  private deskMode: DeskMode = DEFAULT_DESK_MODE;
  private chrome: MessageChrome;

  public constructor(init: {
    trust: TrustBoundary;
    math: MathPipeline;
    diagrams: DiagramPipeline;
  }) {
    this.trust = init.trust;
    this.math = init.math;
    this.diagrams = init.diagrams;
    this.chrome = new ClassicMessageChrome((text) => this.trust.escapeHtml(text));
    marked.setOptions({ gfm: true, breaks: false });
    marked.use({ renderer: { checkbox: ({ checked }) => taskBoxHtml(checked) } });
  }

  /** Who the conversation is with. The transcript redraws every message after
   * a change, since the signature it compares includes the persona. */
  public setPersona(persona: TranscriptPersona): void {
    this.persona = persona;
    const escapeHtml = (text: string): string => this.trust.escapeHtml(text);
    this.chrome = persona.isAstroShown ? new AstroMessageChrome(persona, escapeHtml) : new ClassicMessageChrome(escapeHtml);
  }

  public get currentPersona(): TranscriptPersona {
    return this.persona;
  }

  /** Switches tool presentation between Studio's inline rows and Everyday /
   * Reading Corner's humanized craft summary ribbon. */
  public setDeskMode(deskMode: DeskMode): void {
    this.deskMode = deskMode;
  }

  public get currentDeskMode(): DeskMode {
    return this.deskMode;
  }

  public messageHtml(message: TranscriptMessage): string {
    const attachments = this.attachmentStripHtml(message.attachments);
    if (message.role === ChatRole.USER) {
      // The sender label lives inside the user bubble so stacked user turns
      // read as sent messages instead of extra compose fields.
      return (
        `<div class="message__answer message__answer--user">` +
        this.chrome.userRoleHtml() +
        this.userStateHtml(message.state) +
        `<div class="markdown-body">${this.renderMarkdown(message.markdown)}</div>` +
        attachments +
        `</div>` +
        this.actionsHtml(message)
      );
    }
    return (
      this.chrome.assistantHeaderHtml(message) +
      `<div class="message__answer">` +
      this.timelineHtml(message) +
      attachments +
      `</div>` +
      this.actionsHtml(message) +
      (this.deskMode === "reading-corner"
        ? readingCornerFollowUpChipsHtml(message, SPEAK_ANSWER_ACTION, (text) => this.trust.escapeHtml(text))
        : "")
    );
  }

  /**
   * The turn in the order it happened: each stretch of reasoning, each run of
   * tool calls (with the documents and pictures they made right after them),
   * and each stretch of text. A thought that follows a tool call is drawn
   * after it, never folded into an earlier block. Every turn has at least one
   * answer body, empty until text arrives, because copy and export read it.
   */
  private timelineHtml(message: TranscriptMessage): string {
    const segments = displayedSegments({
      segments: message.segments,
      reasoning: message.reasoning,
      answerText: message.markdown,
      toolSteps: message.toolSteps,
    });
    const toolStepsByCallID = new Map(message.toolSteps.map((toolStep) => [toolStep.toolCallID, toolStep]));
    const isStreaming = message.state === ChatMessageState.STREAMING;
    const timelineParts: string[] = [];
    let pendingToolSteps: ToolStep[] = [];
    let reasoningOrdinal = 0;
    let toolGroupOrdinal = 0;
    let hasAnswerBody = false;
    const closeToolGroup = (): void => {
      if (pendingToolSteps.length > 0) {
        timelineParts.push(this.toolGroupHtml(message.id, toolGroupOrdinal, pendingToolSteps));
        toolGroupOrdinal += 1;
        pendingToolSteps = [];
      }
    };
    for (const [segmentIndex, segment] of segments.entries()) {
      if (segment.kind === TurnSegmentKind.TOOL) {
        const toolStep = toolStepsByCallID.get(segment.toolCallID ?? "");
        if (toolStep !== undefined) {
          pendingToolSteps.push(toolStep);
        }
        continue;
      }
      closeToolGroup();
      if (segment.kind === TurnSegmentKind.REASONING) {
        // Only the last segment of a turn still streaming is being written.
        const isBeingWritten = isStreaming && segmentIndex === segments.length - 1;
        timelineParts.push(this.reasoningHtml(message.id, reasoningOrdinal, segment.text, isBeingWritten));
        reasoningOrdinal += 1;
        continue;
      }
      timelineParts.push(`<div class="markdown-body">${this.renderMarkdown(segment.text)}</div>`);
      hasAnswerBody = true;
    }
    closeToolGroup();
    if (!hasAnswerBody) {
      timelineParts.push(`<div class="markdown-body"></div>`);
    }
    return timelineParts.join("");
  }

  /** A user message shows its state only when it was not simply sent: still
   * queued behind an answer, or never sent because the turn stopped. */
  private userStateHtml(state: ChatMessageState): string {
    if (state === ChatMessageState.QUEUED) {
      return `<span class="message__state" data-testid="message-state-queued">queued</span>`;
    }
    if (state === ChatMessageState.FAILED) {
      return `<span class="message__state" data-testid="message-state-not-sent">not sent</span>`;
    }
    return "";
  }

  /**
   * One reasoning disclosure. It carries a stable id and starts open while it
   * is being written. The id is what lets TranscriptView re-apply the reader's
   * expand/collapse preference after each streamed patch; without it morphdom
   * would re-apply this template's form and clobber every manual expansion
   * the moment the next delta arrives. The active attribute tells the
   * transcript when the block is finished, so it can fold it away once.
   */
  private reasoningHtml(messageID: string, reasoningOrdinal: number, reasoningText: string, isBeingWritten: boolean): string {
    const disclosureIdentifier = this.trust.escapeHtml(reasoningDisclosureIdentifier(messageID, reasoningOrdinal));
    const openAttribute = isBeingWritten ? " open" : "";
    return (
      `<details class="reasoning" id="${disclosureIdentifier}" data-testid="${disclosureIdentifier}" ` +
      `${REASONING_ACTIVE_ATTRIBUTE}="${isBeingWritten ? "true" : "false"}"${openAttribute}>` +
      `<summary>${this.chrome.reasoningSummary(isBeingWritten)}</summary>` +
      `<div class="reasoning__body">${this.trust.escapeHtml(reasoningText)}</div>` +
      `</details>`
    );
  }

  /** One run of consecutive tool calls: a collapsed row per call (the label
   * and outcome in the summary, the arguments and result inside, every value
   * escaped), then the documents and pictures those calls made, outside the
   * rows. The first run keeps the plain `tool-steps:<message id>` selector
   * every turn has had; later runs add their position. */
  private toolGroupHtml(messageID: string, toolGroupOrdinal: number, toolSteps: readonly ToolStep[]): string {
    const groupIdentifier = toolGroupOrdinal === 0 ? `tool-steps:${messageID}` : `tool-steps:${messageID}:${toolGroupOrdinal}`;
    const escapedGroupID = this.trust.escapeHtml(groupIdentifier);
    const toolStepRows = toolSteps.map((toolStep) => this.toolStepHtml(messageID, toolStep)).join("");
    const stepsMarkup = `<div class="tool-steps" data-testid="${escapedGroupID}">${toolStepRows}</div>`;
    const assistantName = this.persona.helperName ?? (this.persona.isAstroShown ? "Astro" : "Assistant");
    const groupedMarkup =
      this.deskMode === "studio"
        ? stepsMarkup
        : `<details class="craft-ribbon" id="craft-ribbon:${escapedGroupID}" data-testid="craft-ribbon:${escapedGroupID}">` +
          `<summary class="craft-ribbon__summary">` +
          `<span class="craft-ribbon__dot" aria-hidden="true"></span>` +
          `<span class="craft-ribbon__text">${this.trust.escapeHtml(summarizeToolSteps(toolSteps, assistantName))}</span>` +
          `<span class="craft-ribbon__toggle">Details</span>` +
          `</summary>` +
          stepsMarkup +
          `</details>`;
    return groupedMarkup + this.documentCardsHtml(toolSteps) + this.generatedImagesHtml(toolSteps);
  }

  /** Clickable cards for canvas documents these calls created or updated,
   * shown outside the collapsed tool-step rows so the reader can reopen them. */
  private documentCardsHtml(toolSteps: readonly ToolStep[]): string {
    return toolSteps
      .filter((toolStep) => toolStep.documentID != null && toolStep.state === ToolStepState.SUCCEEDED)
      .map((toolStep) => this.documentCardHtml(toolStep))
      .join("");
  }

  private documentCardHtml(toolStep: ToolStep): string {
    const escapedID = this.trust.escapeHtml(toolStep.documentID ?? "");
    const escapedTitle = this.trust.escapeHtml(toolStep.documentTitle ?? "Document");
    const escapedCallID = this.trust.escapeHtml(toolStep.toolCallID);
    const subtitle = toolStep.toolName === "update_document" ? "Updated document" : "Document";
    return (
      `<div class="document-card-row">` +
      `<button type="button" class="document-card" data-action="${OPEN_DOCUMENT_ACTION}" data-document-id="${escapedID}" data-testid="document-card:${escapedCallID}">` +
      `<span class="document-card__icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h9l4 4v14H6z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/></svg></span>` +
      `<span class="document-card__text"><span class="document-card__title">${escapedTitle}</span><span class="document-card__subtitle">${subtitle}</span></span>` +
      `<span class="document-card__open">Open</span>` +
      `</button>` +
      `<button type="button" class="document-card__booklet" data-action="${PRINT_BOOKLET_ACTION}" data-document-id="${escapedID}" data-testid="document-card-booklet:${escapedCallID}" aria-label="Print Booklet for ${escapedTitle}">Print Booklet…</button>` +
      `</div>`
    );
  }

  /** The images these calls generated, in call order. */
  private generatedImagesHtml(toolSteps: readonly ToolStep[]): string {
    return toolSteps
      .filter((toolStep) => toolStep.generatedImageName != null)
      .map((toolStep) => this.generatedImageHtml(toolStep))
      .join("");
  }

  /** A generated image is part of the answer, so it is shown outside the
   * collapsed rows. Its source is the app's own `generated` host; the name was
   * checked against the stored-name pattern when the step was built. */
  private generatedImageHtml(toolStep: ToolStep): string {
    const imageSource = `thintalk-asset://generated/${toolStep.generatedImageName ?? ""}`;
    if (!this.trust.isAllowedImageSource(imageSource)) {
      return "";
    }
    const imageDescription = this.trust.escapeHtml(generatedImageDescription(toolStep.argumentsJSON));
    // A picture is made to be kept or sent to someone, so the two ways out of
    // the conversation sit right under it. The buttons carry the stored name,
    // which the host checks before it touches a file.
    const storedImageName = this.trust.escapeHtml(toolStep.generatedImageName ?? "");
    return (
      `<figure class="generated-image" data-testid="generated-image:${this.trust.escapeHtml(toolStep.toolCallID)}">` +
      `<img src="${this.trust.escapeHtml(imageSource)}" alt="${imageDescription}" loading="lazy">` +
      `<figcaption class="generated-image__actions">` +
      `<button type="button" class="message__action" data-action="${SAVE_IMAGE_ACTION}" data-image-name="${storedImageName}">Save…</button>` +
      `<button type="button" class="message__action" data-action="${COPY_IMAGE_ACTION}" data-image-name="${storedImageName}">Copy picture</button>` +
      `</figcaption>` +
      `</figure>`
    );
  }

  /** "· FLUX.2 Klein 4B 4-bit" after an image call's outcome, so the person
   * sees which model drew the picture without opening the row. */
  private imageModelSuffix(toolStep: ToolStep): string {
    return toolStep.generatedImageModelName != null ? ` · ${this.trust.escapeHtml(toolStep.generatedImageModelName)}` : "";
  }

  private toolStepHtml(messageID: string, toolStep: ToolStep): string {
    const stepIdentifier = this.trust.escapeHtml(toolStepIdentifier(messageID, toolStep.toolCallID));
    const argumentsText = toolStep.argumentsJSON.length === 0 || toolStep.argumentsJSON === "{}" ? "None" : toolStep.argumentsJSON;
    const resultText = toolStep.state === ToolStepState.RUNNING ? "Waiting for the result." : toolStep.resultText;
    return (
      `<details class="tool-step" id="${stepIdentifier}" data-testid="${stepIdentifier}" data-state="${toolStep.state}"${this.chrome.toolStepAttributes(toolStep)}>` +
      this.chrome.toolStepSummaryHtml(toolStep, this.imageModelSuffix(toolStep)) +
      `<div class="tool-step__body">` +
      `<span>Arguments</span><pre>${this.trust.escapeHtml(argumentsText)}</pre>` +
      `<span>Result</span><pre>${this.trust.escapeHtml(resultText)}</pre>` +
      `</div>` +
      `</details>`
    );
  }

  private attachmentStripHtml(attachments: readonly TranscriptAttachment[]): string {
    if (attachments.length === 0) {
      return "";
    }
    const items = attachments.map((attachment) => this.attachmentItemHtml(attachment)).join("");
    const imageCount = attachments.filter((attachment) => this.trust.isAllowedImageSource(attachment.assetURL)).length;
    const badgeUnit = imageCount === attachments.length ? "images" : imageCount === 0 ? "files" : "attachments";
    const badge =
      attachments.length > 1
        ? `<span class="attachment-strip__badge" data-testid="attachment-badge">${attachments.length} ${badgeUnit}</span>`
        : "";
    return `<div class="attachment-strip" data-testid="attachment-strip">${items}${badge}</div>`;
  }

  /** One attachment chip. The thumbnail only renders when its source passes
   * the trust boundary's single image-scheme rule; a disallowed source falls
   * back to its escaped label so conversation text can never nominate a
   * remote or otherwise disallowed image for loading. */
  private attachmentItemHtml(attachment: TranscriptAttachment): string {
    const label = this.trust.escapeHtml(attachment.label || "attachment");
    if (!this.trust.isAllowedImageSource(attachment.assetURL)) {
      return (
        `<span class="attachment-strip__item attachment-strip__item--file" title="${label}">` +
        `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h9l4 4v14H6zM14 3v5h5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>` +
        `<span>${label}</span>` +
        `</span>`
      );
    }
    return (
      `<span class="attachment-strip__item" title="${label}">` +
      `<img alt="${label}" src="${this.trust.escapeHtml(attachment.assetURL)}">` +
      `</span>`
    );
  }

  private actionsHtml(message: TranscriptMessage): string {
    const isFinished = message.state === ChatMessageState.COMPLETE || message.state === ChatMessageState.STOPPED;
    if (!isFinished && !(message.role === ChatRole.USER && message.canEdit)) {
      return "";
    }
    const editButton =
      message.role === ChatRole.USER && message.canEdit
        ? `<button type="button" class="message__action" data-testid="action-edit" data-action="${EDIT_MESSAGE_ACTION}">Edit</button>`
        : "";
    // An answer can leave the app as a file; a question on its own is not
    // worth a file, and it is exported with its answer or the whole chat.
    const exportButton =
      message.role === ChatRole.ASSISTANT
        ? `<button type="button" class="message__action" data-testid="action-export" data-action="${EXPORT_ANSWER_ACTION}">Export…</button>`
        : "";
    // A reply with nothing to hear (only code, a table or a picture) gets no
    // Speak button. Its label and state are applied by the transcript, by
    // attribute, so a redraw of the markup never has to know about playback.
    const canSpeak = message.role === ChatRole.ASSISTANT && hasSpeakableText(message.markdown);
    const speakButton = canSpeak
      ? `<button type="button" class="message__action message__action--speak" data-testid="action-speak" data-action="${SPEAK_ANSWER_ACTION}" data-speak-phase="resting">Speak</button>`
      : "";
    const branchSwitcher = this.branchSwitcherHtml(message);
    const metricsHtml =
      message.role === ChatRole.ASSISTANT && isFinished ? this.metricsHtml(message) : "";
    const timestampHtml = this.timestampHtml(message.createdAt);
    const footerMeta =
      metricsHtml.length > 0 || timestampHtml.length > 0
        ? `<span class="message__footer-meta">${metricsHtml}${timestampHtml}</span>`
        : "";
    return `<div class="message__actions"><button type="button" class="message__action" data-testid="action-copy" data-action="copy">Copy</button>${editButton}${speakButton}${exportButton}${branchSwitcher}${footerMeta}</div>`;
  }

  private metricsHtml(message: TranscriptMessage): string {
    const formatted = formatReplyMetrics(message.metrics);
    if (formatted === null) {
      return "";
    }
    return `<span class="message__metrics" data-testid="reply-metrics">${this.trust.escapeHtml(formatted)}</span>`;
  }

  private timestampHtml(createdAt: string | null): string {
    const formatted = formatMessageTimestamp(createdAt);
    if (formatted === null || createdAt === null) {
      return "";
    }
    const full = formatMessageFullTimestamp(createdAt) ?? formatted;
    return `<time class="message__timestamp" data-testid="message-timestamp" datetime="${this.trust.escapeHtml(createdAt)}" title="${this.trust.escapeHtml(full)}">${this.trust.escapeHtml(formatted)}</time>`;
  }

  private branchSwitcherHtml(message: TranscriptMessage): string {
    if (message.alternateCount < 2) {
      return "";
    }
    const prevDisabled = !message.canSwitchAlternates || message.activeAlternateIndex <= 0 ? " disabled" : "";
    const nextDisabled =
      !message.canSwitchAlternates || message.activeAlternateIndex >= message.alternateCount - 1 ? " disabled" : "";
    return (
      `<span class="message__branches" data-testid="branch-switcher">` +
      `<button type="button" class="message__branch-btn" data-testid="branch-prev" data-action="${BRANCH_PREV_ACTION}" aria-label="Previous version"${prevDisabled}>‹</button>` +
      `<span class="message__branch-count" data-testid="branch-count">${message.activeAlternateIndex + 1} / ${message.alternateCount}</span>` +
      `<button type="button" class="message__branch-btn" data-testid="branch-next" data-action="${BRANCH_NEXT_ACTION}" aria-label="Next version"${nextDisabled}>›</button>` +
      `</span>`
    );
  }

  /**
   * One rule set for streaming and snapshots alike: maths is carved out before
   * marked sees the text, the surviving prose is sanitised, and the rendered maths
   * is grafted back into that sanitised result.
   */
  public renderMarkdown(markdown: string): string {
    const source = typeof markdown === "string" ? markdown : "";
    if (!source) {
      return "";
    }
    const collectedMathSpans: MathSpan[] = [];
    try {
      const tokenedSource = this.math.tokenize(source, collectedMathSpans);
      const parsed = marked.parse(tokenedSource);
      if (typeof parsed !== "string") {
        throw new Error("marked returned an asynchronous parse");
      }
      const sanitisedHtml = this.trust.sanitizeHtml(parsed);
      return this.math.graft(sanitisedHtml, collectedMathSpans);
    } catch {
      // A partial answer can defeat the parser mid-stream. Showing the raw text
      // keeps the conversation readable instead of dropping the message body.
      return this.trust.sanitizeHtml(`<p>${this.trust.escapeHtml(source)}</p>`);
    }
  }

  public highlightCodeBlocks(root: ParentNode): void {
    root.querySelectorAll("pre > code").forEach((codeBlock) => {
      const codeElement = codeBlock as HTMLElement;
      if (codeElement.dataset.highlighted === "true" || codeElement.dataset.highlighted === "skipped") {
        return;
      }
      const languageMatch: RegExpMatchArray | null = codeElement.className.match(/language-([\w+#-]+)/);
      const language = languageMatch != null ? languageMatch[1] : undefined;
      const highlighter = syntaxHighlighter();
      if (!language || !highlighter.getLanguage(language)) {
        codeElement.dataset.highlighted = "skipped";
        return;
      }
      const codeText: string | null = codeElement.textContent;
      const highlightSource: string = codeText != null ? codeText : "";
      codeElement.innerHTML = highlighter.highlight(highlightSource, { language }).value;
      codeElement.dataset.highlighted = "true";
      codeElement.classList.add("hljs");
    });
  }

  /** Wraps every fenced block with its tools: the language, when the fence
   * named one, and a Copy button for the code alone. People copy a script far
   * more often than a whole answer, and selecting it by hand drags in the
   * prose around it. */
  public labelCodeBlocks(root: ParentNode): void {
    root.querySelectorAll("pre > code").forEach((codeBlock) => {
      const pre = codeBlock.parentElement;
      if (
        !pre ||
        !pre.parentElement ||
        pre.parentElement.classList.contains("code-block") ||
        pre.parentElement.dataset.mdKey
      ) {
        return;
      }
      const languageMatch: RegExpMatchArray | null =
        (codeBlock as HTMLElement).className.match(/language-([\w+#-]+)/);
      const language = languageMatch != null ? languageMatch[1] : undefined;
      const codeBlockWrapper = document.createElement("div");
      codeBlockWrapper.className = "code-block";
      const codeBlockTools = document.createElement("div");
      codeBlockTools.className = CODE_BLOCK_TOOLS_CLASS;
      if (language) {
        const languageLabel = document.createElement("span");
        languageLabel.className = "code-block__label";
        languageLabel.textContent = language;
        codeBlockTools.appendChild(languageLabel);
      }
      const copyButton = document.createElement("button");
      copyButton.type = "button";
      copyButton.className = "code-block__copy";
      copyButton.dataset.action = COPY_CODE_ACTION;
      copyButton.textContent = "Copy";
      codeBlockTools.appendChild(copyButton);
      pre.parentElement.insertBefore(codeBlockWrapper, pre);
      codeBlockWrapper.appendChild(pre);
      codeBlockWrapper.appendChild(codeBlockTools);
    });
  }

  /**
   * Expensive blocks are stamped with a stable key derived from their content, so
   * the transcript's diffing keeps the existing node when nothing about that block
   * changed. That is what lets a streamed answer stay rendered: highlighting,
   * expanded details, and installed diagrams are not recomputed while unrelated
   * prose updates around them.
   */
  public stampExpensiveKeys(root: ParentNode): void {
    root.querySelectorAll("div.code-block").forEach((codeBlockWrapper) => {
      const wrapper = codeBlockWrapper as HTMLElement;
      const codeBlock = wrapper.querySelector("code");
      if (codeBlock && (codeBlock as HTMLElement).dataset.mdKey) {
        wrapper.dataset.mdKey = (codeBlock as HTMLElement).dataset.mdKey;
        return;
      }
      wrapper.dataset.mdKey = `code-${ContentKey.hash(codeBlock ? codeBlock.textContent : "")}`;
    });
  }

  public nodeKey(node: Node): string {
    if (!(node instanceof Element)) {
      return "";
    }
    return node.getAttribute("data-md-key") || node.id || "";
  }

  /**
   * Reuses the existing subtree when a keyed block is textually identical, which
   * preserves its rendered form instead of re-highlighting or collapsing it.
   */
  public beforeElUpdated(fromElement: Element, toElement: Element): boolean {
    const fromKey = this.nodeKey(fromElement);
    const toKey = this.nodeKey(toElement);
    if (fromKey && fromKey === toKey && fromElement.textContent === toElement.textContent) {
      return false;
    }
    return true;
  }

  /** Diagrams render once per finished message; the pipeline owns the policy. */
  public renderDiagrams(root: ParentNode): void {
    this.diagrams.render(root);
  }
}
