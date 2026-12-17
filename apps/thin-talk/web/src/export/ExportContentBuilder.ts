import { cleanExportBody, PAPER_DRAWN_ATTRIBUTE } from "./ExportBodyCleaner";
import type { ExportEnvironment, ExportableMessage, ExportPictureData } from "./ExportEnvironment";
import type { ExportOptions, ExportScope } from "./ExportOptions";
import type { ExportTypography } from "./ExportTypography";

/** The class of a generated picture's figure in an exported body. */
export const EXPORT_PICTURE_CLASS = "export-picture";

/** One message in the exported document: whose it is, and its cleaned body
 * with its pictures already inside. */
export interface ExportEntry {
  readonly isQuestion: boolean;
  readonly body: HTMLElement;
}

/** A conversation, or part of one, ready to be written in any format. */
export interface ExportContent {
  readonly title: string;
  readonly dateText: string;
  readonly entries: readonly ExportEntry[];
  readonly typography?: ExportTypography;
}

const UNTITLED_CONVERSATION_TITLE = "Conversation";
const MAXIMUM_FILE_NAME_CHARACTERS = 80;
/** Characters a file name cannot hold on macOS or Windows; a Word file is
 * often opened on a school's Windows machine. */
const UNSAFE_FILE_NAME_CHARACTERS = /[\\/:*?"<>|\u0000-\u001f]/g;

/** The file name a document with this title is offered under, without an
 * extension. */
export function suggestedExportName(title: string): string {
  const safeName = title.replace(UNSAFE_FILE_NAME_CHARACTERS, " ").replace(/\s+/g, " ").trim().slice(0, MAXIMUM_FILE_NAME_CHARACTERS).trim();
  return safeName.length > 0 ? safeName : UNTITLED_CONVERSATION_TITLE;
}

/** Returns the first child element that is not a standalone image/figure or a
 * paragraph containing only media, so a title heading placed right after a hero
 * banner is still detected and deduplicated. */
function firstHeadingSkippingLeadingMedia(body: HTMLElement | null): Element | null {
  if (body === null) {
    return null;
  }
  for (const child of [...body.children]) {
    const tag = child.tagName;
    if (tag === "IMG" || tag === "FIGURE") {
      continue;
    }
    if (tag === "P" && (child.textContent ?? "").trim().length === 0 && child.querySelector("img, figure") !== null) {
      continue;
    }
    return child;
  }
  return null;
}

/** The messages a scope covers, in conversation order. One answer brings the
 * question right before it, so "My questions" has something to show or hide. */
export function messagesInScope(messages: readonly ExportableMessage[], scope: ExportScope): ExportableMessage[] {
  if (scope.kind === "canvasDocument") {
    return [];
  }
  if (scope.kind === "wholeChat") {
    return [...messages];
  }
  if (scope.kind === "pickedMessages") {
    return messages.filter((message) => scope.messageIDs.includes(message.messageID));
  }
  const answerIndex = messages.findIndex((message) => message.messageID === scope.messageID);
  if (answerIndex < 0) {
    return [];
  }
  const precedingMessage = answerIndex > 0 ? messages[answerIndex - 1] : undefined;
  const leadingQuestion = precedingMessage !== undefined && precedingMessage.isQuestion ? [precedingMessage] : [];
  return [...leadingQuestion, messages[answerIndex] as ExportableMessage];
}

/**
 * The heading one exported answer opens with, taken out of the answer so it
 * can be the document's title. A chat is named after its first question, so
 * an answer exported on its own from a long chat got a title about something
 * else, with its real heading directly beneath. Null when the answer does
 * not open with a heading, and the chat's name is used.
 */
function takeOpeningHeading(entries: readonly ExportEntry[]): string | null {
  const answer = entries.find((entry) => !entry.isQuestion);
  const openingElement = answer?.body.firstElementChild ?? null;
  const opensWithHeading = openingElement !== null && /^H[1-3]$/.test(openingElement.tagName) && answer?.body.firstChild === openingElement;
  const headingText = opensWithHeading ? (openingElement.textContent ?? "").trim() : "";
  if (openingElement === null || headingText.length === 0) {
    return null;
  }
  openingElement.remove();
  return headingText;
}

/**
 * Whether the export is one answer standing on its own: exported from the
 * answer itself, or the only answer among the messages someone picked. One
 * picked answer was first treated as part of its chat and kept the chat's
 * name, which read wrongly in the same way: "Explain black holes" above a
 * report on the water cycle. A whole chat keeps its name even when it holds
 * a single answer, because that is the thing the person chose to export.
 */
function standsAsOneAnswer(scope: ExportScope, entries: readonly ExportEntry[]): boolean {
  if (scope.kind === "wholeChat") {
    return false;
  }
  return entries.filter((entry) => !entry.isQuestion).length === 1;
}

type ContentSource = Pick<ExportEnvironment, "conversationTitle" | "exportableMessages" | "canvasDocument" | "loadPicture" | "drawDiagramForPaper">;

/**
 * Builds the document a person asked for from the conversation on screen.
 *
 * It is rebuilt every time an option changes, because the sheet previews the
 * real document. Pictures are megabytes each and cross the host bridge, so
 * they are fetched once and kept for as long as the sheet is open.
 */
export class ExportContentBuilder {
  private readonly source: ContentSource;
  private readonly isDarkAppearance: boolean;
  private readonly currentDate: () => Date;
  private readonly picturesByName = new Map<string, Promise<ExportPictureData | null>>();
  private readonly paperDiagramsBySource = new Map<string, Promise<string | null>>();

  public constructor(source: ContentSource, isDarkAppearance: boolean, currentDate: () => Date = () => new Date()) {
    this.source = source;
    this.isDarkAppearance = isDarkAppearance;
    this.currentDate = currentDate;
  }

  public async build(options: ExportOptions): Promise<ExportContent> {
    if (options.scope.kind === "canvasDocument") {
      return this.buildCanvasDocument(options);
    }
    const scopedMessages = messagesInScope(this.source.exportableMessages(), options.scope);
    const includedMessages = scopedMessages.filter((message) => options.includesQuestions || !message.isQuestion);
    const entries: ExportEntry[] = [];
    for (const message of includedMessages) {
      await this.redrawDiagramsForPaper(message.renderedBody);
      const body = cleanExportBody(message.renderedBody, this.isDarkAppearance);
      if (options.includesPictures) {
        await this.prependPictures(body, message);
      }
      if ((body.textContent ?? "").trim().length > 0 || body.querySelector("img, svg, math") !== null) {
        entries.push({ isQuestion: message.isQuestion, body });
      }
    }
    const conversationTitle = this.source.conversationTitle().trim();
    const title = (standsAsOneAnswer(options.scope, entries) ? takeOpeningHeading(entries) : null) ?? conversationTitle;
    return {
      title: title.length > 0 ? title : UNTITLED_CONVERSATION_TITLE,
      dateText: new Intl.DateTimeFormat(undefined, { dateStyle: "long" }).format(this.currentDate()),
      entries,
      typography: options.typography,
    };
  }

  private async buildCanvasDocument(options: ExportOptions): Promise<ExportContent> {
    const canvasDocument = this.source.canvasDocument?.() ?? null;
    const entries: ExportEntry[] = [];
    let title = canvasDocument?.title.trim() ?? "";
    if (canvasDocument !== null) {
      const clonedBody = canvasDocument.renderedBody.cloneNode(true) as HTMLElement;
      await this.redrawDiagramsForPaper(clonedBody);
      await this.inlineGeneratedImages(clonedBody);
      const body = cleanExportBody(clonedBody, this.isDarkAppearance);
      if ((body.textContent ?? "").trim().length > 0 || body.querySelector("img, svg, math") !== null) {
        entries.push({ isQuestion: false, body });
      }
      // Drop a redundant opening heading (including right after a leading hero image).
      const openingElement = firstHeadingSkippingLeadingMedia(entries[0]?.body ?? null);
      if (openingElement !== null && /^H[1-3]$/.test(openingElement.tagName)) {
        const headingText = (openingElement.textContent ?? "").trim();
        if (headingText.length > 0 && headingText.toLowerCase() === title.toLowerCase()) {
          openingElement.remove();
        } else if (title.length === 0 && headingText.length > 0) {
          title = headingText;
          openingElement.remove();
        }
      }
    }
    return {
      title: title.length > 0 ? title : "Document",
      dateText: new Intl.DateTimeFormat(undefined, { dateStyle: "long" }).format(this.currentDate()),
      entries,
      typography: options.typography,
    };
  }

  /** Paper is white whatever the Mac's appearance, so each diagram is drawn
   * again in the light theme. One that cannot be redrawn keeps its screen
   * drawing, and the cleaner gives a dark one its dark ground. */
  private async redrawDiagramsForPaper(renderedBody: HTMLElement): Promise<void> {
    for (const diagramFigure of [...renderedBody.querySelectorAll<HTMLElement>("figure.diagram[data-diagram-source]")]) {
      const diagramSource = diagramFigure.dataset.diagramSource ?? "";
      let pendingDrawing = this.paperDiagramsBySource.get(diagramSource);
      if (pendingDrawing === undefined) {
        pendingDrawing = this.source.drawDiagramForPaper(diagramSource).catch(() => null);
        this.paperDiagramsBySource.set(diagramSource, pendingDrawing);
      }
      const paperDrawing = await pendingDrawing;
      if (paperDrawing !== null) {
        diagramFigure.innerHTML = paperDrawing;
        diagramFigure.setAttribute(PAPER_DRAWN_ATTRIBUTE, "");
      }
    }
  }

  /** Pictures go above the text, where the transcript shows them. A picture
   * the host no longer has is left out; the rest of the answer still exports. */
  private async prependPictures(body: HTMLElement, message: ExportableMessage): Promise<void> {
    const pictureFigures: HTMLElement[] = [];
    for (const imageName of message.generatedImageNames) {
      const pictureData = await this.loadPictureOnce(imageName);
      if (pictureData === null) {
        continue;
      }
      const pictureFigure = document.createElement("figure");
      pictureFigure.className = EXPORT_PICTURE_CLASS;
      const picture = document.createElement("img");
      picture.setAttribute("src", `data:${pictureData.mimeType};base64,${pictureData.base64}`);
      picture.setAttribute("alt", message.generatedImageDescriptions.get(imageName) ?? "Generated image");
      pictureFigure.appendChild(picture);
      pictureFigures.push(pictureFigure);
    }
    body.prepend(...pictureFigures);
  }

  private async inlineGeneratedImages(renderedBody: HTMLElement): Promise<void> {
    const prefix = "thintalk-asset://generated/";
    for (const imageElement of [...renderedBody.querySelectorAll<HTMLImageElement>("img[src]")]) {
      const source = imageElement.getAttribute("src") ?? "";
      if (!source.startsWith(prefix)) {
        continue;
      }
      const imageName = source.slice(prefix.length);
      const pictureData = await this.loadPictureOnce(imageName);
      if (pictureData !== null) {
        imageElement.setAttribute("src", `data:${pictureData.mimeType};base64,${pictureData.base64}`);
      }
    }
  }

  private loadPictureOnce(imageName: string): Promise<ExportPictureData | null> {
    let pendingPicture = this.picturesByName.get(imageName);
    if (pendingPicture === undefined) {
      pendingPicture = this.source.loadPicture(imageName).catch(() => null);
      this.picturesByName.set(imageName, pendingPicture);
    }
    return pendingPicture;
  }
}
