import type { SessionBridge } from "../bridge/SessionBridge";
import { MAX_INLINE_ATTACHMENT_CHARACTERS, sliceInlineTextAtLineBoundary } from "../chat/MessageAttachment";

/** The host's `read` returns up to 60 KB per call, so a long document is
 * paged; this bounds how many pages one inline preview may read up front.
 * Any remaining lines stay readable via `read(path, offset)` using the
 * already-authorized handed-over path. */
const MAXIMUM_READ_PAGES = 8;
const READ_TIMEOUT_MILLISECONDS = 30_000;
/** Matches both the current continuation note and legacy format. */
const CONTINUE_NOTE_PATTERN = /\n\n\[Showing lines \d+-\d+ of (\d+)(?: \(\d+%\)\. \d+ lines remain — call read with|\. Use) offset=(\d+) to continue[^\]]*\]$/;
const LONG_LINE_NOTE_PATTERN = /\n\n\[Line \d+ is longer than \d+ KB;[^\]]*\]$/;

/** What a handed-over file turned out to be once the host read it. */
export type HandedOverFileContent =
  | {
      readonly kind: "text";
      readonly fileName: string;
      readonly text: string;
      readonly isTruncated: boolean;
      readonly didCutMidLine?: boolean;
      readonly inlineLineCount: number;
      readonly totalLineCount: number | null;
    }
  | { readonly kind: "image"; readonly fileName: string; readonly base64: string; readonly mimeType: string }
  | { readonly kind: "failed"; readonly fileName: string; readonly reason: string };

/** The last component of a host path such as `~/Downloads/paper.pdf`. */
export function fileNameOfPath(chosenPath: string): string {
  const lastComponent = chosenPath.split("/").filter((component) => component.length > 0).pop();
  return lastComponent ?? chosenPath;
}

/**
 * Reads a file the person just picked in the open panel through the host's
 * `read` tool, which already turns PDF and Word into text and returns
 * pictures as bytes. The app reads the opening preview up front so small and
 * medium files arrive 100% inline, while recording total line counts so long
 * files tell the model the exact path and offset to read the rest.
 */
export async function readHandedOverFile(
  bridge: SessionBridge,
  conversationID: string,
  chosenPath: string,
): Promise<HandedOverFileContent> {
  const fileName = fileNameOfPath(chosenPath);
  const collectedPages: string[] = [];
  let collectedCharacters = 0;
  let nextLineOffset: number | null = null;
  let knownTotalLines: number | null = null;
  for (let pageIndex = 0; pageIndex < MAXIMUM_READ_PAGES; pageIndex += 1) {
    const readArguments: Record<string, unknown> = nextLineOffset === null ? { path: chosenPath } : { path: chosenPath, offset: nextLineOffset };
    const readAnswer = await bridge.useWorkFolderTool("read", readArguments, conversationID, AbortSignal.timeout(READ_TIMEOUT_MILLISECONDS));
    if (readAnswer["outcome"] !== "done") {
      return { kind: "failed", fileName, reason: readAnswer["reason"] ?? "the file could not be read" };
    }
    const imageBase64 = readAnswer["imageBase64"];
    if (pageIndex === 0 && imageBase64 !== undefined && imageBase64.length > 0) {
      return { kind: "image", fileName, base64: imageBase64, mimeType: readAnswer["imageMimeType"] ?? "image/png" };
    }
    const page = splitContinuation(readAnswer["text"] ?? "");
    if (page.totalLines !== null) {
      knownTotalLines = page.totalLines;
    }
    collectedPages.push(page.text);
    collectedCharacters += page.text.length;
    if (page.nextLineOffset === null || collectedCharacters >= MAX_INLINE_ATTACHMENT_CHARACTERS) {
      return textContent(fileName, collectedPages, page.nextLineOffset !== null || page.isCutShort, page.isCutShort, knownTotalLines);
    }
    nextLineOffset = page.nextLineOffset;
  }
  return textContent(fileName, collectedPages, true, false, knownTotalLines);
}

function textContent(
  fileName: string,
  collectedPages: readonly string[],
  hasMoreText: boolean,
  hostCutLongLine: boolean,
  knownTotalLines: number | null,
): HandedOverFileContent {
  // The host returns each page as lines joined by "\n" (without an extra
  // terminator), so joining pages with "\n" preserves empty first pages and
  // intentional blank lines at page boundaries.
  const joinedText = collectedPages.join("\n");
  if (joinedText.trim().length === 0) {
    return { kind: "failed", fileName, reason: "it has no readable text" };
  }
  const sliced = sliceInlineTextAtLineBoundary(joinedText, MAX_INLINE_ATTACHMENT_CHARACTERS);
  const isTruncated = hasMoreText || sliced.isTruncated;
  const didCutMidLine = hostCutLongLine || sliced.didCutMidLine === true;
  const totalLineCount = knownTotalLines ?? (hasMoreText ? null : sliced.totalLineCount);
  const baseResult: Extract<HandedOverFileContent, { kind: "text" }> = {
    kind: "text",
    fileName,
    text: sliced.inlineText,
    isTruncated,
    inlineLineCount: sliced.inlineLineCount,
    totalLineCount,
  };
  return didCutMidLine ? { ...baseResult, didCutMidLine: true } : baseResult;
}

/** Removes the host's "read on from line N" note, which is for a model paging
 * with tools, and reports both the total line count and where the next page starts. */
function splitContinuation(pageText: string): {
  text: string;
  nextLineOffset: number | null;
  totalLines: number | null;
  isCutShort: boolean;
} {
  const continueMatch = CONTINUE_NOTE_PATTERN.exec(pageText);
  if (continueMatch !== null) {
    return {
      text: pageText.slice(0, continueMatch.index),
      totalLines: Number(continueMatch[1]),
      nextLineOffset: Number(continueMatch[2]),
      isCutShort: false,
    };
  }
  const longLineMatch = LONG_LINE_NOTE_PATTERN.exec(pageText);
  if (longLineMatch !== null) {
    return { text: pageText.slice(0, longLineMatch.index), totalLines: null, nextLineOffset: null, isCutShort: true };
  }
  return { text: pageText, totalLines: null, nextLineOffset: null, isCutShort: false };
}
