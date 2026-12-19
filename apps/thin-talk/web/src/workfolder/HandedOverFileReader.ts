import type { SessionBridge } from "../SessionBridge";
import { MAX_INLINE_ATTACHMENT_CHARACTERS } from "../MessageAttachment";

/** The host's `read` returns at most 15 KB per call, so a long document is
 * paged; this bounds how many pages one attachment may take. */
const MAXIMUM_READ_PAGES = 8;
const READ_TIMEOUT_MILLISECONDS = 30_000;
const CONTINUE_NOTE_PATTERN = /\n\n\[Showing lines \d+-\d+ of \d+\. Use offset=(\d+) to continue\.\]$/;
const LONG_LINE_NOTE_PATTERN = /\n\n\[Line \d+ is longer than 15 KB;[^\]]*\]$/;

/** What a handed-over file turned out to be once the host read it. */
export type HandedOverFileContent =
  | { readonly kind: "text"; readonly fileName: string; readonly text: string; readonly isTruncated: boolean }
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
 * pictures as bytes. The app reads it, not the model: a model left to decide
 * whether to call a tool on a path outside the work folder often refuses.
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
    collectedPages.push(page.text);
    collectedCharacters += page.text.length;
    if (page.nextLineOffset === null || collectedCharacters >= MAX_INLINE_ATTACHMENT_CHARACTERS) {
      return textContent(fileName, collectedPages, page.nextLineOffset !== null || page.isCutShort);
    }
    nextLineOffset = page.nextLineOffset;
  }
  return textContent(fileName, collectedPages, true);
}

function textContent(fileName: string, collectedPages: readonly string[], hasMoreText: boolean): HandedOverFileContent {
  const joinedText = collectedPages.join("\n");
  if (joinedText.trim().length === 0) {
    return { kind: "failed", fileName, reason: "it has no readable text" };
  }
  const isTruncated = hasMoreText || joinedText.length > MAX_INLINE_ATTACHMENT_CHARACTERS;
  return { kind: "text", fileName, text: joinedText.slice(0, MAX_INLINE_ATTACHMENT_CHARACTERS), isTruncated };
}

/** Removes the host's "read on from line N" note, which is for a model paging
 * with tools, and reports where the next page starts. */
function splitContinuation(pageText: string): { text: string; nextLineOffset: number | null; isCutShort: boolean } {
  const continueMatch = CONTINUE_NOTE_PATTERN.exec(pageText);
  if (continueMatch !== null) {
    return { text: pageText.slice(0, continueMatch.index), nextLineOffset: Number(continueMatch[1]), isCutShort: false };
  }
  const longLineMatch = LONG_LINE_NOTE_PATTERN.exec(pageText);
  if (longLineMatch !== null) {
    return { text: pageText.slice(0, longLineMatch.index), nextLineOffset: null, isCutShort: true };
  }
  return { text: pageText, nextLineOffset: null, isCutShort: false };
}
