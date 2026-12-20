const FENCE_OPEN_RE = /^[ \t]{0,3}(`{3,}|~{3,})/;
const TABLE_LINE_RE = /^[ \t]*\|/;
const DISPLAY_MATH_DELIMITER_RE = /^[ \t]*\$\$[ \t]*$/;
const LIST_ORDINAL_PREFIX_RE = /(?:^|\n)[ \t]*\d+$/;

export interface MarkdownSplitResult {
  readonly units: string[];
  readonly remainder: string;
}

/**
 * Splits a streaming markdown buffer into completed prose units ready for
 * `speakableTextOf` while holding unclosed fenced code blocks, tables, and
 * multiline `$$...$$` display math blocks so non-prose syntax is never read
 * aloud mid-stream.
 */
export function splitCompletedMarkdownUnits(
  markdownBuffer: string,
  flushAll: boolean,
): MarkdownSplitResult {
  const { proseBlocks, heldTail } = partitionNonProseBlocks(markdownBuffer, flushAll);
  const completedUnits: string[] = [];
  let trailingProse = "";

  for (let blockIndex = 0; blockIndex < proseBlocks.length; blockIndex += 1) {
    const isFinalBlock = blockIndex === proseBlocks.length - 1 && heldTail.length === 0;
    const shouldFlushBlock = flushAll || !isFinalBlock;
    const { sentences, remainder } = splitProseSentences(
      proseBlocks[blockIndex] ?? "",
      shouldFlushBlock,
    );
    completedUnits.push(...sentences);
    if (isFinalBlock) {
      trailingProse = remainder;
    }
  }

  return {
    units: completedUnits,
    remainder: flushAll ? "" : `${trailingProse}${heldTail}`,
  };
}

interface PartitionState {
  proseBlocks: string[];
  currentProseLines: string[];
  activeFenceChar: string;
  activeFenceLength: number;
  inDisplayMathBlock: boolean;
  heldFenceLines: string[];
  heldMathLines: string[];
  heldTableLines: string[];
}

function partitionNonProseBlocks(
  markdownBuffer: string,
  flushAll: boolean,
): { readonly proseBlocks: string[]; readonly heldTail: string } {
  const lines = markdownBuffer.split("\n");
  const state: PartitionState = {
    proseBlocks: [],
    currentProseLines: [],
    activeFenceChar: "",
    activeFenceLength: 0,
    inDisplayMathBlock: false,
    heldFenceLines: [],
    heldMathLines: [],
    heldTableLines: [],
  };

  for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
    const line = lines[lineIndex] ?? "";
    const isLastLine = lineIndex === lines.length - 1;
    const heldPartial = stepPartitionLine(state, line, isLastLine, flushAll);
    if (heldPartial !== null) {
      return { proseBlocks: state.proseBlocks, heldTail: heldPartial };
    }
  }

  flushProseLines(state);
  if (flushAll) {
    return { proseBlocks: state.proseBlocks, heldTail: "" };
  }
  const heldTail =
    state.activeFenceLength > 0
      ? state.heldFenceLines.join("\n")
      : state.inDisplayMathBlock
        ? state.heldMathLines.join("\n")
        : state.heldTableLines.length > 0
          ? state.heldTableLines.join("\n")
          : "";
  return { proseBlocks: state.proseBlocks, heldTail };
}

function stepPartitionLine(
  state: PartitionState,
  line: string,
  isLastLine: boolean,
  flushAll: boolean,
): string | null {
  if (state.activeFenceLength > 0) {
    state.heldFenceLines.push(line);
    if (isClosingFence(line, state.activeFenceChar, state.activeFenceLength)) {
      state.activeFenceChar = "";
      state.activeFenceLength = 0;
      state.heldFenceLines = [];
    }
    return null;
  }

  if (state.inDisplayMathBlock) {
    state.heldMathLines.push(line);
    if (DISPLAY_MATH_DELIMITER_RE.test(line)) {
      state.inDisplayMathBlock = false;
      state.heldMathLines = [];
    }
    return null;
  }

  const fenceMatch = FENCE_OPEN_RE.exec(line);
  if (fenceMatch !== null) {
    state.heldTableLines = [];
    flushProseLines(state);
    const fenceMarker = fenceMatch[1] ?? "```";
    state.activeFenceChar = fenceMarker[0] ?? "`";
    state.activeFenceLength = fenceMarker.length;
    state.heldFenceLines = [line];
    return null;
  }

  if (DISPLAY_MATH_DELIMITER_RE.test(line)) {
    state.heldTableLines = [];
    flushProseLines(state);
    state.inDisplayMathBlock = true;
    state.heldMathLines = [line];
    return null;
  }

  if (TABLE_LINE_RE.test(line)) {
    if (state.heldTableLines.length === 0) {
      flushProseLines(state);
    }
    state.heldTableLines.push(line);
    return null;
  }

  if (state.heldTableLines.length > 0) {
    state.heldTableLines = [];
  }

  if (isLastLine && !flushAll && isPotentialPartialBlockOpener(line)) {
    flushProseLines(state);
    return line;
  }

  state.currentProseLines.push(line);
  return null;
}

function flushProseLines(state: PartitionState): void {
  if (state.currentProseLines.length > 0) {
    state.proseBlocks.push(state.currentProseLines.join("\n"));
    state.currentProseLines = [];
  }
}

function isClosingFence(line: string, fenceChar: string, minimumLength: number): boolean {
  const trimmedLine = line.trim();
  if (trimmedLine.length < minimumLength) {
    return false;
  }
  for (let characterIndex = 0; characterIndex < trimmedLine.length; characterIndex += 1) {
    if (trimmedLine[characterIndex] !== fenceChar) {
      return false;
    }
  }
  return true;
}

function isPotentialPartialBlockOpener(line: string): boolean {
  const trimmedStart = line.trimStart();
  return (
    trimmedStart === "`" ||
    trimmedStart === "``" ||
    trimmedStart === "~" ||
    trimmedStart === "~~" ||
    trimmedStart === "$"
  );
}

function splitProseSentences(
  prose: string,
  flushAll: boolean,
): { readonly sentences: string[]; readonly remainder: string } {
  const sentences: string[] = [];
  let cursor = 0;
  let scanIndex = 0;

  while (scanIndex < prose.length) {
    if (prose[scanIndex] === "\n" && prose[scanIndex + 1] === "\n") {
      const paragraph = prose.slice(cursor, scanIndex).trim();
      if (paragraph.length > 0) {
        sentences.push(paragraph);
      }
      while (prose[scanIndex] === "\n") {
        scanIndex += 1;
      }
      cursor = scanIndex;
      continue;
    }
    const boundaryEndIndex = sentenceBoundaryEnd(prose, scanIndex);
    if (boundaryEndIndex !== -1) {
      const sentence = prose.slice(cursor, boundaryEndIndex).trim();
      if (sentence.length > 0) {
        sentences.push(sentence);
      }
      cursor = boundaryEndIndex;
      scanIndex = boundaryEndIndex;
      continue;
    }
    scanIndex += 1;
  }

  const trailingProse = prose.slice(cursor);
  if (flushAll) {
    const trimmedTrailing = trailingProse.trim();
    if (trimmedTrailing.length > 0) {
      sentences.push(trimmedTrailing);
    }
    return { sentences, remainder: "" };
  }
  return { sentences, remainder: trailingProse };
}

function sentenceBoundaryEnd(proseText: string, characterIndex: number): number {
  const punctuationCharacter = proseText[characterIndex];
  if (
    punctuationCharacter !== "." &&
    punctuationCharacter !== "!" &&
    punctuationCharacter !== "?" &&
    punctuationCharacter !== "…"
  ) {
    return -1;
  }
  // Avoid splitting on ellipsis dots mid-sequence ("..." splits on the final dot).
  if (punctuationCharacter === "." && proseText[characterIndex + 1] === ".") {
    return -1;
  }
  // Do not split markdown numbered-list markers ("1. ", "2. ") into standalone numbers.
  if (
    punctuationCharacter === "." &&
    LIST_ORDINAL_PREFIX_RE.test(proseText.slice(0, characterIndex))
  ) {
    return -1;
  }
  let boundaryEndIndex = characterIndex + 1;
  while (
    boundaryEndIndex < proseText.length &&
    (proseText[boundaryEndIndex] === '"' ||
      proseText[boundaryEndIndex] === "'" ||
      proseText[boundaryEndIndex] === ")" ||
      proseText[boundaryEndIndex] === "]")
  ) {
    boundaryEndIndex += 1;
  }
  // Require whitespace after punctuation so decimals ("3.14") and URLs never split mid-token.
  const followingCharacter = proseText[boundaryEndIndex];
  if (followingCharacter === undefined || !/\s/.test(followingCharacter)) {
    return -1;
  }
  return boundaryEndIndex;
}
