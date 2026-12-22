/**
 * Pure DOM matching and highlighting engine for in-conversation Find (⌘F).
 *
 * Searches each message's content containers by concatenating their descendant
 * text nodes into one logical string, so a match that spans inline formatting
 * (such as `code`, `strong`, or links) is found as one contiguous range.
 * Uses the CSS Custom Highlight API when supported so streaming never collides
 * with highlight markup, and falls back to removable `<mark>` spans otherwise.
 */

import { preferredScrollBehavior } from "./JumpToLatestButton";

export const FIND_HIGHLIGHT_ALL = "thintalk-find";
export const FIND_HIGHLIGHT_ACTIVE = "thintalk-find-active";

export type FindHighlightStrategy = "auto" | "custom-highlight" | "marks";

export interface FindMatch {
  readonly range: Range;
  readonly containerElement: HTMLElement;
}

interface TextSegment {
  readonly node: Text;
  readonly startOffset: number;
  readonly endOffset: number;
}

const SEARCHABLE_SELECTOR = ".markdown-body, .reasoning__body, details.tool-step > summary, .tool-step__summary, .tool-step__body";
const EXCLUDED_ANCESTOR_SELECTOR =
  "button, .code-block__tools, .code-block__label, .code-block__copy, .message__actions, .message__branches, script, style";
const MARK_CLASS = "transcript-find-mark";
const ACTIVE_MARK_CLASS = "transcript-find-mark--active";

interface CustomHighlightRegistry {
  set(name: string, highlight: unknown): void;
  delete(name: string): void;
}

interface CustomHighlightCtor {
  new (...ranges: AbstractRange[]): unknown;
}

function customHighlightAPI(): { registry: CustomHighlightRegistry; HighlightCtor: CustomHighlightCtor } | null {
  const globalRecord = globalThis as unknown as {
    CSS?: { highlights?: CustomHighlightRegistry };
    Highlight?: CustomHighlightCtor;
  };
  if (globalRecord.CSS?.highlights !== undefined && typeof globalRecord.Highlight === "function") {
    return { registry: globalRecord.CSS.highlights, HighlightCtor: globalRecord.Highlight };
  }
  return null;
}

/** Collects text nodes inside one searchable container, skipping interactive
 * chrome (such as code-block Copy buttons). */
function collectSearchableTextSegments(container: HTMLElement): { segments: TextSegment[]; joinedLowercase: string } {
  const segments: TextSegment[] = [];
  const textParts: string[] = [];
  let cursor = 0;

  const visit = (node: Node): void => {
    if (node.nodeType === 3) {
      const textNode = node as Text;
      const content = textNode.data;
      if (content.length > 0) {
        segments.push({ node: textNode, startOffset: cursor, endOffset: cursor + content.length });
        textParts.push(content);
        cursor += content.length;
      }
      return;
    }
    if (node.nodeType === 1) {
      const element = node as Element;
      if (element.matches(EXCLUDED_ANCESTOR_SELECTOR)) {
        return;
      }
      for (let child = element.firstChild; child !== null; child = child.nextSibling) {
        visit(child);
      }
    }
  };

  visit(container);
  return { segments, joinedLowercase: textParts.join("").toLowerCase() };
}

function resolveSegmentPoint(segments: readonly TextSegment[], offset: number, preferEnd: boolean): { node: Text; localOffset: number } | null {
  for (const segment of segments) {
    const within = preferEnd
      ? offset > segment.startOffset && offset <= segment.endOffset
      : offset >= segment.startOffset && offset < segment.endOffset;
    if (within) {
      return { node: segment.node, localOffset: offset - segment.startOffset };
    }
  }
  return null;
}

/** Finds every non-overlapping case-insensitive match of `query` inside
 * `#transcript` messages, preserving DOM order (including folded reasoning and
 * tool rows). */
export function findTranscriptMatches(transcriptRoot: HTMLElement, query: string): FindMatch[] {
  const normalizedQuery = query.trim().toLowerCase();
  if (normalizedQuery.length === 0) {
    return [];
  }
  const ownerDocument = transcriptRoot.ownerDocument;
  const matches: FindMatch[] = [];
  const containers = transcriptRoot.querySelectorAll<HTMLElement>(SEARCHABLE_SELECTOR);

  for (const container of containers) {
    if (container.closest("article.message") === null) {
      continue;
    }
    const { segments, joinedLowercase } = collectSearchableTextSegments(container);
    if (segments.length === 0 || joinedLowercase.length < normalizedQuery.length) {
      continue;
    }
    let searchFrom = 0;
    while (searchFrom <= joinedLowercase.length - normalizedQuery.length) {
      const matchStart = joinedLowercase.indexOf(normalizedQuery, searchFrom);
      if (matchStart === -1) {
        break;
      }
      const matchEnd = matchStart + normalizedQuery.length;
      const startPoint = resolveSegmentPoint(segments, matchStart, false);
      const endPoint = resolveSegmentPoint(segments, matchEnd, true);
      if (startPoint !== null && endPoint !== null) {
        const range = ownerDocument.createRange();
        range.setStart(startPoint.node, startPoint.localOffset);
        range.setEnd(endPoint.node, endPoint.localOffset);
        matches.push({ range, containerElement: container });
      }
      searchFrom = matchEnd;
    }
  }
  return matches;
}

/** Removes all CSS Custom Highlights and unwraps every fallback `<mark>`. */
export function clearFindHighlights(transcriptRoot: HTMLElement): void {
  const api = customHighlightAPI();
  if (api !== null) {
    api.registry.delete(FIND_HIGHLIGHT_ALL);
    api.registry.delete(FIND_HIGHLIGHT_ACTIVE);
  }
  const existingMarks = transcriptRoot.querySelectorAll<HTMLElement>(`mark.${MARK_CLASS}`);
  if (existingMarks.length === 0) {
    return;
  }
  const touchedParents = new Set<Node>();
  for (const mark of existingMarks) {
    const parent = mark.parentNode;
    if (parent === null) {
      continue;
    }
    while (mark.firstChild !== null) {
      parent.insertBefore(mark.firstChild, mark);
    }
    parent.removeChild(mark);
    touchedParents.add(parent);
  }
  for (const parent of touchedParents) {
    parent.normalize();
  }
}

function wrapRangeWithMarks(range: Range, isActive: boolean, matchIndex: number): HTMLElement | null {
  const ownerDocument = range.startContainer.ownerDocument ?? document;
  const textSlices: Array<{ node: Text; start: number; end: number }> = [];

  if (range.startContainer === range.endContainer && range.startContainer.nodeType === 3) {
    textSlices.push({ node: range.startContainer as Text, start: range.startOffset, end: range.endOffset });
  } else {
    const ancestor = range.commonAncestorContainer;
    const walker = ownerDocument.createTreeWalker(ancestor, 4);
    let current = walker.nextNode();
    let started = false;
    while (current !== null) {
      if (current === range.startContainer) {
        started = true;
      }
      if (started && current.nodeType === 3) {
        const textNode = current as Text;
        const parentElement = textNode.parentElement;
        if (parentElement === null || parentElement.closest(EXCLUDED_ANCESTOR_SELECTOR) === null) {
          const start = current === range.startContainer ? range.startOffset : 0;
          const end = current === range.endContainer ? range.endOffset : textNode.data.length;
          if (end > start) {
            textSlices.push({ node: textNode, start, end });
          }
        }
      }
      if (current === range.endContainer) {
        break;
      }
      current = walker.nextNode();
    }
  }

  let firstMark: HTMLElement | null = null;
  for (const slice of textSlices) {
    const targetNode = slice.start > 0 ? slice.node.splitText(slice.start) : slice.node;
    const sliceLength = slice.end - slice.start;
    if (sliceLength < targetNode.data.length) {
      targetNode.splitText(sliceLength);
    }
    const mark = ownerDocument.createElement("mark");
    mark.className = isActive ? `${MARK_CLASS} ${ACTIVE_MARK_CLASS}` : MARK_CLASS;
    mark.dataset.findMatch = String(matchIndex);
    targetNode.parentNode?.insertBefore(mark, targetNode);
    mark.appendChild(targetNode);
    if (firstMark === null) {
      firstMark = mark;
    }
  }
  return firstMark;
}

/** Applies highlights for every match and marks `activeIndex` distinctly.
 * Returns the active element (if fallback `<mark>`s were created) so callers
 * can scroll it into view cleanly. */
export function applyFindHighlights(
  transcriptRoot: HTMLElement,
  matches: readonly FindMatch[],
  activeIndex: number,
  strategy: FindHighlightStrategy = "auto",
): { mode: "custom-highlight" | "marks" | "none"; activeElement: Element | null } {
  clearFindHighlights(transcriptRoot);
  if (matches.length === 0) {
    return { mode: "none", activeElement: null };
  }

  const api = strategy === "marks" ? null : customHighlightAPI();
  if (api !== null) {
    const allRanges = matches.map((match) => match.range);
    api.registry.set(FIND_HIGHLIGHT_ALL, new api.HighlightCtor(...allRanges));
    const activeMatch = matches[activeIndex];
    if (activeMatch !== undefined) {
      api.registry.set(FIND_HIGHLIGHT_ACTIVE, new api.HighlightCtor(activeMatch.range));
    }
    return { mode: "custom-highlight", activeElement: null };
  }

  // Wrap in reverse document order so earlier text-node offsets stay valid as
  // splitText divides later nodes inside the same container.
  let activeElement: Element | null = null;
  for (let matchIndex = matches.length - 1; matchIndex >= 0; matchIndex -= 1) {
    const match = matches[matchIndex];
    if (match === undefined) {
      continue;
    }
    const isActive = matchIndex === activeIndex;
    const firstMark = wrapRangeWithMarks(match.range, isActive, matchIndex);
    if (isActive && firstMark !== null) {
      activeElement = firstMark;
    }
  }
  return { mode: "marks", activeElement };
}

/** Opens any folded `<details>` ancestor (reasoning disclosure or tool row)
 * holding `match` and scrolls the match into view. */
export function revealFindMatch(match: FindMatch, activeElement: Element | null): void {
  let ancestor: Element | null = activeElement ?? (match.range.startContainer.nodeType === 1
    ? (match.range.startContainer as Element)
    : match.range.startContainer.parentElement);
  while (ancestor !== null) {
    if (ancestor.tagName === "DETAILS" && !(ancestor as HTMLDetailsElement).open) {
      (ancestor as HTMLDetailsElement).open = true;
    }
    ancestor = ancestor.parentElement;
  }

  const scrollTarget =
    activeElement ??
    (match.range.startContainer.nodeType === 1
      ? (match.range.startContainer as Element)
      : match.range.startContainer.parentElement);
  if (scrollTarget !== null && typeof scrollTarget.scrollIntoView === "function") {
    scrollTarget.scrollIntoView({ block: "center", behavior: preferredScrollBehavior() });
  }
}
