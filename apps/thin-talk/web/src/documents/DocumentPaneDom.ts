import { countDocumentWords } from "./CanvasDocument";

const COPIED_CONFIRMATION_MILLISECONDS = 1500;
const COPY_BUTTON_LABEL = "Copy";

export const ICON_COPY = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5.5" y="5.5" width="7.5" height="8" rx="1.5" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M3.5 10.5H3a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1h6.5a1 1 0 0 1 1 1v.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" fill="none"/></svg>`;
export const ICON_CHECK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.2 8.4l3 3 6.6-6.8" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`;

export function flashCopiedText(button: Element): void {
  button.textContent = "Copied";
  window.setTimeout(() => {
    button.textContent = COPY_BUTTON_LABEL;
  }, COPIED_CONFIRMATION_MILLISECONDS);
}

export function flashCopiedIcon(button: HTMLButtonElement): void {
  button.innerHTML = ICON_CHECK;
  button.classList.add("is-copied");
  window.setTimeout(() => {
    button.innerHTML = ICON_COPY;
    button.classList.remove("is-copied");
  }, COPIED_CONFIRMATION_MILLISECONDS);
}

export function formatWordCount(markdown: string): string {
  const wordCount = countDocumentWords(markdown);
  return wordCount === 1 ? "1 word" : `${wordCount.toLocaleString()} words`;
}

/** Wraps source code in a backtick fence longer than any run inside `content`. */
export function fencedCodeMarkdown(content: string, language: string | null): string {
  let longestRun = 2;
  for (const match of content.matchAll(/`+/g)) {
    longestRun = Math.max(longestRun, match[0].length);
  }
  const fence = "`".repeat(longestRun + 1);
  return `${fence}${language ?? ""}\n${content}\n${fence}`;
}

export function createTextButton(init: { id: string; className: string; label: string; text: string; title?: string }): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.id = init.id;
  button.dataset.testid = init.id;
  button.className = init.className;
  button.setAttribute("aria-label", init.label);
  if (init.title !== undefined) {
    button.title = init.title;
  }
  button.textContent = init.text;
  return button;
}

export function createIconButton(init: { id: string; className: string; label: string; svg: string; title?: string }): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.id = init.id;
  button.dataset.testid = init.id;
  button.className = init.className;
  button.setAttribute("aria-label", init.label);
  button.title = init.title ?? init.label;
  button.innerHTML = init.svg;
  return button;
}
