import { ChatMessageState } from "../chat/ChatMessageState";
import { ChatRole } from "../chat/ChatRole";
import { ToolStepState } from "../agent/ToolStep";
import type { ToolStep } from "../agent/ToolStep";
import type { TranscriptMessage } from "./TranscriptMessage";
import { hasSpeakableText } from "../speech/SpeakableText";

export const PRINT_BOOKLET_ACTION = "print-booklet";
export const STARTER_PROMPT_ACTION = "starter-prompt";

interface StepCategoryCounts {
  pictures: number;
  createdDocuments: number;
  updatedDocuments: number;
  inspectedCanvas: number;
  browsedWeb: number;
  readFiles: number;
  ranCommands: number;
  other: number;
}

/**
 * Turns a run of consecutive tool calls into one calm, plain-English narrative
 * sentence for Everyday and Reading Corner Desk Modes (e.g. "Astro painted 4
 * pictures and checked the layout") while Studio continues showing every raw
 * tool step inline.
 */
export function summarizeToolSteps(toolSteps: readonly ToolStep[], assistantName = "Astro"): string {
  if (toolSteps.length === 0) {
    return "";
  }
  const runningStep = toolSteps.find((step) => step.state === ToolStepState.RUNNING);
  if (runningStep !== undefined) {
    return `${assistantName} ${runningAction(runningStep.toolName)}`;
  }
  const counts = countStepCategories(toolSteps);
  const phrases = completedPhrases(counts);
  if (phrases.length === 0) {
    const noun = toolSteps.length === 1 ? "step" : "steps";
    return `${assistantName} completed ${toolSteps.length} ${noun}`;
  }
  return `${assistantName} ${joinPhrases(phrases)}`;
}

function runningAction(toolName: string): string {
  switch (toolName) {
    case "generate_image":
      return "is painting a picture…";
    case "create_document":
      return "is drafting your document…";
    case "update_document":
      return "is updating your document…";
    case "inspect_document_canvas":
    case "inspect_document_print_preview":
    case "inspect_canvas":
    case "inspect_print_preview":
      return "is checking the layout…";
    case "fetch":
    case "browser_open":
    case "browser_read":
    case "browser_click":
    case "browser_type":
    case "browser_scroll":
    case "browser_back":
    case "browser_navigate":
    case "browser_fetch":
    case "browser_search":
      return "is looking that up…";
    case "read":
    case "choose_file":
    case "read_file":
    case "get_youtube_transcript":
      return "is reading your file…";
    case "bash":
    case "write":
    case "edit":
    case "ls":
    case "grep":
    case "run_command":
    case "write_file":
      return "is working in your folder…";
    default:
      return "is working…";
  }
}

function countStepCategories(toolSteps: readonly ToolStep[]): StepCategoryCounts {
  const counts: StepCategoryCounts = {
    pictures: 0,
    createdDocuments: 0,
    updatedDocuments: 0,
    inspectedCanvas: 0,
    browsedWeb: 0,
    readFiles: 0,
    ranCommands: 0,
    other: 0,
  };
  for (const step of toolSteps) {
    switch (step.toolName) {
      case "generate_image":
        counts.pictures += 1;
        break;
      case "create_document":
        counts.createdDocuments += 1;
        break;
      case "update_document":
        counts.updatedDocuments += 1;
        break;
      case "inspect_document_canvas":
      case "inspect_document_print_preview":
      case "inspect_canvas":
      case "inspect_print_preview":
        counts.inspectedCanvas += 1;
        break;
      case "fetch":
      case "browser_open":
      case "browser_read":
      case "browser_click":
      case "browser_type":
      case "browser_scroll":
      case "browser_back":
      case "browser_navigate":
      case "browser_fetch":
      case "browser_search":
        counts.browsedWeb += 1;
        break;
      case "read":
      case "choose_file":
      case "read_file":
      case "get_youtube_transcript":
        counts.readFiles += 1;
        break;
      case "bash":
      case "write":
      case "edit":
      case "ls":
      case "grep":
      case "run_command":
      case "write_file":
        counts.ranCommands += 1;
        break;
      default:
        counts.other += 1;
        break;
    }
  }
  return counts;
}

function completedPhrases(counts: StepCategoryCounts): string[] {
  const phrases: string[] = [];
  if (counts.pictures > 0) {
    phrases.push(counts.pictures === 1 ? "painted a picture" : `painted ${counts.pictures} pictures`);
  }
  if (counts.createdDocuments > 0) {
    phrases.push(counts.createdDocuments === 1 ? "drafted your document" : `drafted ${counts.createdDocuments} documents`);
  }
  if (counts.updatedDocuments > 0) {
    phrases.push(counts.createdDocuments > 0 ? "refined it" : "updated your document");
  }
  if (counts.inspectedCanvas > 0) {
    phrases.push("checked the layout");
  }
  if (counts.browsedWeb > 0) {
    phrases.push("checked the web");
  }
  if (counts.readFiles > 0) {
    phrases.push(counts.readFiles === 1 ? "read your file" : `read ${counts.readFiles} files`);
  }
  if (counts.ranCommands > 0) {
    phrases.push("ran your folder tools");
  }
  return phrases;
}

function joinPhrases(phrases: readonly string[]): string {
  if (phrases.length === 1) {
    return phrases[0]!;
  }
  if (phrases.length === 2) {
    return `${phrases[0]!} and ${phrases[1]!}`;
  }
  return `${phrases.slice(0, -1).join(", ")}, and ${phrases[phrases.length - 1]!}`;
}

/** Finds the latest successfully created or updated canvas document referenced
 * by a turn, so follow-up chips can jump directly to Print Booklet. */
export function latestTurnDocumentID(toolSteps: readonly ToolStep[]): string | null {
  for (let stepIndex = toolSteps.length - 1; stepIndex >= 0; stepIndex -= 1) {
    const candidate = toolSteps[stepIndex];
    if (candidate !== undefined && candidate.documentID !== null && candidate.state === ToolStepState.SUCCEEDED) {
      return candidate.documentID;
    }
  }
  return null;
}

/** Encouraging one-tap follow-up chips rendered beneath finished assistant
 * turns in Reading Corner mode. desk-modes.css shows them only on the newest
 * turn (`.message--latest`) so earlier replies stay clean as the story grows. */
export function readingCornerFollowUpChipsHtml(
  message: TranscriptMessage,
  speakAction: string,
  escapeHtml: (text: string) => string,
): string {
  const isFinishedAssistant =
    message.role === ChatRole.ASSISTANT &&
    (message.state === ChatMessageState.COMPLETE || message.state === ChatMessageState.STOPPED);
  if (!isFinishedAssistant) {
    return "";
  }
  const chips: string[] = [];
  if (hasSpeakableText(message.markdown)) {
    chips.push(
      `<button type="button" class="reading-chip" data-testid="reading-chip-speak" data-action="${speakAction}" data-resting-label="Read aloud">Read aloud</button>`,
    );
  }
  chips.push(
    `<button type="button" class="reading-chip" data-testid="reading-chip-picture" data-action="${STARTER_PROMPT_ACTION}" data-prompt="Paint one more picture for this story">Paint one more picture</button>`,
  );
  const documentID = latestTurnDocumentID(message.toolSteps);
  if (documentID !== null) {
    chips.push(
      `<button type="button" class="reading-chip reading-chip--accent" data-testid="reading-chip-booklet" data-action="${PRINT_BOOKLET_ACTION}" data-document-id="${escapeHtml(documentID)}">Print my booklet</button>`,
    );
  }
  return `<div class="reading-corner-chips" data-testid="reading-corner-chips" role="group" aria-label="Next ideas">${chips.join("")}</div>`;
}
