import type { ChatStreamRequest } from "../chat/ChatStreamer";
import type { ToolCatalog } from "../agent/ToolCatalog";
import type { ConversationRole, TurnSetup } from "../roles/ConversationRole";
import { RULES_FOR_USING_TOOLS, introduction } from "../roles/SharedInstructions";
import { COMMAND_TOOL_NAME, READ_FILE_TOOL_NAME } from "../workfolder/WorkFolderTools";
import { CREATE_DOCUMENT_TOOL_NAME, DELETE_DOCUMENT_TOOL_NAME, READ_DOCUMENT_TOOL_NAME } from "../documents/DocumentTools";
import { INSPECT_CANVAS_TOOL_NAME, INSPECT_PRINT_PREVIEW_TOOL_NAME } from "../documents/DocumentInspectionTools";
import { BROWSER_OPEN_TOOL_NAME } from "../browser/BrowserTools";
import { YOUTUBE_TRANSCRIPT_TOOL_NAME } from "../browser/YouTubeTranscriptTool";

/** What Astro can do without the work folder tools. Without a true
 * account a model judges its abilities by guessing from its tools, and
 * says yes to things it cannot do. */
const ABILITIES_WITHOUT_TOOLS = [
  "You can talk things through, explain, and write, including code for the person to copy and run themselves.",
  "You cannot run code, use a terminal, open web pages, or read or change files by yourself. When asked for something you cannot do, say so plainly and offer what you can do instead.",
].join("\n");

/** Same boundary when browser tools are offered without a work folder: never
 * tell the model it cannot open web pages when browser_open is attached. */
const ABILITIES_WITHOUT_A_WORK_FOLDER_WITH_BROWSER = [
  "You can talk things through, explain, and write, including code for the person to copy and run themselves.",
  "You cannot run code, use a terminal, or read or change local files by yourself. When asked for something you cannot do, say so plainly and offer what you can do instead.",
].join("\n");

/** What is true instead when the turn has the work folder tools. */
const ABILITIES_WITH_A_WORK_FOLDER = [
  "This conversation has a work folder on this Mac. You are strictly sandboxed to it by design: you can read, write and edit files, list, and search only inside the work folder (use relative paths). Never attempt to browse, search, read, or modify files outside it (including /, ~, Desktop, Documents, Downloads, or system folders).",
  "To read a file outside the work folder, call choose_file so the person can hand it over (read-only); to edit files in another folder, ask the person to switch the work folder with the folder button beside the message box.",
  "Protected locations (keys, passwords, ~/.ssh, Keychains, browser/mail data, Astronomical settings) and self-running files (.git, .envrc, shell profiles) are blocked by design.",
  "bash runs in a macOS sandbox inside the work folder: it writes only to the work folder and temp folders, cannot read personal or protected folders, cannot drive other apps or start background jobs, and has no internet unless enabled in the folder menu. Use browser_* (or fetch) for live public web pages.",
  "read opens Word and PDF documents as text, so use it for them. When a tool reports a sandbox block, accept it, do not try workarounds, and explain the boundary plainly.",
  "Do the work with your tools instead of describing it, check your work by running it when you can, and say plainly what you did.",
].join("\n");

/** Guidance appended whenever the conversation offers the document/artifact canvas tools. */
const DOCUMENT_CANVAS_GUIDANCE =
  `Use ${CREATE_DOCUMENT_TOOL_NAME} to present long-form writing (kind: "markdown"), interactive self-contained HTML/CSS/JS widgets or charts (kind: "html", runs in an offline sandbox with no external network), vector graphics (kind: "svg"), or standalone code files (kind: "code", with language) in the side canvas pane instead of dumping them in chat, and keep your chat reply brief. To embed a generated image inside a Markdown document, use the ![alt](thintalk-asset://generated/...) URL returned by generate_image — never search disk for it. Before updating an item the person may have edited, call ${READ_DOCUMENT_TOOL_NAME} first. Use ${DELETE_DOCUMENT_TOOL_NAME} to remove one document or pass all: true to clear all documents when asked.`;

/** Guidance appended whenever visual inspection tools are offered. */
const DOCUMENT_INSPECTION_GUIDANCE =
  `You can visually inspect the rendered canvas with ${INSPECT_CANVAS_TOOL_NAME} and individual paginated print-preview pages with ${INSPECT_PRINT_PREVIEW_TOOL_NAME} to catch broken layout, clipped images, awkward page breaks, or garbled HTML/SVG before handing work back.`;

/** Guidance appended whenever the conversation offers the embedded browser tools. */
const SIDE_BROWSER_GUIDANCE =
  `You have live internet access through the side browser pane using ${BROWSER_OPEN_TOOL_NAME} and the other browser_* tools (the person can stop you from the browser bar at any time). Whenever asked for today's news, live facts, or current information from the internet — even without a specific URL — call ${BROWSER_OPEN_TOOL_NAME} on a relevant public news or search page (such as https://apnews.com, https://www.bbc.com/news, or https://duckduckgo.com/?q=...), and use browser_click, browser_scroll, or browser_read as needed instead of saying you cannot access the internet.`;

/** Guidance appended whenever the conversation offers the file-reading tool. */
const COMPLETE_FILE_READING_GUIDANCE =
  `When a user message already includes an <attached_file> block, its extracted text is already provided directly — answer from it without calling ${READ_FILE_TOOL_NAME} unless an [INCOMPLETE FILE] notice gives you a path and offset. When an attached file or a ${READ_FILE_TOOL_NAME} result is marked INCOMPLETE (showing only part of its lines), you MUST keep calling ${READ_FILE_TOOL_NAME} with the given path and next offset until you reach the final line before summarizing, analyzing, or answering. Never summarize only an opening excerpt or claim you read parts you did not read.`;

/** Guidance appended whenever the conversation offers the YouTube transcript tool. */
const YOUTUBE_TRANSCRIPT_GUIDANCE =
  `When asked to read, summarize, or analyze a YouTube video, call ${YOUTUBE_TRANSCRIPT_TOOL_NAME} directly instead of opening YouTube in the browser or calling fetch. Check the returned Status header: if Status is INCOMPLETE, you MUST keep calling ${YOUTUBE_TRANSCRIPT_TOOL_NAME} with the returned offset_characters until Status is COMPLETE (100% read) before summarizing or answering. Never summarize a partial transcript.`;

/** What Astro is told, given the tools this turn offers. Kept short
 * because it is read again with every message. */
export function astroInstructions(offeredToolNames: readonly string[]): string {
  const opening = introduction("Astro", "assistant");
  if (offeredToolNames.length === 0) {
    return `${opening}\n${ABILITIES_WITHOUT_TOOLS}`;
  }
  const hasWorkFolder = offeredToolNames.includes(COMMAND_TOOL_NAME);
  const hasBrowser = offeredToolNames.includes(BROWSER_OPEN_TOOL_NAME);
  const abilities = hasWorkFolder
    ? ABILITIES_WITH_A_WORK_FOLDER
    : hasBrowser
      ? ABILITIES_WITHOUT_A_WORK_FOLDER_WITH_BROWSER
      : ABILITIES_WITHOUT_TOOLS;
  const sections = [opening, abilities];
  if (offeredToolNames.includes(READ_FILE_TOOL_NAME)) {
    sections.push(COMPLETE_FILE_READING_GUIDANCE);
  }
  if (offeredToolNames.includes(CREATE_DOCUMENT_TOOL_NAME)) {
    sections.push(DOCUMENT_CANVAS_GUIDANCE);
  }
  if (offeredToolNames.includes(INSPECT_CANVAS_TOOL_NAME) || offeredToolNames.includes(INSPECT_PRINT_PREVIEW_TOOL_NAME)) {
    sections.push(DOCUMENT_INSPECTION_GUIDANCE);
  }
  if (hasBrowser) {
    sections.push(SIDE_BROWSER_GUIDANCE);
  }
  if (offeredToolNames.includes(YOUTUBE_TRANSCRIPT_TOOL_NAME)) {
    sections.push(YOUTUBE_TRANSCRIPT_GUIDANCE);
  }
  sections.push(RULES_FOR_USING_TOOLS);
  return sections.join("\n");
}

/**
 * Astro, the everyday companion: it answers every conversation no other
 * role claims, on the model and with the tools the person chose.
 */
export class AstroRole implements ConversationRole {
  private readonly toolCatalog: ToolCatalog;

  public constructor(toolCatalog: ToolCatalog) {
    this.toolCatalog = toolCatalog;
  }

  public answers(): boolean {
    return true;
  }

  public async setUpTurn(askedRequest: ChatStreamRequest): Promise<TurnSetup> {
    return {
      request: askedRequest,
      temperature: null,
      toolCatalog: this.toolCatalog,
      toolsSwitchApplies: true,
      instructions: astroInstructions,
    };
  }
}
