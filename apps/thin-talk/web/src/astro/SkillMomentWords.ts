import { ToolStepState } from "../agent/ToolStep";

/**
 * What Astro says it is doing while a tool runs, once it is done, and when it
 * could not. Tools not listed here keep their own label, so a new tool still
 * shows up sensibly before it gets words of its own.
 */
const WORDS_BY_TOOL_NAME: Readonly<Record<string, Record<ToolStepState, string>>> = {
  generate_image: {
    [ToolStepState.RUNNING]: "Generating an image…",
    [ToolStepState.SUCCEEDED]: "Image generated",
    [ToolStepState.FAILED]: "Image generation failed",
  },
  choose_file: {
    [ToolStepState.RUNNING]: "Opening the file you choose…",
    [ToolStepState.SUCCEEDED]: "Read the file you chose",
    [ToolStepState.FAILED]: "Couldn't read the file",
  },
  // The picker tools choose_file replaced, still named in saved
  // conversations.
  describe_image: {
    [ToolStepState.RUNNING]: "Describing the image…",
    [ToolStepState.SUCCEEDED]: "Described the image",
    [ToolStepState.FAILED]: "Couldn't describe the image",
  },
  read_file: {
    [ToolStepState.RUNNING]: "Reading the file…",
    [ToolStepState.SUCCEEDED]: "Read the file",
    [ToolStepState.FAILED]: "Couldn't read the file",
  },
  search_conversations: {
    [ToolStepState.RUNNING]: "Searching past chats…",
    [ToolStepState.SUCCEEDED]: "Searched past chats",
    [ToolStepState.FAILED]: "Search failed",
  },
  get_current_time: {
    [ToolStepState.RUNNING]: "Checking the time…",
    [ToolStepState.SUCCEEDED]: "Checked the time",
    [ToolStepState.FAILED]: "Couldn't check the time",
  },
  // The work folder tools. A command that exits with an error is a failed
  // step too, so "didn't work" covers both a refusal and a broken program.
  read: {
    [ToolStepState.RUNNING]: "Reading a file…",
    [ToolStepState.SUCCEEDED]: "Read a file",
    [ToolStepState.FAILED]: "Couldn't read the file",
  },
  write: {
    [ToolStepState.RUNNING]: "Writing a file…",
    [ToolStepState.SUCCEEDED]: "Wrote a file",
    [ToolStepState.FAILED]: "Couldn't write the file",
  },
  edit: {
    [ToolStepState.RUNNING]: "Editing a file…",
    [ToolStepState.SUCCEEDED]: "Edited a file",
    [ToolStepState.FAILED]: "Couldn't edit the file",
  },
  ls: {
    [ToolStepState.RUNNING]: "Looking in a folder…",
    [ToolStepState.SUCCEEDED]: "Looked in a folder",
    [ToolStepState.FAILED]: "Couldn't look in the folder",
  },
  grep: {
    [ToolStepState.RUNNING]: "Searching files…",
    [ToolStepState.SUCCEEDED]: "Searched files",
    [ToolStepState.FAILED]: "Couldn't search the files",
  },
  bash: {
    [ToolStepState.RUNNING]: "Running a command…",
    [ToolStepState.SUCCEEDED]: "Ran a command",
    [ToolStepState.FAILED]: "Command didn't work",
  },
  fetch: {
    [ToolStepState.RUNNING]: "Opening a web page…",
    [ToolStepState.SUCCEEDED]: "Opened a web page",
    [ToolStepState.FAILED]: "Couldn't open the web page",
  },
  get_youtube_transcript: {
    [ToolStepState.RUNNING]: "Reading YouTube transcript…",
    [ToolStepState.SUCCEEDED]: "Read YouTube transcript",
    [ToolStepState.FAILED]: "Couldn't read YouTube transcript",
  },
  browser_open: {
    [ToolStepState.RUNNING]: "Opening a page in the browser…",
    [ToolStepState.SUCCEEDED]: "Opened a page in the browser",
    [ToolStepState.FAILED]: "Couldn't open the page",
  },
  browser_read: {
    [ToolStepState.RUNNING]: "Reading the browser page…",
    [ToolStepState.SUCCEEDED]: "Read the browser page",
    [ToolStepState.FAILED]: "Couldn't read the browser page",
  },
  browser_click: {
    [ToolStepState.RUNNING]: "Clicking on the page…",
    [ToolStepState.SUCCEEDED]: "Clicked on the page",
    [ToolStepState.FAILED]: "Couldn't click on the page",
  },
  browser_type: {
    [ToolStepState.RUNNING]: "Typing on the page…",
    [ToolStepState.SUCCEEDED]: "Typed on the page",
    [ToolStepState.FAILED]: "Couldn't type on the page",
  },
  browser_scroll: {
    [ToolStepState.RUNNING]: "Scrolling the page…",
    [ToolStepState.SUCCEEDED]: "Scrolled the page",
    [ToolStepState.FAILED]: "Couldn't scroll the page",
  },
  browser_back: {
    [ToolStepState.RUNNING]: "Going back in the browser…",
    [ToolStepState.SUCCEEDED]: "Went back in the browser",
    [ToolStepState.FAILED]: "Couldn't go back",
  },
  create_document: {
    [ToolStepState.RUNNING]: "Creating a document…",
    [ToolStepState.SUCCEEDED]: "Created a document",
    [ToolStepState.FAILED]: "Couldn't create the document",
  },
  update_document: {
    [ToolStepState.RUNNING]: "Updating the document…",
    [ToolStepState.SUCCEEDED]: "Updated the document",
    [ToolStepState.FAILED]: "Couldn't update the document",
  },
  read_document: {
    [ToolStepState.RUNNING]: "Reading the document…",
    [ToolStepState.SUCCEEDED]: "Read the document",
    [ToolStepState.FAILED]: "Couldn't read the document",
  },
  list_documents: {
    [ToolStepState.RUNNING]: "Listing documents…",
    [ToolStepState.SUCCEEDED]: "Listed documents",
    [ToolStepState.FAILED]: "Couldn't list documents",
  },
  delete_document: {
    [ToolStepState.RUNNING]: "Removing a document…",
    [ToolStepState.SUCCEEDED]: "Removed a document",
    [ToolStepState.FAILED]: "Couldn't remove the document",
  },
  inspect_document_canvas: {
    [ToolStepState.RUNNING]: "Inspecting the document canvas…",
    [ToolStepState.SUCCEEDED]: "Inspected the document canvas",
    [ToolStepState.FAILED]: "Couldn't inspect the document canvas",
  },
  inspect_document_print_preview: {
    [ToolStepState.RUNNING]: "Inspecting print preview…",
    [ToolStepState.SUCCEEDED]: "Inspected print preview",
    [ToolStepState.FAILED]: "Couldn't inspect print preview",
  },
};

const FALLBACK_OUTCOME: Record<ToolStepState, string> = {
  [ToolStepState.RUNNING]: "working…",
  [ToolStepState.SUCCEEDED]: "done",
  [ToolStepState.FAILED]: "didn't work",
};

export function skillMomentWords(toolName: string, toolLabel: string, state: ToolStepState): string {
  const knownWords = Object.prototype.hasOwnProperty.call(WORDS_BY_TOOL_NAME, toolName)
    ? WORDS_BY_TOOL_NAME[toolName]
    : undefined;
  if (knownWords === undefined) {
    return `${toolLabel}: ${FALLBACK_OUTCOME[state]}`;
  }
  return knownWords[state];
}
