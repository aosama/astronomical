/**
 * A command the native host sends into the page: a menu item or toolbar button
 * that acts on the conversation. The host is a separate process boundary in
 * spirit (Swift evaluating JavaScript), so a payload is parsed and checked here
 * instead of trusted, and an unknown name is refused rather than guessed at.
 */
export enum HostCommand {
  NEW_CHAT = "newChat",
  TOGGLE_SIDEBAR = "toggleSidebar",
  STOP_GENERATING = "stopGenerating",
  COPY_LAST_ANSWER = "copyLastAnswer",
  DELETE_CONVERSATION = "deleteConversation",
  /** File ▸ Export… and the toolbar's Export button: the whole chat. */
  EXPORT_CONVERSATION = "exportConversation",
  FOCUS_COMPOSER = "focusComposer",
  /** Settings (⌘,): opens the Settings page. */
  OPEN_SETTINGS = "openSettings",
  /** The Focus switch: hides or shows Astro. */
  TOGGLE_ASTRO = "toggleAstro",
  /** Closes the right-hand web document pane when the native side browser opens. */
  CLOSE_DOCUMENT_PANE = "closeDocumentPane",
  /** Toggles the right-hand document/artifact canvas pane from the toolbar. */
  TOGGLE_DOCUMENT_PANE = "toggleDocumentPane",
  /** Edit ▸ Find… (⌘F): opens the in-conversation Find bar. */
  FIND_IN_CONVERSATION = "findInConversation",
  /** Edit ▸ Find Next (⌘G): advances to the next match in the transcript. */
  FIND_NEXT = "findNext",
  /** Edit ▸ Find Previous (⇧⌘G): moves to the previous match in the transcript. */
  FIND_PREVIOUS = "findPrevious",
  /** Conversation ▸ Speak Last Answer (⌥⌘S): speaks or toggles the latest answer. */
  SPEAK_LAST_ANSWER = "speakLastAnswer",
  /** Conversation ▸ Search Conversations (⌘K): focuses the sidebar search box. */
  SEARCH_CONVERSATIONS = "searchConversations",
  /** Conversation ▸ Edit Last Message (⌘↑): opens inline editing on the latest user message. */
  EDIT_LAST_MESSAGE = "editLastMessage",
  /** Conversation ▸ Regenerate Last Answer (⌘R): regenerates the latest assistant answer. */
  REGENERATE_LAST_ANSWER = "regenerateLastAnswer",
  /** Carries `text`: a draft to put in the message field, replacing what is
   * there. A development host sends it so a question can be typed without
   * taking the keyboard; the person, or a test, still presses Send. */
  FILL_DRAFT = "fillDraft",
  /** Carries `model`: the model ID to chat with. The Observatory's "Chat with
   * this model" sends it through the chat link, so the window opens on the
   * model the person picked instead of the one it had. */
  SELECT_CHAT_MODEL = "selectChatModel",
  /** Carries `points`: the title bar height in CSS pixels at the current zoom. */
  SET_TITLEBAR_INSET = "setTitlebarInset",
}

const KNOWN_HOST_COMMANDS: ReadonlySet<string> = new Set<string>(Object.values(HostCommand));

/** The longest draft a host may send: far more than a question, and small
 * enough that a mistaken payload cannot fill the field with megabytes. */
export const MAXIMUM_DRAFT_CHARACTERS = 4000;

/** The draft a `fillDraft` payload carries, or null when it is not text of
 * a usable length. */
export function validDraftText(candidate: unknown): string | null {
  return typeof candidate === "string" && candidate.trim().length > 0 && candidate.length <= MAXIMUM_DRAFT_CHARACTERS ? candidate : null;
}

/** The longest model ID a host may send; real ones are well under 100. */
export const MAXIMUM_MODEL_ID_CHARACTERS = 200;
/** A model ID is a Hugging Face folder name: letters, digits, dots, dashes and
 * underscores. Anything else is not a model this app could serve. */
const MODEL_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

/** The model ID a `selectChatModel` payload carries, or null when it is not one. */
export function validChatModelID(candidate: unknown): string | null {
  return typeof candidate === "string" && candidate.length <= MAXIMUM_MODEL_ID_CHARACTERS && MODEL_ID_PATTERN.test(candidate) ? candidate : null;
}

/** Reads `{name: "<command>"}`; `null` for anything else, so a malformed or
 * future command from a newer host is a no-op instead of a page error. */
export function parseHostCommand(payload: unknown): HostCommand | null {
  if (typeof payload !== "object" || payload === null) {
    return null;
  }
  const commandName = (payload as Record<string, unknown>)["name"];
  if (typeof commandName !== "string" || !KNOWN_HOST_COMMANDS.has(commandName)) {
    return null;
  }
  return commandName as HostCommand;
}
