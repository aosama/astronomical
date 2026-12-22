import type { DeskMode } from "../themes/DeskMode";

/** Every moment Astro says something. */
export enum AstroMoment {
  WELCOME = "welcome",
  NEEDS_CHAT_MODEL = "needsChatModel",
  DOWNLOADING = "downloading",
  MODEL_READY = "modelReady",
  DOWNLOAD_FAILED = "downloadFailed",
  LIBRARY_BUSY = "libraryBusy",
  NEEDS_IMAGE_MODEL = "needsImageModel",
  HOME_GREETING = "homeGreeting",
  HOME_PROMPT = "homePrompt",
  SETTINGS = "settings",
  ASK_NAME = "askName",
  PRIVACY = "privacy",
  SAVE_FAILED = "saveFailed",
  ENGINE_SILENT = "engineSilent",
  ENGINE_STARTING = "engineStarting",
  ENGINE_WONT_START = "engineWontStart",
}

/** "Hey, Maya" with a name, "Hey" without one: a name is optional, and
 * Astro must never say "Hey, " or invent a name. */
function addressed(opening: string, nickname: string): string {
  return nickname.length > 0 ? `${opening}, ${nickname}` : opening;
}

/**
 * Astro's words. Kept in one table, apart from any drawing, so the copy can
 * be read and reviewed as a script: short plain sentences, the words the rest
 * of the app uses ("chat model", "image model"), and never blaming the person
 * when something goes wrong.
 */
const LINES: Record<AstroMoment, (nickname: string) => string> = {
  [AstroMoment.WELCOME]: () => "Astronomical runs AI models privately on this Mac. Its assistant is called Astro.",
  [AstroMoment.NEEDS_CHAT_MODEL]: () => "Download a chat model to get started. It's a one-time download.",
  [AstroMoment.DOWNLOADING]: () => "Downloading. You can keep going while it runs.",
  // Shown under a headline that already says the model is ready, so it adds
  // what a newcomer does not know yet instead of repeating the headline.
  [AstroMoment.MODEL_READY]: () => "It is on this Mac now and works without the internet.",
  [AstroMoment.DOWNLOAD_FAILED]: () => "The download stopped. Try again?",
  [AstroMoment.LIBRARY_BUSY]: () => "Another download is paused. Resume or cancel it on the Models page, then try again.",
  [AstroMoment.NEEDS_IMAGE_MODEL]: () => "Pictures need an image model: a one-time download.",
  [AstroMoment.HOME_GREETING]: (nickname) => addressed(timeOfDayOpening(new Date().getHours()), nickname),
  [AstroMoment.HOME_PROMPT]: () => "What can I help with?",
  [AstroMoment.SETTINGS]: () => "These settings are kept on this Mac.",
  [AstroMoment.ASK_NAME]: () => "What should Astro call you?",
  [AstroMoment.PRIVACY]: () => "What Astro does and what stays private.",
  [AstroMoment.SAVE_FAILED]: () => "That didn't save. Try again?",
  [AstroMoment.ENGINE_STARTING]: () => "One moment. Starting up.",
  [AstroMoment.ENGINE_WONT_START]: () => "The engine didn't start. A restart usually fixes it.",
  [AstroMoment.ENGINE_SILENT]: () => "The engine isn't answering. Check again in a moment.",
};

export function astroLine(moment: AstroMoment, nickname: string): string {
  return LINES[moment](nickname);
}

/** "Good morning" before noon, "Good afternoon" until six, "Good evening"
 * after that and through the night: a greeting that follows the clock reads
 * as the Mac noticing the person, where a fixed "Hey" read as a slogan. */
export function timeOfDayOpening(hourOfDay: number): string {
  if (hourOfDay >= 5 && hourOfDay < 12) {
    return "Good morning";
  }
  if (hourOfDay >= 12 && hourOfDay < 18) {
    return "Good afternoon";
  }
  return "Good evening";
}

/** What kind of help a home idea shows off. Each kind is drawn with the glyph
 * the message field's own buttons use, so the idea also teaches that button. */
export enum HomeIdeaKind {
  WRITE = "write",
  PICTURES = "pictures",
  LOOK = "look",
  READ = "read",
  /** Work done in the conversation's work folder: files written and
   * programs run there. Drawn with the folder button's glyph. */
  FOLDER = "folder",
}

/** One idea offered as a chip on Astro's home. */
export interface HomeIdea {
  readonly kind: HomeIdeaKind;
  readonly prompt: string;
  /** True when the idea asks for a picture. Without an image model the chip
   * offers that download instead of a prompt that can only fail. */
  readonly needsImageModel: boolean;
}

/**
 * Everyday requests for the person Astronomical is for, an ordinary Mac
 * owner, rather than school exercises. One idea of each kind is shown, so the
 * five chips together show everything the window can do. The photo and file
 * ideas keep "I choose" in their words: that is what makes the model open the
 * picker instead of asking the person to paste something. The folder ideas
 * say "save" or "run": those are the words that lead the model to write a
 * file into the work folder or run a program there, which a conversation
 * gets on its own the first time it needs one.
 */
const HOME_IDEA_CHOICES: Readonly<Record<HomeIdeaKind, readonly string[]>> = {
  [HomeIdeaKind.WRITE]: [
    "Write a polite reply to a late invoice",
    "Plan a week of easy dinners",
    "Help me write a thank-you note to a neighbour",
  ],
  // Scenes with nothing to spell. A poster or a card is mostly lettering,
  // and the image model misspells the words.
  [HomeIdeaKind.PICTURES]: [
    "Draw a cosy reading nook by a rainy window",
    "Draw a bunch of spring flowers for my mum",
    "Draw a cosy cabin in the snow",
  ],
  [HomeIdeaKind.LOOK]: [
    "Describe a photo I choose",
    "Read the text in a photo I choose",
  ],
  [HomeIdeaKind.READ]: [
    "Summarise a file I choose in five points",
    "Explain a document I choose in plain words",
  ],
  [HomeIdeaKind.FOLDER]: [
    "Write a small program that picks tonight's dinner, and run it",
    "Make a packing list for a weekend away and save it as a file",
    "Make a monthly budget table and save it as a spreadsheet",
  ],
};

const HOME_IDEA_ORDER: readonly HomeIdeaKind[] = [HomeIdeaKind.WRITE, HomeIdeaKind.PICTURES, HomeIdeaKind.LOOK, HomeIdeaKind.READ, HomeIdeaKind.FOLDER];
const MILLISECONDS_PER_DAY = 86_400_000;

/** The four ideas shown on `day`, one of each kind. They change once a day,
 * not on every visit, so an idea someone meant to try is still there when
 * they come back to an empty chat later the same day. */
export function homeIdeasFor(day: Date): readonly HomeIdea[] {
  const dayNumber = Math.floor((day.getTime() - day.getTimezoneOffset() * 60_000) / MILLISECONDS_PER_DAY);
  return HOME_IDEA_ORDER.map((kind) => ({ kind, prompt: ideaOfTheDay(kind, dayNumber), needsImageModel: kind === HomeIdeaKind.PICTURES }));
}

const EVERYDAY_HOME_IDEAS: readonly HomeIdea[] = [
  { kind: HomeIdeaKind.WRITE, prompt: "Create an illustrated 4-page storybook booklet for my class", needsImageModel: true },
  { kind: HomeIdeaKind.WRITE, prompt: "Draft a one-page lesson handout with a clear diagram", needsImageModel: false },
  { kind: HomeIdeaKind.READ, prompt: "Summarise a file I choose in five points", needsImageModel: false },
  { kind: HomeIdeaKind.LOOK, prompt: "Describe a photo I choose", needsImageModel: false },
];

const READING_CORNER_HOME_IDEAS: readonly HomeIdea[] = [
  { kind: HomeIdeaKind.WRITE, prompt: "Write a bedtime story about a brave little fox", needsImageModel: false },
  { kind: HomeIdeaKind.PICTURES, prompt: "Draw a treehouse glowing in a starry forest", needsImageModel: true },
  { kind: HomeIdeaKind.PICTURES, prompt: "Make an illustrated mini-book about space adventures", needsImageModel: true },
  { kind: HomeIdeaKind.WRITE, prompt: "Tell me a fun nature riddle to guess", needsImageModel: false },
];

/** Desk-mode-tailored subtitle beneath Astro's greeting. */
export function homePromptForDeskMode(deskMode: DeskMode): string {
  if (deskMode === "everyday") {
    return "What shall we write, illustrate, or print today?";
  }
  if (deskMode === "reading-corner") {
    return "What story or adventure shall we make today?";
  }
  return astroLine(AstroMoment.HOME_PROMPT, "");
}

/** Desk-mode-tailored starter ideas: Studio keeps the daily rotating set, while
 * Everyday and Reading Corner surface classroom/booklet and story/art starters. */
export function homeIdeasForDeskMode(deskMode: DeskMode, day: Date): readonly HomeIdea[] {
  if (deskMode === "everyday") {
    return EVERYDAY_HOME_IDEAS;
  }
  if (deskMode === "reading-corner") {
    return READING_CORNER_HOME_IDEAS;
  }
  return homeIdeasFor(day);
}

function ideaOfTheDay(kind: HomeIdeaKind, dayNumber: number): string {
  const choices = HOME_IDEA_CHOICES[kind];
  const chosenPrompt = choices[Math.abs(dayNumber) % choices.length];
  if (chosenPrompt === undefined) {
    throw new Error(`there are no home ideas of kind "${kind}"`);
  }
  return chosenPrompt;
}
