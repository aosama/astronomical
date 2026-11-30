/**
 * The words and addresses a problem report is shared with. Astronomical
 * sends nothing itself: the person copies the report, or opens one of these
 * pages in their own browser and posts it under their own name.
 */

/** Where "Report on GitHub" opens a new issue. */
const GITHUB_NEW_ISSUE_URL = "https://github.com/aosama/astronomical/issues/new";

/** The community server, where "Ask on Discord" and the one-time invite lead. */
export const DISCORD_INVITE_URL = "https://discord.gg/E8a5qmhRhr";

/** The longest note kept; the field stops at the same length, so a pasted
 * document cannot ride along into an issue's address. */
export const MAXIMUM_NOTE_CHARACTERS = 500;

const PROBLEM_LINE_PREFIX = "Problem: ";

function keptNote(typedNote: string): string {
  return typedNote.trim().slice(0, MAXIMUM_NOTE_CHARACTERS);
}

/** The report as it is copied: the lines the person read, then their note. */
export function reportText(readableLines: readonly string[], typedNote: string): string {
  const note = keptNote(typedNote);
  const copiedLines = note === "" ? [...readableLines] : [...readableLines, `Your note: ${note}`];
  return copiedLines.join("\n");
}

/** The issue title: the report's own problem line, so issues about the same
 * failure read alike in the list. */
export function issueTitle(readableLines: readonly string[]): string {
  for (const readableLine of readableLines) {
    if (readableLine.startsWith(PROBLEM_LINE_PREFIX)) {
      return `Problem report: ${readableLine.slice(PROBLEM_LINE_PREFIX.length)}`;
    }
  }
  return "Problem report";
}

/** The address of a new GitHub issue already holding the report. Nothing is
 * posted by opening it: the person reads the issue and presses Submit. */
export function gitHubIssueURL(readableLines: readonly string[], typedNote: string): string {
  const note = keptNote(typedNote);
  const whatHappened = note === "" ? "(Say what you were doing when this happened.)" : note;
  const issueBody = ["**What happened**", whatHappened, "", "**Report from Astronomical**", "```", ...readableLines, "```"].join("\n");
  return `${GITHUB_NEW_ISSUE_URL}?title=${encodeURIComponent(issueTitle(readableLines))}&body=${encodeURIComponent(issueBody)}`;
}
