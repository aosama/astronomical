/**
 * What the model is told when the app's native side did not carry out a
 * tool: the person said no, the turn was stopped, the tool could not be
 * offered, or it failed.
 *
 * Every tool that hands work to the native side ends in one of these, and
 * the model must read them the same way whichever tool it called: a "no"
 * is final for this answer, nothing happened, and nothing is to be guessed.
 * So the wording lives here once.
 */
export interface UnfinishedToolUse {
  readonly outcome: string | undefined;
  readonly reason?: string | undefined;
}

/** The error to report for a use that did not finish, or null when the
 * outcome is a finished one the caller reads itself. `afterRefusal` adds
 * one sentence a particular tool needs after a "no". */
export function errorForUnfinishedToolUse(toolLabel: string, toolUse: UnfinishedToolUse, afterRefusal = ""): Error | null {
  switch (toolUse.outcome) {
    case "refused":
      return new Error(
        `The person chose not to allow "${toolLabel}", so it did not happen. Do not try it again in this answer. Tell them it did not happen because they chose not to allow it, what you wanted to do and why, and that they can allow it if they ask again. Do not say or guess what the result would have been: you do not have it.${afterRefusal === "" ? "" : ` ${afterRefusal}`}`,
      );
    case "nothingChosen":
      return new Error(`The person allowed "${toolLabel}" but did not choose anything. Continue without it.`);
    case "cancelled":
      return new Error(`"${toolLabel}" was stopped, so it did not happen.`);
    case "unavailable":
      return new Error(`"${toolLabel}" is not available right now (${toolUse.reason ?? "unknown"}). The person was not asked. Continue without it.`);
    case "failed":
      return new Error(toolUse.reason ?? `"${toolLabel}" did not work.`);
    default:
      return null;
  }
}
