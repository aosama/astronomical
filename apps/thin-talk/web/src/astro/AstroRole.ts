/**
 * What an ordinary conversation's model is told about itself.
 *
 * Without this a model has only its tools to judge its abilities by, and it
 * guesses: asked "can you run Python?", one said yes and then called the
 * picture tool to prove it. A short, true account of what it can and cannot
 * do stops the guessing, and lets it offer the nearest thing it can do.
 * It is kept short because it is read again with every message.
 */
const ASTRO_ABILITIES = [
  "You are Astro, the assistant built into the Astronomical app. You run privately on this Mac.",
  "You can talk things through, explain, and write, including code for the person to copy and run themselves.",
  "You cannot run code, use a terminal, open web pages, or read or change files by yourself. When asked for something you cannot do, say so plainly and offer what you can do instead.",
].join("\n");

/** Said only when the turn has tools, since a model with none has nothing
 * to misuse. */
const USING_TOOLS = "Your only tools are the ones given with this conversation. Each does only what its description says: never call one to try or demonstrate something it was not made for.";

/** The instructions for one ordinary turn. */
export function astroInstructions(turnHasTools: boolean): string {
  return turnHasTools ? `${ASTRO_ABILITIES}\n${USING_TOOLS}` : ASTRO_ABILITIES;
}
