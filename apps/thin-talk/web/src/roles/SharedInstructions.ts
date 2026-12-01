/**
 * The words every assistant in the app opens with, and the rules every one
 * that has tools follows. Each was learned from a model getting it wrong,
 * so they are written once and every assistant gets the same fix.
 */

/** Who the assistant is and where it runs. */
export function introduction(assistantName: string, assistantKind: string): string {
  return `You are ${assistantName}, the ${assistantKind} built into the Astronomical app. You run privately on this Mac.`;
}

/** Without this a model judged its abilities by guessing from its tools'
 * names, and called the picture tool to "demonstrate" running code. */
export const TOOLS_DO_ONLY_WHAT_THEY_SAY =
  "Your only tools are the ones given with this conversation. Each does only what its description says: never call one to try or demonstrate something it was not made for.";

/** Without this a model whose command was declined printed the output the
 * command "would have" given, which reads exactly like a real result. */
export const REPORT_ONLY_WHAT_TOOLS_RETURNED =
  "Only report what a tool returned. Never show a command's output, a file's contents or a page's text that you did not get from a tool.";

/** Without this a model asked again and again after the person said no. */
export const ACCEPT_A_NO =
  "The app may ask the person before you act. If they say no, do not try again: say what you wanted to do and carry on.";

/** The rules every assistant with tools follows, in one block. */
export const RULES_FOR_USING_TOOLS = [TOOLS_DO_ONLY_WHAT_THEY_SAY, REPORT_ONLY_WHAT_TOOLS_RETURNED, ACCEPT_A_NO].join("\n");
