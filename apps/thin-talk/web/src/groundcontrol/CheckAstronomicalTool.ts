import type { ConversationTool, ToolParametersSchema } from "../agent/ConversationTool";

/** The fetch signature, so tests can stand in for the engine. */
export type CheckFetchFunction = (input: string) => Promise<Response>;

/** What is read, in the order it is reported, and the heading each part is
 * given so the model can tell them apart. */
const CHECKED_PARTS: ReadonlyArray<{ heading: string; path: string }> = [
  { heading: "Status (what is running and loaded, memory, the last requests)", path: "/v1/status" },
  { heading: "Models on this Mac", path: "/v1/models" },
  { heading: "Problems the app noticed and is holding for the person", path: "/v1/problem-reports" },
];

/** Enough for the status and the model list of a well-stocked Mac, short
 * enough to leave the model room to think. */
const MAXIMUM_PART_CHARACTERS = 6_000;

/**
 * Lets Ground Control look at the app as it is right now: what is running,
 * which models are here, what has gone wrong lately, and whether each coding
 * tool is connected and current. It only reads: the first three from the
 * engine on this Mac, the last from the host, which hands back a verdict and
 * model names and never the tools' settings themselves. So it asks for no
 * approval.
 */
export class CheckAstronomicalTool implements ConversationTool {
  public readonly name = "check_astronomical";
  public readonly label = "Checking Astronomical";
  public readonly description =
    "Reads the current state of Astronomical on this Mac: whether the engine is running, which model is loaded, the memory limit, the models that are installed, any problem the app noticed, and whether OpenCode, Pi and Grok CLI are connected and list the right models. Use it before diagnosing a problem, before recommending a model or a setting, and before saying whether a coding tool is connected. It changes nothing.";
  public readonly parameters: ToolParametersSchema = { type: "object", properties: {}, additionalProperties: false };
  private readonly daemonBaseURL: string;
  private readonly fetchFunction: CheckFetchFunction;
  private readonly readCodingToolStatuses: (() => Promise<string[]>) | null;

  public constructor(init: {
    daemonBaseURL: string;
    fetchFunction?: CheckFetchFunction;
    /** One line a coding tool saying whether it is connected and current.
     * Reported with every check, so the helper never has to remember to
     * look, or answer about a tool from what was said earlier. */
    readCodingToolStatuses?: () => Promise<string[]>;
  }) {
    this.daemonBaseURL = init.daemonBaseURL;
    this.fetchFunction = init.fetchFunction ?? ((input) => fetch(input));
    this.readCodingToolStatuses = init.readCodingToolStatuses ?? null;
  }

  public async execute(): Promise<string> {
    const reportedParts: string[] = [];
    for (const checkedPart of CHECKED_PARTS) {
      reportedParts.push(`## ${checkedPart.heading}\n${await this.readPart(checkedPart.path)}`);
    }
    if (this.readCodingToolStatuses !== null) {
      const statusLines = await this.readCodingToolStatuses().catch(() => ["Could not be read."]);
      reportedParts.push(`## Coding tools, as their settings files stand right now\n${statusLines.join("\n")}`);
    }
    return reportedParts.join("\n\n");
  }

  /** One part's answer, or a plain line saying it could not be read: a part
   * that is silent is itself something the helper should know. */
  private async readPart(path: string): Promise<string> {
    try {
      const response = await this.fetchFunction(`${this.daemonBaseURL}${path}`);
      if (!response.ok) {
        return `Could not be read (the app answered ${response.status}).`;
      }
      const answerText = JSON.stringify(await response.json());
      return answerText.length > MAXIMUM_PART_CHARACTERS ? `${answerText.slice(0, MAXIMUM_PART_CHARACTERS)} … (cut short)` : answerText;
    } catch {
      return "Could not be read (the app did not answer).";
    }
  }
}
