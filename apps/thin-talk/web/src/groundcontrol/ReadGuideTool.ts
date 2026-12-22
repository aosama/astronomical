import type { ConversationTool, ToolParametersSchema } from "../agent/ConversationTool";
import type { AstronomicalGuideClient } from "./AstronomicalGuideClient";

/**
 * Lets Ground Control read one file of the Astronomical guide. Reading the
 * app's own guide touches nothing of the person's, so it asks for no
 * approval.
 */
export class ReadGuideTool implements ConversationTool {
  public readonly name = "read_astronomical_guide";
  public readonly label = "Astronomical guide";
  public readonly description =
    "Reads one file of the Astronomical guide and returns its text. Use it before answering any question about setting up, using or fixing Astronomical, and before guiding the person through connecting a coding tool. The index you were given lists the files and what each covers.";
  public readonly parameters: ToolParametersSchema = {
    type: "object",
    properties: {
      file: {
        type: "string",
        description: 'The file to read, as the index names it, for example "references/troubleshooting.md".',
      },
    },
    required: ["file"],
    additionalProperties: false,
  };
  private readonly guide: AstronomicalGuideClient;

  public constructor(guide: AstronomicalGuideClient) {
    this.guide = guide;
  }

  public async execute(toolArguments: Record<string, unknown>): Promise<string> {
    const requestedFile = typeof toolArguments["file"] === "string" ? toolArguments["file"] : "";
    const fileText = await this.guide.fileText(requestedFile);
    if (fileText !== null) {
      return fileText;
    }
    const availablePaths = (await this.guide.files()).map((guideFile) => guideFile.path);
    throw new Error(`The guide has no file "${requestedFile}". Its files are: ${availablePaths.join(", ")}.`);
  }
}
