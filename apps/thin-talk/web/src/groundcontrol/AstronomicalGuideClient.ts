/** One file of the Astronomical skill, as the engine serves it. */
export interface GuideFile {
  path: string;
  text: string;
}

/** The fetch signature, so tests can stand in for the engine. */
export type GuideFetchFunction = (input: string) => Promise<Response>;

/** The skill's index file, which says what the other files hold. */
export const GUIDE_INDEX_PATH = "SKILL.md";

/**
 * Reads the Astronomical skill from the engine on this Mac: the guide Ground
 * Control answers from. The engine serves the copy installed with the running
 * app, so the guide always matches the version the person has. The files are
 * fetched once a window and kept, since they change only with an update.
 */
export class AstronomicalGuideClient {
  private readonly daemonBaseURL: string;
  private readonly fetchFunction: GuideFetchFunction;
  private guideFiles: Promise<GuideFile[]> | null = null;

  public constructor(init: { daemonBaseURL: string; fetchFunction?: GuideFetchFunction }) {
    this.daemonBaseURL = init.daemonBaseURL;
    this.fetchFunction = init.fetchFunction ?? ((input) => fetch(input));
  }

  /** Every file of the guide. A failed read is not kept, so the next
   * question tries again instead of answering without a guide all session. */
  public files(): Promise<GuideFile[]> {
    if (this.guideFiles === null) {
      const fetchedFiles = this.fetchFiles();
      this.guideFiles = fetchedFiles;
      fetchedFiles.catch(() => {
        this.guideFiles = null;
      });
    }
    return this.guideFiles;
  }

  /** One file's text, or null when the guide has no such file. */
  public async fileText(guidePath: string): Promise<string | null> {
    const guideFiles = await this.files();
    const wantedPath = guidePath.trim().replace(/^\.?\//u, "");
    return guideFiles.find((guideFile) => guideFile.path === wantedPath)?.text ?? null;
  }

  private async fetchFiles(): Promise<GuideFile[]> {
    const response = await this.fetchFunction(`${this.daemonBaseURL}/v1/skill`);
    if (!response.ok) {
      throw new Error(`the guide answered ${response.status}`);
    }
    const plainFiles = ((await response.json()) as { files?: unknown } | null)?.files;
    if (!Array.isArray(plainFiles)) {
      throw new Error("the guide has no files");
    }
    const guideFiles: GuideFile[] = [];
    for (const plainFile of plainFiles) {
      const fileRecord = plainFile as { path?: unknown; text?: unknown } | null;
      if (typeof fileRecord?.path === "string" && typeof fileRecord.text === "string") {
        guideFiles.push({ path: fileRecord.path, text: fileRecord.text });
      }
    }
    return guideFiles;
  }
}
