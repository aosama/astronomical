/** One report waiting for the person, as the lines they read. */
export interface WaitingProblemReport {
  reportNumber: number;
  readableLines: string[];
}

/** The fetch signature, so tests can stand in for the engine. */
export type FetchFunction = (input: string, init?: RequestInit) => Promise<Response>;

/**
 * Talks to the engine's problem report endpoints on this Mac. Neither it nor
 * the engine talks to the internet about a report: the engine only describes
 * what went wrong, and the person decides what to do with the words.
 */
export class ProblemReportClient {
  private readonly daemonBaseURL: string;
  private readonly fetchFunction: FetchFunction;

  public constructor(init: { daemonBaseURL: string; fetchFunction?: FetchFunction }) {
    this.daemonBaseURL = init.daemonBaseURL;
    this.fetchFunction = init.fetchFunction ?? ((input, requestInit) => fetch(input, requestInit));
  }

  /** The reports waiting for the person, oldest first. */
  public async fetchWaitingReports(): Promise<WaitingProblemReport[]> {
    const response = await this.fetchFunction(`${this.daemonBaseURL}/v1/problem-reports`);
    if (!response.ok) {
      throw new Error(`problem reports answered ${response.status}`);
    }
    return ProblemReportClient.waitingFromPlain(await response.json());
  }

  /** Starts a report the person asked for, and returns it as the lines they
   * will see; null when the engine cannot start one. */
  public async startPersonReport(): Promise<WaitingProblemReport | null> {
    const response = await this.fetchFunction(`${this.daemonBaseURL}/v1/problem-reports`, { method: "POST" });
    if (!response.ok) {
      return null;
    }
    const started = ProblemReportClient.waitingFromPlain({ waiting: [await response.json()] })[0];
    return started ?? null;
  }

  /** Tells the engine the person has finished with a report. A failure to
   * say so is ignored: the report is dropped when the engine restarts. */
  public async dismissReport(reportNumber: number): Promise<void> {
    await this.fetchFunction(`${this.daemonBaseURL}/v1/problem-reports/${reportNumber}/dismiss`, { method: "POST" }).catch(() => undefined);
  }

  private static waitingFromPlain(plain: unknown): WaitingProblemReport[] {
    const waitingList = (plain as { waiting?: unknown } | null)?.waiting;
    if (!Array.isArray(waitingList)) {
      return [];
    }
    const waitingReports: WaitingProblemReport[] = [];
    for (const plainReport of waitingList) {
      const record = plainReport as { report_number?: unknown; readable_lines?: unknown } | null;
      if (typeof record?.report_number !== "number" || !Array.isArray(record.readable_lines)) {
        continue;
      }
      waitingReports.push({
        reportNumber: record.report_number,
        readableLines: record.readable_lines.filter((line): line is string => typeof line === "string"),
      });
    }
    return waitingReports;
  }
}
