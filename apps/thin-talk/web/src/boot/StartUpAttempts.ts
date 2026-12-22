/**
 * How the window waits for an engine that was not answering when it opened.
 * The engine normally starts within a few seconds, so the first retries are
 * quick; after that a stopped engine is asked rarely, which still brings the
 * window back by itself once the engine returns. Tests shorten these.
 */
export const ENGINE_START_PATIENCE = {
  quickRetryMilliseconds: 1_000,
  quickRetryCount: 30,
  slowRetryMilliseconds: 5_000,
};

/** How one start-up attempt ended: it reached the engine, it failed in a way
 * that can change by itself, or it failed in a way asking again cannot fix. */
export type StartUpOutcome = "started" | "worth-retrying" | "not-worth-retrying";

/**
 * Paces the window's start-up attempts. The window opens with the app, at the
 * same moment the menu-bar agent starts the engine, so the first attempt can
 * reach a port nothing listens on yet. A failed attempt is therefore repeated
 * until the engine answers: without that the window kept "Load failed" and an
 * empty model list until the app was quit and opened again.
 *
 * Attempts asked for at the same moment share one run, so the retry timer and
 * a caller such as a model landing never start the session twice. What one
 * attempt does is the controller's; this only decides when it runs.
 */
export class StartUpAttempts {
  private readonly runAttempt: () => Promise<StartUpOutcome>;
  private attemptInFlight: Promise<void> | null = null;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private failedAttemptCount = 0;

  public constructor(runAttempt: () => Promise<StartUpOutcome>) {
    this.runAttempt = runAttempt;
  }

  /** Runs an attempt now, or joins the one already running. */
  public attempt(): Promise<void> {
    if (this.attemptInFlight === null) {
      this.clearRetry();
      this.attemptInFlight = this.runAndPace().finally(() => {
        this.attemptInFlight = null;
      });
    }
    return this.attemptInFlight;
  }

  private async runAndPace(): Promise<void> {
    const outcome = await this.runAttempt();
    if (outcome === "started") {
      this.failedAttemptCount = 0;
    } else if (outcome === "worth-retrying") {
      this.scheduleRetry();
    }
  }

  private scheduleRetry(): void {
    this.failedAttemptCount += 1;
    const retryDelayMilliseconds = this.failedAttemptCount <= ENGINE_START_PATIENCE.quickRetryCount
      ? ENGINE_START_PATIENCE.quickRetryMilliseconds
      : ENGINE_START_PATIENCE.slowRetryMilliseconds;
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      void this.attempt();
    }, retryDelayMilliseconds);
  }

  private clearRetry(): void {
    if (this.retryTimer !== null) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }
}
