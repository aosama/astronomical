import { ChatMessageState } from "../chat/ChatMessageState";
import { ChatRole } from "../chat/ChatRole";
import type { ChatSurfaceState } from "../chat/ChatSurfaceState";

/** What model preparation activity the engine is performing before first words arrive. */
export type ModelLoadActivity = "none" | "loading" | "compiling";

/** On the transcript while the engine is loading a model for the answer
 * being waited on; the stylesheet then swaps "thinking…" for the loading
 * words on that answer. */
export const MODEL_LOADING_CLASS = "transcript--model-loading";

/** On the transcript while Core ML is compiling programs for the Apple Neural Engine. */
export const MODEL_COMPILING_CLASS = "transcript--model-compiling";

/** Half a second: a warm load of a large model measured 2.5 seconds, and at
 * a slower pace the words showed for a second of it or not at all. The
 * status is a few kilobytes from this Mac, asked only while an answer's
 * first words are awaited. */
export const STATUS_POLL_MILLISECONDS = 500;

/** Whether the active streaming answer has been asked for and has shown nothing
 * yet (ignoring any user messages queued behind it): the only stretch in which
 * a model can still be loading for it. */
export function isWaitingForFirstWords(state: ChatSurfaceState): boolean {
  const messages = state.transcript.messages;
  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const candidate = messages[messageIndex];
    if (candidate === undefined) {
      continue;
    }
    if (candidate.role === ChatRole.ASSISTANT && candidate.state === ChatMessageState.STREAMING) {
      return (
        candidate.markdown.length === 0 &&
        candidate.reasoning.length === 0 &&
        candidate.toolSteps.length === 0
      );
    }
  }
  return false;
}

/**
 * Says that a model is loading or compiling for the Neural Engine while someone
 * waits for an answer's first words.
 *
 * A large model takes tens of seconds to load, and a pure Neural Engine model
 * compiles on first use, so the wait can take tens of seconds. Without this the
 * answer says "thinking…" the whole time, which reads as a stuck app.
 */
export class ModelLoadNotice {
  private readonly readActivity: () => Promise<ModelLoadActivity>;
  private readonly transcriptElement: HTMLElement;
  private readonly onModelLoading: (() => void) | undefined;
  private pollTimer: ReturnType<typeof setInterval> | null = null;
  private waitGeneration = 0;
  private isRefreshInFlight = false;

  public constructor(init: {
    isModelLoading?: () => Promise<boolean>;
    readModelLoadActivity?: () => Promise<ModelLoadActivity>;
    transcriptElement: HTMLElement;
    onModelLoading?: () => void;
  }) {
    if (init.readModelLoadActivity) {
      this.readActivity = init.readModelLoadActivity;
    } else if (init.isModelLoading) {
      const checkLoading = init.isModelLoading;
      this.readActivity = async () => ((await checkLoading()) ? "loading" : "none");
    } else {
      this.readActivity = async () => "none";
    }
    this.transcriptElement = init.transcriptElement;
    this.onModelLoading = init.onModelLoading;
  }

  /** Starts asking while an answer's first words are awaited, and stops
   * and clears the notice the moment they arrive or the turn ends. */
  public setWaitingForFirstWords(isWaiting: boolean): void {
    if (isWaiting && this.pollTimer === null) {
      this.waitGeneration += 1;
      const activeGeneration = this.waitGeneration;
      this.pollTimer = setInterval(() => void this.refresh(activeGeneration), STATUS_POLL_MILLISECONDS);
      void this.refresh(activeGeneration);
    } else if (!isWaiting && this.pollTimer !== null) {
      this.waitGeneration += 1;
      clearInterval(this.pollTimer);
      this.pollTimer = null;
      this.isRefreshInFlight = false;
      this.transcriptElement.classList.remove(MODEL_LOADING_CLASS, MODEL_COMPILING_CLASS);
    }
  }

  /** A status that cannot be read is treated as no load: the notice is a
   * courtesy, and the chat's own failure handling reports a dead engine. */
  private async refresh(generation: number): Promise<void> {
    if (this.isRefreshInFlight) {
      return;
    }
    this.isRefreshInFlight = true;
    try {
      const activity = await this.readActivity().catch((): ModelLoadActivity => "none");
      if (this.pollTimer !== null && this.waitGeneration === generation) {
        this.transcriptElement.classList.toggle(MODEL_LOADING_CLASS, activity === "loading");
        this.transcriptElement.classList.toggle(MODEL_COMPILING_CLASS, activity === "compiling");
        if (activity !== "none") {
          this.onModelLoading?.();
        }
      }
    } finally {
      if (this.waitGeneration === generation) {
        this.isRefreshInFlight = false;
      }
    }
  }
}
