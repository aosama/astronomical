import { SessionBridgeRequest } from "./SessionBridgeRequest";

interface ThintalkMessageHandlers {
  thintalk?: { postMessage: (payload: unknown) => void };
}

/**
 * The one place the page talks to its Swift host: session bridge calls, user
 * actions that must leave the page (copy, open a link, restart the local
 * engine), and error reports.
 * Everything else — chat traffic — goes straight to the daemon over REST.
 */
export class HostChannel {
  private readonly handlers: ThintalkMessageHandlers | null;

  public constructor() {
    const detectedHandlers: ThintalkMessageHandlers | null =
      window.webkit?.messageHandlers != null ? window.webkit.messageHandlers : null;
    this.handlers = detectedHandlers;
  }

  public postSessionCall(request: SessionBridgeRequest): void {
    this.deliver(request);
  }

  public postAction(action: string, messageID: string, detail: string): void {
    this.deliver({ kind: "action", action, messageId: messageID, detail });
  }

  /** Reports which conversation commands are currently runnable so native menus
   * disable inapplicable items cleanly. */
  public postCommandAvailability(availability: unknown): void {
    this.deliver({ kind: "commandAvailability", availability });
  }

  /** Asks the host to restart the local engine. Sent only when the host's
   * configuration says it can (AppConfig.canRestartEngine). */
  public requestEngineRestart(): void {
    this.deliver({ kind: "action", action: "restartEngine", messageId: "", detail: "" });
  }

  public postError(detail: string): void {
    this.deliver({ kind: "error", detail });
  }

  private deliver(payload: unknown): void {
    this.handlers?.thintalk?.postMessage(payload);
  }
}
