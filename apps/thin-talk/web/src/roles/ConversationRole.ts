import type { ChatStreamRequest } from "../chat/ChatStreamer";
import type { ToolCatalog } from "../agent/ToolCatalog";

/** How one turn is to be answered: everything that differs between the
 * assistants a conversation can have. The turn runner reads only this, so
 * it never needs to know which assistant is answering. */
export interface TurnSetup {
  /** The request as it will be sent: a role may answer on its own model. */
  readonly request: ChatStreamRequest;
  /** The temperature to ask for, or null to use the person's own setting
   * for the model. */
  readonly temperature: number | null;
  readonly toolCatalog: ToolCatalog;
  /** False when the role cannot do its job without its tools, so the
   * person's Tools switch, which is about Astro's tools, leaves them on. */
  readonly toolsSwitchApplies: boolean;
  /** What the model is told, given the tools this turn actually offers. */
  instructions(offeredToolNames: readonly string[]): string;
}

/**
 * One assistant a conversation can have: Astro, the everyday companion, or
 * Ground Control, the helper for setting up and fixing the app.
 *
 * A role decides which conversations it answers and how it answers a turn.
 * Adding an assistant means adding a role, not adding branches to the turn
 * runner.
 */
export interface ConversationRole {
  answers(conversationID: string | null): boolean;
  /** Prepares one turn. Throws a ChatFailure when the turn cannot be
   * answered at all, before anything is sent. */
  setUpTurn(askedRequest: ChatStreamRequest): Promise<TurnSetup>;
}

/** The role for a conversation: the first that answers it. The last role
 * must answer every conversation, so there is always one. */
export function roleFor(roles: readonly ConversationRole[], conversationID: string | null): ConversationRole {
  const answeringRole = roles.find((role) => role.answers(conversationID)) ?? roles[roles.length - 1];
  if (answeringRole === undefined) {
    throw new Error("no conversation role was given");
  }
  return answeringRole;
}
