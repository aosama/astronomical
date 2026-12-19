import type { SessionSummary } from "./SessionSummary";

export interface PartitionedSidebarSessions {
  readonly pinned: readonly SessionSummary[];
  readonly regular: readonly SessionSummary[];
  readonly archived: readonly SessionSummary[];
}

/** Splits sidebar conversations into Pinned (top), regular (middle), and
 * Archived (collapsed bottom), preserving newest-first order in each group. */
export function partitionSessionsForSidebar(sessions: readonly SessionSummary[]): PartitionedSidebarSessions {
  const pinned: SessionSummary[] = [];
  const regular: SessionSummary[] = [];
  const archived: SessionSummary[] = [];
  for (const session of sessions) {
    if (session.archived) {
      archived.push(session);
    } else if (session.pinned) {
      pinned.push(session);
    } else {
      regular.push(session);
    }
  }
  return { pinned, regular, archived };
}
