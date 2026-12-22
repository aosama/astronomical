import type { SessionSummary } from "../chat/SessionSummary";

export interface PartitionedSidebarSessions {
  readonly pinned: readonly SessionSummary[];
  readonly regular: readonly SessionSummary[];
  readonly archived: readonly SessionSummary[];
}

export interface SidebarDateGroup {
  readonly key: string;
  readonly label: string;
  readonly sessions: readonly SessionSummary[];
}

const MILLISECONDS_PER_DAY = 24 * 60 * 60 * 1000;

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

/** Local-midnight calendar-day difference (`nowDay - targetDay`). Comparing
 * UTC dates of local calendar components avoids DST 23h/25h off-by-one errors. */
function localCalendarDaysAgo(target: Date, now: Date): number {
  const nowDayUTC = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  const targetDayUTC = Date.UTC(target.getFullYear(), target.getMonth(), target.getDate());
  return Math.round((nowDayUTC - targetDayUTC) / MILLISECONDS_PER_DAY);
}

function dateBucketFor(updatedAt: string, now: Date, locale?: string): { key: string; label: string } {
  const parsedMs = Date.parse(updatedAt);
  if (updatedAt.trim().length === 0 || Number.isNaN(parsedMs)) {
    return { key: "older", label: "Older" };
  }
  const date = new Date(parsedMs);
  const daysAgo = localCalendarDaysAgo(date, now);
  if (daysAgo <= 0) {
    return { key: "today", label: "Today" };
  }
  if (daysAgo === 1) {
    return { key: "yesterday", label: "Yesterday" };
  }
  if (daysAgo <= 7) {
    return { key: "previous-7-days", label: "Previous 7 days" };
  }
  if (daysAgo <= 30) {
    return { key: "previous-30-days", label: "Previous 30 days" };
  }
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const label =
    year === now.getFullYear()
      ? new Intl.DateTimeFormat(locale, { month: "long" }).format(date)
      : new Intl.DateTimeFormat(locale, { month: "long", year: "numeric" }).format(date);
  return { key: `month-${year}-${month}`, label };
}

/** Groups non-pinned, non-archived conversations under Today, Yesterday,
 * Previous 7 days, Previous 30 days, then by month (and Older for missing or
 * unreadable dates), preserving input order within each bucket. */
export function groupSessionsByDate(
  sessions: readonly SessionSummary[],
  now: Date = new Date(),
  locale?: string,
): SidebarDateGroup[] {
  const groupsByKey = new Map<string, { key: string; label: string; sessions: SessionSummary[] }>();
  const orderedGroups: Array<{ key: string; label: string; sessions: SessionSummary[] }> = [];
  for (const session of sessions) {
    const bucket = dateBucketFor(session.updatedAt, now, locale);
    let group = groupsByKey.get(bucket.key);
    if (group === undefined) {
      group = { key: bucket.key, label: bucket.label, sessions: [] };
      groupsByKey.set(bucket.key, group);
      orderedGroups.push(group);
    }
    group.sessions.push(session);
  }
  return orderedGroups;
}
