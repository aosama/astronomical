/**
 * Pure formatting and validation for message timestamps (#3237).
 *
 * Uses `Intl.DateTimeFormat` with the system's locale and 12/24-hour clock
 * preference. Missing or unreadable timestamps always return `null` rather
 * than guessing a time.
 */

export function parseValidTimestamp(raw: unknown): string | null {
  if (typeof raw !== "string") {
    return null;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  const parsedMs = Date.parse(trimmed);
  if (Number.isNaN(parsedMs)) {
    return null;
  }
  return trimmed;
}

export function isSameLocalDay(first: Date, second: Date): boolean {
  return (
    first.getFullYear() === second.getFullYear() &&
    first.getMonth() === second.getMonth() &&
    first.getDate() === second.getDate()
  );
}

/** Formats one message timestamp for hover display: time-only for today,
 * short date + time for earlier days, including the year for prior years. */
export function formatMessageTimestamp(
  isoTimestamp: string | null,
  now: Date = new Date(),
  locale?: string,
): string | null {
  const valid = parseValidTimestamp(isoTimestamp);
  if (valid === null) {
    return null;
  }
  const date = new Date(valid);
  if (isSameLocalDay(date, now)) {
    return new Intl.DateTimeFormat(locale, { timeStyle: "short" }).format(date);
  }
  if (date.getFullYear() === now.getFullYear()) {
    return new Intl.DateTimeFormat(locale, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    }).format(date);
  }
  return new Intl.DateTimeFormat(locale, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

/** Full date and time for the `<time title="...">` tooltip. */
export function formatMessageFullTimestamp(isoTimestamp: string | null, locale?: string): string | null {
  const valid = parseValidTimestamp(isoTimestamp);
  if (valid === null) {
    return null;
  }
  return new Intl.DateTimeFormat(locale, { dateStyle: "medium", timeStyle: "short" }).format(new Date(valid));
}
