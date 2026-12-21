/** One installed catalog model that has a verified newer commit on Hugging Face. */
export interface AvailableModelUpdate {
  readonly huggingfaceID: string;
  readonly modelID: string;
  readonly installedRevision: string | null;
  readonly availableRevision: string;
  readonly source: "catalog" | "hugging_face";
  readonly approximateSizeBytes: number;
  readonly replacesExistingInPlace: boolean;
  readonly destinationDirectory: string;
  readonly reminderDeferredUntilUnixMillis: number | null;
  readonly downloadState: string | null;
}

/** Response returned by `GET /v1/library/updates` and `POST /v1/library/updates/check`. */
export interface ModelUpdatesResponse {
  readonly updates: readonly AvailableModelUpdate[];
  readonly lastCheckedAtUnixMillis: number | null;
}

/** Response returned by `POST /v1/library/updates/apply`. */
export interface ApplyModelUpdateResult {
  readonly status: "starting" | "queued" | "current";
  readonly huggingfaceID: string;
  readonly revision: string;
}

/** Response returned by `POST /v1/library/updates/defer`. */
export interface DeferModelUpdateResult {
  readonly deferred: boolean;
  readonly huggingfaceID: string;
  readonly revision: string;
  readonly remindAfterUnixMillis: number;
}

/** Error thrown when the daemon refuses a model-update control request. */
export class ModelUpdateRefusal extends Error {
  public readonly refusalCode: string | null;

  public constructor(refusalCode: string | null, message?: string | null) {
    super(
      message != null && message.length > 0
        ? message
        : refusalCode != null
          ? `the daemon refused the model update: ${refusalCode}`
          : "Astronomical could not be reached",
    );
    this.refusalCode = refusalCode;
  }
}

const BYTES_PER_BINARY_GIGABYTE = 1_073_741_824;

/** Formats a byte count in binary gigabytes (2^30 bytes), matching macOS and the menu bar. */
export function formatBinaryGigabytes(byteCount: number): string {
  if (!Number.isFinite(byteCount) || byteCount <= 0) {
    return "0.00 GB";
  }
  return `${(byteCount / BYTES_PER_BINARY_GIGABYTE).toFixed(2)} GB`;
}

/** Short 7-character git SHA prefix for compact display. */
export function shortRevisionLabel(revision: string): string {
  return revision.slice(0, 7);
}

/** Stable key identifying one specific revision offer for a repository. */
export function modelUpdateRevisionKey(update: Pick<AvailableModelUpdate, "huggingfaceID" | "availableRevision">): string {
  return `${update.huggingfaceID}@${update.availableRevision}`;
}

export function parseModelUpdatesResponse(bodyText: string): ModelUpdatesResponse {
  let document: unknown;
  try {
    document = JSON.parse(bodyText);
  } catch {
    return { updates: [], lastCheckedAtUnixMillis: null };
  }
  if (typeof document !== "object" || document === null) {
    return { updates: [], lastCheckedAtUnixMillis: null };
  }
  const record = document as Record<string, unknown>;
  const rawUpdates = Array.isArray(record["updates"]) ? record["updates"] : [];
  const updates = rawUpdates
    .map(parseAvailableModelUpdate)
    .filter((entry): entry is AvailableModelUpdate => entry !== null);
  const rawCheckedAt = record["last_checked_at_unix_millis"];
  return {
    updates,
    lastCheckedAtUnixMillis: typeof rawCheckedAt === "number" && Number.isFinite(rawCheckedAt) ? rawCheckedAt : null,
  };
}

function parseAvailableModelUpdate(rawUpdate: unknown): AvailableModelUpdate | null {
  if (typeof rawUpdate !== "object" || rawUpdate === null) {
    return null;
  }
  const record = rawUpdate as Record<string, unknown>;
  const huggingfaceID = record["huggingface_id"];
  const modelID = record["model_id"];
  const availableRevision = record["available_revision"];
  const approximateSizeBytes = record["approximate_size_bytes"];
  if (
    typeof huggingfaceID !== "string"
    || typeof modelID !== "string"
    || typeof availableRevision !== "string"
    || typeof approximateSizeBytes !== "number"
  ) {
    return null;
  }
  const installedRevision = record["installed_revision"];
  const source = record["source"] === "catalog" ? "catalog" : "hugging_face";
  const destinationDirectory = record["destination_directory"];
  const rawDeferredUntil = record["reminder_deferred_until_unix_millis"];
  const downloadState = record["download_state"];
  return {
    huggingfaceID,
    modelID,
    installedRevision: typeof installedRevision === "string" ? installedRevision : null,
    availableRevision,
    source,
    approximateSizeBytes,
    replacesExistingInPlace: record["replaces_existing_in_place"] === true,
    destinationDirectory: typeof destinationDirectory === "string" ? destinationDirectory : "",
    reminderDeferredUntilUnixMillis:
      typeof rawDeferredUntil === "number" && Number.isFinite(rawDeferredUntil) ? rawDeferredUntil : null,
    downloadState: typeof downloadState === "string" ? downloadState : null,
  };
}

export function parseModelUpdateError(errorBodyText: string): { code: string | null; message: string | null } {
  try {
    const parsed = JSON.parse(errorBodyText) as Record<string, unknown>;
    const errorObject = parsed["error"] as Record<string, unknown> | undefined;
    const code = typeof errorObject?.["code"] === "string" ? errorObject["code"] : null;
    const message = typeof errorObject?.["message"] === "string" ? errorObject["message"] : null;
    return { code, message };
  } catch {
    return { code: null, message: null };
  }
}
