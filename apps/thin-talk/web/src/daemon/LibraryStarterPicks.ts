/** One model the Library recommends to a newcomer. */
export interface LibraryStarterPick {
  readonly huggingfaceID: string;
  readonly approximateSizeBytes: number;
}

/** The Library's get-started recommendations Astro offers: a chat model and
 * an image model. Either may be missing from a catalog. */
export interface LibraryStarterPicks {
  readonly chatModel: LibraryStarterPick | null;
  readonly imageModel: LibraryStarterPick | null;
}

const CHAT_ROLE = "chat";
const IMAGE_GENERATION_ROLE = "image_generation";

/**
 * Reads the get-started chat and image models out of a `/v1/library/catalog`
 * document. The first-run journey offers the catalog's Get started picks, the
 * same models the Models page marks on a first visit, with Chat as "Start
 * here". The engine's suggestions for a stronger model stay on that page once
 * a model is already here: a roomy Mac would otherwise be offered the largest
 * suggested model on the very first download. Returns null when the text is not
 * a catalog.
 */
export function parseLibraryStarterPicks(catalogBodyText: string): LibraryStarterPicks | null {
  const rawEntries = catalogEntries(catalogBodyText);
  if (rawEntries === null) {
    return null;
  }
  return {
    chatModel: firstStarterPick(rawEntries, CHAT_ROLE),
    imageModel: firstStarterPick(rawEntries, IMAGE_GENERATION_ROLE),
  };
}

/** Whether the catalog marks this model as installed and ready on this Mac. */
export function isLibraryModelReady(catalogBodyText: string, huggingfaceID: string): boolean {
  const rawEntries = catalogEntries(catalogBodyText);
  if (rawEntries === null) {
    return false;
  }
  return rawEntries.some(
    (rawEntry) =>
      typeof rawEntry === "object" && rawEntry !== null &&
      (rawEntry as Record<string, unknown>)["huggingface_id"] === huggingfaceID &&
      (rawEntry as Record<string, unknown>)["ready_on_this_mac"] === true,
  );
}

/** The `entries` list of a `/v1/library/catalog` document, or null when the
 * text is not one. */
function catalogEntries(catalogBodyText: string): readonly unknown[] | null {
  let catalogDocument: unknown;
  try {
    catalogDocument = JSON.parse(catalogBodyText);
  } catch {
    return null;
  }
  const rawEntries = typeof catalogDocument === "object" && catalogDocument !== null ? (catalogDocument as Record<string, unknown>)["entries"] : null;
  return Array.isArray(rawEntries) ? rawEntries : null;
}

function firstStarterPick(rawEntries: readonly unknown[], role: string): LibraryStarterPick | null {
  for (const rawEntry of rawEntries) {
    if (typeof rawEntry !== "object" || rawEntry === null) {
      continue;
    }
    const entryRecord = rawEntry as Record<string, unknown>;
    const huggingfaceID = entryRecord["huggingface_id"];
    const approximateSizeBytes = entryRecord["approximate_size_bytes"];
    if (entryRecord["role"] !== role || entryRecord["get_started"] !== true) {
      continue;
    }
    if (typeof huggingfaceID !== "string" || typeof approximateSizeBytes !== "number") {
      continue;
    }
    return { huggingfaceID, approximateSizeBytes };
  }
  return null;
}
