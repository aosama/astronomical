import type { DaemonClient } from "./DaemonClient";

/** Reads the Library catalog document as text, the way `DaemonClient` does. */
export type LibraryCatalogRead = (signal?: AbortSignal) => Promise<string>;

/** A catalog read made at most once, however many readers ask for it.
 *
 * The model panel's refresh hands one of these to the model descriptions and
 * to the image model list, so opening the panel reads `/v1/library/catalog`
 * once instead of once a reader (issue #2075). It lives only as long as that
 * one refresh, so it needs no rule for when its answer becomes old, which a
 * cache inside `DaemonClient` would. A failed read fails for every reader,
 * and each keeps its last good answer as it would after its own failed read.
 * The first reader's stop signal is the one the read uses: the panel's
 * refresh passes none. */
export function sharedLibraryCatalogRead(client: DaemonClient): LibraryCatalogRead {
  let pendingCatalogText: Promise<string> | null = null;
  return (signal?: AbortSignal) => {
    pendingCatalogText ??= client.fetchLibraryCatalogText(signal);
    return pendingCatalogText;
  };
}
