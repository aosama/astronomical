/**
 * Stable identity and open-state rules for a turn's reasoning disclosures.
 *
 * The renderer stamps every reasoning block with this id so the transcript can
 * find it again after each streamed patch, and the transcript records the
 * reader's expand/collapse choice per block id. Both layers share this one
 * naming rule so the accessibility tree and selector-based agents agree, and so
 * a rename cannot silently break the reconciliation that keeps a manual
 * expansion from being clobbered by the next delta.
 *
 * A turn that thinks between tool calls has one block per stretch of thought.
 * The first keeps the plain `reasoning:<message id>` form every turn has always
 * had, so existing selectors keep finding it; later ones add their position.
 */
export function reasoningDisclosureIdentifier(messageID: string, reasoningOrdinal = 0): string {
  return reasoningOrdinal === 0 ? `reasoning:${messageID}` : `reasoning:${messageID}:${reasoningOrdinal}`;
}

/** The attribute saying whether a reasoning block is still being written,
 * which the transcript reads to decide when to fold it away. */
export const REASONING_ACTIVE_ATTRIBUTE = "data-reasoning-active";
