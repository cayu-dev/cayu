/** How the card reads the full text of a knowledge proposal, and what it says once it is gone. */
import { partKeys } from "../keys.ts"
import type { InboxItem, PendingKnowledgeDetailResponse } from "../types.ts"

const statusOf = (error: unknown): unknown =>
  error && typeof error === "object" ? (error as { status?: unknown }).status : undefined

/** Whether a read failed because the proposal isn't waiting any more: somebody decided it
 * elsewhere, it expired, or the store closed it. */
export const noLongerWaits = (error: unknown): boolean =>
  [404, 409].includes(Number(statusOf(error)))

/**
 * The read of `item`'s proposal. It is made again when the Inbox lists the item with another
 * revision or without the keep it offered, so only for one that still waits. `settling` is
 * whether this card is deciding it or has: then it isn't asked for again, and what was read
 * stays on the card.
 */
export const proposalQuery = (
  item: Pick<InboxItem, "kind" | "decisions" | "knowledge">,
  read:
    | ((entryId: string, signal?: AbortSignal) => Promise<PendingKnowledgeDetailResponse>)
    | undefined,
  settling: boolean,
) => ({
  queryKey: partKeys.knowledgeEntry(
    item.knowledge?.entry_id,
    item.knowledge?.revision,
    item.decisions.includes("keep"),
  ),
  queryFn: ({ signal }: { signal: AbortSignal }) => read!(item.knowledge!.entry_id, signal),
  enabled: !!read && item.kind === "knowledge" && !!item.knowledge && !settling,
  // The Inbox says when to read again; the item may be gone by the time a tab gets focus.
  refetchOnWindowFocus: false,
  refetchOnReconnect: false,
})
