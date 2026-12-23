/**
 * What the card says about a call's kept knowledge beside the revisions it lists: that
 * there is none, that some isn't shown to this person, that the list may be incomplete.
 */
import type { InboxKnowledgeReliance, InboxSettleRequest } from "../types.ts"

export function relianceNotes(relied: InboxKnowledgeReliance): string[] {
  const notes: string[] = []
  const gaps = relied.incomplete_because?.filter((reason) => reason !== "withheld") ?? []
  if (relied.withheld)
    notes.push(
      "Some of the knowledge this call rests on isn't shown to you, and it may be in doubt. Ask someone who can see it.",
    )
  // An empty list proves nothing unless the record is complete.
  else if (relied.revisions.length === 0)
    notes.push(relied.complete ? "It rests on no kept knowledge." : "No revisions were recorded.")
  if (!relied.complete && (!relied.withheld || gaps.length > 0))
    notes.push(`May be incomplete${gaps.length > 0 ? `: ${gaps.join(", ")}` : ""}.`)
  return notes
}

/** Whether an approval failed because what its call rests on isn't what the card showed. */
export function isKnowledgeChangedConflict(error: unknown): boolean {
  if (!error || typeof error !== "object") return false
  const { status, code } = error as { status?: unknown; code?: unknown }
  return status === 409 && code === "knowledge_changed"
}

/**
 * An approval by someone who read what the call rests on approves that, not what it became
 * since: `seen` is the digest of what the card last showed them.
 */
export function withKnowledgeSeen(
  body: InboxSettleRequest,
  seen: string | undefined,
): InboxSettleRequest {
  return body.decision === "approve" && seen ? { ...body, knowledge_seen: seen } : body
}
