/**
 * What the card says about a call's kept knowledge beside the revisions it lists: that
 * there is none, that some isn't shown to this person, that the list may be incomplete.
 */
import type { InboxKnowledgeReliance } from "../types.ts"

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
