/** What the card says about the notes a proposed merge was made from. */
import type { MergedKnowledgeNote } from "../types.ts"

/** Whether a note changed or is gone since: the merge can then only be dropped. */
export const mergeOutOfDate = (notes: MergedKnowledgeNote[]): boolean =>
  notes.some((note) => note.changed)

/** The notes to show beside an item that offers a keep (`keepable`) or doesn't. Null when they
 * were read before one of them changed, so that the item's own words say what holds now. */
export const notesFor = (
  notes: MergedKnowledgeNote[] | null | undefined,
  keepable: boolean,
): MergedKnowledgeNote[] | null => (notes && (keepable || mergeOutOfDate(notes)) ? notes : null)

/** What a keep of the merge of `notes` does to one of them, or how that one differs from the
 * note that was merged. */
export function mergedNoteState(note: MergedKnowledgeNote, notes: MergedKnowledgeNote[]): string {
  if (note.withheld) return "changed since: you may not read it as it is now"
  if (note.current_revision === null) return "can't be read any more"
  if (note.changed)
    return note.current_revision === note.revision
      ? `changed since: now ${note.status}`
      : `changed since: now revision ${note.current_revision}, ${note.status}`
  if (mergeOutOfDate(notes)) return "unchanged"
  return note.kept === "archives" ? "Keep archives it" : "Keep leaves it as it is"
}

/** What deciding does, said above the notes. */
export function mergeSummary(notes: MergedKnowledgeNote[]): string {
  if (mergeOutOfDate(notes))
    return "One of these notes was changed or deleted after the merge was proposed, so it can only be dropped. Dropping it changes none of them."
  return "Drop changes none of these notes."
}
