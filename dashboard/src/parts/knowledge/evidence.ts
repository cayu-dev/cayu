/** What the dashboard says about what a knowledge entry rests on. */
import type { ApiKnowledgeEvidence } from "../types.ts"

const ROLES = [
  ["contradicting", "Evidence against it"],
  ["supporting", "Evidence for it"],
  ["origin", "Its origin"],
] as const

/** `evidence` by role, what contradicts the entry first; a role without any is left out. */
export const evidenceByRole = (
  evidence: ApiKnowledgeEvidence[],
): { title: string; items: ApiKnowledgeEvidence[] }[] =>
  ROLES.map(([role, title]) => ({
    title,
    items: evidence.filter((item) => item.role === role),
  })).filter((group) => group.items.length > 0)

/** The entry `item` cites, when it cites one. */
export const citedEntry = (item: ApiKnowledgeEvidence): string | null =>
  item.source_type === "knowledge_revision" ? item.source_id : null

/** What sort of source `item` names. Only a kept entry has a page. */
export const evidenceKind = (item: ApiKnowledgeEvidence): string =>
  citedEntry(item) === null
    ? item.source_type.replaceAll("_", " ")
    : item.source_kept
      ? "kept entry"
      : "entry that isn't kept now"

/** What `item` names. The server doesn't say which session one comes from. */
export function evidenceSource(item: ApiKnowledgeEvidence): string {
  const named = item.source_id ?? item.source_uri
  if (named === null) return "a source not named here"
  const revision = item.source_revision
  if (revision === null) return named
  return citedEntry(item) === null ? `${named} (${revision})` : `${named}, revision ${revision}`
}

const number = (value: string | number) => String(Number(value))

/** The entry's confidence, with the one asked for where the evidence lowered it. */
export function confidenceText(entry: {
  confidence: string | number | null
  confidence_asked_for?: string | number | null
}): string | null {
  if (entry.confidence === null) return null
  const asked = entry.confidence_asked_for ?? null
  return asked === null
    ? number(entry.confidence)
    : `${number(entry.confidence)}, lowered by the evidence from ${number(asked)}`
}
