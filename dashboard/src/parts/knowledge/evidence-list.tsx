import type { ReactNode } from "react"
import type { KnowledgeLink } from "../host"
import type { ApiKnowledgeEvidence } from "../types"
import { citedEntry, evidenceByRole, evidenceKind, evidenceSource } from "./evidence"

/** An entry's name, linked to its page when it has one and the host links there. */
export function EntryName({
  entryId,
  kept,
  Link,
  children,
}: {
  entryId: string | null
  kept: boolean
  Link?: KnowledgeLink
  children: ReactNode
}) {
  const name = <bdi>{children}</bdi>
  if (entryId === null || !kept || !Link) return name
  return (
    <Link entryId={entryId} className="underline underline-offset-2">
      {name}
    </Link>
  )
}

/** What speaks against an entry, what speaks for it and what it comes from. */
export function KnowledgeEvidenceList({
  evidence,
  Link,
}: {
  /** Null when the server can't say. */
  evidence: ApiKnowledgeEvidence[] | null | undefined
  /** Without it, a cited entry is named and not linked. */
  Link?: KnowledgeLink
}) {
  if (!evidence) return <p>Its evidence can't be read.</p>
  if (evidence.length === 0) return <p>No evidence to show.</p>
  return (
    <div className="space-y-2">
      {evidenceByRole(evidence).map(({ title, items }) => (
        <section key={title} aria-label={title}>
          <p className="font-medium">{title}</p>
          <ul className="list-disc pl-5">
            {items.map((item, index) => (
              // oxlint-disable-next-line react/no-array-index-key -- the list is read whole, and two records can read the same
              <li key={index} className="[overflow-wrap:anywhere]">
                <EntryName entryId={citedEntry(item)} kept={item.source_kept === true} Link={Link}>
                  {evidenceSource(item)}
                </EntryName>{" "}
                <span className="text-muted-foreground">({evidenceKind(item)})</span>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  )
}
