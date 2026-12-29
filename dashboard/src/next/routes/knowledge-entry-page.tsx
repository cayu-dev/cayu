/** One kept knowledge entry: its text, how sure it is and what it rests on. */
import { useParams } from "@tanstack/react-router"
import { Fragment } from "react"
import { useDashboardCapability } from "@/components/dashboard/server-contract"
import type { KeptKnowledgeDetailResponse } from "@/lib/generated/server-api"
import { dashboardCapabilityUnavailableText } from "@/lib/dashboard-capabilities"
import { confidenceText } from "../../parts/knowledge/evidence"
import { KnowledgeEvidenceList } from "../../parts/knowledge/evidence-list"
import { useKeptKnowledgeEntry } from "../app/knowledge-query"
import { DashboardKnowledgeLink } from "../app/parts-host"
import { ErrorState, NavLink, PageBody, sessionRoute, TopBar } from "./common"

/** The page where the server says whether it lists kept knowledge. */
export function KnowledgeEntryRoute() {
  const kept = useDashboardCapability({ kind: "surface", surface: "kept_knowledge" })
  return <KnowledgeEntryPage unavailable={dashboardCapabilityUnavailableText(kept)} />
}

export function KnowledgeEntryPage({ unavailable = null }: { unavailable?: string | null } = {}) {
  const { entryId = "" } = useParams({ strict: false })
  const entry = useKeptKnowledgeEntry(entryId, unavailable === null)
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <TopBar>
        <NavLink to="/knowledge" className="hover:underline">
          Knowledge
        </NavLink>
      </TopBar>
      <PageBody width="max-w-3xl">
        {unavailable ? (
          <p role="status">Kept knowledge is unavailable. {unavailable}</p>
        ) : entry.error ? (
          <ErrorState error={entry.error} />
        ) : entry.data ? (
          <Entry entry={entry.data} />
        ) : (
          <p role="status" className="text-sm text-muted-foreground">
            Loading the entry…
          </p>
        )}
      </PageBody>
    </div>
  )
}

function Entry({ entry }: { entry: KeptKnowledgeDetailResponse }) {
  const labels = Object.entries(entry.labels)
    .map(([key, value]) => `${key}=${value}`)
    .join(", ")
  const details = [
    ["Entry", entry.entry_id],
    ["Revision", String(entry.revision)],
    ["Kind", entry.kind],
    ["Namespace", entry.namespace],
    ["Labels", labels],
    ["Aspects", entry.aspects.join(", ")],
    ["Impact targets", entry.impact_targets.join(", ")],
    ["Source URI", entry.source_uri ?? ""],
    ["Created by", `${entry.created_by_type}${entry.created_by ? `: ${entry.created_by}` : ""}`],
  ].filter(([, value]) => value)
  return (
    <article className="min-w-0 space-y-6 text-sm" aria-label={`Knowledge ${entry.entry_id}`}>
      <div className="space-y-2">
        {entry.title && (
          <h1 className="text-base font-medium [overflow-wrap:anywhere]">{entry.title}</h1>
        )}
        <p className="whitespace-pre-wrap leading-relaxed [overflow-wrap:anywhere]">{entry.text}</p>
        {entry.source_type === "tool" && entry.source_id && (
          <NavLink
            {...sessionRoute(entry.source_id)}
            className="text-xs text-muted-foreground break-all hover:underline"
          >
            from {entry.source_id}
          </NavLink>
        )}
      </div>
      <section className="space-y-2" aria-labelledby="knowledge-confidence">
        <h2 id="knowledge-confidence" className="font-medium">
          Confidence
        </h2>
        <p>{confidenceText(entry) ?? "Nobody rated it."}</p>
      </section>
      <section className="space-y-2" aria-labelledby="knowledge-evidence">
        <h2 id="knowledge-evidence" className="font-medium">
          Evidence
        </h2>
        <KnowledgeEvidenceList evidence={entry.evidence} Link={DashboardKnowledgeLink} />
      </section>
      <section className="space-y-2" aria-labelledby="knowledge-details">
        <h2 id="knowledge-details" className="font-medium">
          Details
        </h2>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
          {details.map(([label, value]) => (
            <Fragment key={label}>
              <dt className="text-muted-foreground">{label}</dt>
              <dd className="[overflow-wrap:anywhere]">{value}</dd>
            </Fragment>
          ))}
        </dl>
      </section>
    </article>
  )
}
