/**
 * What an approval card marks about the call: an external effect, each taint label that asked
 * for it, and the calls whose results added those labels. All are names the application chose,
 * shown as escaped text like the rest of the item.
 */

import type { InboxItem } from "../types"

type ApprovalContext = NonNullable<InboxItem["approval"]>

const POLICY: Record<NonNullable<ApprovalContext["policy"]>, string> = {
  taint_aware: "Asked because untrusted content entered the session.",
  approval_floor: "Asked because this tool always needs approval.",
  mandatory_control: "Asked because a mandatory control covers this tool.",
}

const ON_GRANT = {
  eligible: "runs if you approve",
  denied: "denied by the policy, doesn't run",
  withheld: "can't run, since nothing allows it",
} as const
const ON_ANSWER = { ...ON_GRANT, eligible: "goes on when you answer" } as const

/**
 * Every call one decision or answer settles, a line each: `null` when it is only the one the
 * card names and it runs, with no runs of its own in other places,
 * `"unknown"` when the server couldn't tell, since settling it may then run others.
 */
export function decidedCalls(item: {
  kind?: InboxItem["kind"]
  question_calls?: InboxItem["question_calls"]
  approval?: ApprovalContext | null
  review?: { calls: number } | null
}):
  | "unknown"
  | {
      position: number
      name: string
      outcome: string
      reason: string | null
      runs: { name: string; place: string; reason: string | null }[]
    }[]
  | null {
  const question = item.kind === "question"
  const calls = (question ? item.question_calls : item.approval?.calls) ?? []
  // A review that couldn't be read counts none; one that disagrees proves nothing.
  const reviewed = item.review?.calls ?? 0
  if (!calls.length) return reviewed === 1 ? null : "unknown"
  if (reviewed && reviewed !== calls.length) return "unknown"
  if (calls.length === 1 && calls[0]?.on_grant === "eligible" && !calls[0].planned_runs?.length)
    return null
  return calls.map((call, index) => ({
    position: index + 1,
    name: call.tool_name ?? "An unnamed call",
    outcome: (question ? ON_ANSWER : ON_GRANT)[call.on_grant],
    reason: call.reason ?? null,
    runs: (call.planned_runs ?? []).map((run) => ({
      name: run.tool_name,
      place: run.place,
      reason: run.reason ?? null,
    })),
  }))
}

export interface ApprovalMarks {
  /** The tool's declared effect is external: it changes something outside, maybe for good. */
  external: boolean
  effect: string
  /** The taint labels that matched the tool's protection. */
  labels: string[]
  /** Why it was asked, when the runtime could tell. */
  policy: string | null
  /** One line per call that added a matched label. */
  sources: string[]
}

export function approvalMarks(item: { approval?: ApprovalContext | null }): ApprovalMarks | null {
  const approval = item.approval
  if (!approval) return null
  return {
    external: approval.tool_effect === "external",
    effect: approval.tool_effect,
    labels: approval.matched_taint_labels ?? [],
    policy: approval.policy ? POLICY[approval.policy] : null,
    sources: (approval.taint_sources ?? []).map(
      (source) =>
        `${source.taint_labels.join(", ")}: added by ${source.tool_name} ` +
        (source.event_id ? `(event ${source.event_id})` : "(earlier in the same step)"),
    ),
  }
}
