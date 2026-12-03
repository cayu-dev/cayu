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
