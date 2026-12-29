import { z } from "zod";
import type { Requester } from "@kit/data";

/**
 * GENERATED. The approvals and questions waiting in the signed-in person's own conversations:
 * Cayu's scoped routes under /app/resources, which decide what the person may see and settle.
 * Text in an item comes from the Agent and its model: show it as text, never as markup.
 */
const onGrant = z.enum(["eligible", "denied", "withheld", "refused", "unchecked"]);
// Runs the call's tool will make in other places, as it planned them; absent when it planned none.
const plannedRun = z.object({ tool_name: z.string(), place: z.string(), reason: z.string().nullable() });
const calls = z.array(
  z.object({
    tool_name: z.string().nullable(),
    on_grant: onGrant,
    reason: z.string().nullable(),
    planned_runs: z.array(plannedRun).optional(),
  }),
);
const item = z.object({
  id: z.string(),
  kind: z.string(),
  session_id: z.string().nullable(),
  session_title: z.string().nullable(),
  created_at: z.string(),
  title: z.string(),
  detail: z.string().nullable(),
  tool_name: z.string().nullable(),
  approval: z
    .object({
      tool_effect: z.string(),
      // Every call the decision settles; absent when Cayu couldn't read them.
      calls: calls.optional(),
    })
    .nullable(),
  question: z.string().nullable(),
  options: z.array(z.string()),
  // Every call of the step that goes on with the answer; absent when Cayu couldn't read them.
  question_calls: calls.optional(),
  decisions: z.array(z.string()),
});
export type InboxItem = z.infer<typeof item>;

const inboxPage = z.object({
  items: z.array(item),
  next_cursor: z.string().nullable(),
  issues: z.array(z.object({ detail: z.string() })),
});
export type InboxPage = z.infer<typeof inboxPage>;

const itemState = z.object({
  status: z.enum(["pending", "settled", "superseded", "unavailable"]),
  settlement: z.object({ decision: z.string(), decided_by: z.object({ subject: z.string() }).nullable() }).nullable(),
});
export type InboxItemState = z.infer<typeof itemState>;

const reviewNeeds = z.object({ required: z.boolean(), purpose: z.string().nullable() });
export type ReviewNeeds = z.infer<typeof reviewNeeds>;

const review = z.object({
  status: z.enum(["permitted", "redacted", "unavailable"]),
  guidance: z.string(),
  calls: z.array(
    z.object({
      tool_call_id: z.string(),
      tool_name: z.string(),
      on_grant: onGrant,
      planned_runs: z.array(plannedRun.omit({ reason: true })).optional(),
    }),
  ),
  fields: z.array(z.object({ label: z.string(), text: z.string() })),
  long_fields: z.array(z.object({ key: z.string(), label: z.string(), characters: z.number() })),
  // Names exactly what was shown. A decision carries it back as it came.
  reference: z.record(z.string(), z.unknown()).nullable(),
});
export type Review = z.infer<typeof review>;

export type Decision = {
  decision: "approve" | "deny" | "answer";
  reason?: string;
  answer?: string;
  review_reference?: Review["reference"];
};

export function inboxApi(request: Requester) {
  const at = (id: string) => `resources/inbox/${encodeURIComponent(id)}`;
  const reviewAt = (session: string) => `resources/sessions/${encodeURIComponent(session)}/human-review`;
  return {
    /** A page with something on it, unless nothing is left: Cayu may answer an empty page and a cursor. */
    list: async (cursor: string | null, signal?: AbortSignal): Promise<InboxPage> => {
      const issues: InboxPage["issues"] = [];
      for (;;) {
        const page: InboxPage = await request("resources/inbox", { query: { limit: 50, cursor }, signal, schema: inboxPage });
        issues.push(...page.issues);
        if (page.items.length > 0 || page.next_cursor === null) return { ...page, issues };
        cursor = page.next_cursor;
      }
    },
    item: (id: string, signal?: AbortSignal) => request(at(id), { signal, schema: itemState }),
    settle: (id: string, body: Decision) => request(`${at(id)}/settle`, { method: "POST", body, schema: z.object({ item: itemState }) }),
    reviewNeeds: (signal?: AbortSignal) => request("inbox-review", { signal, schema: reviewNeeds }),
    review: (session: string, purpose: string) => request(reviewAt(session), { query: { purpose }, schema: review }),
    longField: (session: string, reference: Review["reference"], key: string) =>
      request(`${reviewAt(session)}/long-field`, {
        method: "POST",
        body: { review_reference: reference, key },
        schema: z.object({ text: z.string().nullable() }),
        // A read sent as POST: it changes nothing.
        read: true,
      }),
  };
}
export type InboxApi = ReturnType<typeof inboxApi>;
