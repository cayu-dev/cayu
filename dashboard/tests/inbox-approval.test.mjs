import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import { approvalMarks } from "../src/parts/inbox/inbox-approval.ts"

test("a taint-aware approval marks the external effect, the label and its source call", () => {
  const marks = approvalMarks({
    approval: {
      tool_effect: "external",
      policy: "taint_aware",
      matched_taint_labels: ["web"],
      taint_sources: [
        {
          tool_name: "web_fetch",
          event_id: "cayu_event_8",
          taint_labels: ["web"],
        },
        { tool_name: "read_inbox", event_id: null, taint_labels: ["email"] },
      ],
    },
  })
  assert.equal(marks.external, true)
  assert.deepEqual(marks.labels, ["web"])
  assert.equal(marks.policy, "Asked because untrusted content entered the session.")
  assert.deepEqual(marks.sources, [
    "web: added by web_fetch (event cayu_event_8)",
    "email: added by read_inbox (earlier in the same step)",
  ])
})

test("an approval floor marks the effect and no labels", () => {
  const marks = approvalMarks({
    approval: {
      tool_effect: "idempotent",
      policy: "approval_floor",
      matched_taint_labels: [],
      taint_sources: [],
    },
  })
  assert.equal(marks.external, false)
  assert.equal(marks.effect, "idempotent")
  assert.deepEqual(marks.labels, [])
  assert.deepEqual(marks.sources, [])
})

test("an item without approval context has no marks", () => {
  assert.equal(approvalMarks({ approval: null }), null)
  assert.equal(approvalMarks({}), null)
})
