import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import { approvalMarks, decidedCalls } from "../src/parts/inbox/inbox-approval.ts"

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

test("an approval lists every call its decision settles", () => {
  const approval = {
    tool_effect: "external",
    policy: null,
    matched_taint_labels: [],
    taint_sources: [],
  }
  const asked = { tool_name: "send_letter", on_grant: "eligible", reason: "Needs a person." }
  assert.equal(decidedCalls({ approval: { ...approval, calls: [asked] } }), null)
  // Alone, but approving doesn't run it: that is said.
  const stuck = { tool_name: null, on_grant: "withheld", reason: null }
  assert.equal(decidedCalls({ approval: { ...approval, calls: [stuck] } }).length, 1)
  assert.deepEqual(
    decidedCalls({
      approval: {
        ...approval,
        calls: [
          asked,
          { tool_name: "delete_letter", on_grant: "denied", reason: null },
          { tool_name: null, on_grant: "withheld", reason: null },
        ],
      },
    }),
    [
      {
        position: 1,
        name: "send_letter",
        outcome: "runs if you approve",
        reason: "Needs a person.",
        runs: [],
      },
      {
        position: 2,
        name: "delete_letter",
        outcome: "denied by the policy, doesn't run",
        reason: null,
        runs: [],
      },
      {
        position: 3,
        name: "An unnamed call",
        outcome: "can't run, since nothing allows it",
        reason: null,
        runs: [],
      },
    ],
  )
})

test("a single call is listed when it plans runs in other places", () => {
  const planned_runs = [{ tool_name: "exec", place: "copy", needs_approval: true, reason: null }]
  const calls = [{ tool_name: "build", on_grant: "eligible", reason: null, planned_runs }]
  const [call] = decidedCalls({ approval: { calls } })
  assert.deepEqual(call.runs, [{ name: "exec", place: "copy", reason: null }])
})

test("one call is said only when a source says so and none disagrees", () => {
  const one = { tool_name: "send", on_grant: "eligible", reason: null }
  const three = [one, { ...one, tool_name: "publish" }, { ...one, tool_name: "archive" }]
  const [absent, unread, reviewedOne, reviewedThree] = [
    undefined,
    { calls: 0 },
    { calls: 1 },
    { calls: 3 },
  ]
  // What the card says for each review: nothing more (null), "unknown", or how many calls.
  const table = [
    [[one], [null, null, null, "unknown"]],
    [three, [3, 3, "unknown", 3]],
    ...[undefined, null, []].map((calls) => [calls, ["unknown", "unknown", null, "unknown"]]),
  ]
  const said = (item) => {
    const calls = decidedCalls(item)
    return Array.isArray(calls) ? calls.length : calls
  }
  for (const [calls, expected] of table) {
    const approval = { tool_effect: "external", calls }
    const reviews = [absent, unread, reviewedOne, reviewedThree]
    assert.deepEqual(
      reviews.map((review) => said({ approval, review })),
      expected,
      JSON.stringify(calls),
    )
  }
  for (const approval of [undefined, null]) {
    assert.equal(said({ approval }), "unknown")
    assert.equal(said({ approval, review: unread }), "unknown")
    assert.equal(said({ approval, review: reviewedOne }), null)
    assert.equal(said({ approval, review: reviewedThree }), "unknown")
  }
})

test("a question lists the calls its answer lets go on", () => {
  const asks = { tool_name: "ask_user", on_grant: "eligible", reason: null }
  const refused = { tool_name: "delete_letter", on_grant: "denied", reason: null }
  assert.equal(decidedCalls({ kind: "question", question_calls: [asks] }), null)
  assert.equal(decidedCalls({ kind: "question" }), "unknown")
  assert.deepEqual(
    decidedCalls({ kind: "question", question_calls: [asks, refused] }).map((call) => call.outcome),
    ["goes on when you answer", "denied by the policy, doesn't run"],
  )
})
