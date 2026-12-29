import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { test } from "vite-plus/test"
import {
  activeDetailForCalls,
  approvalMarks,
  decidedCalls,
  hasUncheckedCalls,
  withDetailCalls,
} from "../src/parts/inbox/inbox-approval.ts"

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

test("profile-changed refused and unchecked outcomes are shown with guidance", () => {
  const approval = {
    tool_effect: "external",
    policy: null,
    matched_taint_labels: [],
    taint_sources: [],
  }
  assert.deepEqual(
    decidedCalls({
      approval: {
        ...approval,
        calls: [
          { tool_name: "read_mail", on_grant: "eligible", reason: null },
          { tool_name: "change_account", on_grant: "refused", reason: "Needs approval." },
        ],
      },
    }),
    [
      {
        position: 1,
        name: "read_mail",
        outcome: "runs if you approve",
        reason: null,
        runs: [],
      },
      {
        position: 2,
        name: "change_account",
        outcome: "approval would be refused; deny so the agent can ask again",
        reason: "Needs approval.",
        runs: [],
      },
    ],
  )
  assert.deepEqual(
    decidedCalls({
      approval: {
        ...approval,
        calls: [{ tool_name: "read_mail", on_grant: "unchecked", reason: null }],
      },
    }),
    [
      {
        position: 1,
        name: "read_mail",
        outcome: "checked when opened",
        reason: null,
        runs: [],
      },
    ],
  )
  assert.deepEqual(
    decidedCalls({
      kind: "question",
      question_calls: [
        { tool_name: "ask_user", on_grant: "eligible", reason: null },
        { tool_name: "change_account", on_grant: "refused", reason: "Policy refuses it." },
      ],
    }).map((call) => call.outcome),
    ["goes on when you answer", "would be refused under current policy"],
  )
})

test("detail reads replace unchecked list outcomes for approvals and questions", () => {
  const approval = {
    tool_effect: "external",
    policy: null,
    matched_taint_labels: [],
    taint_sources: [],
    calls: [
      { tool_name: "read_mail", on_grant: "unchecked", reason: null },
      { tool_name: "change_account", on_grant: "unchecked", reason: null },
    ],
  }
  const listedApproval = {
    id: "approval:1",
    kind: "approval",
    approval,
  }
  assert.equal(hasUncheckedCalls(listedApproval), true)
  const revalidatedApproval = withDetailCalls(listedApproval, {
    id: "approval:1",
    kind: "approval",
    status: "pending",
    item: {
      ...listedApproval,
      approval: {
        ...approval,
        calls: [
          { tool_name: "read_mail", on_grant: "eligible", reason: null },
          { tool_name: "change_account", on_grant: "refused", reason: "Needs approval." },
        ],
      },
    },
  })
  assert.equal(hasUncheckedCalls(revalidatedApproval), false)
  assert.deepEqual(
    decidedCalls(revalidatedApproval).map((call) => [call.name, call.outcome, call.reason]),
    [
      ["read_mail", "runs if you approve", null],
      [
        "change_account",
        "approval would be refused; deny so the agent can ask again",
        "Needs approval.",
      ],
    ],
  )

  // Non-pending or mismatched detail states are ignored.
  assert.equal(
    withDetailCalls(listedApproval, {
      id: "approval:1",
      kind: "approval",
      status: "settled",
      item: null,
    }),
    listedApproval,
  )
  assert.equal(
    withDetailCalls(listedApproval, {
      id: "approval:other",
      kind: "approval",
      status: "pending",
      item: { ...listedApproval, id: "approval:other" },
    }),
    listedApproval,
  )

  const listedQuestion = {
    id: "question:1",
    kind: "question",
    question_calls: [
      { tool_name: "ask_user", on_grant: "unchecked", reason: null },
      { tool_name: "change_account", on_grant: "unchecked", reason: null },
    ],
  }
  assert.equal(hasUncheckedCalls(listedQuestion), true)
  const revalidatedQuestion = withDetailCalls(listedQuestion, {
    id: "question:1",
    kind: "question",
    status: "pending",
    item: {
      ...listedQuestion,
      question_calls: [
        { tool_name: "ask_user", on_grant: "eligible", reason: null },
        { tool_name: "change_account", on_grant: "refused", reason: "Policy refuses it." },
      ],
    },
  })
  assert.equal(hasUncheckedCalls(revalidatedQuestion), false)
  assert.deepEqual(
    decidedCalls(revalidatedQuestion).map((call) => [call.name, call.outcome, call.reason]),
    [
      ["ask_user", "goes on when you answer", null],
      ["change_account", "would be refused under current policy", "Policy refuses it."],
    ],
  )
})

test("stale cached detail never overrides a newer unchecked listing", () => {
  const approvalBase = {
    tool_effect: "external",
    policy: null,
    matched_taint_labels: [],
    taint_sources: [],
  }
  const beforeRedeploy = {
    id: "approval:1",
    kind: "approval",
    approval: {
      ...approvalBase,
      calls: [{ tool_name: "change_account", on_grant: "eligible", reason: null }],
    },
  }
  const afterRedeploy = {
    id: "approval:1",
    kind: "approval",
    approval: {
      ...approvalBase,
      calls: [{ tool_name: "change_account", on_grant: "unchecked", reason: null }],
    },
  }
  const cachedEligible = {
    id: "approval:1",
    kind: "approval",
    status: "pending",
    item: beforeRedeploy,
  }
  const freshRefused = {
    id: "approval:1",
    kind: "approval",
    status: "pending",
    item: {
      ...afterRedeploy,
      approval: {
        ...approvalBase,
        calls: [{ tool_name: "change_account", on_grant: "refused", reason: "Policy refuses it." }],
      },
    },
  }

  // Closed knowledge section: stale cached detail from before redeploy is ignored.
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: false,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 1000,
      reliedBaseUpdatedAt: null,
      checked: null,
    }),
    null,
  )

  // Reopening knowledge section: pre-open cached detail (dataUpdatedAt === base) is still ignored
  // until the fresh fetch lands with dataUpdatedAt > base.
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: true,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 1000,
      reliedBaseUpdatedAt: 1000,
      checked: null,
    }),
    null,
  )
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: true,
      reliedData: freshRefused,
      reliedDataUpdatedAt: 2000,
      reliedBaseUpdatedAt: 1000,
      checked: null,
    }),
    freshRefused,
  )

  // Explicit check applies to its listing reference, and is discarded once a newer listing arrives.
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: false,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 1000,
      reliedBaseUpdatedAt: null,
      checked: { forItem: beforeRedeploy, state: cachedEligible, updatedAt: 1500 },
    }),
    null,
  )
  const revalidated = withDetailCalls(
    afterRedeploy,
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: false,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 1000,
      reliedBaseUpdatedAt: null,
      checked: { forItem: afterRedeploy, state: freshRefused, updatedAt: 2500 },
    }),
  )
  assert.equal(hasUncheckedCalls(afterRedeploy), true)
  assert.equal(hasUncheckedCalls(revalidated), false)
  assert.equal(
    decidedCalls(revalidated)[0].outcome,
    "approval would be refused; deny so the agent can ask again",
  )

  // Explicit recheck while the knowledge section is open wins over an older open-section read,
  // and a strictly newer open-section poll later wins over that earlier recheck.
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: true,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 2000,
      reliedBaseUpdatedAt: 1000,
      checked: { forItem: afterRedeploy, state: freshRefused, updatedAt: 3000 },
    }),
    freshRefused,
  )
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: true,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 2000,
      reliedBaseUpdatedAt: 1000,
      checked: { forItem: afterRedeploy, state: freshRefused, updatedAt: 2000 },
    }),
    freshRefused,
  )
  assert.equal(
    activeDetailForCalls({
      item: afterRedeploy,
      reliedOpen: true,
      reliedData: cachedEligible,
      reliedDataUpdatedAt: 4000,
      reliedBaseUpdatedAt: 1000,
      checked: { forItem: afterRedeploy, state: freshRefused, updatedAt: 3000 },
    }),
    cachedEligible,
  )
})

test("inbox card revalidates unchecked calls via single-item reads and protected review separates question refusal text", () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const card = readFileSync(`${root}/src/parts/inbox/inbox-card.tsx`, "utf8")
  assert.match(card, /activeDetailForCalls\(/)
  assert.match(card, /withDetailCalls\(item,\s*activeDetail\)/)
  assert.match(card, /const listedUnchecked = hasUncheckedCalls\(item\)/)
  assert.match(card, /<DecidedCalls item=\{displayItem\} \/>/)
  assert.match(card, /Check calls/)
  assert.match(card, /Recheck calls/)

  const review = readFileSync(`${root}/src/parts/protected-review.tsx`, "utf8")
  assert.match(review, /kind === "tool_approval"/)
  assert.match(review, /refused \(deny so the agent can ask again\)/)
  assert.match(review, /refused \(would be refused under current policy\)/)
})
