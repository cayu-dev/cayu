import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import {
  isKnowledgeChangedConflict,
  relianceNotes,
  withKnowledgeSeen,
} from "../src/parts/inbox/inbox-reliance.ts"

const none = { revisions: [], in_doubt: false, complete: true, incomplete_because: [] }
const withheld = { ...none, complete: false, incomplete_because: ["withheld"], withheld: true }

test("only a complete, wholly shown record says the call rests on no knowledge", () => {
  assert.deepEqual(relianceNotes(none), ["It rests on no kept knowledge."])
  assert.deepEqual(
    relianceNotes({ ...none, complete: false, incomplete_because: ["unreported_read"] }),
    ["No revisions were recorded.", "May be incomplete: unreported_read."],
  )
})

test("knowledge held back from this person is said, whether or not some is listed", () => {
  for (const revisions of [[], [{ entry_id: "fees", revision: 1 }]]) {
    const [note, ...rest] = relianceNotes({ ...withheld, revisions })
    assert.match(note, /isn't shown to you, and it may be in doubt/)
    assert.deepEqual(rest, [])
  }
  assert.equal(
    relianceNotes({ ...withheld, incomplete_because: ["withheld", "flags_unavailable"] })[1],
    "May be incomplete: flags_unavailable.",
  )
})

test("only the server's own refusal says the knowledge changed since the card showed it", () => {
  assert.equal(isKnowledgeChangedConflict({ status: 409, code: "knowledge_changed" }), true)
  for (const other of [
    null,
    "knowledge_changed",
    { status: 409, code: "conflict" },
    { status: 500, code: "knowledge_changed" },
  ])
    assert.equal(isKnowledgeChangedConflict(other), false)
})

test("only an approval names what was seen, and only when something was", () => {
  const retried = { decision: "approve", knowledge_seen: "old", profile_adoption: {} }
  assert.deepEqual(withKnowledgeSeen(retried, "new"), { ...retried, knowledge_seen: "new" })
  assert.deepEqual(withKnowledgeSeen({ decision: "approve" }, undefined), { decision: "approve" })
  assert.deepEqual(withKnowledgeSeen({ decision: "deny" }, "new"), { decision: "deny" })
})
