import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import { relianceNotes } from "../src/parts/inbox/inbox-reliance.ts"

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
