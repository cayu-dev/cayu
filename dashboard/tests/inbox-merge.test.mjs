import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import {
  mergedNoteState,
  mergeOutOfDate,
  mergeSummary,
  notesFor,
} from "../src/parts/inbox/inbox-merge.ts"

const note = {
  entry_id: "fees",
  revision: 2,
  kept: "archives",
  changed: false,
  withheld: false,
  current_revision: 2,
  status: "active",
  kind: "fact",
  title: "Fees",
  text: "The fee is 2%.",
}
const gone = {
  ...note,
  changed: true,
  current_revision: null,
  status: null,
  title: null,
  text: null,
}

test("a note says what a keep does to it", () => {
  assert.equal(mergedNoteState(note, [note]), "Keep archives it")
  const cited = { ...note, kept: "leaves" }
  assert.equal(mergedNoteState(cited, [note, cited]), "Keep leaves it as it is")
  assert.equal(mergedNoteState(note, [note, gone]), "unchanged")
})

test("a note that changed since says how it stands now", () => {
  const edited = { ...note, changed: true, current_revision: 3 }
  const archived = { ...note, changed: true, status: "archived" }
  assert.equal(mergedNoteState(edited, [edited]), "changed since: now revision 3, active")
  assert.equal(mergedNoteState(archived, [archived]), "changed since: now archived")
  assert.equal(mergedNoteState(gone, [gone]), "can't be read any more")
  const withheld = { ...gone, withheld: true }
  assert.match(mergedNoteState(withheld, [withheld]), /^changed since: you may not read it/)
  assert.match(mergeSummary([note, withheld]), /can only be dropped/)
})

test("notes read before one of them changed don't stand beside an item that says so", () => {
  const edited = { ...note, changed: true, current_revision: 3 }
  assert.deepEqual(notesFor([note], true), [note])
  assert.equal(notesFor([note], false), null)
  // Notes newer than the item are shown: they say that it can only be dropped.
  for (const keepable of [true, false]) assert.deepEqual(notesFor([edited], keepable), [edited])
  assert.equal(notesFor(undefined, true), null)
})

test("a merge can be kept only while every note is the one that was merged", () => {
  assert.equal(mergeOutOfDate([note, note]), false)
  assert.match(mergeSummary([note]), /^Drop changes none/)
  for (const other of [gone, { ...note, changed: true, current_revision: 3 }]) {
    assert.equal(mergeOutOfDate([note, other]), true)
    assert.match(mergeSummary([note, other]), /can only be dropped/)
  }
})
