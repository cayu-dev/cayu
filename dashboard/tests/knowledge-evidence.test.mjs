import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import {
  citedEntry,
  confidenceText,
  evidenceByRole,
  evidenceKind,
  evidenceSource,
} from "../src/parts/knowledge/evidence.ts"

const item = (role, fields = {}) => ({
  role,
  source_type: "file",
  source_id: null,
  source_uri: "repo://prices.md",
  source_revision: null,
  disposition: "live",
  created_at: "2026-01-01T00:00:00+00:00",
  ...fields,
})
const cited = item("contradicting", {
  source_type: "knowledge_revision",
  source_id: "fees",
  source_uri: null,
  source_revision: "3",
})

test("what contradicts an entry comes first, and a role without evidence is left out", () => {
  const groups = evidenceByRole([item("origin"), cited, item("contradicting")])
  assert.deepEqual(
    groups.map((group) => [group.title, group.items.length]),
    [
      ["Evidence against it", 2],
      ["Its origin", 1],
    ],
  )
  assert.equal(evidenceByRole([item("supporting")])[0].title, "Evidence for it")
  assert.deepEqual(evidenceByRole([]), [])
})

test("only evidence that names an entry is linked to one", () => {
  assert.equal(citedEntry(cited), "fees")
  assert.equal(citedEntry(item("supporting", { source_id: "fees" })), null)
})

test("an entry is called kept only when the server says it is", () => {
  assert.equal(evidenceKind({ ...cited, source_kept: true }), "kept entry")
  assert.equal(evidenceKind({ ...cited, source_kept: false }), "entry that isn't kept now")
  assert.equal(evidenceKind(item("origin", { source_type: "api_record" })), "api record")
})

test("a source is named with its version, and one the server withholds is not", () => {
  assert.equal(evidenceSource(cited), "fees, revision 3")
  assert.equal(evidenceSource(item("origin")), "repo://prices.md")
  assert.equal(evidenceSource(item("origin", { source_revision: "a1" })), "repo://prices.md (a1)")
  assert.equal(
    evidenceSource(item("origin", { source_type: "session", source_uri: null })),
    "a source not named here",
  )
})

test("a lowered confidence is shown with the one that was asked for", () => {
  assert.equal(confidenceText({ confidence: null }), null)
  assert.equal(confidenceText({ confidence: "0.90" }), "0.9")
  assert.equal(confidenceText({ confidence: "0", confidence_asked_for: null }), "0")
  assert.equal(
    confidenceText({ confidence: "0.3", confidence_asked_for: "0.9" }),
    "0.3, lowered by the evidence from 0.9",
  )
})
