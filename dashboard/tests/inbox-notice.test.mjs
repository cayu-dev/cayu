import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import { noticeLines } from "../src/parts/inbox/inbox-notice.ts"

test("a notice card shows its title, and its text when it has one", () => {
  assert.deepEqual(noticeLines({ title: "Nightly scans are failing", detail: "disk full" }), [
    "Nightly scans are failing",
    "disk full",
  ])
  assert.deepEqual(noticeLines({ title: "Quota nearly used", detail: null }), ["Quota nearly used"])
})
