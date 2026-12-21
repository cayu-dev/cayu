import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { test } from "vite-plus/test"
import { fileURLToPath } from "node:url"
import { rolldown } from "vite/rolldown"

const root = fileURLToPath(new URL("..", import.meta.url))
const builder = await rolldown({ cwd: root, input: "src/next/api/real.ts", platform: "node" })
const bundled = await builder.generate({ format: "esm", codeSplitting: false })
await builder.close()
globalThis.window = { __CAYU_DASHBOARD_CONFIG__: { apiBaseUrl: "/control/api" } }
const { realApi } = await import(
  `data:text/javascript;base64,${Buffer.from(bundled.output[0].code).toString("base64")}`
)

test("the dashboard reads one inbox item with what a waiting approval rests on", async () => {
  const original = globalThis.fetch
  const seen = []
  const controller = new AbortController()
  globalThis.fetch = async (url, init) => {
    seen.push({ url: String(url), signal: init?.signal })
    return new Response(
      JSON.stringify({ id: "a/1", kind: "approval", status: "pending", knowledge_relied_on: null }),
      { status: 200, headers: { "content-type": "application/json" } },
    )
  }
  try {
    const state = await realApi.inboxItem("a/1", controller.signal)
    assert.equal(state.id, "a/1")
    assert.equal(seen.length, 1)
    assert.match(seen[0].url, /\/control\/api\/inbox\/a%2F1$/)
    assert.equal(seen[0].signal, controller.signal)
  } finally {
    globalThis.fetch = original
  }
})

test("the dashboard's own parts host gives the Inbox its single-item read", () => {
  // Without it the approval card has no "Knowledge it rests on" section.
  const host = readFileSync(`${root}/src/next/app/parts-host.tsx`, "utf8")
  assert.match(host, /item: \(id, signal\) => api\.inboxItem\(id, signal\)/)
})

test("an open approval card reads what it rests on again as the Inbox polls", () => {
  // The list never carries it, so a doubt raised while the card is open reaches it only by
  // reading the item again: on the Inbox's cadence, and afresh on each reopening.
  const card = readFileSync(`${root}/src/parts/inbox/inbox-card.tsx`, "utf8")
  const query = card.slice(card.indexOf("queryKey: inboxKeys.item(item.id)"))
  const options = query.slice(0, query.indexOf("retry:"))
  assert.match(options, /staleTime: 0/)
  assert.match(options, /refetchInterval: pollMs/)
})
