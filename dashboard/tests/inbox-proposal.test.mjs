import assert from "node:assert/strict"
import { QueryClient, QueryObserver } from "@tanstack/react-query"
import { test } from "vite-plus/test"
import { noLongerWaits, proposalQuery } from "../src/parts/inbox/inbox-proposal.ts"
import { inboxKeys, refreshAfterChange } from "../src/parts/inbox/keys.ts"

const item = {
  id: "i1",
  kind: "knowledge",
  decisions: ["keep", "drop"],
  knowledge: { entry_id: "k1", revision: 1 },
}
const settled = { part: "inbox", item: { id: "i1", status: "dropped" }, decision: "drop" }

/** An open card's read, answered by `answers.next`. */
function opened() {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 0, retry: false } } })
  const reads = []
  const answers = { next: async () => ({ revision: 1, merges: [] }) }
  const read = (entryId) => {
    reads.push(entryId)
    return answers.next()
  }
  const observer = new QueryObserver(client, proposalQuery(item, read, false))
  const close = observer.subscribe(() => {})
  const show = (shown, settling = false) =>
    observer.setOptions(proposalQuery(shown, read, settling))
  const idle = async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
    while (client.isFetching()) await new Promise((resolve) => setTimeout(resolve, 0))
  }
  return { client, reads, answers, observer, close, show, idle }
}

test("a decided proposal isn't read again, and what was read stays", async () => {
  const card = opened()
  await card.idle()
  assert.deepEqual(card.reads, ["k1"])
  // As the card does it: the Inbox is refreshed while the decision still counts as pending,
  // here by a host that refreshes everything besides.
  card.show(item, true)
  const host = { onSettled: () => card.client.invalidateQueries() }
  await refreshAfterChange(card.client, host, settled)
  await card.idle()
  assert.deepEqual(card.reads, ["k1"])
  assert.equal(card.observer.getCurrentResult().data.revision, 1)
  card.close()
})

test("another item's decision or the Inbox's watch doesn't read an open proposal again", async () => {
  const card = opened()
  await card.idle()
  await refreshAfterChange(card.client, {}, settled)
  await card.client.invalidateQueries({ queryKey: inboxKeys.all })
  await card.idle()
  assert.deepEqual(card.reads, ["k1"])
  card.close()
})

test("a merge that still waits is read again when a note of it changed", async () => {
  const card = opened()
  await card.idle()
  card.answers.next = async () => ({ revision: 1, merges: [{ changed: true }] })
  card.show({ ...item, decisions: ["drop"] })
  await card.idle()
  assert.deepEqual(card.reads, ["k1", "k1"])
  assert.equal(card.observer.getCurrentResult().data.merges[0].changed, true)
  card.close()
})

test("a decision that failed reads the proposal again, and one that is gone says so", async () => {
  for (const status of [404, 409]) {
    const card = opened()
    await card.idle()
    card.show(item, true)
    card.answers.next = async () => {
      throw Object.assign(new Error("gone"), { status })
    }
    // Decided in another tab, expired, or closed by the store.
    card.show(item, false)
    await card.idle()
    assert.deepEqual(card.reads, ["k1", "k1"])
    assert.equal(noLongerWaits(card.observer.getCurrentResult().error), true)
    card.close()
  }
  for (const error of [null, undefined, new Error("offline"), { status: 500 }, { status: 403 }])
    assert.equal(noLongerWaits(error), false)
})
