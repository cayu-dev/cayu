import assert from "node:assert/strict"
import { test } from "vite-plus/test"
import { guardUnsentInput, sessionDraftStore } from "../src/lib/unsent-input.ts"

function fakeWindow() {
  const listeners = new Set()
  return {
    listeners,
    addEventListener: (type, listener) => {
      assert.equal(type, "beforeunload")
      listeners.add(listener)
    },
    removeEventListener: (type, listener) => {
      assert.equal(type, "beforeunload")
      listeners.delete(listener)
    },
    unload() {
      let prevented = false
      const event = {
        returnValue: undefined,
        preventDefault: () => {
          prevented = true
        },
      }
      for (const listener of listeners) listener(event)
      return prevented
    },
  }
}

test("unsent input asks before the page unloads, as a sign-in reload does", () => {
  const target = fakeWindow()
  const release = guardUnsentInput(true, target)
  assert.equal(target.unload(), true)
  release()
  assert.equal(target.unload(), false)
  assert.equal(target.listeners.size, 0)
})

test("nothing unsent leaves the page free to reload", () => {
  const target = fakeWindow()
  guardUnsentInput(false, target)
  assert.equal(target.listeners.size, 0)
  assert.equal(target.unload(), false)
})

test("without a window the guard does nothing", () => {
  assert.doesNotThrow(() => guardUnsentInput(true, undefined)())
})

function fakeStorage() {
  const items = new Map()
  return {
    items,
    getItem: (key) => (items.has(key) ? items.get(key) : null),
    setItem: (key, value) => items.set(key, value),
    removeItem: (key) => items.delete(key),
  }
}

test("a draft is kept under the host's prefix until it is cleared", () => {
  const storage = fakeStorage()
  const drafts = sessionDraftStore("cayu.inbox-draft:/api:", storage)
  assert.equal(drafts.read("inbox:i1:answer"), null)
  drafts.write("inbox:i1:answer", "yes, go ahead")
  assert.equal(storage.getItem("cayu.inbox-draft:/api:inbox:i1:answer"), "yes, go ahead")
  // A new page (after a sign-in reload) reads it back.
  assert.equal(
    sessionDraftStore("cayu.inbox-draft:/api:", storage).read("inbox:i1:answer"),
    "yes, go ahead",
  )
  drafts.write("inbox:i1:answer", null)
  assert.equal(storage.items.size, 0)
})

test("blocked storage keeps nothing and never throws", () => {
  const blocked = {
    getItem: () => {
      throw new Error("blocked")
    },
    setItem: () => {
      throw new Error("blocked")
    },
    removeItem: () => {
      throw new Error("blocked")
    },
  }
  const drafts = sessionDraftStore("p:", blocked)
  assert.doesNotThrow(() => drafts.write("k", "v"))
  assert.equal(drafts.read("k"), null)
})

test("protected review renders on its own, with no parts host", async () => {
  const { createElement } = await import("react")
  const { renderToStaticMarkup } = await import("react-dom/server")
  const { ProtectedReviewPart } = await import("../src/parts/protected-review.tsx")
  const html = renderToStaticMarkup(
    createElement(ProtectedReviewPart, {
      api: { inspect: async () => ({}), longField: async () => ({}) },
      purpose: "review",
      sessionId: "session-1",
      kind: "tool_approval",
      disabled: false,
      onDecision: async () => {},
    }),
  )
  assert.match(html, /Protected human review/)
})
