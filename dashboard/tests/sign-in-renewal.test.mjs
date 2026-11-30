import assert from "node:assert/strict"
import { test } from "vite-plus/test"

/**
 * The browser tab the dashboard runs in. A reload unloads it (its `pagehide` listeners run)
 * and starts a new page. With `storageBlocked`, reading `sessionStorage` throws, as it does
 * where the browser blocks storage.
 */
const tab = { reloads: 0, stored: new Map(), listeners: new Set(), storageBlocked: false }
const storage = {
  getItem: (key) => (tab.stored.has(key) ? tab.stored.get(key) : null),
  setItem: (key, value) => tab.stored.set(key, String(value)),
  removeItem: (key) => tab.stored.delete(key),
}
function newLocation() {
  return {
    href: "https://agent.example/cayu/sessions#latest",
    assign: () => assert.fail("assigning the same URL doesn't load a page with a fragment"),
    reload() {
      tab.reloads += 1
      for (const listener of tab.listeners) listener()
      tab.listeners.clear()
      globalThis.window.location = newLocation()
    },
  }
}
globalThis.window = {
  __CAYU_DASHBOARD_CONFIG__: { apiBaseUrl: "/cayu/api" },
  location: newLocation(),
  get sessionStorage() {
    if (tab.storageBlocked) throw new DOMException("The operation is insecure.", "SecurityError")
    return storage
  },
  addEventListener: (type, listener) => type === "pagehide" && tab.listeners.add(listener),
  removeEventListener: (type, listener) => tab.listeners.delete(listener),
}
const api = await import("../src/lib/api.ts")
const { SIGN_IN_REQUIRED_HEADER } = await import("../src/lib/sign-in-renewal.ts")

function reset({ storageBlocked = false } = {}) {
  Object.assign(tab, { reloads: 0, storageBlocked })
  tab.stored.clear()
  tab.listeners.clear()
  globalThis.window.location = newLocation()
}

function answer(status, headers = {}) {
  return new Response(JSON.stringify({ detail: status === 200 ? {} : "Sign-in required." }), {
    status,
    headers: { "content-type": "application/json", ...headers },
  })
}

const marked = () => answer(401, { [SIGN_IN_REQUIRED_HEADER]: "required" })

async function withFetch(respond, run) {
  const original = globalThis.fetch
  globalThis.fetch = async () => respond()
  try {
    await run()
  } finally {
    globalThis.fetch = original
  }
}

test("a 401 the router marks reloads the page once until a signed-in answer", async () => {
  reset()
  await withFetch(marked, async () => {
    await assert.rejects(api.fetchDashboardIdentity(), (error) => error.status === 401)
    // Reloaded, not assigned: the URL has a fragment.
    assert.equal(tab.reloads, 1)
    // The reloaded page met the same answer: the request's own 401 is shown, with no reload.
    await assert.rejects(api.fetchDashboardIdentity(), (error) => error.status === 401)
    assert.equal(tab.reloads, 1)
  })
  await withFetch(
    () => answer(200),
    () => api.requestJson("/app"),
  )
  assert.equal(tab.stored.size, 0)
  await withFetch(marked, async () => {
    await assert.rejects(api.fetchDashboardIdentity(), (error) => error.status === 401)
  })
  assert.equal(tab.reloads, 2)
})

test("blocked storage neither fails a successful request nor reloads", async () => {
  reset({ storageBlocked: true })
  await withFetch(
    () => answer(200),
    () => api.requestJson("/app"),
  )
  await withFetch(marked, async () => {
    await assert.rejects(api.fetchDashboardIdentity(), (error) => error.status === 401)
  })
  assert.equal(tab.reloads, 0)
})

test("a 401 without the router's mark is only the request's error", async () => {
  reset()
  await withFetch(
    () => answer(401),
    async () => {
      await assert.rejects(api.fetchDashboardIdentity(), (error) => error.status === 401)
    },
  )
  assert.equal(tab.reloads, 0)
})
