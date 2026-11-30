// Behavior tests for the generated web app's sign-in renewal (its kit's sign-in.ts), which
// the app's requester and session store call on a 401.
// Run with: node --test tests/browser_client/*.test.mjs
import assert from "node:assert/strict"
import { test } from "node:test"

import {
  renewSignIn,
  SIGN_IN_REQUIRED_HEADER,
  signedIn,
  signInRequired,
} from "../../src/cayu/cli/templates/app_web/src/kit/shadcn/sign-in.ts"

/**
 * A browser tab: a reload unloads it (its `pagehide` listeners run) and starts a new page,
 * unless `unloads` is false, as when a `beforeunload` handler cancels it. With
 * `storageBlocked`, reading `sessionStorage` throws, as it does where the browser blocks it.
 */
function browserTab({ unloads = true, storageBlocked = false } = {}) {
  const stored = new Map()
  const listeners = new Set()
  const tab = { reloads: 0, stored }
  const storage = {
    getItem: (key) => (stored.has(key) ? stored.get(key) : null),
    setItem: (key, value) => stored.set(key, String(value)),
    removeItem: (key) => stored.delete(key),
  }
  const newLocation = () => ({
    href: "https://agent.example/app/inbox#open",
    assign: () => assert.fail("assigning the same URL doesn't load a page with a fragment"),
    reload() {
      tab.reloads += 1
      if (!unloads) return
      for (const listener of listeners) listener()
      listeners.clear()
      tab.page.location = newLocation()
    },
  })
  tab.page = {
    location: newLocation(),
    get sessionStorage() {
      if (storageBlocked) throw new DOMException("The operation is insecure.", "SecurityError")
      return storage
    },
    addEventListener: (type, listener) => type === "pagehide" && listeners.add(listener),
    removeEventListener: (type, listener) => listeners.delete(listener),
  }
  return tab
}

const answer = (status, headers = {}) => new Response(null, { status, headers })

test("only a 401 with the router's mark asks for a sign-in", () => {
  assert.equal(SIGN_IN_REQUIRED_HEADER, "X-Cayu-Sign-In")
  assert.equal(signInRequired(answer(401, { "X-Cayu-Sign-In": "required" })), true)
  assert.equal(signInRequired(answer(401, { "x-cayu-sign-in": " Required " })), true)
  assert.equal(signInRequired(answer(401)), false)
  assert.equal(signInRequired(answer(401, { "X-Cayu-Sign-In": "optional" })), false)
  assert.equal(signInRequired(answer(403, { "X-Cayu-Sign-In": "required" })), false)
})

test("a marked 401 reloads the page, once until a signed-in answer", () => {
  const tab = browserTab()

  assert.equal(renewSignIn(tab.page), true)
  // Reloaded, not assigned: the URL has a fragment.
  assert.equal(tab.reloads, 1)
  // The reloaded page met the same answer: the caller shows its sign-in-again page instead.
  assert.equal(renewSignIn(tab.page), false)
  assert.equal(tab.reloads, 1)

  signedIn(tab.page)
  assert.equal(renewSignIn(tab.page), true)
  assert.equal(tab.reloads, 2)
})

test("a reload that never unloads the page leaves no guard behind", () => {
  const tab = browserTab({ unloads: false })

  assert.equal(renewSignIn(tab.page), true)
  assert.equal(tab.stored.size, 0)
  // This page asked once; the next marked 401 shows the sign-in-again page.
  assert.equal(renewSignIn(tab.page), false)
  assert.equal(tab.reloads, 1)
})

test("a reload that throws is no reload", () => {
  const tab = browserTab()
  tab.page.location.reload = () => {
    throw new Error("navigation refused")
  }

  assert.equal(renewSignIn(tab.page), false)
  assert.equal(tab.stored.size, 0)
})

test("blocked storage, or no page, never reloads and never throws", () => {
  const tab = browserTab({ storageBlocked: true })

  assert.equal(renewSignIn(tab.page), false)
  assert.doesNotThrow(() => signedIn(tab.page))
  assert.equal(tab.reloads, 0)
  assert.equal(renewSignIn(undefined), false)
  signedIn(undefined)
})
