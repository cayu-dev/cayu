/*
 * Signing in again without a prompt. When the person's sign-in at a sign-in proxy in front of
 * the server has lapsed, a proxy that supports it answers a background request with its own 401
 * carrying `SIGN_IN_REQUIRED_HEADER`. Loading the page again goes through the proxy's
 * sign-in: it renews the session without asking, or shows its sign-in page when the person
 * has to sign in. Any other 401 is shown where the request was made, as before.
 */

/** Set by a sign-in proxy in front of the server on its own 401, to `required`, when
 * loading the page again signs the person in. */
export const SIGN_IN_REQUIRED_HEADER = "X-Cayu-Sign-In"

/** In `sessionStorage` once a reload for sign-in has unloaded the page, until a signed-in
 * answer, so a proxy that keeps asking gets the request's own 401 instead of a reload loop.
 * `client.js` and the generated web app use the same key, so a page that uses several
 * reloads once. */
const RENEWING_KEY = "cayu.sign-in-renewal"

export type SignInBrowser = {
  location: { reload(): void }
  // Reading it throws where the browser blocks storage.
  readonly sessionStorage: Pick<Storage, "getItem" | "setItem" | "removeItem">
  addEventListener(type: "pagehide", listener: () => void, options: { once: true }): void
  removeEventListener(type: "pagehide", listener: () => void): void
}

function browser(): SignInBrowser | undefined {
  // Only the window itself: its `sessionStorage` is read inside a try, since that throws where
  // the browser blocks storage.
  const target = (globalThis as { window?: Partial<SignInBrowser> }).window
  return target?.location && typeof target.addEventListener === "function"
    ? (target as SignInBrowser)
    : undefined
}

// The pages that already asked for a reload, by their location: a reload a `beforeunload`
// handler cancelled is asked for once, and the next marked 401 is only the request's error.
const asked = new WeakSet<object>()

/** Whether `response` is the sign-in proxy's 401 that a page load answers. */
export function signInRequired(response: { status: number; headers: Headers }): boolean {
  return (
    response.status === 401 &&
    response.headers.get(SIGN_IN_REQUIRED_HEADER)?.trim().toLowerCase() === "required"
  )
}

/**
 * Loads the page again so the sign-in proxy signs the person in, and says whether it asked
 * to. It doesn't when a reload for sign-in already unloaded this tab since the last signed-in
 * answer, when this page already asked, or when it can't remember the reload in
 * `sessionStorage`; the caller's 401 then stands. The guard is written only
 * when the page actually unloads (`pagehide`), so a reload that never happens can't hold back
 * a later page's 401.
 */
export function renewSignIn(target: SignInBrowser | undefined = browser()): boolean {
  if (target === undefined || asked.has(target.location)) return false
  let storage: SignInBrowser["sessionStorage"]
  try {
    storage = target.sessionStorage
    if (storage.getItem(RENEWING_KEY) !== null) return false
  } catch {
    return false
  }
  const remember = () => {
    try {
      storage.setItem(RENEWING_KEY, "1")
    } catch {
      // Storage was readable a moment ago; nothing better to do while unloading.
    }
  }
  target.addEventListener("pagehide", remember, { once: true })
  asked.add(target.location)
  try {
    // `reload`, not assigning the same URL: with a fragment that wouldn't load the page.
    target.location.reload()
  } catch {
    target.removeEventListener("pagehide", remember)
    return false
  }
  return true
}

/** A signed-in answer arrived: a later lapsed sign-in may load the page again. */
export function signedIn(target: SignInBrowser | undefined = browser()): void {
  if (target === undefined) return
  asked.delete(target.location)
  try {
    target.sessionStorage.removeItem(RENEWING_KEY)
  } catch {
    // Nothing was remembered either.
  }
}
