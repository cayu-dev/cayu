/*
 * Keeping a person's unsent input when the page is about to unload. The dashboard reloads the
 * page to renew a lapsed proxy sign-in (`sign-in-renewal.ts`), and a background poll can be what
 * starts it. While a part holds text the person hasn't sent, the browser asks before leaving; if
 * they stay, the reload is cancelled and the request's own sign-in error shows instead, with the
 * text still in the form. Parts reach this through the host's `holdUnsentInput` (for text they
 * must not store) and `drafts` (`sessionDraftStore`, for everything else).
 */

/** The part of `window` the guard uses. */
export type UnloadTarget = {
  addEventListener(type: "beforeunload", listener: (event: BeforeUnloadEvent) => void): void
  removeEventListener(type: "beforeunload", listener: (event: BeforeUnloadEvent) => void): void
}

function windowTarget(): UnloadTarget | undefined {
  const target = (globalThis as { window?: Partial<UnloadTarget> }).window
  return typeof target?.addEventListener === "function" ? (target as UnloadTarget) : undefined
}

/**
 * Asks the browser to confirm leaving the page while `unsent` is true. Returns the function that
 * removes the guard; it does nothing when there is no unsent input or no window.
 */
export function guardUnsentInput(
  unsent: boolean,
  target: UnloadTarget | undefined = windowTarget(),
): () => void {
  if (!unsent || target === undefined) return () => {}
  const listener = (event: BeforeUnloadEvent) => {
    event.preventDefault()
    // Older browsers ask only when `returnValue` is set.
    event.returnValue = ""
  }
  target.addEventListener("beforeunload", listener)
  return () => target.removeEventListener("beforeunload", listener)
}

/** The part of `sessionStorage` the draft store uses. */
export type DraftStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">

function sessionDrafts(): DraftStorage | undefined {
  try {
    return (globalThis as { window?: { sessionStorage?: DraftStorage } }).window?.sessionStorage
  } catch {
    // Reading it throws where the browser blocks storage.
    return undefined
  }
}

/**
 * Drafts a part keeps until they're sent, in this tab's `sessionStorage` under `prefix`, so they
 * survive a reload and a sign-in gate unmounting the page, and go when the tab closes. Storage
 * that is blocked or full keeps nothing; the field still works while the page stays.
 */
export function sessionDraftStore(
  prefix: string,
  storage: DraftStorage | undefined = sessionDrafts(),
) {
  return {
    read(key: string): string | null {
      try {
        return storage?.getItem(prefix + key) ?? null
      } catch {
        return null
      }
    },
    write(key: string, value: string | null): void {
      try {
        if (value === null) storage?.removeItem(prefix + key)
        else storage?.setItem(prefix + key, value)
      } catch {
        // Blocked or full: the draft lives only while the page stays.
      }
    },
  }
}
