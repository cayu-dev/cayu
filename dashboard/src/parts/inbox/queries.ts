/**
 * The Inbox's reads: one page of items at a time, refreshing the newest, and the exact
 * counts by kind. Both read the host's inbox client (../host), so the Developer dashboard
 * and an app that imports the Inbox share them.
 */
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useEffect, useMemo, useRef, useState } from "react"
import { useUnchangedBackoff } from "../backoff"
import { type InboxCountsQuery, type InboxHost, useInboxHost } from "../host"
import type { InboxQuery } from "../types"
import { inboxKeys } from "./keys"

/** Refuses a `role` the server would ignore: it would answer with everything that waits. */
export function requireRoleFilter(host: Pick<InboxHost, "roleFilter">, role?: string): void {
  if (role && !host.roleFilter) throw new Error("This server can't filter the Inbox by role.")
}

/**
 * One page of the Inbox. `poll` refreshes the newest page while it shows: every
 * `pollMs` (default 10 s) while it changes, backing off to a minute while it stays the
 * same, and on each change `api.watch` reports when the host passes it.
 */
export function useInbox(query: InboxQuery = {}, poll = true) {
  const host = useInboxHost().inbox
  const { api, pollMs = 10_000 } = host
  const client = useQueryClient()
  const backoff = useUnchangedBackoff(pollMs)
  const key = useMemo(
    () =>
      inboxKeys.list({
        session_id: query.session_id,
        agent_name: query.agent_name,
        q: query.q,
        kind: query.kind,
        role: query.role,
        limit: query.limit,
      }),
    [query.session_id, query.agent_name, query.q, query.kind, query.role, query.limit],
  )
  const identity = JSON.stringify(key)
  const [position, setPosition] = useState({
    identity,
    cursor: null as string | null,
    visited: [] as string[],
    number: 1,
  })
  const current =
    position.identity === identity ? position : { identity, cursor: null, visited: [], number: 1 }
  const result = useQuery({
    queryKey: [...key, current.cursor],
    queryFn: async ({ signal }) => {
      requireRoleFilter(host, query.role)
      return api.list({ limit: 50, ...query, cursor: current.cursor }, signal)
    },
    retry: false,
    refetchInterval: (query) => (poll && current.cursor === null ? backoff(query) : false),
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
  const page = result.data
  const next = page?.next_cursor
  const cycleError =
    next && current.visited.includes(next)
      ? new Error("The Inbox source did not advance. Refresh the list.")
      : null
  const advance = () => {
    if (next && !cycleError && !result.isFetching)
      setPosition({
        identity,
        cursor: next,
        visited: [...current.visited, next],
        number: current.number + 1,
      })
  }
  const watching =
    poll && current.cursor === null && !!api.watch && (!query.role || !!host.roleFilter)
  const { session_id, agent_name, q, kind, role } = query
  useEffect(() => {
    if (!watching || !api.watch) return
    return api.watch(
      { session_id, agent_name, q, kind, role },
      () => void client.invalidateQueries({ queryKey: inboxKeys.all }),
    )
  }, [watching, api, client, session_id, agent_name, q, kind, role])
  const restarted = useRef<string | null>(null)
  useEffect(() => {
    if (
      (result.error as { status?: unknown } | null)?.status === 422 &&
      current.cursor &&
      restarted.current !== identity
    ) {
      restarted.current = identity
      setPosition({ identity, cursor: null, visited: [], number: 1 })
      void client.resetQueries({ queryKey: [...key, null], exact: true })
    }
  }, [result.error, current.cursor, identity, client, key])
  const refresh = async () => {
    await client.cancelQueries({ queryKey: key })
    setPosition({ identity, cursor: null, visited: [], number: 1 })
    await client.resetQueries({ queryKey: [...key, null], exact: true })
  }
  return {
    ...result,
    refetch: refresh,
    fetchNextPage: advance,
    isFetchingNextPage: result.isFetching,
    historical: current.cursor !== null,
    error: result.error ?? cycleError,
    isError: result.isError || !!cycleError,
    isSuccess: result.isSuccess && !cycleError,
    hasNextPage: !!next && !cycleError,
    data: page ? { ...page, issues: page.issues ?? [] } : undefined,
  }
}

/** How often the Inbox counts (the shell's badge) are read while they show. */
export const INBOX_COUNTS_POLL_MS = 60_000

/** Exact counts are separate from list pagination and may deliberately be unavailable. */
export function useInboxCounts(query: InboxCountsQuery = {}) {
  const host = useInboxHost().inbox
  const { api, enabled } = host
  return useQuery({
    enabled,
    queryKey: inboxKeys.counts(query),
    queryFn: async ({ signal }) => {
      requireRoleFilter(host, query.role)
      return api.counts(query, signal)
    },
    // The badge: once a minute (a 304 when the server sends an ETag), and on focus.
    refetchInterval: INBOX_COUNTS_POLL_MS,
    refetchOnWindowFocus: true,
  })
}
