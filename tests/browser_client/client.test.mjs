// Behavior tests for the browser client served by mount_cayu at {path}/client.js.
// Run with: node --test tests/browser_client/*.test.mjs
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { afterEach, beforeEach, mock, test } from "node:test"

import {
  CayuClientError,
  CLIENT_VERSION,
  CONTRACT_VERSION,
  connect,
} from "../../src/cayu/server/browser_client/client.js"

const API = "http://cayu.test/cayu/api"
const START = 1_000_000

class FakeDocument extends EventTarget {
  hidden = false

  setHidden(hidden) {
    this.hidden = hidden
    this.dispatchEvent(new Event("visibilitychange"))
  }
}

function enabled() {
  return { configured: true, read: { enabled: true, unavailable_reason: null } }
}

// Mirrors the session follow contract advertised by the server.
function sessionFollowContract(pathTemplate = "/cayu/api/sessions/{session_id}/events/stream") {
  return {
    method: "GET",
    path_template: pathTemplate,
    event_id_format: "session_id:cayu_event_<sequence>",
    start_query_param: "after_sequence",
    resume_header: "Last-Event-ID",
    unknown_event_marker_behavior: "reject",
    filter_query_params: ["event_type", "exclude_event_type", "interaction_id"],
    event_data_schema: "SseEventEnvelope",
    end_event_name: "end",
    end_data_schema: "SseSessionFollowEndEnvelope",
    terminal_behavior: "end_after_terminal_event",
    limit_exceeded_status: 429,
  }
}

function makeContract({
  stream = false,
  follow = sessionFollowContract(),
  usage = true,
  inbox = true,
  inboxRoleFilter = inbox,
  tasks = true,
  taskValueFilters = tasks,
  contractVersion = CONTRACT_VERSION,
  clientVersion = CLIENT_VERSION,
} = {}) {
  const sse = { content_type: "text/event-stream" }
  const surfaces = {
    usage: usage
      ? enabled()
      : { configured: false, read: { enabled: false, unavailable_reason: "not_configured" } },
  }
  if (inbox) surfaces.inbox = enabled()
  if (inboxRoleFilter) surfaces.inbox_role_filter = enabled()
  if (tasks) surfaces.tasks = enabled()
  if (taskValueFilters) surfaces.task_value_filters = enabled()
  if (stream) {
    sse.session_follow = follow
    surfaces.session_follow = enabled()
  }
  return {
    api_prefix: "/cayu/api",
    contract_version: contractVersion,
    sse,
    client: {
      module_url: "/cayu/client.js",
      types_url: "/cayu/client.d.ts",
      version: clientVersion,
      guide_topic: "app-ui",
    },
    capabilities: { surfaces },
  }
}

function record(sequence, type = "model.text.delta") {
  return {
    sequence,
    id: `event_${sequence}`,
    type,
    session_id: "s1",
    interaction_id: null,
    agent_name: "assistant",
    environment_name: null,
    workflow_name: null,
    tool_name: null,
    payload: {},
    timestamp: "2026-09-01T00:00:00+00:00",
  }
}

function json(body, { status = 200, headers = {} } = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  })
}

/** SSE response body following the session follow stream frame format. */
class FakeStream {
  constructor(request) {
    this.request = request
    this.aborted = false
    this.closed = false
    const encoder = new TextEncoder()
    this.body = new ReadableStream({
      start: (controller) => {
        this.push = (text) => this.pushBytes(encoder.encode(text))
        this.pushBytes = (bytes) => {
          if (!this.closed && !this.aborted) controller.enqueue(bytes)
        }
        this.finish = () => {
          if (this.closed || this.aborted) return
          this.closed = true
          controller.close()
        }
        request.init.signal?.addEventListener("abort", () => {
          if (this.closed) return
          this.aborted = true
          controller.error(new DOMException("The operation was aborted.", "AbortError"))
        })
      },
      cancel: () => {
        this.closed = true
      },
    })
  }

  event(sequence, type = "model.text.delta") {
    const { sequence: _sequence, ...envelope } = record(sequence, type)
    this.push(`id: s1:cayu_event_${sequence}\ndata: ${JSON.stringify(envelope)}\n\n`)
  }

  heartbeat() {
    this.push(": heartbeat\n\n")
  }

  end(status) {
    const data = { type: "session.follow.end", session_id: "s1", status }
    this.push(`event: end\ndata: ${JSON.stringify(data)}\n\n`)
    this.finish()
  }
}

class FakeServer {
  constructor(contract = makeContract()) {
    this.contract = contract
    this.requests = []
    this.overrides = []
    this.streams = []
    this.events = []
    this.status = "running"
    this.sessions = []
    this.usage = { session_id: "s1", total_tokens: "12" }
    this.usageEtag = '"usage-1"'
    // Inbox pages by cursor; the first page has the null cursor.
    this.inboxPages = new Map([[null, { items: [], issues: [], next_cursor: null }]])
    this.tasks = []
  }

  /** Answer the next request whose path ends with `suffix` with `respond()`. */
  once(suffix, respond) {
    this.overrides.push({ suffix, respond })
  }

  fetch = async (input, init = {}) => {
    const url = new URL(String(input))
    const request = { url, path: url.pathname, query: url.searchParams, init, at: Date.now() }
    request.headers = new Headers(init.headers)
    this.requests.push(request)
    if (init.signal?.aborted) throw new DOMException("The operation was aborted.", "AbortError")
    const override = this.overrides.findIndex((item) => request.path.endsWith(item.suffix))
    if (override !== -1) {
      const [item] = this.overrides.splice(override, 1)
      return item.respond(request)
    }
    const path = request.path.slice("/cayu/api".length)
    if (path === "/contract") return json(this.contract)
    if (path === "/sessions/s1") return json({ id: "s1", status: this.status })
    if (path === "/sessions/s1/events") return json(this.eventPage(request.query))
    if (path === "/sessions/s1/events/stream" || path === "/custom/s1/follow") {
      const stream = new FakeStream(request)
      this.streams.push(stream)
      return new Response(stream.body, { headers: { "content-type": "text/event-stream" } })
    }
    if (path === "/sessions/s1/usage") {
      if (request.headers.get("If-None-Match") === this.usageEtag) {
        return new Response(null, { status: 304, headers: { ETag: this.usageEtag } })
      }
      return json(this.usage, { headers: { ETag: this.usageEtag } })
    }
    if (path === "/inbox") {
      const page = this.inboxPages.get(request.query.get("cursor"))
      return page
        ? json({ has_more: page.next_cursor !== null, ...page })
        : json({}, { status: 422 })
    }
    if (path === "/tasks") {
      // Mirrors GET /api/tasks: one type, any of several statuses, input and metadata
      // key=value filters, and a weak ETag over the body.
      const type = request.query.get("type")
      const statuses = request.query.getAll("statuses")
      const valueFilters = ["input", "metadata"].flatMap((name) =>
        request.query.getAll(name).map((text) => {
          const at = text.indexOf("=")
          return [name, text.slice(0, at), text.slice(at + 1)]
        }),
      )
      const body = this.tasks.filter(
        (task) =>
          (type === null || task.type === type) &&
          (statuses.length === 0 || statuses.includes(task.status)) &&
          valueFilters.every(([name, key, value]) => String(task[name]?.[key]) === value),
      )
      const etag = `W/"${JSON.stringify(body.map((task) => [task.id, task.status, task.updated_at]))}"`
      if (request.headers.get("If-None-Match") === etag) {
        return new Response(null, { status: 304, headers: { ETag: etag } })
      }
      return json(body, { headers: { ETag: etag } })
    }
    if (path === "/sessions") {
      const status = request.query.get("status")
      return json({
        sessions: this.sessions.filter((session) => status === null || session.status === status),
        next_cursor: null,
        total_count: null,
      })
    }
    return json({ detail: "Not Found" }, { status: 404 })
  }

  eventPage(query) {
    const after = query.has("after_sequence") ? Number(query.get("after_sequence")) : null
    const limit = Number(query.get("limit") ?? 100)
    const excluded = query.get("exclude_event_type")
    const unseen = this.events.filter((event) => after === null || event.sequence > after)
    const matching = unseen.filter((event) => event.type !== excluded)
    const page = matching.slice(0, limit)
    const hasMore = matching.length > limit
    const scanned = hasMore
      ? page.at(-1).sequence
      : Math.max(after ?? 0, ...unseen.map((event) => event.sequence))
    return {
      session_id: "s1",
      events: page,
      order_by: "sequence_asc",
      next_sequence: page.at(-1)?.sequence ?? after,
      scan_through_sequence: after === null && unseen.length === 0 ? null : scanned,
      has_more: hasMore,
    }
  }

  requestsTo(suffix) {
    return this.requests.filter((request) => request.path.endsWith(suffix))
  }
}

async function flush() {
  for (let round = 0; round < 30; round += 1) {
    await new Promise((resolve) => setImmediate(resolve))
  }
}

async function advance(milliseconds, step = 250) {
  for (let elapsed = 0; elapsed < milliseconds; elapsed += step) {
    mock.timers.tick(Math.min(step, milliseconds - elapsed))
    await flush()
  }
}

async function assertQuiet(server, milliseconds = 10 * 60_000) {
  const count = server.requests.length
  await advance(milliseconds, 5_000)
  assert.equal(server.requests.length, count, "no request may follow")
}

let document

beforeEach(() => {
  mock.timers.enable({ apis: ["setTimeout", "Date"], now: START })
  mock.method(Math, "random", () => 0.5)
  document = new FakeDocument()
  globalThis.document = document
})

afterEach(() => {
  mock.timers.reset()
  mock.restoreAll()
  delete globalThis.document
})

test("connect reads the current server contract with same-origin credentials", async () => {
  // Read the server authority, not the client's own constant: mirroring the latter
  // in a fixture would let an obsolete client reject every real server unnoticed.
  const authority = readFileSync(
    new URL("../../src/cayu/_server_contract_version.py", import.meta.url),
    "utf8",
  )
  const serverVersion = authority.match(/^SERVER_CONTRACT_VERSION = "([^"\n]+)"/m)?.[1]
  assert.ok(serverVersion)
  const server = new FakeServer(makeContract({ contractVersion: serverVersion }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })

  assert.equal(server.requests.length, 1)
  assert.equal(server.requests[0].url.href, `${API}/contract`)
  assert.equal(server.requests[0].init.credentials, "same-origin")
  assert.equal(client.contract.contract_version, serverVersion)
  assert.equal(client.streamAvailable, false)
})

test("connect defaults to the API next to the module", async () => {
  const urls = []
  await connect({
    fetch: async (input) => {
      urls.push(String(input))
      return json(makeContract())
    },
  })

  assert.match(urls[0], /\/src\/cayu\/server\/browser_client\/api\/contract$/)
})

test("connect rejects a different contract or client version", async () => {
  for (const contract of [
    makeContract({ contractVersion: "999" }),
    makeContract({ clientVersion: "999" }),
  ]) {
    const server = new FakeServer(contract)
    await assert.rejects(
      connect({ apiBaseUrl: API, fetch: server.fetch }),
      (error) =>
        error instanceof CayuClientError && error.kind === "contract" && /v999/.test(error.message),
    )
  }
})

test("connect reports an authentication failure", async () => {
  const server = new FakeServer()
  server.once("/contract", () => json({ detail: "Not authenticated" }, { status: 401 }))

  await assert.rejects(
    connect({ apiBaseUrl: API, fetch: server.fetch }),
    (error) =>
      error.kind === "auth" && error.status === 401 && /Not authenticated/.test(error.message),
  )
})

/**
 * A browser tab on globalThis while `run` runs: `location`, `sessionStorage` and `pagehide`
 * listeners. A reload unloads the page (its `pagehide` listeners run) and starts a new one,
 * unless `unloads` is false, as when a `beforeunload` handler cancels it. With
 * `storageBlocked`, reading `sessionStorage` throws, as it does where the browser blocks it.
 */
async function inPage(run, { unloads = true, storageBlocked = false } = {}) {
  const names = ["location", "sessionStorage", "addEventListener", "removeEventListener"]
  const kept = names.map((name) => Object.getOwnPropertyDescriptor(globalThis, name))
  const stored = new Map()
  const listeners = new Set()
  const page = { href: "https://agent.example/#/sessions?tab=open", reloads: 0, stored }
  const newLocation = () => ({
    href: page.href,
    assign: () => assert.fail("assigning the same URL doesn't load a page with a fragment"),
    reload() {
      page.reloads += 1
      if (!unloads) return
      for (const listener of listeners) listener()
      listeners.clear()
      globalThis.location = newLocation()
    },
  })
  const storage = {
    getItem: (key) => (stored.has(key) ? stored.get(key) : null),
    setItem: (key, value) => stored.set(key, String(value)),
    removeItem: (key) => stored.delete(key),
  }
  const values = {
    location: { value: newLocation(), writable: true },
    sessionStorage: storageBlocked
      ? {
          get() {
            throw new DOMException("The operation is insecure.", "SecurityError")
          },
        }
      : { value: storage, writable: true },
    addEventListener: {
      value: (type, listener) => type === "pagehide" && listeners.add(listener),
      writable: true,
    },
    removeEventListener: {
      value: (type, listener) => listeners.delete(listener),
      writable: true,
    },
  }
  for (const name of names) {
    Object.defineProperty(globalThis, name, { ...values[name], configurable: true })
  }
  try {
    await run(page)
  } finally {
    names.forEach((name, index) => {
      if (kept[index]) Object.defineProperty(globalThis, name, kept[index])
      else delete globalThis[name]
    })
  }
}

const signInRequired = () =>
  json({ detail: "Sign-in required." }, { status: 401, headers: { "X-Cayu-Sign-In": "required" } })

test("a 401 the router marks reloads the page once until a signed-in answer", async () => {
  await inPage(async (page) => {
    const server = new FakeServer()
    server.once("/contract", signInRequired)
    await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), {
      kind: "auth",
      status: 401,
    })
    // Reloaded, not assigned: the URL has a fragment.
    assert.equal(page.reloads, 1)

    // The reloaded page met the same answer: no second reload, only the error.
    server.once("/contract", signInRequired)
    await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
    assert.equal(page.reloads, 1)

    // A signed-in answer lets a later lapse reload again.
    await connect({ apiBaseUrl: API, fetch: server.fetch })
    assert.equal(page.stored.size, 0)
    server.once("/contract", signInRequired)
    await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
    assert.equal(page.reloads, 2)
  })
})

test("a reload that never unloads the page leaves no guard behind", async () => {
  await inPage(
    async (page) => {
      const server = new FakeServer()
      server.once("/contract", signInRequired)
      await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
      assert.equal(page.reloads, 1)
      assert.equal(page.stored.size, 0)
      // This page asked once; another marked 401 is only the error.
      server.once("/contract", signInRequired)
      await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
      assert.equal(page.reloads, 1)
    },
    { unloads: false },
  )
})

test("blocked storage neither breaks requests nor reloads", async () => {
  await inPage(
    async (page) => {
      const server = new FakeServer()
      await connect({ apiBaseUrl: API, fetch: server.fetch })
      server.once("/contract", signInRequired)
      await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
      assert.equal(page.reloads, 0)
    },
    { storageBlocked: true },
  )
})

test("a 401 without the router's mark, or with renewSignIn off, doesn't reload", async () => {
  await inPage(async (page) => {
    const server = new FakeServer()
    server.once("/contract", () => json({ detail: "Not authenticated" }, { status: 401 }))
    await assert.rejects(connect({ apiBaseUrl: API, fetch: server.fetch }), { kind: "auth" })
    server.once("/contract", signInRequired)
    await assert.rejects(
      connect({ apiBaseUrl: API, fetch: server.fetch, renewSignIn: false }),
      { kind: "auth" },
    )
    assert.equal(page.reloads, 0)
  })
})

test("followSession streams events once, in order, and stops at the end frame", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const statuses = []
  const follow = client.followSession("s1", {
    excludeEventTypes: ["model.text.delta"],
    onEvent: (event) => seen.push(`${event.sequence}:${event.type}`),
    onStatus: (status) => statuses.push(status),
  })
  await flush()

  assert.deepEqual(
    server.requests.map((request) => request.path),
    ["/cayu/api/contract", "/cayu/api/sessions/s1", "/cayu/api/sessions/s1/events/stream"],
  )
  const [stream] = server.streams
  assert.equal(stream.request.headers.get("Last-Event-ID"), null)
  assert.equal(stream.request.query.get("after_sequence"), null)
  assert.equal(stream.request.query.get("exclude_event_type"), "model.text.delta")
  assert.equal(stream.request.headers.get("Accept"), "text/event-stream")
  stream.event(1, "session.started")
  stream.heartbeat()
  stream.event(2)
  stream.event(2)
  stream.event(3, "tool.completed")
  stream.event(4, "session.completed")
  stream.end("completed")

  assert.deepEqual(await follow.done, { reason: "terminal", status: "completed", lastSequence: 4 })
  assert.deepEqual(seen, ["1:session.started", "3:tool.completed", "4:session.completed"])
  assert.deepEqual(statuses, ["running", "completed"])
  assert.equal(follow.transport, "stream")
  await assertQuiet(server)
})

test("a hidden tab closes the stream, sends nothing, and resumes after the last sequence", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", { onEvent: (event) => seen.push(event.sequence) })
  await flush()
  server.streams[0].event(1, "session.started")
  server.streams[0].event(2)
  await flush()

  document.setHidden(true)
  await flush()
  assert.equal(server.streams[0].aborted, true)
  await assertQuiet(server, 5 * 60_000)

  document.setHidden(false)
  await flush()
  assert.equal(server.streams.length, 2)
  const resumed = server.streams[1]
  assert.equal(resumed.request.query.get("after_sequence"), "2")
  assert.equal(resumed.request.headers.get("Last-Event-ID"), null)
  resumed.event(2)
  resumed.event(3)
  resumed.event(4, "session.completed")
  resumed.end("completed")

  assert.equal((await follow.done).reason, "terminal")
  assert.deepEqual(seen, [1, 2, 3, 4])
  await assertQuiet(server)
})

test("followSession polls after_sequence when the stream is not advertised", async () => {
  const server = new FakeServer()
  server.events = [record(1, "session.started"), record(2), record(3, "tool.completed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", {
    excludeEventTypes: ["model.text.delta", "session.completed"],
    onEvent: (event) => seen.push(`${event.sequence}:${event.type}`),
  })
  await flush()

  const [first, ...rest] = server.requestsTo("/events")
  assert.equal(first.query.get("after_sequence"), null)
  // One non-lifecycle type is excluded on the server; lifecycle types never are.
  assert.equal(first.query.get("exclude_event_type"), "model.text.delta")
  assert.ok(rest.every((request) => request.query.get("after_sequence") === "3"))
  assert.deepEqual(seen, ["1:session.started", "3:tool.completed"])

  server.events.push(record(4), record(5, "session.completed"))
  server.status = "completed"
  await advance(2_000)

  assert.deepEqual(await follow.done, { reason: "terminal", status: "completed", lastSequence: 5 })
  assert.deepEqual(seen, ["1:session.started", "3:tool.completed"])
  assert.equal(follow.transport, "poll")
  await assertQuiet(server)
})

test("a terminal session drains its remaining events without opening a stream", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  server.status = "completed"
  server.events = [record(1, "session.started"), record(2), record(3, "session.completed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", {
    afterSequence: 1,
    onEvent: (event) => seen.push(event.sequence),
  })

  assert.deepEqual(await follow.done, { reason: "terminal", status: "completed", lastSequence: 3 })
  assert.deepEqual(seen, [2, 3])
  assert.equal(server.streams.length, 0)
  assert.equal(server.requestsTo("/events")[0].query.get("after_sequence"), "1")
  await assertQuiet(server)
})

test("polling sends nothing while hidden and resumes without a gap", async () => {
  const server = new FakeServer()
  server.events = [record(1, "session.started")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", { onEvent: (event) => seen.push(event.sequence) })
  await flush()
  assert.deepEqual(seen, [1])

  document.setHidden(true)
  server.events.push(record(2), record(3))
  await assertQuiet(server, 5 * 60_000)

  document.setHidden(false)
  await flush()
  const resumed = server.requestsTo("/events").at(-1)
  assert.equal(resumed.query.get("after_sequence"), "1")
  assert.deepEqual(seen, [1, 2, 3])

  follow.stop()
  assert.equal((await follow.done).reason, "aborted")
  await assertQuiet(server)
})

test("polling backs off while nothing changes and resets on new events", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const follow = client.followSession("s1")
  await advance(100_000, 100)

  const times = server.requestsTo("/events").map((request) => request.at)
  const gaps = times.slice(1).map((time, index) => time - times[index])
  assert.deepEqual(gaps.slice(0, 6), [2_000, 4_000, 8_000, 16_000, 30_000, 30_000])

  server.events.push(record(1, "tool.completed"))
  const before = server.requestsTo("/events").length
  await advance(30_000, 100)
  const after = server.requestsTo("/events").slice(before - 1)
  assert.equal(after[1].at - after[0].at <= 30_000, true)
  assert.equal(after[2].at - after[1].at, 2_000)
  follow.stop()
  await follow.done
})

test("retries honor Retry-After and otherwise back off exponentially", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/events", () =>
    json({ detail: "busy" }, { status: 503, headers: { "Retry-After": "7" } }),
  )
  server.once("/events", () => json({ detail: "busy" }, { status: 503 }))
  const follow = client.followSession("s1")
  await flush()
  assert.equal(server.requestsTo("/events").length, 1)

  await advance(6_900, 100)
  assert.equal(server.requestsTo("/events").length, 1)
  await advance(200, 100)
  assert.equal(server.requestsTo("/events").length, 2)
  // Second consecutive failure without Retry-After: 2 s (jitter is centered by the mock).
  await advance(1_800, 100)
  assert.equal(server.requestsTo("/events").length, 2)
  await advance(200, 100)
  assert.equal(server.requestsTo("/events").length, 3)
  assert.equal(follow.lastError.status, 503)
  follow.stop()
  await follow.done
})

test("an authentication failure stops following and reports why", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/events", () => json({ detail: "Session expired" }, { status: 401 }))
  const errors = []
  const follow = client.followSession("s1", { onError: (error) => errors.push(error) })

  await assert.rejects(
    follow.done,
    (error) => error.kind === "auth" && /Session expired/.test(error.message),
  )
  assert.equal(errors.length, 1)
  assert.equal(errors[0].status, 401)
  await assertQuiet(server)
})

test("an invalid response is a contract failure that stops following", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/events", () => json({ unexpected: true }))
  const follow = client.followSession("s1")

  await assert.rejects(follow.done, (error) => error.kind === "contract")
  await assertQuiet(server)
})

test("an advertised stream that is unavailable falls back to polling", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  server.events = [record(1, "tool.completed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/events/stream", () => json({ detail: "Not Found" }, { status: 404 }))
  const seen = []
  const follow = client.followSession("s1", { onEvent: (event) => seen.push(event.sequence) })
  await flush()

  assert.equal(server.requestsTo("/events/stream").length, 1)
  assert.deepEqual(seen, [1])
  await advance(10_000)
  assert.equal(server.requestsTo("/events/stream").length, 1)
  assert.equal(follow.transport, "poll")
  follow.stop()
  await follow.done
})

/** Serialize one event frame the way the follow stream does, with a chosen line ending. */
function eventFrame(sequence, type, newline, { name = null, payload = {} } = {}) {
  const { sequence: _sequence, ...envelope } = { ...record(sequence, type), payload }
  const lines = [`id: s1:cayu_event_${sequence}`]
  if (name !== null) lines.push(`event: ${name}`)
  lines.push(`data: ${JSON.stringify(envelope)}`)
  return lines.join(newline) + newline + newline
}

function endFrame(status, newline) {
  const data = JSON.stringify({ type: "session.follow.end", session_id: "s1", status })
  return `event: end${newline}data: ${data}${newline}${newline}`
}

/** Follow s1 over a stream whose body is delivered as exactly `chunks`, then closed. */
async function followChunks(chunks) {
  const server = new FakeServer(makeContract({ stream: true }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", { onEvent: (event) => seen.push(event) })
  await flush()
  const [stream] = server.streams
  for (const chunk of chunks) {
    if (typeof chunk === "string") stream.push(chunk)
    else stream.pushBytes(chunk)
    await flush()
  }
  stream.finish()
  await flush()
  // A parser regression can leave the follow reconnecting instead of ending;
  // stop it so the assertions fail rather than the test hanging.
  follow.stop()
  return { result: await follow.done, seen, server }
}

function splitAfter(text, marker) {
  const index = text.indexOf(marker)
  assert.notEqual(index, -1, marker)
  return [text.slice(0, index + marker.length), text.slice(index + marker.length)]
}

test("a CRLF split right after the event id line keeps the event", async () => {
  const body =
    eventFrame(1, "model.text.delta", "\r\n", { name: "model.text.delta" }) +
    endFrame("completed", "\r\n")
  const { result, seen } = await followChunks(splitAfter(body, "cayu_event_1\r"))

  assert.deepEqual(result, { reason: "terminal", status: "completed", lastSequence: 1 })
  assert.deepEqual(
    seen.map((event) => event.sequence),
    [1],
  )
})

test("CRLF splits after event, data, and blank-line CRs keep every event", async () => {
  const body =
    eventFrame(1, "tool.completed", "\r\n") +
    eventFrame(2, "tool.completed", "\r\n", { name: "tool.completed" }) +
    endFrame("completed", "\r\n")
  // Split between CR and LF after the first data line, after the second
  // event's `event:` line, and inside the blank line that ends the second event.
  const cuts = [
    body.indexOf("}\r\n") + 2,
    body.indexOf("event: tool.completed\r") + "event: tool.completed\r".length,
    body.indexOf("\r\n\r\n", body.indexOf("cayu_event_2")) + 3,
  ]
  const chunks = [0, ...cuts].map((cut, index) => body.slice(cut, cuts[index]))
  assert.ok(chunks.slice(0, -1).every((chunk) => chunk.endsWith("\r")))
  assert.ok(chunks.slice(1).every((chunk) => chunk.startsWith("\n")))
  const { result, seen } = await followChunks(chunks)

  assert.deepEqual(result, { reason: "terminal", status: "completed", lastSequence: 2 })
  assert.deepEqual(
    seen.map((event) => event.sequence),
    [1, 2],
  )
})

test("a stream delivered one byte at a time parses the same as one chunk", async () => {
  const payload = { text: "héllo — ✓ 😀", nested: { values: [1, 2, 3] } }
  for (const newline of ["\r\n", "\n", "\r"]) {
    const body =
      ": heartbeat" +
      newline +
      newline +
      eventFrame(1, "tool.completed", newline, { payload }) +
      eventFrame(2, "tool.completed", newline, { name: "tool.completed", payload }) +
      endFrame("completed", newline)
    const bytes = new TextEncoder().encode(body)
    const chunks = [...bytes].map((byte) => Uint8Array.of(byte))
    const { result, seen } = await followChunks(chunks)

    assert.deepEqual(result, { reason: "terminal", status: "completed", lastSequence: 2 }, newline)
    assert.deepEqual(
      seen.map((event) => [event.sequence, event.payload]),
      [
        [1, payload],
        [2, payload],
      ],
    )
  }
})

test("a multi-byte character split across reads is decoded intact", async () => {
  const payload = { text: "😀 and ✓" }
  const body = eventFrame(1, "tool.completed", "\n", { payload }) + endFrame("completed", "\n")
  const bytes = new TextEncoder().encode(body)
  // The emoji is four bytes (F0 9F 98 80); split after its second byte.
  const emoji = bytes.indexOf(0xf0)
  const { seen } = await followChunks([bytes.slice(0, emoji + 2), bytes.slice(emoji + 2)])

  assert.deepEqual(seen[0].payload, payload)
})

test("a lone CR that is the stream's last byte still ends the final frame", async () => {
  const body = eventFrame(1, "tool.completed", "\r") + endFrame("completed", "\r")
  assert.ok(body.endsWith("}\r\r"))
  const { result, seen } = await followChunks(splitAfter(body, "}\r"))

  assert.deepEqual(result, { reason: "terminal", status: "completed", lastSequence: 1 })
  assert.equal(seen.length, 1)
})

test("a frame cut off by the end of the stream is not dispatched", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const follow = client.followSession("s1")
  await flush()
  const data = JSON.stringify({ type: "session.follow.end", session_id: "s1", status: "completed" })
  server.streams[0].push(`${eventFrame(1, "tool.completed", "\n")}event: end\ndata: ${data}\n`)
  server.streams[0].finish()
  await flush()

  // Without its blank line the end frame is incomplete, so the client reconnects.
  assert.equal(follow.status, "running")
  await advance(2_000)
  assert.equal(server.streams.length, 2)
  assert.equal(server.streams[1].request.query.get("after_sequence"), "1")
  follow.stop()
  assert.equal((await follow.done).reason, "aborted")
})

test("a stream error frame catches up by polling, then streams again", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  server.events = [record(1, "tool.completed"), record(2, "tool.completed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", { onEvent: (event) => seen.push(event.sequence) })
  await flush()
  const [first] = server.streams
  first.event(1, "tool.completed")
  // For example an event too large for the live transport.
  first.push(
    `event: error\ndata: ${JSON.stringify({ type: "stream.error", error: "too large", retryable: false })}\n\n`,
  )
  await flush()

  const catchUp = server.requestsTo("/events")
  assert.equal(catchUp.length, 1)
  assert.equal(catchUp[0].query.get("after_sequence"), "1")
  assert.deepEqual(seen, [1, 2])
  assert.equal(server.streams.length, 2)
  assert.equal(server.streams[1].request.query.get("after_sequence"), "2")
  assert.equal(server.streams[1].request.headers.get("Last-Event-ID"), null)
  assert.equal(follow.lastError.kind, "protocol")
  follow.stop()
  await follow.done
})

test("the stream uses the advertised path_template and starts with after_sequence", async () => {
  const server = new FakeServer(
    makeContract({
      stream: true,
      follow: sessionFollowContract("/cayu/api/custom/{session_id}/follow"),
    }),
  )
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const seen = []
  const follow = client.followSession("s1", {
    afterSequence: 0,
    excludeEventTypes: ["model.text.delta", "session.completed"],
    onEvent: (event) => seen.push(event.sequence),
  })
  await flush()

  const [stream] = server.streams
  assert.equal(stream.request.path, "/cayu/api/custom/s1/follow")
  // afterSequence 0 need not name an event, so it goes in the start query,
  // never in a synthesized Last-Event-ID marker. Lifecycle types stay unfiltered.
  assert.equal(stream.request.query.get("after_sequence"), "0")
  assert.equal(stream.request.query.get("exclude_event_type"), "model.text.delta")
  assert.equal(stream.request.headers.get("Last-Event-ID"), null)
  stream.event(1, "tool.completed")
  stream.event(2, "session.completed")
  stream.end("completed")

  assert.deepEqual(await follow.done, { reason: "terminal", status: "completed", lastSequence: 2 })
  assert.deepEqual(seen, [1])
  assert.equal(server.requestsTo("/events/stream").length, 0)
})

test("a session_follow entry without path_template uses the default stream path", async () => {
  const follow = sessionFollowContract()
  delete follow.path_template
  const server = new FakeServer(makeContract({ stream: true, follow }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const handle = client.followSession("s1", { afterSequence: 4 })
  await flush()

  assert.equal(server.streams[0].request.path, "/cayu/api/sessions/s1/events/stream")
  assert.equal(server.streams[0].request.query.get("after_sequence"), "4")
  handle.stop()
  await handle.done
})

test("a stream limit response waits for Retry-After before reconnecting", async () => {
  const server = new FakeServer(makeContract({ stream: true }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/events/stream", () =>
    json({ detail: "Too many follow streams" }, { status: 429, headers: { "Retry-After": "5" } }),
  )
  const follow = client.followSession("s1")
  await flush()
  assert.equal(server.requestsTo("/events/stream").length, 1)

  await advance(4_900, 100)
  assert.equal(server.requestsTo("/events/stream").length, 1)
  await advance(200, 100)
  assert.equal(server.streams.length, 1)
  assert.equal(follow.lastError.status, 429)
  follow.stop()
  await follow.done
})

function session(id, status, updatedAt = "2026-09-01T00:00:00+00:00") {
  return { id, status, agent_name: "assistant", updated_at: updatedAt }
}

test("watchSessions refreshes no faster than 15 s and backs off while unchanged", async () => {
  const server = new FakeServer()
  server.sessions = [session("a", "running")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  const stop = client.watchSessions(
    { status: ["pending", "running"] },
    { intervalMs: 1_000, onChange: (sessions) => changes.push(sessions.map((item) => item.id)) },
  )
  await flush()
  assert.equal(server.requestsTo("/sessions")[0].at, START)
  await advance(240_000, 1_000)

  const refreshes = server
    .requestsTo("/sessions")
    .filter((r) => r.query.get("status") === "pending")
  assert.ok(
    server
      .requestsTo("/sessions")
      .every((r) => ["pending", "running"].includes(r.query.get("status"))),
  )
  const gaps = refreshes.slice(1).map((request, index) => request.at - refreshes[index].at)
  assert.deepEqual(gaps, [15_000, 30_000, 60_000, 120_000])
  assert.deepEqual(changes, [["a"]])

  // The next unchanged-backoff refresh, at 345 s, sees the change and resets to 15 s.
  server.sessions = [session("a", "running", "2026-09-01T00:05:00+00:00"), session("b", "pending")]
  await advance(105_000, 1_000)
  assert.deepEqual(changes, [["a"], ["a", "b"]])
  const count = server.requestsTo("/sessions").length
  await advance(14_000, 1_000)
  assert.equal(server.requestsTo("/sessions").length, count)
  await advance(1_000, 1_000)
  assert.equal(server.requestsTo("/sessions").length, count + 2)
  stop()
  await assertQuiet(server)
})

test("watchSessions reports a row change that keeps status and updated_at", async () => {
  const server = new FakeServer()
  server.sessions = [{ ...session("a", "running"), model: "first" }]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  const stop = client.watchSessions({}, { onChange: ([row]) => changes.push(row.model) })
  await flush()
  await advance(15_000, 1_000)
  server.sessions = [{ ...session("a", "running"), model: "second" }]
  await advance(30_000, 1_000)
  assert.deepEqual(changes, ["first", "second"])
  stop()
  await flush()
})

test("watchSessions stops when nothing is active", async () => {
  const server = new FakeServer()
  server.sessions = [session("a", "completed"), session("b", "failed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  const stops = []
  client.watchSessions(
    {},
    { onChange: (sessions) => changes.push(sessions), onStop: (reason) => stops.push(reason) },
  )
  await flush()

  assert.equal(changes.length, 1)
  assert.deepEqual(stops, ["idle"])
  assert.equal(server.requestsTo("/sessions")[0].query.get("status"), null)
  await assertQuiet(server)
})

test("watchSessions sends nothing while hidden", async () => {
  const server = new FakeServer()
  server.sessions = [session("a", "running")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  document.setHidden(true)
  const stop = client.watchSessions({ status: "running" }, {})
  await assertQuiet(server, 5 * 60_000)

  document.setHidden(false)
  await flush()
  assert.equal(server.requestsTo("/sessions").length, 1)
  document.setHidden(true)
  await assertQuiet(server, 5 * 60_000)
  stop()
})

test("watchSessions honors Retry-After and stops on authorization failures", async () => {
  const server = new FakeServer()
  server.sessions = [session("a", "running")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/sessions", () =>
    json({ detail: "slow down" }, { status: 429, headers: { "Retry-After": "45" } }),
  )
  const errors = []
  const stops = []
  client.watchSessions(
    { status: "running" },
    { onError: (error) => errors.push(error), onStop: (reason) => stops.push(reason) },
  )
  await flush()
  assert.equal(server.requestsTo("/sessions").length, 1)
  await advance(44_000, 1_000)
  assert.equal(server.requestsTo("/sessions").length, 1)
  server.once("/sessions", () => json({ detail: "Forbidden" }, { status: 403 }))
  await advance(1_000, 1_000)
  assert.equal(server.requestsTo("/sessions").length, 2)

  assert.equal(errors.length, 1)
  assert.equal(errors[0].kind, "auth")
  assert.deepEqual(stops, ["error"])
  await assertQuiet(server)
})

test("getSessionUsage revalidates with the usage ETag", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })

  assert.deepEqual(await client.getSessionUsage("s1"), server.usage)
  assert.deepEqual(await client.getSessionUsage("s1"), server.usage)
  const [first, second] = server.requestsTo("/usage")
  assert.equal(first.headers.get("If-None-Match"), null)
  assert.equal(second.headers.get("If-None-Match"), '"usage-1"')
})

test("getSessionUsage does not request a surface the contract reports unavailable", async () => {
  const server = new FakeServer(makeContract({ usage: false }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })

  await assert.rejects(client.getSessionUsage("s1"), (error) => error.kind === "unavailable")
  assert.equal(server.requestsTo("/usage").length, 0)
})

function inboxItem(id, kind = "approval") {
  return {
    id,
    kind,
    attention_id: `attention_${id}`,
    session_id: "s1",
    agent_name: "assistant",
    created_at: "2026-09-01T00:00:00+00:00",
    title: "Tool approval required",
    detail: "Approve the September correction package.",
    tool_name: "record",
    question: null,
    options: [],
    knowledge: null,
    decisions: ["approve", "deny"],
  }
}

function settledState(id, subject = "signer") {
  return {
    id,
    kind: "approval",
    status: "settled",
    session_id: "s1",
    agent_name: "assistant",
    item: null,
    settlement: {
      decision: "approve",
      decided_by: { subject, tenant: null, source: "http_auth" },
      decided_at: "2026-09-01T00:01:00+00:00",
    },
  }
}

test("settleInboxItem posts the decision and answers a conflict with the item's state", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const id = "inbox_abc-_1"
  server.once(`/inbox/${id}/settle`, () => json({ replayed: false, item: settledState(id) }))
  server.once(`/inbox/${id}/settle`, () =>
    json(
      { detail: { code: "already_settled", message: "Already settled.", item: settledState(id) } },
      { status: 409 },
    ),
  )
  server.once(`/inbox/${id}`, () => json(settledState(id)))

  const decision = { decision: "approve", reason: "Checked it." }
  assert.deepEqual(await client.settleInboxItem(id, decision), {
    settled: true,
    replayed: false,
    item: settledState(id),
  })
  const [post] = server.requestsTo("/settle")
  assert.equal(post.init.method, "POST")
  assert.equal(post.headers.get("Content-Type"), "application/json")
  assert.deepEqual(JSON.parse(post.init.body), decision)

  assert.deepEqual(await client.settleInboxItem(id, { decision: "deny" }), {
    settled: false,
    code: "already_settled",
    message: "Already settled.",
    item: settledState(id),
  })
  assert.deepEqual(await client.getInboxItem(id), settledState(id))
})

test("the inbox methods refuse a server that has no inbox without a request", async () => {
  const server = new FakeServer(makeContract({ inbox: false }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })

  assert.equal(client.inboxAvailable, false)
  await assert.rejects(client.listInbox(), (error) => error.kind === "unavailable")
  await assert.rejects(
    client.settleInboxItem("inbox_a", { decision: "approve" }),
    (error) => error.kind === "unavailable",
  )
  assert.throws(
    () => client.watchInbox(),
    (error) => error.kind === "unavailable",
  )
  assert.equal(server.requests.length, 1)
})

test("a role is refused by a server that would ignore it, and sent to one that filters", async () => {
  const older = new FakeServer(makeContract({ inboxRoleFilter: false }))
  const before = await connect({ apiBaseUrl: API, fetch: older.fetch })
  const refused = (error) => error.kind === "unavailable" && /by role/.test(error.message)
  assert.equal(before.inboxRoleFilterAvailable, false)
  await assert.rejects(before.listInbox({ role: "analyst" }), refused)
  await assert.rejects(before.getInboxCounts({ role: "analyst" }), refused)
  assert.throws(() => before.watchInbox({ role: "analyst" }), refused)
  assert.equal(older.requests.length, 1)
  await before.listInbox({ kind: "notice" })
  assert.equal(older.requests.length, 2)

  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  assert.equal(client.inboxRoleFilterAvailable, true)
  await client.listInbox({ role: "analyst" })
  assert.equal(server.requestsTo("/inbox")[0].query.get("role"), "analyst")
})

test("watchInbox reads every page, backs off while unchanged and never stops as idle", async () => {
  const server = new FakeServer()
  server.inboxPages = new Map([
    [null, { items: [inboxItem("a")], issues: [], next_cursor: "next" }],
    ["next", { items: [inboxItem("b", "question")], issues: [], next_cursor: null }],
  ])
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  const stops = []
  const stop = client.watchInbox({
    intervalMs: 1_000,
    onChange: (inbox) => changes.push([inbox.items.map((item) => item.id), inbox.complete]),
    onStop: (reason) => stops.push(reason),
  })
  await flush()
  assert.deepEqual(changes, [[["a", "b"], true]])
  assert.deepEqual(
    server.requestsTo("/inbox").map((request) => request.query.get("cursor")),
    [null, "next"],
  )

  await advance(240_000, 1_000)
  const firstPages = server.requestsTo("/inbox").filter((r) => r.query.get("cursor") === null)
  const gaps = firstPages.slice(1).map((request, index) => request.at - firstPages[index].at)
  assert.deepEqual(gaps, [15_000, 30_000, 60_000, 120_000])

  // Settled elsewhere: the item leaves, and the interval resets to 15 s.
  server.inboxPages = new Map([
    [null, { items: [inboxItem("b", "question")], issues: [], next_cursor: null }],
  ])
  await advance(105_000, 1_000)
  assert.deepEqual(changes.at(-1), [["b"], true])
  const count = server.requestsTo("/inbox").length
  await advance(15_000, 1_000)
  assert.equal(server.requestsTo("/inbox").length, count + 1)
  assert.deepEqual(stops, [])
  stop()
  assert.deepEqual(stops, [])
  await assertQuiet(server)
  assert.deepEqual(stops, ["stopped"])
})

/** Follows one inbox page of `items`; `next(items)` waits for the poll that reads them. */
async function followInbox(items) {
  const server = new FakeServer()
  const answer = (listed) => {
    server.inboxPages = new Map([[null, { items: listed, issues: [], next_cursor: null }]])
  }
  answer(items)
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const calls = []
  const stop = client.watchInbox({ onChange: (inbox) => calls.push(inbox.items) })
  await flush()
  return {
    calls,
    stop,
    async next(listed) {
      answer(listed)
      const count = server.requestsTo("/inbox").length
      while (server.requestsTo("/inbox").length === count) await advance(15_000, 15_000)
    },
  }
}

function noticeItem(changes = {}, notice = {}) {
  return {
    ...inboxItem("n", "notice"),
    detail: "Disk full.",
    notice: {
      key: "scan",
      occurrence: 1,
      severity: "warning",
      role: null,
      link: null,
      fields: [],
      ...notice,
    },
    ...changes,
  }
}

test("watchInbox reports an open notice raised again with other values, once each", async () => {
  const raised = [
    noticeItem({ title: "Scans failed" }),
    noticeItem({ detail: "Disk full on two hosts." }),
    noticeItem({}, { severity: "error" }),
    noticeItem({}, { role: "analyst" }),
    noticeItem({}, { link: "https://example.com/runs/2" }),
    noticeItem({}, { fields: [{ label: "Hosts", value: 2 }] }),
    // A field this client doesn't know counts as shown.
    noticeItem({ added_later: "new" }),
  ]
  const watch = await followInbox([noticeItem()])
  const expected = [[noticeItem()]]
  for (const item of raised) {
    await watch.next([item])
    expected.push([item])
    assert.deepEqual(watch.calls, expected)
    await watch.next([item])
    await watch.next([item])
    assert.deepEqual(watch.calls, expected)
  }
  watch.stop()
  await flush()
})

test("watchInbox reports an item whose state changed by the clock, with no write", async () => {
  // A question in a notice has a time limit. When it is up the server leaves the notice
  // out; nothing was written, so no revision, update time or other item says so.
  const DEADLINE = "2026-09-01T01:00:00+00:00"
  const asks = noticeItem({}, { question: { choices: ["Yes", "No"], answer_by: DEADLINE } })
  const approval = inboxItem("a")
  const watch = await followInbox([approval, asks])
  await watch.next([approval, asks])
  await watch.next([approval])
  await watch.next([approval])
  // An approval whose session ran out of time: the same item, which can only be denied now.
  await watch.next([{ ...approval, decisions: ["deny"] }])
  await watch.next([{ ...approval, decisions: ["deny"] }])
  assert.deepEqual(watch.calls, [
    [approval, asks],
    [approval],
    [{ ...approval, decisions: ["deny"] }],
  ])
  watch.stop()
  await flush()
})

test("watchInbox reports a new order once, and an item that leaves and comes back", async () => {
  const [a, b] = [inboxItem("a"), inboxItem("b", "question")]
  const watch = await followInbox([a, b])
  for (const items of [[b, a], [b, a], [b], [b], [b, a], [b, a]]) await watch.next(items)
  assert.deepEqual(
    watch.calls.map((items) => items.map((item) => item.id)),
    [["a", "b"], ["b", "a"], ["b"], ["b", "a"]],
  )
  watch.stop()
  await flush()
})

test("watchInbox reports an inbox with a truncation issue as incomplete", async () => {
  const server = new FakeServer()
  const issue = { code: "knowledge_truncated", detail: "More are waiting." }
  server.inboxPages = new Map([
    [null, { items: [inboxItem("k", "knowledge")], issues: [issue], next_cursor: null }],
  ])
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const snapshots = []
  const stop = client.watchInbox({ onChange: (inbox) => snapshots.push(inbox) })
  await flush()

  assert.equal(snapshots.length, 1)
  assert.equal(snapshots[0].complete, false)
  assert.deepEqual(snapshots[0].issues, [issue])
  stop()
})

test("watchInbox starts a refresh over when a later page's cursor is refused", async () => {
  const server = new FakeServer()
  server.inboxPages = new Map([
    [null, { items: [inboxItem("a")], issues: [], next_cursor: "next" }],
    ["next", { items: [inboxItem("b")], issues: [], next_cursor: null }],
  ])
  // The server restarted between the first two pages, so it refuses the cursor
  // the first page gave.
  server.once("/inbox", () =>
    json({ items: [inboxItem("a")], issues: [], has_more: true, next_cursor: "stale" }),
  )
  server.once("/inbox", () => json({ detail: "Restart the inbox listing." }, { status: 409 }))
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const snapshots = []
  const stops = []
  const stop = client.watchInbox({
    onChange: (inbox) => snapshots.push([inbox.items.map((item) => item.id), inbox.complete]),
    onStop: (reason) => stops.push(reason),
  })
  await flush()

  // The refresh drops the page it read before the refusal, so "a" appears once.
  assert.deepEqual(snapshots, [[["a", "b"], true]])
  assert.deepEqual(
    server.requestsTo("/inbox").map((request) => request.query.get("cursor")),
    [null, "stale", null, "next"],
  )
  assert.deepEqual(stops, [])
  stop()
})

test("watchInbox stops with the error when the restarted refresh is refused too", async () => {
  const server = new FakeServer()
  // Every later page is refused, as when workers lack a shared inbox_cursor_key.
  server.inboxPages = new Map([
    [null, { items: [inboxItem("a")], issues: [], next_cursor: "elsewhere" }],
  ])
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const snapshots = []
  const errors = []
  const stops = []
  client.watchInbox({
    onChange: (inbox) => snapshots.push(inbox),
    onError: (error) => errors.push(error),
    onStop: (reason) => stops.push(reason),
  })
  await flush()

  assert.deepEqual(snapshots, [])
  assert.equal(errors.length, 1)
  assert.equal(errors[0].status, 422)
  assert.deepEqual(stops, ["error"])
  assert.deepEqual(
    server.requestsTo("/inbox").map((request) => request.query.get("cursor")),
    [null, "elsewhere", null, "elsewhere"],
  )
  await assertQuiet(server)
})

test("watchInbox sends nothing while hidden and stops on authorization failures", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  document.setHidden(true)
  const errors = []
  const stops = []
  client.watchInbox({
    onError: (error) => errors.push(error),
    onStop: (reason) => stops.push(reason),
  })
  await assertQuiet(server, 5 * 60_000)

  server.once("/inbox", () => json({ detail: "Forbidden" }, { status: 403 }))
  document.setHidden(false)
  await flush()
  assert.equal(server.requestsTo("/inbox").length, 1)
  assert.equal(errors[0].kind, "auth")
  assert.deepEqual(stops, ["error"])
  await assertQuiet(server)
})

test("inbox filters reach list and every watched continuation", async () => {
  const server = new FakeServer()
  server.inboxPages = new Map([
    [null, { items: [], issues: [], next_cursor: "hidden-position" }],
    ["hidden-position", { items: [inboxItem("approval")], issues: [], next_cursor: null }],
  ])
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const filters = {
    session_id: "public session",
    agent_name: "specialist",
    kind: "approval",
    q: "safe public text",
  }
  await client.listInbox({ ...filters, limit: 1, review_purpose: "approvals" })
  assert.equal(server.requestsTo("/inbox")[0].query.get("review_purpose"), "approvals")
  const changes = []
  const stop = client.watchInbox({
    ...filters,
    onChange: (inbox) => changes.push(inbox),
  })
  await flush()
  assert.equal(changes.length, 1)
  assert.equal(changes[0].complete, true)
  for (const request of server.requestsTo("/inbox")) {
    for (const [key, value] of Object.entries(filters)) assert.equal(request.query.get(key), value)
  }
  stop()
  await flush()
})

test("getInboxCounts sends only scope filters to the shared count endpoint", async () => {
  const server = new FakeServer()
  const counts = {
    counts: null,
    total_count: null,
    complete: false,
    unavailable_reason: "access_limited",
  }
  const requests = []
  const client = await connect({
    apiBaseUrl: API,
    fetch: (url, init) => {
      const parsed = new URL(url)
      if (parsed.pathname.endsWith("/inbox/counts")) {
        requests.push(parsed)
        return Promise.resolve(json(counts))
      }
      return server.fetch(url, init)
    },
  })
  assert.deepEqual(
    await client.getInboxCounts({
      session_id: "public/session",
      agent_name: "agent",
      kind: "approval",
      q: "safe public text",
    }),
    counts,
  )
  assert.equal(requests.length, 1)
  assert.equal(requests[0].searchParams.get("session_id"), "public/session")
  assert.equal(requests[0].searchParams.get("agent_name"), "agent")
  assert.equal(requests[0].searchParams.has("kind"), false)
  assert.equal(requests[0].searchParams.get("q"), "safe public text")
})

test("getAppInfo reads whether deciding needs protected review, and with which purpose", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const info = {
    name: "Keeper",
    runtime_version: "0.19.1",
    role: "member",
    full_access: false,
    human_review_required: true,
    human_review_purpose: "merges",
  }
  server.once("/api/app", () => json(info))

  assert.deepEqual(await client.getAppInfo(), info)
  const [request] = server.requestsTo("/api/app")
  assert.equal(request.init.method, "GET")
  assert.equal(request.init.credentials, "same-origin")
})

test("getHumanReview and readHumanReviewLongField read the review a person decides with", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const reference = {
    content_tag: "tag",
    policy_version: "v1",
    context: { purpose: "merges", recipient: "alice", tenant: null },
  }
  const view = {
    session_id: "s/1",
    status: "permitted",
    guidance: "Review all calls before deciding.",
    reference,
  }
  const field = { session_id: "s/1", key: "body", status: "permitted", text: "All of it." }
  server.once("/human-review", () => json(view))
  server.once("/human-review/long-field", () => json(field))

  assert.deepEqual(await client.getHumanReview("s/1", { purpose: "merges" }), view)
  assert.deepEqual(await client.readHumanReviewLongField("s/1", reference, "body"), field)
  const [inspect] = server.requestsTo("/human-review")
  assert.equal(inspect.path, "/cayu/api/sessions/s%2F1/human-review")
  assert.equal(inspect.query.get("purpose"), "merges")
  const [read] = server.requestsTo("/long-field")
  assert.equal(read.init.method, "POST")
  assert.deepEqual(JSON.parse(read.init.body), { review_reference: reference, key: "body" })

  server.once("/human-review", () =>
    json({ detail: "Human-review access is not authorized." }, { status: 403 }),
  )
  await assert.rejects(client.getHumanReview("s1", { purpose: "merges" }), (error) => {
    assert.equal(error.kind, "auth")
    assert.equal(error.status, 403)
    return true
  })
  await assert.rejects(client.getHumanReview("s1", {}), TypeError)
  await assert.rejects(client.readHumanReviewLongField("s1", null, "body"), TypeError)
  await assert.rejects(client.readHumanReviewLongField("s1", reference, ""), TypeError)
})

function task(id, status, { type = "keeper_pass", updatedAt = "2026-09-01T00:00:00+00:00", input = {}, metadata = {} } = {}) {
  return { id, type, status, updated_at: updatedAt, input, metadata }
}

test("watchTasks filters by type, status, input and run, and revalidates with the ETag", async () => {
  const server = new FakeServer()
  server.tasks = [
    task("cayu", "running", { input: { repository: "example/app" }, metadata: { run: "r1" } }),
    task("design", "running", { input: { repository: "example/app-design" }, metadata: { run: "r1" } }),
    task("digest", "running", { type: "digest", input: { repository: "example/app" } }),
    task("recheck", "completed", { type: "recheck", input: { repository: "example/app" }, metadata: { run: "r1" } }),
  ]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  assert.equal(client.tasksAvailable, true)
  const changes = []
  const stops = []
  const stop = client.watchTasks(
    {
      type: ["keeper_pass", "recheck"],
      status: ["running", "completed"],
      input: { repository: "example/app" },
      run: "r1",
    },
    (tasks) => changes.push(tasks.map((item) => item.id)),
    { intervalMs: 1_000, onStop: (reason) => stops.push(reason) },
  )
  await flush()
  assert.deepEqual(changes, [["cayu", "recheck"]])
  const [first, second] = server.requestsTo("/tasks")
  assert.deepEqual(
    [first.query.get("type"), second.query.get("type")],
    ["keeper_pass", "recheck"],
  )
  assert.deepEqual(first.query.getAll("statuses"), ["running", "completed"])
  assert.deepEqual(first.query.getAll("input"), ["repository=example/app"])
  assert.deepEqual(first.query.getAll("metadata"), ["run=r1"])
  assert.equal(first.headers.get("If-None-Match"), null)

  // Unchanged: every refresh is a 304, and the interval backs off.
  await advance(240_000, 1_000)
  const passes = server.requestsTo("/tasks").filter((r) => r.query.get("type") === "keeper_pass")
  const gaps = passes.slice(1).map((request, index) => request.at - passes[index].at)
  assert.deepEqual(gaps, [15_000, 30_000, 60_000, 120_000])
  assert.ok(passes.slice(1).every((request) => request.headers.get("If-None-Match") !== null))
  assert.deepEqual(changes, [["cayu", "recheck"]])

  // The pass finishes: the next refresh sees it and the interval resets to 15 s.
  server.tasks[0] = task("cayu", "completed", {
    updatedAt: "2026-09-01T00:10:00+00:00",
    input: { repository: "example/app" },
    metadata: { run: "r1" },
  })
  await advance(105_000, 1_000)
  assert.deepEqual(changes.at(-1), ["cayu", "recheck"])
  assert.equal(changes.length, 2)
  const count = server.requestsTo("/tasks").length
  await advance(15_000, 1_000)
  assert.equal(server.requestsTo("/tasks").length, count + 2)
  assert.deepEqual(stops, [])
  stop()
  await assertQuiet(server)
  assert.deepEqual(stops, ["stopped"])
})

test("watchTasks reports a row change that keeps status and updated_at", async () => {
  const server = new FakeServer()
  server.tasks = [{ ...task("a", "failed"), error_summary: "Error: token abc123" }]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  const stop = client.watchTasks({}, (tasks) => changes.push(tasks[0].error_summary))
  await flush()
  server.tasks = [{ ...task("a", "failed"), error_summary: "Error: [REDACTED]" }]
  // The fake's ETag covers id, status and updated_at only, so send a fresh body.
  server.once("/tasks", () => json(server.tasks, { headers: { ETag: 'W/"scrubbed"' } }))
  await advance(15_000, 1_000)
  assert.deepEqual(changes, ["Error: token abc123", "Error: [REDACTED]"])
  stop()
  await flush()
})

test("watchTasks takes the watchSessions form and sends nothing while hidden", async () => {
  const server = new FakeServer()
  server.tasks = [task("a", "completed")]
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  const changes = []
  document.setHidden(true)
  const stop = client.watchTasks({}, { onChange: (tasks) => changes.push(tasks.length) })
  await assertQuiet(server, 5 * 60_000)

  document.setHidden(false)
  await flush()
  assert.deepEqual(changes, [1])
  const [request] = server.requestsTo("/tasks")
  assert.equal(request.query.get("type"), null)
  assert.equal(request.query.get("limit"), "100")
  document.setHidden(true)
  await assertQuiet(server, 5 * 60_000)
  stop()
})

test("watchTasks refuses a filter key the server would read as another key", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  for (const filter of [{ input: { "a=b": "c" } }, { metadata: { "a=b": "c" } }]) {
    assert.throws(() => client.watchTasks(filter, () => {}), TypeError)
  }
  // A value may hold "=": everything after the first one is the value.
  const stop = client.watchTasks({ input: { a: "b=c" } }, () => {})
  await flush()
  assert.deepEqual(server.requestsTo("/tasks")[0].query.getAll("input"), ["a=b=c"])
  stop()
  await flush()
})

test("watchTasks stops on authorization failures and refuses a server without tasks", async () => {
  const server = new FakeServer()
  const client = await connect({ apiBaseUrl: API, fetch: server.fetch })
  server.once("/tasks", () => json({ detail: "Forbidden" }, { status: 403 }))
  const errors = []
  const stops = []
  client.watchTasks({ type: "digest" }, () => {}, {
    onError: (error) => errors.push(error),
    onStop: (reason) => stops.push(reason),
  })
  await flush()
  assert.equal(errors.length, 1)
  assert.equal(errors[0].kind, "auth")
  assert.deepEqual(stops, ["error"])
  await assertQuiet(server)

  const bare = new FakeServer(makeContract({ tasks: false }))
  const without = await connect({ apiBaseUrl: API, fetch: bare.fetch })
  assert.equal(without.tasksAvailable, false)
  assert.throws(
    () => without.watchTasks({}, () => {}),
    (error) => error.kind === "unavailable",
  )
  assert.equal(bare.requests.length, 1)

  // A server from before the input and metadata filters would ignore them, so the
  // client refuses to send them there rather than show other tasks.
  const older = new FakeServer(makeContract({ taskValueFilters: false }))
  const before = await connect({ apiBaseUrl: API, fetch: older.fetch })
  for (const filter of [{ input: { repository: "a/b" } }, { metadata: { k: "v" } }, { run: "r1" }]) {
    assert.throws(
      () => before.watchTasks(filter, () => {}),
      (error) => error.kind === "unavailable" && /input, metadata or run/.test(error.message),
    )
  }
  assert.equal(older.requests.length, 1)
  const plain = before.watchTasks({ type: "digest" }, () => {})
  await flush()
  plain()
  assert.equal(older.requests.length, 2)
})
