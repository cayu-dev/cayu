import assert from "node:assert/strict"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { createElement } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { test } from "vite-plus/test"
import { filterInboxItems } from "../src/next/api/paging.ts"
import { PartsHostProvider } from "../src/parts/host.tsx"
import { InboxCard } from "../src/parts/inbox/inbox-card.tsx"
import { InboxFilters } from "../src/parts/inbox/inbox-filters.tsx"
import { requireRoleFilter } from "../src/parts/inbox/queries.ts"

const render = (inbox, element) =>
  renderToStaticMarkup(
    createElement(
      QueryClientProvider,
      { client: new QueryClient() },
      createElement(
        PartsHostProvider,
        { value: { now: () => 0, Link: () => null, inbox: { api: {}, enabled: true, ...inbox } } },
        element,
      ),
    ),
  )

test("the role filter is offered only by a server that has it", () => {
  const filters = (search) => createElement(InboxFilters, { search, onSearch: () => {} })
  assert.match(render({ roleFilter: true }, filters({})), /Notices for role/)
  assert.doesNotMatch(render({}, filters({})), /Notices for role/)
  // One already in the URL can still be cleared.
  assert.match(render({}, filters({ role: "analyst" })), /Notices for role/)
})

test("a role is never read from a server that would ignore it", () => {
  assert.throws(() => requireRoleFilter({}, "analyst"), /can't filter the Inbox by role/)
  requireRoleFilter({}, undefined)
  requireRoleFilter({ roleFilter: true }, "analyst")
})

test("the prototype's inbox answers a role with that role's notices", () => {
  const items = [
    { id: "a", kind: "notice", notice: { role: "analyst" } },
    { id: "b", kind: "notice", notice: { role: null } },
    { id: "c", kind: "approval" },
  ]
  assert.deepEqual(
    filterInboxItems(items, { role: "analyst" }).map((item) => item.id),
    ["a"],
  )
})

test("a card links a path only when the host says where it leads", () => {
  const item = {
    id: "n",
    kind: "notice",
    title: "Ready",
    created_at: "2030-01-01T00:00:00Z",
    decisions: ["acknowledge"],
    notice: { key: "k", occurrence: 1, severity: "info", link: "/claims/1", fields: [] },
  }
  const card = (link) =>
    createElement(InboxCard, { item: { ...item, notice: { ...item.notice, link } } })
  assert.match(render({ sitePage: (path) => path }, card("/claims/1")), /href="\/claims\/1"/)
  const text = render({}, card("/claims/1"))
  assert.doesNotMatch(text, /href=/)
  assert.match(text, /\/claims\/1/)
  assert.match(render({}, card("https://app.example/1")), /href="https:\/\/app.example\/1"/)
})
