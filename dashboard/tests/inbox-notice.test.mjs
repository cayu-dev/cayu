import assert from "node:assert/strict"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { createElement } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { test } from "vite-plus/test"
import { applicationPage } from "../src/lib/application-page.ts"
import { PartsHostProvider } from "../src/parts/host.tsx"
import { InboxCard } from "../src/parts/inbox/inbox-card.tsx"
import { noticeFields, noticeLines, noticeLink } from "../src/parts/inbox/inbox-notice.ts"

test("a notice card shows its title, and its text when it has one", () => {
  assert.deepEqual(noticeLines({ title: "Nightly scans are failing", detail: "disk full" }), [
    "Nightly scans are failing",
    "disk full",
  ])
  assert.deepEqual(noticeLines({ title: "Quota nearly used", detail: null }), ["Quota nearly used"])
})

test("a notice's link is clickable only when it is https or a path on the application's site", () => {
  for (const link of [
    "https://app.example/claims/1?a=1#top",
    "https://app.example",
    "https://[::1]:8443/x",
    "/claims/1",
    "/",
    "/a%20b",
  ]) {
    assert.equal(
      noticeLink(link, (path) => path),
      link,
    )
  }
  for (const link of [
    "javascript:alert(1)",
    "data:text/html,x",
    "http://app.example/",
    "//other.example/x",
    "/\\other.example/x",
    "https://bank.example@other.example/",
    "https://app.example\\@other.example/",
    "https:/other.example",
    "/a b",
    "/a\nb",
    "/a\n",
    "claims/1",
    "",
    null,
    undefined,
  ]) {
    assert.equal(
      noticeLink(link, (path) => path),
      null,
    )
  }
})

test("a path is a link only where the application's site is known", () => {
  const origin = "https://dashboard.example"
  const from = (apiBaseUrl) => (path) => applicationPage(path, apiBaseUrl, origin)
  // The API on this origin: the application is here too.
  for (const api of ["/api", "/", "https://dashboard.example/api"])
    assert.equal(noticeLink("/claims/1", from(api)), "/claims/1")
  // The API elsewhere: this origin isn't the application's, and nothing names the one that is.
  for (const api of ["https://agent.example/api", "http://dashboard.example/api"]) {
    assert.equal(noticeLink("/claims/1", from(api)), null)
    assert.equal(
      noticeLink("https://app.example/claims/1", from(api)),
      "https://app.example/claims/1",
    )
  }
  // A host that doesn't say: text.
  assert.equal(noticeLink("/claims/1"), null)
})

test("a notice's values are shown exactly as recorded", () => {
  assert.deepEqual(
    noticeFields([
      { name: "claimed", value: "1250.10", currency: "USD" },
      { name: "due", value: "2030-01-05", currency: null },
    ]),
    [
      ["claimed", "1250.10 USD"],
      ["due", "2030-01-05"],
    ],
  )
  assert.deepEqual(noticeFields(undefined), [])
})

test("a notice that asks a question takes an answer and offers no Acknowledge", () => {
  const card = (options, decisions) =>
    renderToStaticMarkup(
      createElement(
        QueryClientProvider,
        { client: new QueryClient() },
        createElement(
          PartsHostProvider,
          { value: { now: () => 0, Link: () => null, inbox: { api: {}, decide: true } } },
          createElement(InboxCard, {
            item: {
              id: "n",
              kind: "notice",
              title: "<b>Raise</b> it?",
              question: "<b>Raise</b> it?",
              options,
              created_at: "2030-01-01T00:00:00Z",
              decisions,
              notice: { key: "k", occurrence: 1, severity: "info", fields: [] },
            },
          }),
        ),
      ),
    )
  const choices = card(["<i>Yes</i>", "No"], ["answer"])
  assert.match(choices, /Needs your answer/)
  assert.match(choices, /&lt;b&gt;Raise&lt;\/b&gt; it\?/)
  assert.match(choices, /&lt;i&gt;Yes&lt;\/i&gt;/)
  // With choices only one of them is taken, so nothing else can be typed; no reason either.
  assert.doesNotMatch(choices, /Acknowledge|Type an answer|Or type|Decision options/)
  assert.match(card([], ["answer"]), /Type an answer/)
  assert.match(card([], ["acknowledge"]), /Acknowledge/)
})
