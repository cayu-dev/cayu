import assert from "node:assert/strict"
import { createElement } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { test } from "vite-plus/test"
import { Markdown } from "../src/parts/markdown/index.tsx"

const render = (text) => renderToStaticMarkup(createElement(Markdown, { text }))

test("raw HTML in model text is shown as text, never as elements", () => {
  const html = render('<script>alert(1)</script>\n\nhi <b onclick="x()">there</b>')
  assert.doesNotMatch(html, /<script|<b[ >]/)
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/)
  assert.match(html, /hi &lt;b onclick=&quot;x\(\)&quot;&gt;there&lt;\/b&gt;/)
})

test("unsafe link targets are dropped and safe ones open apart from the app", () => {
  const html = render("[bad](javascript:alert(1)) and [good](https://example.com/a)")
  assert.doesNotMatch(html, /javascript:/)
  assert.match(html, /<span>bad<\/span>/)
  assert.match(
    html,
    /<a [^>]*href="https:\/\/example\.com\/a" target="_blank" rel="noopener noreferrer">good<\/a>/,
  )
})

test("images are shown as their description and load nothing", () => {
  const html = render("![a chart](https://example.com/chart.png) ![](https://example.com/x.png)")
  assert.doesNotMatch(html, /<img|example\.com/)
  assert.match(html, /\[a chart\]/)
  assert.match(html, /\[image\]/)
})

test("GitHub tables, task lists and strikethrough render", () => {
  const html = render("| a | b |\n|---|---|\n| 1 | 2 |\n\n- [x] done\n\n~~old~~")
  assert.match(html, /<div class="overflow-x-auto"><table[^>]*><thead>/)
  assert.match(html, /<td[^>]*>2<\/td>/)
  assert.match(html, /<input type="checkbox" disabled="" checked=""\/> done/)
  assert.match(html, /<del>old<\/del>/)
})

test("headings step down so a reply never outranks the page around it", () => {
  const html = render("# One\n\n## Two\n\n### Three")
  assert.doesNotMatch(html, /<h[12][ >]/)
  assert.match(html, /<h3[^>]*>One<\/h3>\s*<h3[^>]*>Two<\/h3>\s*<h4[^>]*>Three<\/h4>/)
})

test("footnote links stay in the reply", () => {
  const html = render("Result[^1]\n\n[^1]: Source")
  assert.match(html, /<a [^>]*href="#user-content-fn-1"[^>]*>1<\/a>/)
  assert.match(html, /<a [^>]*href="#user-content-fnref-1"/)
  assert.doesNotMatch(html, /href="#[^"]*"[^>]*target=/)
})

test("a list with a task item keeps its markers", () => {
  const html = render("1. First\n2. [x] Second")
  assert.match(html, /<ol class="list-decimal space-y-1 pl-5 contains-task-list">/)
})

test("long words wrap inside the column", () => {
  assert.match(render("`" + "a".repeat(64) + "`"), /^<div class="[^"]*\bbreak-words\b/)
})
