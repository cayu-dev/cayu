# @cayu-tech/dashboard-parts

The Cayu Developer dashboard's pages as parts an Agent's own app can show, starting
with the Inbox. The package's version is the Cayu version it shipped with, and its
types and calls follow that version's server contract, so install the copy your Cayu
wrote:

```sh
cayu dashboard parts            # writes web/vendor/cayu-dashboard-parts-<version>.tgz
cd web && npm install           # after the first run: npm install ./vendor/cayu-dashboard-parts-<version>.tgz
```

`cayu check` warns when `web/package-lock.json` resolves this package to another
version than the installed Cayu.

## What the app provides

- `@kit/ui`, `@kit/lib` and `@kit/icons`: the app's component kit, mapped in Vite's
  `resolve.alias` and in tsconfig `paths`. Parts use `Button`, `Card`, `CardContent`
  and `Input` from `@kit/ui`, `cn` from `@kit/lib`, and `Icon`, `KitIcon` and the
  HugeIcons names they show from `@kit/icons`.
- `optimizeDeps: { exclude: ["@cayu-tech/dashboard-parts"] }` in the Vite config, so
  Vite doesn't pre-bundle a second copy of the app's kit into the package.
- `@import "@cayu-tech/dashboard-parts/styles.css";` in the kit stylesheet, so
  Tailwind generates the parts' classes.
- React 19, React DOM 19 and TanStack Query 5, as peer dependencies.
- A host: `<PartsHostProvider value={host}>` around the parts, with `now`, a `Link`,
  an optional `onSettled`, optional `drafts` (where an Inbox card keeps an answer, reason or
  edited arguments until sent), an optional `holdUnsentInput` (while protected review holds
  text it must not store, so a browser host can ask before a reload drops it), and an `inbox` section (its `api` and what the person may
  do). `inboxApiFromCayuClient(client)` builds the `api` from client.js. Its optional
  `roleFilter` offers the filter by a notice's role (`client.inboxRoleFilterAvailable`), and
  its optional `sitePage(path)` says where a path on the application's own site leads;
  without it a notice's path is shown as text.

## Entries

- `@cayu-tech/dashboard-parts`: `PartsHostProvider`, `usePartsHost`, the host and
  record types, `partKeys`, `EmptyState`, `ErrorState`, `relativeTime`,
  `CAYU_VERSION` and `SERVER_CONTRACT_VERSION`; and `ProtectedReviewPart` with its
  `ReviewApi` and `reviewApiFromCayuClient`, for deciding under protected human review.
- `@cayu-tech/dashboard-parts/inbox`: `InboxPart` (the preset), and `InboxFilters`,
  `InboxList` and `InboxCard` on their own; `useInbox`, `useInboxCounts`,
  `inboxKeys` and `inboxApiFromCayuClient`.
- `@cayu-tech/dashboard-parts/markdown`: `Markdown`, which shows model text (an
  agent's reply, a model's answer) as Markdown with GitHub's tables. Raw HTML in the
  text is shown as text and never run, unsafe link targets are dropped, and images are
  shown as their description, so nothing loads from where the text points. It needs no
  host and no `@kit`. Its react-markdown and remark-gfm are the package's own
  dependencies, and only this entry imports them.
- `@cayu-tech/dashboard-parts/styles.css`: the Tailwind `@source` line.
