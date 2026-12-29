# Contributing to Cayu

Thank you for contributing! This guide covers what we're looking for, how to set up a
development environment, and how to get an issue or pull request accepted.

---

## Contribution priorities

Our current maintainer priorities are:

1. **Security fixes and hardening** — exploitable boundary failures are the
   highest-priority bugs and must be coordinated through
   [private reporting](SECURITY.md). Preventative hardening that does not disclose a
   suspected vulnerability can use the normal public contribution process.
2. **Bug fixes** — crashes, incorrect behavior, data loss. Among ordinary bugs,
   durability and recovery correctness (resume, replay, budgets, ledgers) comes first.
3. **Conformance gaps** — cases where a built-in provider, runner, or workspace adapter
   diverges from the shared conformance suites, or where the suites miss a real behavior.
4. **Performance and robustness** — retry classification, graceful degradation, bounded
   queries, recovery paths.
5. **Documentation and examples** — fixes, clarifications, runnable examples.
6. **New integrations** — usually belong outside this repo; see
   [placement policy](#placement-policy-what-lands-in-tree) before writing code.

## Release notes

Update `docs/release-notes.md` only when preparing a release. Ordinary feature,
fix, documentation, and maintenance PRs must leave it unchanged, including the
`Unreleased` section. Describe user-visible changes, breaking changes, and upgrade
steps in the PR description so release preparation can curate them from merged PRs.
Published release sections remain immutable. See [Releasing Cayu](docs/releasing.md).

## CI triggers

CI runs when a non-draft pull request opens, receives a push, reopens, or is
marked ready for review. Draft PRs skip CI workers; converting a PR back to draft
cancels its superseded run. New PR pushes also cancel older runs for that PR.

Each push to `main`, including a merge, runs CI on the merged result, because a PR
need not be current with `main` before it merges. It runs the pull request gate's
SQLite store set, and the path selector compares the commits the push added. A run
in progress finishes when a newer push arrives, and only the newest waiting push runs
after it, so a burst of merges is verified on its first commit and on its newest one.
Main shards use dedicated workers, never the shared PR workers.
When a pull request run already passed on exactly the files a merge brings to `main`, the
first run of that push skips the Python test jobs and still runs every other gate. A run
that cannot prove it, and "Re-run all jobs", test everything
(`scripts/ci_same_tree.py`).
Maintainers can run `ci.yml` manually against a selected branch or tag from the Actions UI or
with `gh workflow run ci.yml --ref <branch-or-tag>`. Manual runs validate without
publishing. `v*` tag pushes retain release validation and gated publishing.
`nightly.yml` runs the Python test jobs with every store each night and on
manual dispatch, and builds a freshly scaffolded Docker coding image from a
wheel of the commit (`docker-live-generated-coding-image` in
`scripts/nightly_verification.py`). Full-scale qualification also retains its separate nightly
schedule and manual trigger.

## Before you start: search first

- Search **open and closed** issues and PRs for your symptom or idea — duplicates are
  common and the tracker can lag the code:

  ```bash
  gh search issues --repo cayu-dev/cayu "<your terms>"
  gh search prs --repo cayu-dev/cayu "<your terms>"   # searches open and closed
  ```

- Search the source too. Many requested capabilities already exist in-tree.
- If an open PR already addresses your problem, review or improve it instead of opening
  a competing one.
- For larger work, comment on the issue first so the approach is agreed before you build.

## Issue taxonomy

Every open issue has exactly one **type**, one **state**, and one **priority**. Types
describe what the work is; states describe whether the project has accepted and
scheduled it.

| Type | Meaning |
| --- | --- |
| `Bug` | A reproduced violation of an existing contract. |
| `Hardening` | Makes existing behavior safer or more reliable under failure, concurrency, recovery, or hostile input. |
| `New Feature` | Introduces a genuinely new caller-visible capability. |
| `Maintenance` | Improves architecture, verification, CI, documentation, examples, releases, or repository health without adding a capability. |

| State | Meaning |
| --- | --- |
| `Proposed` | Reported or suggested, but not yet accepted or scheduled. |
| `Backlog` | Accepted work, but not selected for the upcoming queue. |
| `Ready` | Selected upcoming work that is fully specified and unblocked. |
| `In Progress` | Actively being implemented. |
| `Blocked` | Selected work that cannot currently proceed. |

Priorities are `P0` through `P3`. `P0` is a stop-the-line exception: do it above
everything else. It should be rare, assigned deliberately, and removed as soon as the
emergency is resolved. Priority does not replace state: a high-priority proposal is
still `Proposed` until accepted, and a high-priority accepted issue is not `Ready`
until it is sufficiently specified and selected for implementation.

## Placement policy: what lands in-tree

Cayu's backend extension points — including model providers, runners, workspaces,
vaults, artifact stores, and knowledge stores — are deliberate seams. The in-tree set
of adapters behind each seam is **curated**: it exists to prove the contract and cover
the foundational backends, not to absorb every vendor SDK.

- **Bug fixes to existing in-tree adapters are always welcome.** Provider, workspace,
  and runner changes should run the corresponding repository suite:

  ```bash
  uv run pytest tests/providers/test_provider_conformance.py -q
  uv run pytest tests/workspaces/test_workspace_conformance.py -q
  uv run pytest tests/runners/test_runner_conformance.py -q
  ```

- **New third-party integrations ship as standalone packages.** Implement the public
  contract and test it in that package. The repository suites above are deterministic
  behavioral references for Cayu's built-in adapters; they do not expose an external
  registration API, certify third-party packages, or ship in the installed wheel or
  source distribution. Vaults, artifact stores, and knowledge stores do not yet have a
  shared conformance suite. If a reusable external conformance harness would unblock an
  integration, open an issue so that contract can be designed explicitly.

  External artifact stores must also implement the cancellation-settlement
  contract on `ArtifactStore.put_bytes`: after dispatch, report exact committed
  state, positively proved absence, or bounded reconciliation-required evidence.
  Call `register_artifact_write_operation` after fixing the artifact identity and
  before dispatch, update its phase, and keep the registration open until the
  exact mutation is terminal. Its `record(...)` method publishes typed caller or
  late evidence and can attach it to the authoritative exception. The lower-level
  `record_artifact_write_settlement` helper remains available for already-terminal
  evidence without an active registration; it cannot finalize or bypass a
  registered operation. Keep a supplied operation ID unique while the current
  observer retains active or recorded evidence; duplicate registration fails
  before dispatch, and draining the record permits deliberate reuse. Do not infer
  absence from cancellation, timeout, or an
  unavailable read, and do not return an orphan candidate as `ArtifactMetadata`.
  An artifact store an application registers must also implement session closure
  claims (`supports_session_closure_claims`, `load_session_closure_claim`,
  `claim_session_closure` and `delete_session_closure_artifact`) for that
  application to delete sessions; without them `delete_session` and
  `DELETE /api/sessions/{id}` refuse with "Artifact store cannot fence session
  closure." See the artifact erasure contract in `docs/runtime-contracts.md`.

  A standalone adapter does not need in-tree placement to be a first-class integration;
  in-tree placement adds maintenance burden without adding capability for its users.
- **If your integration needs a capability the seam doesn't expose**, that's a feature
  request to widen the contract — never a special case for one adapter in core.
- A well-built integration PR can be technically flawless and still be redirected to a
  standalone package. That's a placement decision, not a verdict on the code.

## Development setup

Prerequisites: [uv](https://docs.astral.sh/uv/) and Python ≥ 3.11 (CI runs 3.14; uv
installs it on demand). Docker is optional. It is required for container-runner and
container-egress tests and for the default testcontainers-managed Postgres setup; the
Postgres tier can instead use a disposable external server with database-creation permission.
Recording tests require FFmpeg with the VP8 encoder on the application host
(`brew install ffmpeg` on macOS or `apt-get install ffmpeg` on Debian/Ubuntu).

```bash
git clone https://github.com/cayu-dev/cayu.git && cd cayu
uv sync --extra dev --extra server
```

### Tests

The [MCP client coverage matrix and Docker conformance gate](docs/mcp-conformance.md)
separate official HTTP scenario evidence from pinned SDK interoperability and
make unsupported or upstream-blocked scenarios explicit.

```bash
uv run pytest                                  # full suite, serial
uv run pytest -n 3 --dist loadfile             # full suite, conservative parallelism
uv run pytest tests/core -q                    # focused runs are fine while iterating
CAYU_TEST_STORES=sqlite uv run pytest tests/core/test_x.py  # the store variants a PR runs
python3 scripts/merge_test_durations.py --run <nightly-run-id>  # refresh .test_durations
```

Store-parametrized tests run every store (memory, SQLite and Postgres) by default.
`CAYU_TEST_STORES=sqlite`, which pull request CI sets, skips a memory or Postgres
variant when the same test with otherwise identical parameters has a SQLite variant.
Every store also runs for tests in storage modules (file names with `conformance`, `store`,
`storage`, `repository`, `migration`, `ledger`, `race` or `concurrency`) and for tests
whose names mention races, concurrency, competing, contention, interleaving, serializing,
locks or clocks (`keeps_every_store` in `scripts/ci_shard_plan.py`). Mark any other test
whose store variants all matter with `@pytest.mark.store_semantics`. Nightly,
release-tag and manual CI runs use `CAYU_TEST_STORES=all`.

The modern MCP stdio suite (`uv run pytest tests/core/test_mcp_stdio_modern.py -q`)
runs both deterministic fault fixtures and a real official MCP Python SDK server.
The SDK is pinned in the `dev` extra and `uv.lock`; it is not a Cayu runtime
dependency. The interoperability test runs during normal CI and checks discovery,
tool/resource operations, exact request metadata, and clean shutdown. Its separate
default-containment test requires supported Linux process enforcement.

Modern HTTP subscriptions are covered by
`uv run pytest tests/core/test_mcp_http_subscriptions.py -q`. This includes a
real localhost HTTP server from the same pinned SDK, verifies catalogue
reconciliation and server-side subscription cancellation, and requires local
socket binding. The bounded client example is
`uv run python examples/mcp_http_subscriptions.py <modern-http-url>`.

Modern stdio subscriptions are covered by
`uv run pytest tests/core/test_mcp_stdio_subscriptions.py -q`, including shared
reply routing, cancellation, refresh fencing, and official SDK interoperability.
Linux also exercises default process containment; other platforms exercise the
explicit graceful-cleanup mode. The provider-free observer is
`uv run python examples/mcp_stdio_subscriptions.py -- <server> [arguments ...]`.

For deterministic pre-commit, acknowledgement-loss, and ownership-handoff
coverage around durable session operations, use the repository-private
[Session operation publication fault harness](docs/session-operation-fault-harness.md).
It preserves each backend's real transaction boundary and must not be copied into
production code or the installed testing API.

The parallel command is safe with the default testcontainers-managed Postgres setup,
where each worker gets an isolated container. Each test module receives a uniquely
named database, keeping schema revisions and deployment alias keyrings isolated.
`CAYU_TEST_POSTGRES_DSN` may point at a shared disposable test server; its role must
be able to create and drop databases. The fixture removes each module's database
at teardown.

Postgres tests **skip automatically** when no disposable database is available. Two
ways to run them:

- Have Docker running — the suite provisions a disposable pgvector Postgres via
  testcontainers.
- Or point `CAYU_TEST_POSTGRES_DSN` at a **disposable** test server using a role with
  database-creation permission.

Cayu supports PostgreSQL 16, 17 and 18. The testcontainers server is PostgreSQL 16; set
`CAYU_TEST_POSTGRES_VERSION=18` for a digest-pinned PostgreSQL 18 image. With a DSN, the
same variable fails the tests when the server runs another major version.

Docker runner and egress tests require a running Docker daemon and skip automatically
when it is unavailable.

CI sets `CAYU_REQUIRE_POSTGRES_TESTS=1` (and the Docker equivalents) so a lost tier fails
loudly instead of hiding behind skips. You don't need those flags locally, but a PR that
touches stores, runners, or egress should be run at least once with the relevant tier
active. Do not set the runtime `CAYU_REQUIRE_POSTGRES` flag for tests: it makes every
Cayu SQLite store refuse to open, and the test suite refuses to start under it.

### Lint and types

CI enforces all three — run them before pushing:

```bash
uv run ruff check src/ tests/ examples/ scripts/ maintenance/
uv run ruff format --check src/ tests/ examples/ scripts/ maintenance/
uv run ty check src/cayu examples maintenance
```

Note: `ruff format --check` is a CI gate, not a suggestion. `ty` is the type oracle for
this repo; don't submit `mypy`/`pyright` suppressions.

### SQLite test resource ownership

Use the test-only `sqlite_resources` fixture for new or migrated SQLite fixture
lifetimes. Enter it **inside** the test's `asyncio.run()` coroutine, so cleanup
runs on the same loop as database work:

```python
def test_store(sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            store = resources.own(SQLiteSessionStore(resources.path()))
            # Exercise the real store; no production behavior is patched.

    asyncio.run(scenario())
```

Register dependent cursors after their connections; resources close in reverse
registration order. `own(..., kind="connection" | "cursor" | "registry")` also
supports explicit synchronous, nonblocking close methods. Blocking work belongs
in `resources.executor().submit(callable)` or a registered
`resources.thread(callable)` (start the returned thread explicitly).
Use `resources.task(coroutine)` for test-owned background operations. All such
work must reach a terminal state before database closure. Release test barriers
in `finally`; registration does not imply permission to kill an opaque operation.
Store-internal SQLite dispatch continues to use the production connection owner.

Cleanup has a five-second total bound, not a new SQLite busy timeout. It reports
the owning test, generated resource identity, kind and lifecycle state without
printing SQL, database contents, task names or exception payloads. Parameter values
are omitted from the diagnostic node ID. Failed work is reported even if it finished
before teardown. The fixture rejects an unentered or unclosed scope. A timeout
does not establish quiescence: the scope keeps ownership, and fault tests must
release their controlled worker and retry `aclose()` on the same loop before
returning. Do not delete an in-use database to make teardown appear successful.
No failed database or diagnostic bundle is uploaded or intentionally archived.

Migration is deliberately selective: the publication-fault conformance fixture,
knowledge owned-publication conformance, and task queue, claim-loss, cancellation,
generation and acknowledgement-loss conformance use this scope.
Existing backend-specific locking, migration and fault assertions remain in place.
Do not replace the SessionStore publication fault harness or change production
SQLite semantics to make a fixture pass; report a demonstrated runtime defect
separately under the durability program.

Run the scope and its repeated forward/reverse storage sequence:

```bash
uv run pytest tests/core/test_sqlite_resources.py -q
uv run pytest tests/core/test_sqlite_resources.py -q -n 2
```

The sequence runs the selected real storage groups three times in one interpreter,
checking that owned roots are removed. For a reproducible randomized development
order without installing a pytest plugin:

```bash
uv run python - <<'PY'
import random
import pytest
from tests.core.test_sqlite_resources import _STORAGE_CASES

cases = list(_STORAGE_CASES)
random.Random(1142).shuffle(cases)
for _ in range(3):
    result = pytest.main(["-q", *cases])
    if result:
        raise SystemExit(result)
PY
```

These sequences detect fixture carryover; they are not proof that every historical
late-suite SQLite timeout had the same cause. Expand migration only when diagnostics
identify another concrete ownership gap. Correctness tests use readiness events and
barriers; the scope's bounded thread polling is cleanup machinery, not a test oracle.

### Repository declarations

Change shared facts in their domain owner, then regenerate or validate their
consumers. Keep the owners small and independent.

| Fact | Canonical declaration | Derived consumers and checks |
| --- | --- | --- |
| Optional dependencies and the exact union for `all` | `pyproject.toml`: `project.optional-dependencies` and `tool.cayu.optional-dependency-policy` | Package metadata; `tests/core/test_optional_dependency_policy.py` derives the union, classification and support-bundle package inventory. Declare a reason for every exclusion. |
| Installed guide topics, filenames and descriptions | `src/cayu/cli/guide.py`: `_GUIDES` | CLI listing/help; required wheel/sdist files in `scripts/check_release_artifacts.py`; registry-driven CLI smoke and missing-guide tests. Import the registry directly without constructing the other CLI commands. |
| Package version | `pyproject.toml`: `project.version` | Installed distribution metadata; dashboard API generation reads that metadata, while the repository bundle writer reads TOML. The source-only fallback in `_version.py` is checked against TOML by `tests/cli/test_console.py`. |
| Server contract version | `src/cayu/_server_contract_version.py`: `SERVER_CONTRACT_VERSION` | Server discovery, generated dashboard release metadata, source-bundle manifest and release validation. |
| Durable label text bounds and unit | `src/cayu/_validation.py`: `LABEL_MAX_KEY_CHARS`, `LABEL_MAX_VALUE_CHARS`, `LABEL_TEXT_LENGTH_UNIT` | Python label/selector validation; generated `label-limits.ts`; dashboard label editing and Usage filtering. Shared boundary fixtures cover scalar text in both languages. |
| Aggregate label filter counts | `src/cayu/sessions/queries.py`: `MAX_AGGREGATE_LABEL_*` | Python aggregate filters and generated `label-limits.ts` for dashboard Usage filtering. |
| Evaluation suite/case text bounds and unit | `src/cayu/evals/corpus.py`: `EVAL_CORPUS_MAX_*_CHARS`, `EVAL_CORPUS_TEXT_LENGTH_UNIT` | Corpus, authoring, catalog and HTTP validation; generated `eval-text-limits.ts`; dashboard evaluation editors. |
| Dashboard inputs, toolchain, output roots and required generated files | `src/cayu/_dashboard_artifacts.py` | API generation, canonical build, source-bundle writer, installed bundle validation, release checks and ejected-build comparison. |
| Dashboard source inventory and digests | `src/cayu/cli/dashboard.py`: `render_dashboard_source_manifest`, `contents_digest` | The bundle writer records the actual source inventory and compiled digest; installed/release validation checks it against archive contents. Tests derive required generated paths from `_dashboard_artifacts.py`. |

For dashboard declarations, run the API generation and canonical build commands
below. Generated TypeScript has provenance headers; the dashboard README records
canonical sources and regeneration commands, including JSON outputs that cannot
carry a comment header. The editable source ZIP includes that README and its inventory
manifest. Check generation with `npm run check:api:repo` and
`uv run python scripts/build_dashboard_source_bundle.py --check`; validate built
archives with `uv run python scripts/check_release_artifacts.py dist/*`.

### Dashboard

Dashboard source checks require Node.js 22.18+, 24.11+ or 26+ (the versions Vite+ supports) and
npm. Lint, format, tests and the build run through Vite+ (`vp`). Run them from `dashboard/`:

```bash
npm ci
npm run lint
npm run format:check
npm run test
npm run typecheck
npm run check:api:repo
npm run build
cd ..
uv run python scripts/build_dashboard.py
uv run python scripts/build_dashboard.py --check
```

The canonical build requires a Git checkout and Docker with Linux/amd64 support.
It runs the existing `build:package` and license finalization in an immutable Node/npm environment, then
uses the existing source-bundle writer and release validator. The pinned image,
toolchain versions and input/output declarations live in `cayu._dashboard_artifacts`.
See [dashboard build instructions](dashboard/README.md) for the environment and inputs.
Commit both `src/cayu/server/dashboard/` and `src/cayu/data/dashboard_source/` when
dashboard source changes. `--check` rebuilds in isolation and reports stale outputs
without modifying the checkout. Local development and ejected applications still
use `npm run build` directly.

After a Python contract or release-version change, run `npm run generate:api:repo`
before the canonical build. If a reviewed dependency license changes, update
`dashboard/THIRD_PARTY_LICENSES.md` from the finalized build before regenerating.

### Pull request verification

Every ready pull request runs repository-wide static checks and the Python 3.14 regression
suite without coverage instrumentation. The PR gate targets approximately ten minutes;
configured job timeouts are ceilings, not measured completion times. See
`.github/workflows/ci.yml` for current limits. A small fail-open path selector additionally
runs the retained SQLite cancellation, package/sidecar, and dashboard gates whenever their
contracts can change. Pushes to `main`, release tags, and manual CI dispatch run every retained
gate. Each main run covers changes from any earlier run it cancels.
The Python test jobs live in `.github/workflows/python-tests.yml`, which `ci.yml` and
`nightly.yml` call with a store mode. Pull requests run SQLite store variants across 43
general shards, six Postgres shards, the host-journey lane and the browser-docker lane.
Release tags, manual runs and the nightly run every store across 32 general and twelve
Postgres shards. General and Postgres shards use four pytest workers with work stealing, so
idle workers take tests from a large file. The shards test on PostgreSQL 16. One more job,
outside the shard plan, runs the Postgres tests in `tests/**/test_*postgres*.py` (stores,
schema checks and migrations) on PostgreSQL 18: `python3 scripts/run_ci.py --lane postgres-18`. Ordinary process recovery regressions remain
in the PR gate. Tests marked `stress` or `qualification`, including full-scale evidence and
capacity checks, run separately across twelve single-worker shards in `qualification.yml`,
daily and on manual dispatch.

Shards do not wait for collection. `scripts/ci_shard_plan.py` assigns whole test files to
shards by bin-packing each file's summed `.test_durations` (files without timings get a
default weight). A file is split across shards only when one lane would spend more than
eight minutes on it (four for the single-worker qualification lanes); each piece takes a
fixed subset of the file's node IDs. Each shard
collects only its own files and applies its lane's marker expression, so every collected
test runs in exactly one shard of its lane. Print the plan with
`python3 scripts/run_ci.py --lane plan --stores sqlite` (or `--stores all`), and one shard's
files with `python3 scripts/ci_shard_plan.py --lane general-3`.

A single unsharded collection job runs alongside the shards. It reports import and
collection errors directly, checks whether more than 5% of collected tests lack timings
(a warning on pull requests and `main`, a failure where every store runs, such as the
nightly), and fails if a collected test belongs to a lane whose shards would not collect
its file (for example a `host_journey` marker applied from a helper the test module never
names). Run it locally with `python3 scripts/run_ci.py --lane collection` (no Docker daemon
required).

Every test job uploads its measured timings as a `test-durations-<lane>` artifact. Refresh
the snapshot from a completed nightly run, which also uploads the full `collected-test-ids`
list so removed tests are dropped:

```bash
python3 scripts/merge_test_durations.py --run <run-id>
python3 scripts/run_ci.py --lane plan --stores sqlite  # check the resulting balance
```

A pull request run refreshes the timings it measured but drops nothing; pass
`--input DIRECTORY` to merge artifacts you already downloaded. Qualification lanes upload
their timings from the separate Full-scale qualification workflow, so also merge a recent
run of it. A qualification test without a timing weighs nothing in the plan, and several of
them can land on one shard.

Which lane runs a test depends on markers that only collection resolves, so the planner
estimates it from the node ID and the test file. The collection job uploads
`test-lanes-<stores>` with each collected test's lane, and the merge script records in
`.test_lanes` the timed tests whose lane differs from that estimate. A nightly run refreshes
the `all` corrections and a pull request run the `sqlite` ones; refresh both when the plan
looks unbalanced.

Use the [CI timing reporter](docs/ci-timing.md) to compare completed workflows,
including retries, job waiting and individual step durations.
The same guide describes optional per-worker CPU, memory and I/O profiling with
`--profile-tests DIRECTORY` and worker-count experiments with
`--test-workers 1..8`. Defaults are four workers for parallel lanes and one
for qualification/host-journey lanes. The manual CI execution profiling workflow
compares representative shards without changing ordinary PR verification.

Deadline and cancellation tests should wait for the intended operation to start before
triggering their fault. Use explicit readiness signals or a controlled clock for unit
coverage, and reserve real wall-clock deadlines for integration checks with enough margin
for process startup. Keep cleanup ownership and settlement assertions intact; a successful
retry alone does not establish that an ownership failure is harmless.

Release tags rerun every retained gate and require full-scale qualification, add release-only
freshness and tag/version checks, and may publish the exact artifact validated by that release
path. Package verification builds one wheel and source archive, then checks those same archives
in parallel core, server, campaign, dashboard, authoring, coding, Docker, and service jobs.

When what `cayu new` writes changes (the scaffold modules, the web app templates, the recorded
preset trees), and on every push to main, one job per case generates a project from the
checkout and runs what the project's own generated CI runs: `uv sync`, its tests, `cayu check`,
and for a web app its smoke test, lint, typecheck and build. The cases are every preset, every
preset that has the web app without it, and the agent preset with organizations
(`uv run --no-sync python scripts/check_generated_project.py --list`). Run one locally with
`uv run --no-sync python scripts/check_generated_project.py CASE`; it needs Node, and Docker for
the cases with application tables.

Run the complete contract, including full-scale qualification, locally from a clean tracked checkout:

```bash
python3 scripts/run_ci.py --base origin/main --head HEAD
```

The command never fetches, pushes, comments, publishes, or changes remote state. It resolves the
exact checked-out head, rejects tracked worktree or index changes, and executes that commit in a
fresh detached worktree. Source untracked paths are recorded but never copied into the execution
checkout, so they cannot affect imports, test collection, or results attributed to the commit. The
runner revalidates the detached head and tracked tree before issuing successful proof. It runs the
hosted pull request lanes (`--stores sqlite`; pass `--stores all` for the release set) with
two concurrent general shards and writes
`/tmp/cayu-local-ci-proof-<sha>.md` with commands, results, durations, pass/skip counts, platform,
and limitations. Use `--all` to retain every optional PR lane regardless of changed paths. Set
`--jobs 1` for the lowest local resource usage or increase it up to `--jobs 43` on a dedicated
machine; specialist, database-conformance, SQLite, dashboard, and package lanes remain serial to
avoid compounding their resource contention.

Publication policy is intentionally separate from ordinary PR readiness. Only a tagged release
checkout with exactly one `v*` tag at `HEAD` may add `--publishing`; that mode includes immutable
tagged-note, source-version, and release-freshness validation. GitHub Actions invokes the same
canonical lane implementations from `scripts/run_ci.py`. Package commands live in the canonical
`scripts/package_ci_steps.yml` manifest consumed by that runner; ordinary PR verification records
the publication-only steps as explicit skips.

## Pull request process

### Keep PRs focused

One logical change per PR. Don't mix a bug fix with a refactor with a feature. Large
mechanical changes (renames, formatting) go in their own PR so review diffs stay honest.

### Requirements

- **Tests pass locally** (`uv run pytest`) along with ruff and ty (commands above).
- **Bug fixes require a regression test** that fails without the fix.
- **Features require tests and doc updates** (README, `docs/`, or docstrings — wherever
  the contract lives).
- **Contract changes require updating `docs/runtime-contracts.md`** when they touch a
  documented runtime boundary.
- **New dependencies need justification** in the PR description. Version constraints
  must reflect the compatibility range Cayu verifies and must not assume compatibility
  across breaking releases. Runtime (non-dev) dependencies need maintainer sign-off
  before you build on them.

### Commit messages

Imperative subject line, ≤ 72 characters, body explains *why* rather than *what*.
Conventional-commit prefixes (`fix(runtime): …`, `feat(workspaces): …`) are welcome and
match much of the existing history, but the imperative subject is the hard rule:

```
Fix budget reservation liveness and window accounting
feat(workspaces): bound SyncBinding tar transfers
```

### Branch naming

```
fix/short-description
feat/short-description
docs/short-description
```

### Maintainer releases

PyPI publishing requires external trusted-publisher, environment-protection,
and immutable-tag configuration in addition to the checked-in workflow. Follow
[the release runbook](docs/releasing.md) exactly; in particular, do not push a
release tag until every one-time security prerequisite is active.

Releases follow the [stability policy](docs/stability.md): it decides whether a
change needs a minor or a patch release, and every new release-note section
needs an upgrade summary and a `### Breaking changes` heading.

## Reporting issues

Use the issue templates. The short version:

- **Bugs**: cayu version, Python version, OS, which provider/runner/store you were
  using, a minimal reproduction, and the full traceback. A failing test is the best bug
  report there is.
- **Features**: describe the problem before the solution, and check the
  [placement policy](#placement-policy-what-lands-in-tree) if it's an integration.
- **Security vulnerabilities**: never open a public issue, pull request, discussion, or
  Discord thread — use [private reporting](SECURITY.md).

## Community

- **Discord**: [discord.gg/jWa3kKJ7R8](https://discord.gg/jWa3kKJ7R8) — questions,
  show-and-tell, and discussion that isn't an actionable bug or feature yet.
- **GitHub issues** — actionable bugs and concrete feature proposals.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE), the same license that covers the project.

The `browser-docker` specialist runs the shared real-browser fixture once for all of its checks; general shards exclude that marker.
