# Cayu Cloud CLI

The `cayu cloud` command group deploys and operates complete Cayu Agent applications.
Cayu Cloud is currently invite-only. `cayu cloud login` signs in to the production service
at `https://cloud.cayu.ai`; `cayu cloud login --api-url URL` signs in to another Cayu Cloud
install instead (see [Signing in to another install](#signing-in-to-another-install)). Run the
remaining commands from an Agent repository.

```console
cayu cloud login
cayu cloud whoami
cayu cloud deploy .
cayu cloud applications show --application my-agent
cayu cloud deployment list --application my-agent
cayu cloud deployment status DEPLOYMENT_ID
cayu cloud deployment timeline DEPLOYMENT_ID
cayu cloud deployment logs DEPLOYMENT_ID
cayu cloud service status --application my-agent
```

## Command inventory

`cayu cloud --help` is the authoritative summary, and `cayu guide cloud` the workflow for a
coding agent ([Teaching a coding agent the CLI](#teaching-a-coding-agent-the-cli)). The
top-level commands are:

- `login`, `logout`, and `whoami` for interactive identity, and `organizations` to
  [list and choose your Organizations](#organizations);
- `organizations limits show|set` for the Organization's
  [quotas or limits, what its Agents use against them, and its ceilings](#limits-and-ceilings);
- `organizations telemetry show|enable|disable` for whether its Agents
  [send their traces and counts to the install](#agent-telemetry);
- `organizations tool-guards show|set|exempt|unexempt|dry-run` for the
  [tool guards its Releases must keep](#tool-guards);
- `team members|roles|invitations|invite|revoke|set-role|remove` for
  [the Organization's members and invitations](#members-and-invitations), and
  `team people|agent-people|set-agent-people` for [who works with each Agent](#an-agents-people);
- `applications list|show|archive|archive-status` for Agent discovery and archive;
- `context use|show|clear` and `doctor` for connection selection and diagnosis, and `hosts` for
  [the hosts to allow behind a proxy or a sandbox allowlist](#hosts-to-allow);
- `init` and `deploy` for local project setup and publication, and for
  [deploying from a repository](#deploying-from-a-repository);
- `bundle` for [writing a deploy's source bundle to a file](#writing-the-bundle-to-a-file);
- `deployment list|logs|status|timeline|wait|source|promote|discard|retry|cancel|resume|destroy`
  and `rollback` for immutable releases, including [candidate releases](#candidate-releases),
  [downloading a release's source](#downloading-a-releases-source) and
  [cancelling, resuming and destroying a release](#cancelling-resuming-and-destroying-a-release);
- `runtimes list|status` for [retained runtime artifacts](#retained-runtime-artifacts);
- `service check|credentials|database|destroy|health|logs|pause|quarantine|redeploy|restart|resume|sleep|status|wake`
  for Agent infrastructure, [publishing its Release again](#redeploying-an-agents-service),
  [its own post-deploy check](#operator-check), [its health](#an-agents-health) and
  [its database's time](#checking-an-agents-database), and
  `schedule run` to run a schedule now;
- `env list|set|unset` for Agent-owned configuration, and `settings list|set|unset`
  for the Agent's [managed settings](#agent-settings);
- `data ls|cat|get|stat` to [read the files in an Agent's `/data`](#reading-an-agents-data-files);
- `database snapshot|snapshots|delete-snapshot|dump|restore|query|statements` to
  [snapshot, dump, restore and query an Agent's database](#snapshots-dumps-and-queries-of-an-agents-database);
- `sandboxes list|show|archives|logs` to [read an Agent's brokered sandboxes](#reading-an-agents-sandboxes);
- `activity status` to [read how Cloud reads an Agent's activity](#clouds-activity-reader), and
  `activity reader show|setup|restart` for an Organization admin to
  [set up or restart that reader](#setting-up-and-restarting-the-activity-reader);
- `activity runs` to [list an Agent's runs with their model cost and total it by
  day](#an-agents-runs-and-their-cost);
- `sessions chains|chain-check` to [read the event-chain hashes Cloud keeps for an Agent's
  sessions and check the Agent against them](#session-chain-hashes-kept-by-cloud);
- `compass agents|show|enroll|disable|verify|pass|passes|job|missions|findings|grants|model-runs|probe`
  for [Compass](#compass);
- `compound start|readiness|evaluation|approve-plan|list|status|watch|steer|pause|resume|stop|requests|candidates|decisions|changes`
  for [Compound missions](#compound-missions);
- `console list|insights|activity|create|rename|delete|show|stop|retry|wake|preview|instruct|answer|events|diff|restore|source|pull|push|deploy|pull-request|deploy-merged`
  for [Console projects](#console-projects), including
  [working on one with your own coding agent](#working-on-a-console-project-locally);
- `inbox list|count|mark-read|mark-unread|show|approve|deny|answer|dismiss|keep|drop|decisions` for
  [what your Agents are waiting on a person for](#the-organizations-inbox);
- `email show|set|senders|held|messages|activity|sending` for an Agent's [own email: its address, who
  may write to it, its mail and what the Organization may send](#agent-email);
- `notifications emails show|set` for
  [which notifications reach you by email](#your-notification-email);
- `notifications show|groups|destinations|agent-people|administrators` for
  [whom the Organization notifies, by email and in Slack](#the-organizations-notifications);
- `eval run|runs|compare|baseline` to [run an Agent's evals](#running-an-agents-evals) and
  read its eval runs;
- `api-keys create|list|revoke` for the Organization's
  [API keys](#organization-api-keys), as a signed-in admin;
- `gateway keys|models|providers|limits|timezone|usage` for the Organization's
  [Gateway keys, model policy, providers, limits and usage](#gateway-keys-models-limits-and-usage);
- `features list|show|enable|disable` for the Organization's
  [built-in features](#built-in-features), such as continuous improvement and Console;
- `cases status|enable|disable` to turn [Arena case review for an Agent](#arena-case-review-for-an-agent)
  on or off;
- `cases set-sealed-allowance|withdraw-sealed-allowance` to manage the sealed submission floor;
- `cases allowance|set-portable-allowance|withdraw-portable-allowance` to check submission limits and manage portable approval;
- `cases mission-policy|set-mission-policy|withdraw-mission-policy` to manage private trials;
- `cases write` and `cases writes list|show` to have Compass
  [write an Agent's cases](#writing-an-agents-cases-with-compass), `cases retry-writers` to
  [run its case writers again](#retrying-case-writers), and
  `cases list|show|confirm|discard` to [review the cases proposed](#reviewing-proposed-cases);
- `reach list|calls|grant|end|rotate` for [which of the Organization's Agents may reach which](#reach-between-agents)
  and the calls they made;
- `connectors` and `connections list|show|add|connect|authorize|check|activity|repositories|github-events|agents|rotate|remove|bound|bind|unbind` for the
  Organization's [connections](#connections) and [people's own](#peoples-own-connections);
- `gateway models list|use|reset` for an Agent's [models](#model-slots);
- `agent routes` and `agent call` to list and
  [call an Agent's own routes as you](#calling-an-agents-own-routes-as-you); and
- `evidence list|show|verify` for local content-free command records.

What spans the install rather than one Organization (creating and renaming Organizations,
moving an Agent to another one, its runtime record, Arena's enrollments, the install's
revision) is its operator's, with the install's own tool (`cayu-install`); see
[The install's operator](#the-installs-operator).

`deployment timeline` shows the release pipeline milestones and whether a failed
release can be retried or an active release can be cancelled. `deployment logs`
returns the Cloud-owned structured publication activity for that exact immutable
release. Both commands use authenticated, tenant-scoped customer API responses and
emit the same machine-readable JSON envelope as the rest of the Cloud CLI.

A wait is never silent: before it first sleeps, and again whenever that changes, it says on
standard error what it is waiting for and where things stand: which Release it waits for
and the status Cloud reports for it, or which Release the Agent's service should run and
which one it still runs. It stops as soon as Cloud reports a failed Release or service.

If a local deployment wait reaches its deadline while Cayu Cloud is still working, the
command exits `2` with category `deployment_still_running`; it does not report the Release
as failed or cancel it. The message names the Release, and the JSON error includes
`waited_seconds`, the current safe status and, when Cloud returned canonical IDs,
ready-to-run noninteractive `deployment status`, `deployment timeline`, and `deployment
wait` commands. Explicit `--context` and `--api-key-file` selections are preserved in those
commands. The validated application and deployment identifiers remain available
independently if the other identifier is invalid. Cayu Cloud owns final promotion and Agent
service publication, so these commands only need to observe the durable Deployment Operation
rather than reproduce those steps.

While it waits, the CLI rides out up to five consecutive unavailable, throttled or HTTP
5xx reads of the Release, because the Release keeps building in Cloud whether or not one
poll arrives. A request that fails before Cloud answers exits `2` with category
`api_unavailable`, `transport_error` naming how it failed (for example `read_timeout` or
`connect_failed`) and `request` naming it as `METHOD /path`. A later `deploy` of the same
source finds the same Release, so running it again is safe.

If release publication finishes but the Agent service is still starting when the same local
deadline expires, `deploy` exits `2` with category `service_still_starting` and a
ready-to-run `service status` command. Its message says what the CLI was waiting for (the
service to run which Release, and what it still runs). The error also carries
`waited_seconds` and, when Cloud reported one, `last_issue`: the last `web_not_ready`
message, which includes how long the web process has been starting. A timed-out service
teardown similarly reports `service_deletion_still_running`; neither result marks the
retained Cloud operation as failed.

## Teaching a coding agent the CLI

`cayu guide cloud` prints the workflow for operating an Agent from the CLI: check where a
command acts and pin each change there (`--organization` on `cayu cloud` changes, `--context`
when there is one), then the commands for deploys, status and logs, releases and rollback,
environment, settings and schedules, sessions and tasks, and the inbox. It points to each
command's `--help` for options.

The same page is the `cayu-cloud` skill for Claude Code and Codex. It ships in the `cayu`
package as a plugin, `cayu`, inside a plugin marketplace directory that `cayu guide
--plugin-dir` prints, so the skill an agent reads matches the CLI that project installs.
From the Agent's repository:

```console
claude plugin marketplace add "$(uv run cayu guide --plugin-dir)"
claude plugin install cayu@cayu
codex plugin marketplace add "$(uv run cayu guide --plugin-dir)"
```

and in Codex enable `cayu@cayu` (`[plugins."cayu@cayu"]` with `enabled = true` in
`.codex/config.toml`). For one Claude Code session, `claude --plugin-dir "$(uv run cayu guide
--plugin-dir)/cayu"` loads it without installing. The marketplace names the directory inside
that environment, so after recreating the environment somewhere else, add it again.

The skill is a plain `SKILL.md` folder and works without the plugin: copy
`cayu/skills/cayu-cloud` from that directory into a repository's `.claude/skills/` (Claude
Code) or `.agents/skills/` (Codex). A copy doesn't follow upgrades of `cayu`; the skill's
first step has the agent compare it with `cayu guide cloud`.

## What an Agent runs

`applications show --application NAME` shows what an Agent runs now: when it last served a
request, its selected release, when it was selected (promoted, or rolled back to), its source
repository and revision, and the Cayu runtime its image is built with, then any candidate or
in-flight release. It also takes the Agent positionally (`applications show NAME`), as it
always has; naming it both ways with different values is refused.
`deployment list --application NAME [--limit N]` lists the Agent's releases newest first
(20 by default) with their status, when each was created and selected, the source revision
and the Cayu runtime. Both print a table; `--json` prints the usual envelope, whose
`result` carries `schema_version` 1.

Selected isn't the same as serving. Cloud keeps the status of a release it refused to
publish, for example for the serving release's [unfinished
sessions](#unfinished-sessions): one a promotion selected first stays `promoted` and
selected while the previous release keeps serving, and only its `publication_error` says
so. Both commands mark such a release `not published` and print Cloud's reason and its hint
for getting past it under the release; `--json` keeps `publication_error` as Cloud returned
it. `service status` names the release the service runs as `deployment_id`.

```console
$ cayu cloud applications show --application my-agent
Agent: My Agent (my-agent)
Lifecycle: active
Last request: 2026-10-30 17:02Z
Selected release: dep_8k2m (version 1.4.0, promoted)
  Selected at: 2026-10-28 21:03Z
  Created at: 2026-10-28 20:51Z
  Source: https://github.com/acme/my-agent @ 3f2a9c1d0b7e4a5f6c8d9e0f1a2b3c4d5e6f7a8b
  Cayu runtime: cayu 0.16.1
  Cayu installed from: registry https://pypi.org/simple
Candidate or in-flight releases: none
```

Cayu Cloud reads the runtime version when it admits a release's source: every image is
built with `uv sync --frozen` from the source's root `uv.lock`, so the `cayu` version
that lock pins is the one the release runs. `deployment status` returns it as
`cayu_runtime` (`version`, `source` and `lock_digest`). Releases admitted before Cloud
recorded it, or whose lock pins no single `cayu` version, show "not recorded".

`deployment status|logs|timeline|wait|source|sbom` take a release id (`dep_...`) on its own: the
CLI asks Cloud which Agent the release belongs to, so `--application` is optional for them. A
Cloud from before that lookup still finds a release an Agent currently selects, and asks
for `--application` for any other release. `promote`, `discard`, `retry` and `rollback`
still require `--application`.

## When an Agent last served a request

`service status`, `applications list` and `applications show` say when the Agent's web
service last answered a request through Cayu Cloud's Agent router, as `last_request_at` (an
ISO 8601 time in UTC, or `null`). Use it to tell which Agents are still used before you
[archive](#archive-an-agent) one. Cloud records it to within about five minutes and
doesn't count its own reads (the inbox, session and activity reads, the home page probe).
`null` means none recorded: an Agent without a web process, one that has served nothing
since Cloud began recording, or a Cloud from before it did, which leaves the field out; the
CLI then gives `null` too. `applications show` prints it as `Last request: 2026-10-30
17:02Z`, or `Last request: never recorded`.

```bash
cayu cloud applications list | jq -r '.result.items[] | "\(.id) \(.last_request_at)"'
```

## Downloading a release's source

`deployment source RELEASE --output DIR` downloads the source bundle `cayu cloud deploy`
uploaded for that release and extracts it into DIR, which it creates when it is missing and
otherwise must be empty. The project's files land directly in DIR (the bundle keeps them
under `source/`). `--archive` writes the `.tar.gz` itself as the file `--output` names
instead, and never replaces an existing file. Like `deployment status`, it takes a `dep_...`
id without `--application`.

```console
$ cayu cloud deployment source dep_8k2m --output ./dep_8k2m
Extracted 214 files and 1 link (3184211 bytes) from release dep_8k2m into /work/dep_8k2m.
Verified digest sha256:9f3c...
$ cayu cloud deployment source dep_8k2m --output dep_8k2m.tar.gz --archive
```

Cloud sends the bundle's SHA-256 with it, and the CLI refuses a download that doesn't
match, writing nothing (`source_digest_mismatch`). Extraction checks every member before it
writes anything and refuses the whole bundle (`source_bundle_unsafe`) for an absolute path,
a `..` segment, a name listed twice, a member written through a link, a device or fifo, or
a link that leads outside DIR, also through a chain of the bundle's own links. Names are
compared the way macOS and Windows compare them, ignoring case, so two names that differ only
in case are refused as a duplicate and `UP` follows a link named `up`. A bundle that unpacks
to more than 100,000 members or 512 MiB of files is refused (`source_bundle_too_large`) as its
headers are read; tar metadata (a long name, PAX records) over 64 KiB is refused too. Python's
`data` extraction filter adds its own checks; a Python without it (3.11 before 3.11.4) refuses
to extract (`source_extraction_unsupported`) and only `--archive` works there. The download
and the extracted files are staged in hidden `.cayu-source-` entries inside DIR (so DIR may be
a mount point or sit under a read-only directory) and published only when all of them are
there. Publication works relative to open directory descriptors and never follows a link
below DIR, so a directory another user swaps for a link meanwhile is never written through;
Windows, which lacks these calls, only keeps the archive (`source_extraction_unsupported`).
Every file, directory and link is created under a name that must not exist yet, so nothing
another process puts in DIR meanwhile is replaced: the command refuses (`output_exists`) and
keeps already-published files for inspection. A failed publication may leave a partial tree;
the error says to inspect DIR and retry with a new or empty directory. Automatic rollback
cannot safely distinguish a published file from a concurrent replacement at the same name.
An archive refused before publication leaves no extracted files. An existing empty DIR keeps
its permissions, and `--output .` extracts into the current directory when empty. `--archive`
keeps the bundle as it is for
inspection. `--json` prints the usual envelope, whose `result` has `output`, `format`
(`directory` or `archive`), `digest`, `bytes` (the archive's size), `files`, `links` and
`file_bytes`.

Cloud refuses with an error `code`:

- `source_not_uploaded` when the release was built from a connected repository: there is
  no uploaded bundle, and the error names the `repository` and `revision` to fetch from it;
- `source_bundle_expired` when Cloud no longer keeps that release's bundle;
- `release_not_found` for a release the Agent doesn't have;
- `developer_required`, `agent_not_yours` or `key_scope_required` when the login or API key
  may not read the Agent's source; and
- `source_bundles_unavailable` when Cloud can't read bundles right now; run it again later.

A Cayu Cloud from before this download answers with category
`source_download_unsupported`.

## Downloading a release's SBOM

When SBOM admission refuses a release, `deployment wait`, `deployment logs` and `deployment
timeline` name the vulnerable packages, but Cloud keeps at most 50 of them. `deployment sbom
RELEASE` saves the whole CycloneDX SBOM that Cloud scanned, exactly as the release's image
build wrote it, to a new file: `--output FILE`, or `RELEASE.cdx.json` in the current directory
without it. It never replaces an existing file (`output_exists`). Like `deployment status`, it
takes a `dep_...` id without `--application`.

```console
$ cayu cloud deployment sbom dep_8k2m --output sbom.cdx.json
Wrote the SBOM of release dep_8k2m to /work/sbom.cdx.json (48213 bytes, 212 components, CycloneDX 1.5).
Verified digest sha256:4be1...
$ jq -r '.components[] | "\(.name) \(.version)"' sbom.cdx.json | grep -i pypdf
pypdf 6.21.2
```

Cloud sends the SBOM's SHA-256 with it. The CLI writes nothing when the download doesn't
match it (`sbom_digest_mismatch`) or isn't a CycloneDX JSON document (`sbom_invalid`).
`--json` prints the usual envelope, whose `result` has `output`, `format` (`CycloneDX`),
`spec_version`, `components` (how many it lists), `digest` and `bytes`.

Cloud refuses with an error `code`:

- `release_sbom_not_found` when the release's image was never built (it stopped before
  `image_built`), so there is no SBOM; the error's `status` is the release's status;
- `release_sbom_removed` when the release was destroyed, which removes its build evidence;
- `release_not_found` for a release the Agent doesn't have;
- `agent_not_yours` or `key_scope_required` when the login or API key may not see the Agent
  (an API key needs `read`); and
- `release_sboms_unavailable` when Cloud can't read SBOMs right now; run it again later.

A Cayu Cloud from before this download answers with category `sbom_download_unsupported`.

## Initialize an Agent project

`cayu cloud init` writes `cayu-cloud.toml`. For a project with a `[tool.cayu]`
factory it writes a web process that runs `cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000`.
For a project that declares `[tool.cayu.workers]` it also writes a `[worker]` that runs
`cayu worker NAME`, next to `[web]` when there is one; without it, runs the web process
queues for the worker would never execute. When the worker's entrypoint returns
`run_task_worker_until_idle`'s result once `worker_until_idle_requested()` is true, init
writes `cayu worker NAME --until-idle`, which Cloud starts only when work is due (below);
otherwise a note says the worker runs all the time and why.
An entrypoint that creates tasks itself when it runs (it builds a `TaskCreate`), such as
timers for the pauses a sweep finds, gets the flag only when the app factory also builds a
runtime hook whose `after_session_interrupted` creates tasks of the same `type` through
its context, as `PauseTimers` in `cayu guide long-running` does: otherwise no task would be
due to start the worker after a session pauses. An entrypoint init can't read, such as one
from a library or one a call builds, gets no flag, and the note says so; add it yourself
when the entrypoint supports it. Cayu Cloud runs one worker process per Agent,
so with several workers init writes the first one declared and names the others in
`result.notes`; combine them into one worker entrypoint, or run the ones that work on a
timetable as [`[[schedules]]`](#schedules). A project with neither
gets a worker that runs its only console script, or `python -m PACKAGE`.
`result.worker.command` reports a worker written next to `[web]`.

`capabilities` lists what the Agent's Releases declare they need from Cayu Cloud. Init
writes `["model.generate"]`, for an Agent that calls models. An Agent that calls no model
and needs nothing else declares an empty list, `capabilities = []`, and deploys like any
other. The field itself is required: a `cayu-cloud.toml` without it, or with a value that
isn't an array, is refused with `manifest_invalid`, so a file that forgot it is never read
as declaring nothing.

`--schedule NAME=EXPRESSION=COMMAND` (repeatable) writes a [`[[schedules]]`](#schedules)
entry, and `--schedule-timezone ZONE` sets the time zone of every one given, for example:

```bash
cayu cloud init . \
  --schedule 'morning=cron(0 8 ? * MON-FRI *)=python -m courier digest --slot morning' \
  --schedule 'evening=cron(0 17 ? * MON-FRI *)=python -m courier digest --slot evening' \
  --schedule-timezone America/Los_Angeles
```

`--force` replaces an existing `cayu-cloud.toml` but keeps what init never writes:
`home`, `[env]`, `[storage]`, `[webhooks]`, `[operator_check]`, `[[schedules]]` and
`[session_replacement]`. A `--schedule` with the name of a kept schedule replaces it.
`result.kept` names what it kept, and `result.replaced` the fields init generates that
the old file set to something else (a hand-raised `cpu_millis`, an `idle_timeout_seconds`
under `[web]`), so they can be set again; both are repeated in `result.notes`. A kept
value TOML can't write back as it was read (a date or time) stops init with
`manifest_invalid` before anything is written.

`cayu cloud init --check` writes nothing. It reads the existing `cayu-cloud.toml` the way
`cayu cloud deploy` reads a local source, with the same loader and Cloud's own
[schedule rules](#schedules), builds the same source bundle without uploading it, and runs
the deploy check's file checks on the `cayu serve` command, with no login. It doesn't boot the
project, which opens (and can create) its stores, so for a public service its `deploy_check` is
`skipped` and names `cayu check --deploy --fail-on warning --json`, which the deploy also runs. It answers `operation` `init.check` with the
processes and schedules it read (each schedule's `timezone`, UTC unless it sets one), or
the error the deploy would stop with, such as `manifest_invalid`, before uploading anything.

Outside `--dev`, the `cayu serve` command needs the `server` extra of `cayu` and a
`[tool.cayu.serve].auth` target, so init checks `pyproject.toml` first:

- If the `cayu` requirement in `[project].dependencies` lacks the `server` extra,
  init adds it (for example `cayu[postgres]==0.8.1` becomes
  `cayu[postgres,server]==0.8.1`). Run `uv lock` afterwards and commit both files;
  Cloud installs from `uv.lock`.
- If no auth target is configured, init adds:

  ```toml
  [tool.cayu.serve]
  auth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"
  ```

  This target reads HTTP Basic credentials from `CAYU_OPERATOR_USERNAME` and
  `CAYU_OPERATOR_PASSWORD`, which Cayu Cloud provides to each Agent. Read them with
  `cayu cloud service credentials --application APP`.
- That module ships only in cayu releases newer than 0.8.1. When the `cayu`
  requirement still allows 0.8.1 or older (for example `cayu[postgres]==0.8.1` or
  `cayu>=0.8`), or a `[tool.uv.sources]` entry installs cayu from somewhere that
  can't be shown to contain the module, init instead creates
  `server_auth.py`, which builds `BasicAuth` from the same two variables and works
  on every release, and sets `auth = "server_auth:OPERATOR_BASIC_AUTH"`.
  `result.serve.auth_module` reports it; commit it with `pyproject.toml`. Init never
  replaces an existing `server_auth.py` or `server_auth/`; it refuses instead and
  lists the requirement edits (including development pins) that would let you use
  the ready-made target. After the project requires a newer release you can switch
  to the ready-made target and delete the file. A `[tool.uv.sources]` path source
  counts only when it is a wheel, a `.tar.gz` source distribution, or a source tree
  that contains `cayu/server/environment_auth.py`; archives are read by file name
  only. Its path must be relative and stay inside the project, and any symlink on
  the way must be relative and stay inside it too, since Cloud builds a copy of the
  project somewhere else. The deploy must [upload](#what-a-deploy-uploads) that
  archive or module file and each of those symlinks. A git, URL, or index source
  never counts.
- An existing auth target is never replaced; init reports that it left it alone.
  A project with a `service_factory` keeps its own product and Developer dashboard access.

`result.serve` lists each change in `pyproject_changes` and any `next_steps`. When
the edit is not safe, for example dynamic dependencies, no `cayu` requirement, or a
requirement string that appears more than once, init exits `2` with category
`serve_setup_required` and the exact edits to make, without writing either file.
Projects generated by `cayu new` already include both settings, so init leaves
them unchanged. See [Project server process](project-server.md#serve-the-developer-dashboard)
for custom authentication.

Init also writes `[sign_in]` and reports its mode as `result.sign_in`. It writes
`mode = "cloud"`, so Cayu Cloud signs people in to the Agent's pages, when
`[tool.cayu.serve].auth` is (or init sets it to)
`cayu.server.environment_auth:OPERATOR_BASIC_AUTH` or `OPERATOR_ONLY_AUTH` (the
organizations capability's, as in the b2b preset, which keeps people signed in as Cloud
members off the Developer dashboard), both of which accept Cloud's sign-in, and for a
worker, which has no pages. Otherwise it writes `mode = "own"`: a project with a
`service_factory`, an auth target of the project's own, or the generated
`server_auth.py` keeps its own sign-in. See
[Sign-in and home page](#sign-in-and-home-page).

For a project generated with `cayu new --with app-database`, init also writes
`[database]` with `migrate = "alembic upgrade head"` and reports it as
`result.database.migrate`. See
[Application database migration](#application-database-migration).

## Agent processes on Cayu Cloud

This section is what an Agent's code can count on once it runs on Cayu Cloud. A
`cayu-cloud.toml` declares up to three kinds of process, all built from one
immutable Release image:

- `[web]` runs one long-lived task serving `port`, reached at the Agent's own
  address. Cloud probes it for readiness (`[web] ready_path`, below) and may
  let it sleep when idle and wake it on the next request.
- `[worker]` runs one long-lived task with no inbound traffic, for example
  `cayu worker NAME`. Cloud runs at most one worker table per Agent and restarts
  the task if it exits.
- Each `[[schedules]]` entry starts a separate short task at the times its
  `expression` names. An Agent declares at most 100 schedules, each with a unique
  `name` of lowercase letters, digits and interior hyphens (at most 63
  characters).

`entrypoint` is used only when the manifest declares none of these. Web, worker
and schedules share the Release image, the Agent's environment variables
(`cayu cloud env`), and `/data`. When Cloud provisions the Agent's PostgreSQL
database, every process gets it as `CAYU_DATABASE_URL` together with
`CAYU_REQUIRE_POSTGRES=1`, so Cayu's SQLite stores refuse to open; keep durable
state in that database. With the database, every process also gets
`CAYU_MEMORY_EVIDENCE_KEY`, the Agent's own stable key for automatic memory's recall
evidence, which Cloud generates once and keeps in the Agent's secrets. A project
made by `cayu new` reads it in place of its git-ignored `data/memory-evidence.key`,
which a deploy doesn't upload. Cloud sets these names itself, and `cayu cloud env set`
refuses them.

Cloud runs each `command` without a shell. It splits the string the way a POSIX
shell splits words (quotes group, nothing is expanded) and starts the program
directly, so pipes, `&&`, redirects and `$VARIABLE` don't work. Wrap such a
command in `sh -c '...'`; the image has the BusyBox `sh`, not `bash`.

### The Agent's model provider

Where the install runs its Gateway, every Agent process gets the Gateway's address as
`CAYU_GATEWAY_BASE_URL` and the Agent's own Gateway key as `CAYU_GATEWAY_API_KEY`.
An Agent that chooses no model provider of its own also gets `CAYU_PROVIDER=cayu-gateway`,
so a project made by `cayu new` calls models through the Gateway with nothing set. Its
model is its `primary` [model slot](#model-slots)'s: the slot's default until someone
chooses another approved model with `cayu cloud gateway models use`. An Agent chooses its own
provider by setting `CAYU_PROVIDER` or a provider key (such as `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY`) with `cayu cloud env set` or in the manifest's `[env]`; the Gateway's
address and key are still set beside them, so `CAYU_PROVIDER=cayu-gateway` alone moves it back.
`cayu cloud deployment timeline` notes which provider each publication gave the Agent.

Each Organization starts with a model policy the install's Gateway gives it: every model
the install's catalog serves, under the install's default spending caps.
`cayu cloud gateway models list --application AGENT` shows the models the Agent may use and
whether each of its models is among them, and an admin changes them with
[`cayu cloud gateway models set`](#models). A slot whose model isn't approved refuses
new sessions with `model_not_approved`.
A deploy that waits for its service and `cayu cloud service status` warn about each such slot,
with its model, the approved models and the command that chooses one.
Cloud learns a release's slots shortly after it is ready, so a deploy can end before it
could warn; `service status` afterwards says.

On an install without a Gateway, Cloud sets none of these: set `CAYU_PROVIDER` and the
provider's key yourself, the key as a secret (`cayu cloud env set NAME --secret`).

### What keeps running

- The web process sleeps once it has been idle for its idle timeout: Cayu Cloud's
  default (15 minutes on Cayu's own Cloud), or `[web] idle_timeout_seconds`
  (60–86400). The next request wakes it, which takes a minute or more. While it
  sleeps, nothing it started runs: no background tasks, loops or watchers that
  it started from its lifespan.
- A worker run with `--until-idle` runs only when its work is due. Cloud reads when
  the Agent's tasks are next due from the schedule the web process serves, and from
  each run's last line, starts the worker then, and lets it exit once nothing is
  left, so an idle Agent costs nothing. The worker's `query` must claim every task
  type the Agent schedules, `cayu.session-wake.v1` and the external-wait types
  included where it uses them. Any other worker never sleeps: Cloud keeps it
  running and restarts it if it exits.
- A run of such a worker that is going when a new release is published finishes on
  the release it started from, so a fix you deploy doesn't reach the task it holds.
  `deploy`, `service status` and `service restart` warn while that lasts, naming the
  run's release and start time (`run_release` and `run_started_at` under `result.wake`,
  or under `result.service.wake` for `deploy`). To stop it sooner, run `service pause` and
  then `service resume`: Cloud starts a worker of the serving release once the task's
  lease has expired. A restartable task can then run again from its saved steps, when a
  worker may settle its lost claim: one declared the only worker, or one whose ids come
  from `cloud_worker_id` ([how](triggering-runs.md#when-a-worker-dies-mid-task)). An older
  Cloud doesn't say which release a run is on, and nothing is printed.
  A worker that declares `until_idle = true` has its run handed over instead
  ([below](#handing-a-run-over-on-a-deploy)).
- Work that must keep going without requests therefore belongs in `[worker]`:
  polling an inbox or a queue, task workers (`run_task_worker`), timers, and event
  watchers. Declare it in `[tool.cayu.workers]` and `cayu cloud init` writes it as
  `[worker]` (`cayu worker NAME --until-idle` when it supports it). Work that runs at fixed times belongs in
  `[[schedules]]`. Don't also start the same work in the web process, or two
  processes will do it.
- External-event waits hosted with `app.host_external_waits(...)` already split this
  way: `cayu serve` takes their webhooks and the worker continues the waiting
  sessions. List the delivery path under
  [`[webhooks] paths`](#webhooks-to-a-sleeping-agent); see
  [external-event waits](external-event-waits.md#run-them-from-cayu-serve-and-cayu-worker).
- `idle_timeout_seconds` can't turn sleep off, and no other manifest value does.

### How the worker stops

A deploy, restart or pause stops the worker with `SIGTERM` and kills it 30
seconds later. A worker that needs longer to finish what it's doing declares its
own grace, a whole number of seconds from 10 to 120 (ECS's largest stop
timeout):

```toml
[worker]
command = "cayu worker sync"
stop_grace_seconds = 120
```

Cloud passes it to the platform and, for a `cayu worker` command that doesn't
set `--shutdown-grace-seconds` itself, sets that flag to the grace less 5
seconds, so the worker's cooperative shutdown finishes before it's killed. Any
other command has to stop within the grace on its own. The web process and
schedules keep 30 seconds. A longer grace makes a deploy that replaces the
worker take up to that much longer, because the old worker stops before the new
one starts. The value is part of the Release; a manifest without it sends the
same payload as before. A Cayu Cloud release that predates the key refuses it.

A task the worker can't finish or hand back within the grace stays fenced; see
[a deploy during a long task](project-workers.md#a-deploy-during-a-long-task).
`cayu cloud service status` reports such tasks (below).

### Handing a run over on a deploy

`until_idle = true` under `[worker]` declares that the command runs what is due, prints
its result and exits. Cloud then starts it only when there is work, as it does a
`cayu worker NAME --until-idle` command without the key, and also stops its run once a
later release serves and starts that release's worker right after. Without the key a
`cayu worker NAME --until-idle` run finishes on its own release. `service restart`
replaces a run the same way. A deploy doesn't wait for, or refuse on, a restartable task
the run holds; it still does for any other. Declare it only when the worker's tasks can be
stopped and run again ([what that asks of a
task](../src/cayu/guides/lost-worker.md#hand-the-task-over-on-a-deploy)).
For a `cayu worker` command the key doesn't replace the flag: only `--until-idle` makes
the entrypoint run until idle, and `cayu check --deploy` warns
(`WORKER_UNTIL_IDLE_FLAG_MISSING`) when the key is declared without it.

```toml
[worker]
command = "cayu worker sync --until-idle"
until_idle = true
woken_only_by_cloud = true
```

A command that isn't `cayu worker` may declare it too, when it behaves as
`--until-idle` does: it prints the whole result of `run_task_worker_until_idle` as one
JSON line at the end of its output (`print(result.model_dump_json(), flush=True)`), as
`cayu worker` does, so Cloud reads every wake time in it, `next_expiry_at` as well as
`next_available_at` ([run due tasks and exit](project-workers.md#run-due-tasks-and-exit)).

`woken_only_by_cloud = true` declares that all of the worker's work reaches it through
Cloud, so Cloud doesn't wake it every fifteen minutes when it can't read the Agent's
schedule. It needs a worker that runs until idle. Both keys take only `true`, and
`until_idle` can't be combined with `drain_seconds`.
A worker runs until idle when it declares `until_idle = true`, or when its command is
one Cloud reads as `cayu worker NAME --until-idle`: `cayu worker` or `python -m cayu
worker`, any path to either, with the flag before any `--` and no wrapper such as
`uv run` or `sh -c`. `cayu check --deploy` and `cayu cloud deploy` refuse a manifest
that breaks these rules. A manifest without the keys sends the same payload as
before, and a Cayu Cloud release that predates them refuses them.

### Draining the worker a deploy replaces

A worker can instead keep running after a later release replaces it, for up to
`drain_seconds` (a whole number from 60 to 172,800, which is 48 hours), and finish the
tasks it holds while the new release's worker takes every new task:

```toml
[worker]
command = "cayu worker sync"
drain_seconds = 10800
```

It is the replaced release's value that counts, so the first release that declares it is
still replaced at once. Cloud drains only an Agent with its provisioned database, since
two workers run side by side, and both see the same `/data`. `cayu worker` asks Cloud
whether its release is draining and, once it is, stops claiming and exits when its tasks
finish ([a deploy during a long task](project-workers.md#a-deploy-during-a-long-task));
another worker command keeps claiming until Cloud stops it at the deadline. The value is
part of the release; a manifest without it sends the same payload as before. A Cayu
Cloud release that predates the key refuses it. `cayu cloud service status` lists each
drain while it lasts, with its deadline and the time left, and `cayu cloud deployment
status` lists the drain a release's publication started.

Before it uploads anything, `cayu cloud deploy` reads the Agent's claimed and running
tasks through the Agent's own task API
([reading an Agent's state](#reading-an-agents-state-from-the-cli)) and, when there
are any, prints a warning to standard error naming them (up to 20 of each) and adds
it to the JSON `warnings`. The JSON `result.running_tasks` has the list (`status`
`read`, with `complete` false when there were more), `not_running` when the service
is stopped or absent, or `unavailable` with the reason the read failed, which never
stops the deploy. An Agent without a `[web]` process has no Cayu API to read, so its
tasks are reported `unavailable` (`no_address`): its worker may still be running them.
Cayu Cloud's deploy check then covers these tasks with the session choice below: `wait`
holds the publication until they finish, `block` refuses, and `proceed` interrupts only
the tasks `--acknowledge-session` names (by task ID, or `'*'`). Once the release is
published, the JSON `warnings` also name the tasks it interrupted, a Cayu Cloud whose
check predates tasks (so the choice didn't cover them), and the drain of the replaced
worker. A candidate release (`--no-promote`) lists the tasks for its later promotion
(`result.running_tasks.candidate`). An Agent with no selected release skips the check.
Reading an asleep Agent wakes its web process.

### A release the tool guards couldn't check

When the Organization keeps tool guards, Cayu Cloud decides each release against them when it
admits it, and keeps the decision in the `tool_guard` field of the release's read by id. A
release it couldn't check for a guard that is on (its check couldn't run, or its `cayu` can't
report the guard's diagnostic) is admitted with one warning per guard, saying why. Once it has
followed the release past its admission, `cayu cloud deploy` reads that decision and adds its
warnings to the JSON `warnings`, with the decision in `result.tool_guard`; `cayu cloud
deployment status` does the same from the release it reads. A Cayu Cloud without tool guards
answers no field, and nothing is added; `--no-wait` doesn't read it.

### Schedules

Cayu Cloud runs each schedule as a Kubernetes CronJob. `expression` is evaluated in UTC,
or in the schedule's `timezone`, and takes one of these forms:

- a CronJob's own schedule, `MINUTES HOURS DAY-OF-MONTH MONTH DAY-OF-WEEK`, such as
  `0 14 * * MON-FRI` for 14:00 UTC on weekdays. Months are 1-12 or `JAN`-`DEC` and days
  of the week 0 (Sunday) to 6 (Saturday) or `SUN`-`SAT`. Each field takes `*`, values,
  lists, ranges and steps, such as `*/5` or `1-5/2`;
- a macro: `@yearly`, `@annually`, `@monthly`, `@weekly`, `@daily`, `@midnight` or
  `@hourly`. `@every` is refused: it counts from the last run, not on the clock, so use
  `rate()` or cron fields;
- `rate(VALUE UNIT)` with a unit of `minute`, `hour` or `day` for a value of 1
  and `minutes`, `hours` or `days` otherwise, such as `rate(15 minutes)`. Runs start on
  the clock, so the value must be a minute rate that divides an hour, an hour rate that
  divides a day, or `rate(1 day)`;
- `cron(MINUTES HOURS DAY-OF-MONTH MONTH DAY-OF-WEEK YEAR)` with six fields, such as
  `cron(0 14 ? * MON-FRI *)`. Here numbered days of the week run from 1 (Sunday) to
  7 (Saturday), and the year is `*` or `?`.

When both day-of-month and day-of-week are set, a run starts when either matches:
`0 3 1 * MON` runs on the first of the month and on every Monday. `L`, `W`, `#` and a
year limit are refused, since a CronJob can't run them.

Runs of a schedule never overlap: while one is still going, Kubernetes doesn't start the
next, so a run that outlasts its interval makes the schedule skip one. Each run's output is in
`cayu cloud service logs --process schedule:NAME` ([reading logs](#reading-an-agents-logs)).
`cayu cloud deploy` and `cayu cloud init --check` apply these rules before anything is
uploaded. A Cayu Cloud that predates some of these forms refuses a Release that uses
them, and its error names the forms it takes.

`timezone` names the IANA time zone the expression is read in, so a schedule fires at
the same local time all year, across daylight-saving changes. Without one it is UTC. A
`rate()` expression counts an interval rather than a time of day, so it takes no time
zone, and an unknown zone is refused. The time zone goes only there: `TZ=` or `CRON_TZ=`
in the expression is refused. A time that a clock change skips or repeats (between 1 AM
and 3 AM in `America/Los_Angeles`) follows Kubernetes, so a run then can be skipped or
start twice; choose another hour, or UTC, for a schedule where that matters:

```toml
[[schedules]]
name = "morning"
command = "python -m courier digest --slot morning"
expression = "0 8 * * MON-FRI"  # 8:00 AM Pacific, winter and summer
timezone = "America/Los_Angeles"
```

A schedule without `timezone`, or with `timezone = "UTC"`, sends the same manifest as
before. A Cayu Cloud that predates schedule time zones refuses any other with
`schedule_timezone_unsupported`; nothing is deployed.

`cayu cloud schedule list --application AGENT` lists the schedules of the Agent's
selected release: each one's `name`, `expression`, `timezone` (`UTC` when it sets none)
and `command`, and its `input` when it has one.

A schedule can carry a JSON `input`, a table, array, string, number or boolean
of at most 4096 bytes as compact JSON once escaped (quotes and backslashes take
two bytes, other non-ASCII characters six). Each run gets it as
`CAYU_SCHEDULE_INPUT`, compact JSON with sorted keys, beside
`CAYU_SCHEDULE_NAME`; scheduled tasks have no standard input, so the command
reads the variable. The input shows in the schedule and its tasks, so it must
never hold a secret. A schedule without `input` sends the same manifest as
before, and `cayu cloud deploy` checks the input before uploading:

```toml
[[schedules]]
name = "pricing"
command = "python -m pricing.run"  # reads CAYU_SCHEDULE_INPUT
expression = "rate(6 hours)"
input = { prompt = "Look for new pricing pages", limit = 20 }
```

`cayu cloud schedule run NAME --application AGENT` starts one run of a deployed
schedule now, as its expression would, and prints the run Cloud started (its
output is in the logs); `--input JSON` gives that run its own input instead of
the schedule's. A Release that declares no such schedule is refused with `code`
`schedule_not_found`. While Cloud deploys or changes the Agent's service it refuses the
run, and `--wait` sends it again once that finishes ([while the service
switches](#while-the-service-switches)); so do the `service` changes below.

`cayu cloud schedule runs --application AGENT [NAME]` lists the schedule runs
Cloud still keeps, newest first, as a table (`--json` prints the JSON envelope):
each run's status (`pending`, `running`, `succeeded` or `failed`), whether the
schedule or a `schedule run` started it, when it was created, started and
finished, and its exit code. A pending or failed run also says why. A run whose
pod no Agent node has room for stays `pending` and writes no log lines, so this
is where its reason shows, with the scheduler's own message (such as `0/6 nodes
are available: 6 Insufficient cpu`). `schedule run --wait-for start` then waits
until the run's process starts, and `--wait-for finish` until the run finishes,
for up to `--wait-seconds` (1,800 by default), polling every `--poll-seconds`
and writing each change of the run's status to standard error. The command
prints the run with its last state in `run_state`. It exits `2` with category
`schedule_run_failed` when the run fails, or `schedule_run_wait_timeout` when
the time runs out first, and the error's message and `run` say why. A Cayu Cloud
that doesn't list schedule runs answers `schedule_runs_unsupported`.

`cayu cloud service pause --application AGENT` scales the worker to zero and
stops the schedules starting runs; runs already started finish, and the web
process keeps serving, so people can still open the Agent and decide what waits
on them. A pause outlasts deploys, rollbacks, environment changes and restarts
until `cayu cloud service resume`; `service destroy` clears it. Both are
idempotent and print the service, whose `paused` and `paused_at` (also in
`service status`) say where it stands. `schedule run` works while the Agent is
paused. These need a Cayu Cloud release that supports them; an older one
answers `service_pause_unsupported` or `schedule_run_unsupported`, and refuses a
manifest with `input`.

`service pause --reason TEXT` says why; without it no body is sent. Cayu Cloud
records who paused the Agent with the reason, and the service (from `pause`,
`resume`, `service status` and `applications list`) carries them as `paused_by`
(`actor` is `user:<id>`, `api-key:<organization>` or `cloud`; `authority` is
`admin`, `developer`, `platform_admin`, `api_key` or `cloud`) and
`pause_reason`, both null when the Agent isn't paused or no one was recorded.
While it is paused, the status's `issues` list a `service_paused` warning with
how long, by whom and why, and the resume command; `service health` shows who
paused it and why beside its status. Cloud refuses a blank reason or one longer
than it keeps, and the command passes its message through. A Cayu Cloud that
records neither still pauses the Agent, and the command warns on standard error
that the reason wasn't kept.

An Agent with no service, never deployed or destroyed, can be paused as well:
`service pause` prints `status: not_deployed` with `paused: true`, and the next
deploy starts the web process with the worker and schedules paused from their
first start, so no worker takes a task until `service resume`. Until then
`service status` exits `2` with category `service_not_deployed` and says the
worker is paused, and by whom and why; `service resume` ends the pause before any deploy.

`cayu cloud deploy --paused` pauses the Agent this way before it uploads
anything, then deploys as usual and prints `result.paused` and the `service
resume` command. Use it when a release needs a step before its worker runs,
such as copying data into the Agent: deploy with `--paused`, run the step, then
resume. The pause also stops the worker of a release already running, and stays
if the deploy fails. A Cayu Cloud that can't pause an Agent without a service
is refused with category `deploy_paused_unsupported` before anything is
deployed; `--paused` can't be combined with `--no-promote`.

`cayu cloud service quarantine --application AGENT --reason TEXT` cuts an Agent
off at once and keeps it for review: its web process, worker and schedules
stop, and Cayu Cloud refuses its connection calls, its Gateway key, reach to
and from it, and its sandboxes (ending the running ones), each naming the
quarantine, who set it and who can lift it. Deploys, restarts, resumes and wakes
are refused while it holds; nothing is deleted. An API key may quarantine, so an
alert can act. The command prints Cloud's record of it and `lift_command`;
`service status` shows it as `quarantine`, with a warning. When the Agent's
service was busy with a deploy, the answer has `complete: false` and a warning:
the same command again finishes stopping its processes.
`cayu cloud service quarantine lift --application AGENT` restores exactly what
the quarantine stopped (a worker paused before it stays paused). Only an
Organization admin signed in as a person can lift it; an API key is refused
with `person_required`. These need a Cayu Cloud that supports quarantine; an
older one answers `service_quarantine_unsupported`.

### The runtime image

Cloud builds each Release on the official `python:3.13-alpine` image, so the
Agent runs Python 3.13 on Alpine Linux with musl libc. The build copies the
uploaded source to `/app`, adds `git` and `ripgrep`, and runs
`uv sync --frozen --no-dev` from `uv.lock`; the project's virtual environment is
first on `PATH`. Development dependencies are not installed, and there is no
`gh`, `bash` or C compiler. Every dependency needs a pure Python or `musllinux`
wheel; one that ships only glibc (`manylinux`) wheels and must compile fails the
build. Call web APIs such as GitHub's REST API instead of command-line tools the
image lacks.

### Files under /data

`/data` is a persistent directory of the Agent's own on a network file system,
mounted read-write in the web process, the worker and every schedule run, which
all see the same files. It survives deploys, rollbacks, restarts, sleep and
`service destroy`; no other Agent can mount it. Production backs it up daily and
keeps each backup 35 days; ask Cayu support for a restore. It is for files: Cloud
refuses a Release that keeps durable database state in local files there unless
you acknowledge them (see [Local file acknowledgements](#local-file-acknowledgements)),
and `cayu cloud service status` reports what it finds under `/data` as
`storage_audit`. Cloud names the directory to the Agent's Cayu as `CAYU_DATA_VOLUME`, so
`cayu cloud data` can [read its files](#reading-an-agents-data-files). To copy an Agent's
files and records into another Agent, [export and import them](#export-and-import-an-agents-data).

The web process, the worker and schedule runs are separate containers that share `/data`,
each with its own temporary directory, so they don't see each other's file locks. A
`LocalArtifactStore` under `/data` orders its work only within one of them; keep artifacts
that more than one of them publishes or deletes in a store whose exclusion spans
containers, such as `S3ArtifactStore`. `cayu check --deploy` reports such a store as
`LOCAL_ARTIFACT_STORE_ACROSS_MACHINES`, information
(`cayu guide diagnostics#local-artifact-store-across-machines`).

## Export and import an Agent's data

`cayu cloud applications export` copies an Agent's PostgreSQL database and its `/data` files
into one archive in the Cayu Cloud install's own storage; `import` restores an export into
another Agent of the same Organization (or the same one). Use them to redeploy an Agent under a
new slug and keep its records, to copy production data into a staging or test Agent, to
hand an Agent's data over, or to restore an Agent's data into a fresh Agent. They need an
organization administrator signed in with `cayu cloud login`; an Organization API key is
refused with error `code` `admin_required`.

```bash
cayu cloud applications export my-agent                  # waits; prints the export and its id
cayu cloud applications exports my-agent                 # the Agent's exports, newest first
cayu cloud applications export-status my-agent EXPORT_ID

cayu cloud service destroy --application my-agent-copy   # the target must be stopped
cayu cloud applications import my-agent-copy --from EXPORT_ID
cayu cloud applications import-status my-agent-copy IMPORT_ID
cayu cloud env set OPENAI_API_KEY --secret --application my-agent-copy   # each missing secret
cayu cloud rollback RELEASE_ID --application my-agent-copy --wait   # start it (its selected Release)
```

Both take the exact Agent slug and wait until Cayu Cloud finishes (`--wait-seconds`, 3600 by
default; `--no-wait` returns once it is queued). The result is the export or import record:
its `id`, `status` (`queued`, `running`, `succeeded` or `failed`) and, when it failed,
`error.code` and `error.message`. A failed one exits `2` with category
`agent_data_export_failed` or `agent_data_import_failed`, Cloud's `code` and the record; a
wait that runs out exits `2` with category `agent_data_transfer_still_running` and the
`export-status` or `import-status` command to read it with, and Cayu Cloud carries on.

- An export dumps the database as the Agent's own database role and archives `/data` from a
  one-off process of the Agent itself. Secret values never leave Cayu Cloud: the export
  records only the secret names (`secret_names`). An export of a running Agent is consistent
  within its database, but files written meanwhile may be newer or older than the dump. For an
  exact copy, stop it first with `cayu cloud service destroy`; `service pause` leaves its web
  process and runs already started writing. An archived Agent can't be exported yet
  (`application_archived`).
- An import needs a stopped target: deploy it once, then `cayu cloud service destroy`
  (`target_not_stopped` otherwise). A target whose database already holds records, or whose
  `/data` holds files, is refused with `target_has_data` and left unchanged; `--overwrite`
  replaces both. Its `missing_secrets` lists the export's secret names the target doesn't set
  yet. Set them, then start the target by deploying or rolling back; its next publication
  checks and migrates the restored database. An import interrupted part way fails with
  `import_interrupted`; run it again with `--overwrite`.
- Only one export or import of an Agent runs at a time (`agent_data_transfer_in_progress`).
  `/data` may be at most 5 GiB compressed.
- An export leaves out Cayu Cloud's record of the Agent's [email](#agent-email): the messages,
  the senders list and held mail, which it keeps under the Agent's own address and an import
  doesn't change. It still holds the mail the Agent kept itself, such as the text and sender
  of each mail a session was shown. A copy has its own address and starts with no mail, so the sessions it was given name
  messages it can't read or answer (`mail_message_not_found`). It also doesn't know what the
  source sent: code that sends under a key of its own sends that mail again, from the copy's
  address. Before starting a copy that declares email, deploy code that doesn't send, unless it
  may write to the same people. Approval of every send holds only what goes through the
  email tools, not code that calls `EmailClient.send` itself, and dropping the `mail:send`
  scope alone can take effect only after the copy's processes have started. The same Agent
  restored in place keeps its mail; mail it picked up since the export isn't offered again,
  so list it with `cayu cloud email messages list --application my-agent --state picked_up`
  and read each message picked up after the export started.

Both work on the Organization's own Agents and exports, in the Organization the command acts
in. Moving an Agent's records to another Organization is the install operator's.

### What a deploy uploads

`cayu cloud deploy .` uploads the project the way Git sees it: tracked files
plus untracked files `.gitignore` doesn't exclude, so `.gitignore` decides what
ships. A folder that isn't a Git repository is read the same way: Git lists its
files as if it were a new repository, so its `.gitignore` files still apply. Only
when Git isn't installed does such a folder upload every file. Either way it
never uploads `.cayu` (Cayu's own local state, such as the uv cache a scaffolded
project keeps there), `.git`, `.hg`, `.svn`, `.venv`, `venv`, `__pycache__`,
`.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `build`, `dist` or `node_modules`
directories, `.DS_Store`, `*.pyc` and `*.pyo` files, `.env`, or any other
`.env.*` file except `.env.example`, `.env.sample` and `.env.template`. Secrets
belong in `cayu cloud env set NAME --secret`, never in the source.

The deploy prints the compressed size of the upload on stderr before sending it,
and `source.size_bytes` in its JSON result gives it in bytes. The compressed
upload may be at most 250 MiB; the CLI refuses a larger one with
`source_too_large` before uploading anything. `pyproject.toml` and `uv.lock` must
be at the root of the upload, and Git must not ignore an untracked `uv.lock`.
Files listed in `[tool.cayu.improvement] evaluator_only_paths` are uploaded for
evaluation but kept out of the image the Agent runs.

### Writing the bundle to a file

`cayu cloud bundle` writes exactly the bundle `cayu cloud deploy` would upload, for a release
that is published and pinned by its checksum. It needs no login and contacts nothing:

```bash
cayu cloud bundle --output ../my-agent.tar.gz                  # the working tree
cayu cloud bundle --revision v1.4.0 --output ../my-agent.tar.gz  # what Git holds at a commit
cayu cloud bundle agents/desk --output ../desk.tar.gz          # a project in a subdirectory
```

It makes the checks the deploy makes before uploading: the manifest, the build inputs, the
size limit and the [deploy check](#local-deploy-check), which
`--skip-deploy-check` leaves out and which boots a public service, as in a deploy.
`--manifest` selects the manifest as it does for a deploy. The JSON `result` has
`content_digest` (`sha256:` and the file's SHA-256), `size_bytes`, `output`, the manifest's
`application` and `version`, `manifest`, `deploy_check`, and with `--revision` the full
`commit`. A refusal exits `2` with the deploy's own `error.category` and writes nothing.

The bundle depends only on the files: their paths, contents, executable bits and link
targets. File times, owners and the folder's location don't change it. The same files give the
same bytes with the same Python (and the zlib it uses), so pin the Python that makes a release.

`--revision` takes any name Git resolves to a commit and reads that commit from Git's objects.
Packing it neither reads nor changes the working tree or the index, and the manifest, build input
and size checks are made on the commit's own files:

- What a deploy never uploads is left out of the commit too, a committed `.env` included. The
  checks don't see those files either.
- Files hold what Git stores. No checkout filter, line-ending conversion or `export-ignore` and
  `export-subst` attribute applies, so a deploy from a checkout that converts files can differ.
- A Git LFS file is its pointer, not its content, and `result.warnings` names it. To bundle the
  content, check the commit out with Git LFS and bundle that folder.
- A submodule's files are left out, as a deploy leaves them out, and `result.warnings` names it.
- A symbolic link stays a link with the target Git holds.
- For a project in a subdirectory, only that directory at the commit is packed. A folder reached
  through a link in the repository is refused; name the folder itself. A link elsewhere, such as a
  shortcut to the repository or to a folder in it, is followed.
- `--manifest` is looked up in the commit, where a link on its path below the project folder leads
  where the commit has it. An absolute path to it follows the rule for the folder above.
- A commit the repository doesn't hold is refused with `source_revision_invalid`, and a file a
  partial clone lacks with `source_unavailable`. Nothing is fetched.

The deploy check promises what a deploy's check promises. With `--revision`, a check that only
reads files (`uv.lock`, a `cayu worker` command) reads the commit's, whatever is checked out. For a
commit with a `cayu serve` web process or a public service the check can import the project, so it
runs on the checkout, in place. The checkout then has to give the same bundle as the commit, which
a clean checkout of it does. Otherwise the command refuses with `deploy_check_not_on_commit` before
it runs any code, and names the first files that are changed, missing or extra. Check the commit
out (`git worktree add <dir> COMMIT`, then `uv sync` there) and bundle that folder, or pass `--skip-deploy-check`; the
result then says `skipped`. A checkout whose files Git converts (line endings, a filter, Git LFS)
doesn't equal the commit: bundle it without `--revision`, or skip the check. The checkout is
compared again after the check, so an edit to the commit's files meanwhile is refused too.

A commit with paths Git wouldn't check out, such as `../x` or a `.git` folder, is refused with
`source_invalid`.

The command reads the repository that holds the source folder; it ignores `GIT_DIR` and the other
variables that name another.

`--output` names a new file: an existing one is refused with `output_exists`. Where the file
system supports hard links, the file appears under its name only once it is complete. Elsewhere,
such as exFAT and some network shares, it is copied into place: a reader can see it incomplete,
and a process killed during the copy leaves a partial file. A bundle never holds itself, but one
written inside the project where Git doesn't ignore it would be part of the next deploy, and
`result.warnings` says so; `dist/` and `build/` are always left out.

### Where an uploaded release came from in git

From a Git checkout, `cayu cloud deploy .` also sends where the upload came from,
read from the checkout alone without fetching anything:

- `commit_sha`: the full commit checked out.
- `branch`: the branch checked out, or null for a detached checkout.
- `remote_url`: the URL the branch pushes to, as `git push` picks its remote (the
  branch's `pushRemote`, `remote.pushDefault`, the branch's `remote`, then
  `origin`), or null without one. Only the scheme, host, port and path are sent:
  any user name, password or token in the URL, and any query or fragment, are
  dropped, so `https://user:token@github.com/example/app.git` is sent as
  `https://github.com/example/app.git`. An scp-like remote such as
  `git@github.com:example/app.git` is sent as `ssh://github.com/example/app.git`.
  A local path or another transport sends no URL.
- `dirty`: true when the upload isn't exactly that commit's files under the
  project. It is read when the bundle is built, by comparing the bundle's own
  files with the commit: a file the upload holds that the commit doesn't (an
  untracked file, or a manifest Git ignores, which the deploy adds anyway), a
  file it holds with other content, or a file the commit has that the upload
  would hold but doesn't (deleted) makes it dirty. What the deploy never uploads
  (`.env`, `.venv` and the rest above, an untracked nested repository, a
  submodule's files) doesn't count.

A folder that isn't a Git checkout, or one with no commit yet, sends none of it,
and so does `--no-git-provenance`. The deploy's JSON result shows what it read as
`source.git`, and `source.git_recorded` says whether the Release Cloud answered
records it. Cayu Cloud keeps it with the Release (`git_source` in `cayu cloud
deployment status`, and in `applications show` for the selected release) as the
uploading client's statement: Cloud doesn't check it against the uploaded files.
A Cayu Cloud that doesn't record it refuses the field; the deploy then says so on
stderr and deploys without it. A deploy of source Cloud already has, under the
same submission, answers the Release with the statement it was first created
with.

### Deploying from a repository

`cayu cloud deploy OWNER/NAME` (or `https://github.com/OWNER/NAME`) has Cayu Cloud build the
Agent from a GitHub repository instead of an upload. Cloud reads the repository through one
of the Organization's GitHub App connections (see [Connections](#connections)), so nothing
of it is read on this machine and a private repository needs no local GitHub login:

```console
cayu cloud deploy acme/my-agent
cayu cloud deploy acme/my-agent --ref release-2026-11
cayu cloud deploy acme/my-agent --revision 1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b
cayu cloud deploy acme/agents --manifest-path desk/cayu-cloud.toml --connection acme-builds
```

- Cloud first reads the manifest at `--ref` (a branch, tag or commit; the repository's
  default branch without one) or at the exact `--revision`, and the command prints the commit
  it read. The deploy then builds exactly that commit, so a push in between changes nothing.
  The Release records the commit with the `--ref` asked for as its label (none for a
  `--revision` or the default branch), the connection and the manifest path (`source` in the
  output).
- On a Cayu Cloud with repository builds, the Agent is the one the manifest's `application`
  names: the command creates it with the manifest's `name` when it doesn't exist.
  `--application SLUG` doesn't choose another Agent there; it must match the manifest, or
  nothing is deployed (`application_mismatch`).
- Without `--application`, Cloud reads the repository only through a connection available to
  every Agent. With it, an existing Agent's own connections count too, as they do for its
  deploys.
- `--manifest-path` selects a `cayu-cloud.toml` in a subdirectory; Cloud builds that
  subdirectory. `--connection NAME` is needed only when more than one ready connection fits.
- The command then follows the build and the rollout as `cayu cloud deploy .` does, with the
  same acknowledgement, session and wait flags and the same output; `source` names the
  repository instead of the uploaded bundle. `--no-promote` takes a local directory only.
- Deploying a commit the Agent already has a Release of follows that Release, as a local
  deploy of unchanged source does, adding any `--acknowledge-breaking` or session choice given
  now. To build a new Release, push a new commit or change `version` in the manifest.

A refusal is a `repository_deploy_refused` error with Cloud's `code` and the next step:

| `code` | What to do |
|---|---|
| `connection_required` | Add a GitHub App connection installed on the repository (`cayu cloud connections add github-app ...`). When GitHub App connections exist but can't be used (listed in `connections`: not ready, or available only to some Agents), pass `--application AGENT` or make one available to every Agent. |
| `connection_ambiguous` | Pass `--connection` with one of the names listed in `connections`. |
| `application_mismatch` | Deploy to the Agent the manifest names (`application`), or change the manifest. |
| `repository_not_installed` | Install the connection's GitHub App on the repository. |
| `scope_not_allowed` | Give the GitHub App the Contents: read permission, then `cayu cloud connections check NAME`. |
| `source_not_found` | Check the repository, `--ref` or `--revision`, and `--manifest-path`. |
| `source_too_large` | Deploy a smaller subdirectory, or a checkout with `cayu cloud deploy .`. |
| `source_fetch_timeout` | Run the same command again. |
| `too_many_calls`, `too_many_previews` | Run the same command again after the wait Cloud gives (`Retry-After`), which the message names. |

A Cayu Cloud without repository builds deploys an exact `--revision` as earlier releases of
the CLI did: it reads the manifest with your own GitHub login (`gh`), deploys to the Agent the
manifest names or the one `--application` selects instead, as `cayu cloud deploy .` does,
and takes `--no-promote`. It refuses a ref or a named connection with
`repository_build_unsupported` before anything is created.

### A deploy that would drop a promoted Compound change

A change a person approved from a [Compound mission](#compound-missions) and promoted runs in
the Agent, but it isn't in the source you deploy from until you put it there. So that the next
deploy doesn't undo it unnoticed, Cayu Cloud compares each deploy's source with the Agent's
promoted changes, for a local directory and a repository alike, and refuses one that doesn't
hold a change exactly as it was promoted at every path it changed. The check compares content
only: an edit of the same file counts as dropping the change until a deploy has carried it
once; after that, Cloud stops checking that change. A refused deploy creates nothing:

```json
{"ok": false, "error": {
  "category": "api_request_rejected",
  "code": "drops_kept_change",
  "message": "This source would drop change 3f9c...e21a of mission m-4d2a9b7c1e0f5a3b, promoted in Release dep_7k2m9 (prompts/triage.md). ... Nothing was deployed. ...",
  "changes": [{"change_id": "3f9c...e21a", "mission_id": "m-4d2a9b7c1e0f5a3b",
               "release_id": "dep_7k2m9", "paths": ["prompts/triage.md"], "paths_total": 1}],
  "next": {
    "keep": ["cayu cloud compound changes pull m-4d2a9b7c1e0f5a3b 3f9c...e21a"],
    "drop": "cayu cloud deploy --acknowledge-dropped-change 3f9c...e21a ."
  }
}}
```

(The ids are shortened here; the output has them in full.) `changes` names each change, its
mission, the Release that promoted it and up to 20 of its paths (`paths_total` counts them
all). `next` has the two ways forward as commands to run. They are rebuilt from the deploy's
own options, shell-quoted, and never repeat a user name or password in a URL. They name the
Organization the deploy acted in, and a context or API key file the environment chose, by their
flags; `note` names `CAYU_CLOUD_API_URL` or `CAYU_CLOUD_API_KEY` when a command still relies on
it, and says what to run instead when a credential was left out or a command can't be shown:

- **Keep it** (`next.keep`): `cayu cloud compound changes pull MISSION_ID CHANGE_ID` writes
  the change into your git checkout as a commit on a new branch; merge it and deploy again.
  For a repository Cloud builds, pull it in a checkout of that repository (with `--path` set to
  the manifest's directory when it isn't the root) and push it.
- **Drop it on purpose** (`next.drop`): the same deploy with `--acknowledge-dropped-change
  CHANGE_ID` for each change (repeatable, the full 64-character id; Cloud judges how many one
  deploy takes, and its refusal is shown in its own words).
  Cloud records that you dropped it, on the new Release and on the one that promoted the
  change, and stops checking it.

Only a signed-in person can acknowledge a change: an Organization API key that sends
`--acknowledge-dropped-change` is refused with `person_required`. So a deploy from CI with an
API key stays refused until a person deploys once with the flag, or the change reaches the
source CI deploys. A Cayu Cloud that doesn't check promoted changes has nothing to
acknowledge: it rejects the flag, and the deploy stops with
`dropped_change_acknowledgement_unsupported` instead of deploying without it; run it again
without the flag. Without the flag a deploy sends nothing new, so it deploys to such a Cloud as
before.

### The release smoke test

Before a Release can serve, Cloud starts each distinct process command (the
web, the worker and every schedule, or the `entrypoint` when there are none) in
an isolated sandbox with no network access and no credentials. A command passes
if it is still running after 2 seconds, or has exited with status 0 by then.
So a process that exits with an error at startup because it can't reach the
network, its database or a secret fails the Release at the `smoke_test` stage; a
schedule that finishes quickly and exits 0 passes. The same sandbox also proves
that the image can't reach the network directly or read cloud credentials.
After promotion, the web process must also pass its readiness probe.

### Approvals in Cayu Cloud

Cayu Cloud Home lists what an Agent is waiting on a person for (approvals,
questions and recoveries), read from the Agent's own inbox, which `cayu serve`
serves from Cayu 0.14.0. Cloud reads it through the web process, so an Agent
without a running `[web]`, such as a worker-only Agent, shows nothing there.
Deciding from Cloud needs `[sign_in] mode = "cloud"`, so the Agent knows who
decided; Cloud can't decide for an Agent on its own sign-in
(`agent_sign_in_required`), so people decide in the Agent itself. A sleeping
Agent is read only while one of its sessions waits for a person.

## Archive an Agent

Archive retires an Agent you no longer use and keeps its Releases, configuration, data and
history. Archive stops the Agent's service itself, so there is no need to run `service
destroy` first. Unlike `service destroy`, an archived Agent can't be deployed again, and archive
can't be undone. Cayu Cloud has no command that deletes an Agent or its database; to keep a copy
of its data elsewhere, export it first (`applications export`, see
[Export and import an Agent's data](#export-and-import-an-agents-data)).

Archive requires an organization administrator signed in with `cayu cloud login`, or with
`cayu cloud login --api-url URL` for another install ([Signing in to another
install](#signing-in-to-another-install)); an Organization API key is refused with error
`code` `organization_admin_required`. If Cayu Cloud can't confirm the administrator, the
command fails with `code` `organization_directory_unavailable` and nothing changes; run it
again.

```bash
cayu cloud applications archive my-agent              # at a terminal: shows it, asks for the slug
cayu cloud applications archive-status my-agent       # read the current revision
cayu cloud applications archive my-agent --expected-revision 3   # in a script: no question
cayu cloud applications list --lifecycle archived
```

`archive` takes the exact Agent slug, never a display name. Without `--expected-revision` it
reads the Agent, says what archiving does and asks you to type the slug, then archives the
revision it showed; any other answer archives nothing (`confirmation_refused`). With no
terminal to ask, it exits `2` with `confirmation_required` and the `--expected-revision` to
pass. With `--expected-revision`, the revision the decision was made on, it archives without
asking; a changed Agent fails with error `code` `application_revision_stale`. The
idempotency key defaults to one derived from the Agent and revision, so repeating the
command replays the same archive. The command waits until Cayu Cloud observes that nothing
of the Agent can run; `--no-wait` returns once it is requested. If the local deadline
expires first, it exits `2` with category `archive_still_running`, the current `blockers`,
and a ready-to-run `applications archive-status` command; Cayu Cloud keeps archiving.
Brief API outages while waiting are retried, like a service wait.

Archived Agents leave `applications list` unless `--lifecycle archived` or `all` is given,
but `--application` still resolves them for reads such as `service status` and `deployment
logs`; `service status` then reports `archived`. An exact slug always names its own Agent,
so an archived Agent's reserved display name never makes another Agent's slug ambiguous.
Deploys, rollbacks, environment changes and service operations on an archived Agent fail
with error `code` `application_archived`, and a deploy that is waiting for its service
stops as soon as archive retires it. The CLI reports a Cloud rejection `code` only for
these documented codes; other rejections carry just `category` and `message`. A refusal
whose code this CLI doesn't know, such as one a newer Cayu Cloud adds, still names Cloud's
code and message in `message` (`Cayu Cloud API returned HTTP 422 (some_code): ...`), as
text: the message is left out when it is over 512 bytes, holds control characters or looks
like a URL, an assignment or a credential.

A Cayu app hosted elsewhere that still uses the archived Agent's Gateway key gets `403
forbidden` from Gateway inference. The app sees this as an ordinary provider error.

`service status` reports `degraded` when a required Agent process repeatedly fails to
start. Its `result.issues` array preserves Cloud's safe structured diagnostics, including
the affected process, failed-attempt count, stable issue code, and remediation hint. Use
the hint together with `cayu cloud service logs --application AGENT_SLUG`; credentials and
raw provider error bodies are never included in the issue payload.

`service status` also returns `result.task_health`, the latest count Cloud read from the
Agent's [activity contract](#runs-and-human-touches) of tasks fenced after their worker
was lost, such as by a deploy during a task that can't be restarted:
`{"fenced_after_worker_loss": 2, "complete": true, "read_at": "..."}`. The count stops at
100 (`complete` is false then), and `read_at` is when Cloud read it. It is `null` until
Cloud has read one, and an older Cayu Cloud leaves it out. While the count is above zero
the output adds a `warnings` entry saying how to list the tasks (`cayu inspect
--fenced-tasks`) and settle them ([when a worker dies
mid-task](triggering-runs.md#when-a-worker-dies-mid-task)). The service status itself is
unchanged: fenced tasks don't make it `degraded`.

`service status` also returns `result.worker_exits`: Cloud's record of the Agent's worker
instances that stopped (an ECS task ARN or a Kubernetes container ID as `instance`, its
`state`, `stopped_at`, `reason` and `exit_code`, newest first, at most 50), with
`looked_at` saying when Cloud last asked the platform, and `status` `read`. It's the same
record the Agent reads at `CAYU_WORKER_EXITS_URL`, so you can confirm that a replaced or
drained worker really exited. A Cayu Cloud that doesn't serve it yet gives `status`
`unsupported` with a message, and a read that fails gives `unavailable`; neither fails the
status. `worker_drains` lists the replaced workers still finishing their tasks
([draining](#draining-the-worker-a-deploy-replaces)), each also as a `warnings` line with
its deadline and the time left.

Where Cayu Cloud serves [agent email](#agent-email), `result.email` has the Agent's address,
what waits for it and is held (`received`, with what was dropped by reason), and what the
Organization sent today against its cap (`sending`, null while the Agent can't send). `in_force`
says whether the Release it runs declares email. Its `message` says the same in words,
also that mail is off on this Cayu Cloud or that the Agent has no email. Paused sending is a
`warnings` line too. `email` is null, with a warning, when it couldn't be read just then, and
absent from an older Cayu Cloud.

By default, `deploy` returns only once the Agent's service runs the new release: `service
status` reports the release's `deployment_id` and `running`. Promotion comes first and
selects the release, so `applications list` shows it as current before that: Cloud then
migrates the Agent's database and updates the service, and meanwhile refuses service
changes and schedule runs ([while the service switches](#while-the-service-switches)). A
`degraded` service ends that wait with a nonzero `service_degraded` result. Its
`error.issues` array preserves every structured process diagnostic, while `error.message`
aggregates their safe messages and remediation hints for humans. `--no-wait-live` returns
once the release is promoted, and `--no-wait` once Cloud accepts it, without following
it; `cayu cloud deployment wait DEPLOYMENT_ID --live` waits for the rest later.

The deployment worker publishes the promoted release once. `deploy` reads the service
and waits for its `deployment_id` to match that release; it does not start another
rollout. A brief 404 while publication is pending is retried as a read, and up to five
consecutive throttled, unavailable or HTTP 5xx service reads are retried before the wait
fails. While the service still runs an older release or none, `deploy` also reads the
release: if Cloud reports a `publication_error` (for example a failed database
migration, or unfinished sessions of the serving release), it exits `2` with category
`service_publication_failed`, Cloud's message and the way past it (for unfinished
sessions, the `deployment retry` commands that acknowledge them or wait for them again;
see [Unfinished sessions](#unfinished-sessions)), and the structured
`error.publication_error`. Cloud doesn't change the status of a release it refused to
publish: one the promotion selected first stays `promoted` and selected while the
previous release keeps serving. If the service still runs an older release when
`--wait-seconds` pass, `deploy` exits `2` with category `service_still_starting`. With
`--no-wait` or `--no-wait-live`, `result.service_publication_pending=true` identifies an
absent service or one still serving an older release. `rollback` still asks Cloud to
publish the selected release and returns once Cloud accepts it; `rollback --wait` (with
`--poll-seconds` and `--wait-seconds`) also waits for the service to run that release and
reports a `publication_error` the same way. `deployment wait` reports a ready release's
`publication_error` the same way instead of returning it as ready. While Cloud holds a
release's publication for the serving release's unfinished sessions, these waits keep
going past `--wait-seconds` (see [Unfinished sessions](#unfinished-sessions)).

`deployment wait DEPLOYMENT_ID` returns once the release is ready to promote, or promoted;
with `--live` it then waits, like `deploy`, until the service runs the release, and prints
the service as `service` next to the release. Each wait has its own `--wait-seconds`, as
`deploy`'s do. A staged release isn't waited for (category `release_not_promoted`: Cloud
publishes it only once someone promotes it), nor is a promoted release the Agent no longer
selects (category `release_not_selected`, with `commands.rollback` to select it again).
A release the service already runs counts while its web process sleeps, and a release
that declares no web, worker or schedule has no service, so `--live` returns it once it
is ready, as `deploy` does.

<a id="while-the-service-switches"></a>

While Cloud migrates the Agent's database and updates its service, it refuses `service
restart`, `sleep`, `wake`, `pause`, `resume` and `destroy`, and `schedule run`, with HTTP
409 and "The Agent's service is being deployed or changed right now; nothing changed. Try
again once that finishes." Each of these commands takes `--wait`, which sends the same
request again every `--poll-seconds` (5 by default; `destroy`'s 2) until Cloud takes it,
writing one line to standard error the first time. The refusal comes before Cloud changes
anything, so sending it again is safe. If Cloud still refuses once `--wait-seconds` pass
(1,800 by default; `destroy`'s 180, which also bounds its wait for the teardown), counted
from the first refusal, the command exits `2` with category `service_busy`,
`waited_seconds` and a `service status` command. Any other refusal is never sent again.
Without `--wait`, the error says to pass it. So a script needs no loop between a deploy
and the next change, even when something else is changing the service too:

```bash
cayu cloud deploy . && cayu cloud schedule run pricing --application my-agent --wait
```

Cloud's deployment worker promotes a smoke-tested release on its own, so `deploy`'s
promote request can race it. The request carries the Agent revision read before the
upload; if another release (often the previous one, still finishing) is promoted in the
meantime, Cloud answers HTTP 409 and then promotes the new release anyway. `deploy` treats
that 409 as a race: it keeps reading the exact release until Cloud promotes it, then waits
for the service as usual. It fails only when the release ends terminally (the normal
`deployment_failed` result) or is still unpromoted when the wait ends, or at once under
`--no-wait`. That failure has category `deployment_promotion_conflict`, Cloud's reason,
the release `status`, and `status`, `timeline` and `promote` commands. Cloud 409 messages
include Cloud's reason (for example "Application changed after the expected revision."),
filtered like deployment failure text, instead of only "HTTP 409".

For web Agents, `[web] ready_path = "/ready"` optionally replaces the default `/`. It is
a local absolute path of printable ASCII without spaces or a fragment; percent-encode
anything else. Cloud's Python stdlib container probe GETs the local web port with a
`ready_timeout_seconds` timeout (default 2, 1-30). HTTP statuses below 500, including
redirects and 401/403, prove readiness; redirects are not followed. After a
`ready_start_period_seconds` grace period (default 180, 0-300), three failed probes ten
seconds apart mark the task unhealthy. Cloud returns `web_not_ready` while starting and
`process_start_failed` with a log/recovery hint for unhealthy tasks or repeated exits.
The CLI waits for the healthy task from the current release and preserves these issues.

The probe is also a liveness check: ECS replaces a task that turns unhealthy, so a web
process whose readiness path stops answering for about 30 seconds is restarted, even in
the middle of a run. Point `ready_path` at a cheap handler, raise `ready_timeout_seconds`
for slow ones, and raise `ready_start_period_seconds` when startup recovery takes longer
than the default grace period. Default values are not sent, so older Cloud builds keep
accepting the manifest. Agent services currently use a single task and stop before
starting its replacement, so each redeploy has downtime while provisioning and startup
complete.

When an immutable Release fails to build, `deploy` automatically reads that Release's
timeline before exiting. If Cloud has a safe structured diagnostic, the nonzero JSON
result uses its stable category and message and includes `error.failure` with the phase,
bounded build detail, remediation hint, and automatic-retry decision. Coding agents do
not need to make a second timeline request. Older Cloud deployments and failures without
a safe diagnostic retain the generic `deployment_failed` result. This fallback now includes
`diagnostic_status=unavailable_or_unsupported` and, when identifiers are valid, the failed
application/deployment and a ready-to-run `deployment logs` command. A failed diagnostic
request does not change the original failed deployment result.

Supported schema-version-1 failures preserve safe structured details without requiring
specific English wording: code, phase, summary, repair hint, retry classification, attempt,
and diagnostic reference. Structured failures also include the application/deployment
identifiers and a logs command, including when evidence is unavailable or truncated.
`failure.diagnostic` includes evidence status/reason, pipeline stage,
exit code, a bounded redacted excerpt, and a truncation flag. Invalid, unsupported, oversized,
or unsafe payloads are withheld rather than printed. Older unversioned safe failures remain
supported through the existing compatibility projection.

`failure.diagnostic.stage` names where the release failed: `source_validation`,
`docker_build`, `image_build`, `database_migration`, or `smoke_test` for the release smoke
test (the same name as the `smoke_test` step in `deployment timeline`). A smoke-test failure
has no build output, so its evidence status is `unavailable` with reason `not_applicable`;
read `failure.detail` for the check that failed and `deployment timeline` for the steps.
Cloud may add phases and stages later. The CLI keeps a failure with an unfamiliar
`failure.phase` or `failure.diagnostic.stage`, including its code, message and hint, and
shows the value as Cloud sent it, or `unknown` when it is missing, isn't a lowercase
identifier, or fails the private-text filter. When the CLI normalizes a phase to `unknown`,
it drops `diagnostic_ref`, because the reference names the phase. Earlier CLIs dropped
such a failure and reported only the generic `deployment_failed` result.

Read explicit evidence noninteractively:

```bash
cayu cloud deployment timeline DEPLOYMENT_ID --application AGENT_SLUG
cayu cloud deployment logs DEPLOYMENT_ID --application AGENT_SLUG
cayu cloud deployment logs DEPLOYMENT_ID --application AGENT_SLUG --diagnostic-offset 20 --diagnostic-limit 20
```

The log response's `diagnostics` array and `next_diagnostic_offset` provide evidence pages.
Offset/limit flags require a Cloud server implementing this contract; omit them for older
servers. A source error generally requires repairing and uploading new source. Transient
infrastructure failures may allow retrying the same source. Neither a new CLI nor a retry
can recover diagnostic output that the server never recorded.

`cayu cloud deploy .` keeps the same source idempotency for in-progress and successful
submissions. If the create response replays a failed or destroyed attempt with a safe,
automatically retryable Cloud failure, the command creates one new attempt from the same
source and includes a `retry` receipt with the old ID, new ID, failure code, and reason.
The source archive and manifest version are unchanged. A newly submitted attempt that
fails while waiting is reported to the caller rather than retried again.

Cloud keeps one immutable Release per source, so a deploy of unchanged source builds
nothing new: Cloud answers it with the Release it already has. The deploy says so on
standard error before it waits on anything, naming that Release, and reports it as
`result.unchanged_source` (its `deployment_id`, the `status` Cloud answered with, and the
same `message`). A Release still building is followed to the end like a new one; to build
a new Release instead, change the source or `version` in `cayu-cloud.toml`.

When unchanged source resolves to a Release that Cloud promoted earlier, no promotion
publishes it again, so the deploy checks the Agent itself. If the Agent's service already
runs that Release, the deploy returns at once, also while its web process sleeps. If that
Release is still the Agent's selected Release but no service runs it, or the service still
runs an earlier Release although the Release passed its session check and nothing holds its
publication (a deploy that selected it stopped before Cloud queued its publication), the
deploy asks Cloud to publish it, as `rollback` does, and reports
`service_publication_requested: true`. While Cloud still publishes it, or holds it for
unfinished sessions, the deploy only waits for it.

A Release whose publication Cloud refused before, selected or not (for example for
unfinished sessions or a failed database migration), is retried, as `deployment retry`
does, and reported as `result.retry`; Cloud selects it once its checks pass. So deploying
the same source again retries a refused publication, and the refusal says so. When the
refusal asks for an acknowledgement, the deploy retries only when given it
(`--acknowledge-breaking`, or a session choice such as `--acknowledge-session`); without
it, or when Cloud says no retry can publish the Release, the deploy exits `2` with
category `service_publication_failed`, Cloud's message and the flags to pass.

If the Agent has selected a different Release, or none, the deploy reads the Agent again.
Unless it now selects the reused Release, the deploy selects it as `rollback` does, with
the Agent's revision and any session choice, asks Cloud to publish it, says so on standard
error, and reports `result.selected_existing_release` (its `deployment_id` and the
`previous_deployment_id`) and `service_publication_requested: true`. If Cloud refuses the
selection (the Agent changed meanwhile, or Cloud no longer keeps the Release's runtime),
the deploy exits `2` with category `release_not_selected` and Cloud's reason. To build a
new Release instead, change the source or `version` in `cayu-cloud.toml`.

`--retry-failed` explicitly enables this default; `--no-retry-failed` reports the retained
attempt without retrying it. Non-retryable source failures include the retained failure and
instructions to change the source and deploy again. Terminal errors carry `deployment_id`,
`status`, and exact logs, timeline, and retry commands when the identifiers are safe.

Submit a retry directly, retaining the same key when retrying an uncertain HTTP outcome.
`--acknowledge-breaking REVISION` adds a breaking storage revision acknowledgement to the
retry (see [Breaking storage revisions](#breaking-storage-revisions)), and
`--session-policy`, `--session-wait-seconds` and `--acknowledge-session` change the
release's choice for unfinished sessions (see [Unfinished sessions](#unfinished-sessions)).
When Cloud's answer doesn't carry an acknowledgement or session choice the retry gave it
(for example because a new attempt was already running), the output adds `not_applied`
next to `result` and says so on standard error:

```bash
cayu cloud deployment retry DEPLOYMENT_ID --application AGENT_SLUG \
  --idempotency-key retry-submission-1
```

Without `--idempotency-key`, each invocation uses a fresh submission key. The server creates
an immutable `-retry-N` Release from retained source; it can retry a destroyed failed attempt
if its source bundle still exists. A missing bundle produces an actionable HTTP 409, and the
CLI reports the server's reason as a `deployment_retry_rejected` error without suggesting
another retry. Paused publication and failed service finalization retain the existing server
retry behavior.

`cayu cloud deploy` creates the 8-63 character application slug declared in
`cayu-cloud.toml` when it does not exist, then updates it on later deploys. Slugs use
lowercase letters, numbers, and interior hyphens. `--application SLUG`
selects a different create-or-update slug; check it carefully because a valid typo
creates a separate application.

Local Python deployments require usable `pyproject.toml` and `uv.lock` files at the
root of the actual upload. Run `uv lock` in the directory you intend to deploy.
The CLI rejects missing, empty, excluded, or unusable linked inputs before uploading;
its `source_build_inputs_invalid` error includes the relative `path`, `reason`, and
repair `hint`. Git ignore rules can omit an untracked lockfile even when it exists
on disk. Include the file in the selected source rather than bypassing preflight.
The CLI does not generate locks or change ignore rules during deployment.

A successful wheel build does not prove the lockfile was uploaded or that the frozen
Linux dependency installation will succeed. A repository source is read and validated by
Cloud at the commit it resolves (see [Deploying from a repository](#deploying-from-a-repository));
local preflight does not inspect remote content.

Deploy verifies that the local evidence directory is writable before authentication or
Cloud mutation. Deploy output and stored evidence replace every runtime `environment`
value with `[redacted]`, including values whose variable names do not look secret.

If Cloud deployment and rollout succeed but the final local evidence write fails, the
remote success remains authoritative: the command exits `0`, returns the successful
deployment result, and includes this machine-readable evidence status:

```json
{
  "evidence": {
    "category": "local_state_unavailable",
    "message": "Deployment succeeded, but local evidence could not be recorded.",
    "status": "unavailable"
  },
  "evidence_id": null,
  "operation": "deploy",
  "result": {}
}
```

The `result` object above is abbreviated; the real response retains the redacted
successful deployment result. An unusable evidence destination discovered during
preflight instead exits `2` with `local_state_unavailable`, before Cloud mutation.

Login uses WorkOS device authorization. Cayu opens the complete verification URL when
possible and prints the URL and one-time user code to standard error. Pass
`--no-browser` on SSH, in a container, or when a coding agent should ask a human to
complete authentication in another browser:

```console
cayu cloud login --no-browser
```

The access and rotating refresh tokens are kept in a private local auth file. Cayu
refreshes the short-lived access token before Cloud API calls. If Cloud still rejects
it with HTTP 401, for example when the local clock runs behind, Cayu refreshes the login
once and retries that call, so a long `deploy --wait` keeps polling. `cayu cloud logout`
deletes that local login.

Authentication selection is explicit: a successful `cayu cloud login` to production clears
the persisted private-context selection (a login to [another install](#signing-in-to-another-install)
selects that install's context instead), while `cayu cloud context use PATH` selects that
context for later commands. Clearing the context falls back to the saved WorkOS login
and the fixed production endpoint. A saved login for any other endpoint is rejected;
run `cayu cloud login` again to sign in to production.

Private contexts and API keys remain the internal noninteractive path for CI,
operational handoffs, and automation:

```console
cayu cloud context use /private/path/cloud-context.json
CAYU_CLOUD_API_KEY_FILE=/private/path/key cayu cloud doctor
```

## Signing in to another install

A staging or dedicated Cayu Cloud install has its own WorkOS sign-in. Sign in to it as yourself
with its address, the one its portal opens at:

```console
cayu cloud login --api-url https://cloud.example.com --no-browser
```

The login reads that install's own WorkOS client from its `GET /v1/portal-config` and runs the
same device sign-in. It keeps the install's login apart from the production one, in a directory
of its own beside the context selection (`~/.config/cayu-cloud/installs/<host>-<digest>/`
by default, under `CAYU_CLOUD_CONFIG`'s directory when that is set). There it writes the
install's context, `context.json`, which names the install's `api_url` and its `login_file`
instead of an `api_key_file`, and selects it, so later commands act on that install;
`result.context` names it. Select it again later with `cayu cloud context use PATH`, and go
back to production with `cayu cloud context clear` or `cayu cloud login`. A login is used only
for the Cloud it was made for: if the context's `api_url` and its login's differ, commands exit
`2` with `login_api_mismatch`, and a refreshed login whose Cloud, WorkOS client, Organization
or user changed is never sent. `--api-url` and an explicit `--context` or `CAYU_CLOUD_CONTEXT`
for another Cloud are refused together. The URL is compared in one spelling (lowercase scheme
and host, the host in IDNA, no default port or trailing slash), so `https://Cloud.cayu.ai:443/`
is production. The directories Cayu creates for it are private to the user (mode `0700`).

A login to production selects no context, but it also writes production a `context.json` in
its own `installs/` directory, naming production's `api_url` and the default login file by its
absolute path. It isn't selected, so commands without a context act as before; it lets a
command name production with `--context PATH` exactly as it names any other install, which a
script or a coding agent uses to pin a change to production. Every login reports the context
file that names its Cloud in `result.context_file`; for another install it is the selected
`result.context`. Signing out through production's context removes the production login.

`cayu cloud logout` and `organizations use` act on the login of the selected install context,
and `context show` reports its `authentication` as `workos`. `logout` reports the `api_url` and
the `login` file it removed. It always removes an install's own `installs/<install>/auth.json`,
even a corrupt one, and any other `login_file` a context names only when it holds a login for
that install. If the persisted selection can't be read, for example because its file was
deleted, both act on the production login and say so in `warnings`, naming the unreadable file
and any install login it leaves behind. A context named with `--context` or
`CAYU_CLOUD_CONTEXT` that can't be read is an error, and nothing is removed.

When an install refuses CLI sign-in, the error says where. An address that doesn't serve the
sign-in settings, such as an install's bare API host, exits `2` with
`portal_config_unavailable` and the HTTP status. When WorkOS refuses to start the device sign-in,
the error is `device_authorization_refused` with WorkOS's HTTP status and error code: check that
the install's WorkOS environment allows device authorization (CLI sign-in) for the client named
in the message.

### An install with its own identity provider

An install that signs people in with its own identity provider (OIDC) signs the CLI in through
its portal when its `GET /v1/portal-config` offers `cli_sign_in`. Cayu uses that sign-in whenever
it is offered, whoever signs people in, and WorkOS's device sign-in only on a WorkOS install that
doesn't offer it. `cayu cloud login --api-url URL` then prints the portal's `/cli` address and a code on standard error, and opens the address
unless `--no-browser` is given. The address never carries the code: type it on that page, check
the device and the time shown there, and approve. The CLI asks for its token as often as Cloud
allows, and less often when Cloud says to slow down. Cloud gives it an opaque token that acts as
you, sent as the bearer of every request; no credential of the identity provider reaches the
machine, and the token is never printed.

The token is kept in the install's own `cli-session.json` (mode `0600`) beside its `context.json`,
which names it as `cli_session_file`. The `auth.json` the context names as its `login_file` is
not created, so an older Cayu reports that you aren't logged in rather than failing to read the
login. `result.authentication` and `context show` report the identity provider's kind, such as
`oidc`. The sign-in acts in one Organization: `--organization` naming another, and
`organizations use`, are refused. It lasts at most 30 days, ending sooner after 7 days without
use or when you revoke it in the portal; then run the login again. `cayu cloud logout` ends it at
Cloud and deletes the file; if Cloud can't end it, the file is still deleted and `warnings` says
so.
When Cloud has ended it, for example after the person left the identity provider's group, the next command exits `2` with `login_required`, Cloud's reason and the login command to run, and the file is deleted. A WorkOS login to the same install replaces it the same way. If confirming the person or saving
the sign-in fails, the new token is ended at Cloud before the error is reported.

An identity-provider install whose Cloud doesn't offer `cli_sign_in` yet exits `2` with
`cli_sign_in_unavailable`; use an Organization API key there. A code that expires before it is
approved ends the login with `login_expired`, and a sign-in Cloud refuses with `login_denied`.

## Hosts to allow

Behind a proxy or a sandbox allowlist (an assistant's sandbox, say), `cayu cloud hosts` lists
the hosts to allow before anyone signs in:

```console
$ cayu cloud hosts
cloud.example.com  Cayu Cloud's API and portal, for every `cayu cloud` command
auth.example.com   sign-in, for `cayu cloud login` and renewing a login

One wildcard entry, *.example.com, covers every host above.

Not listed: the Agent domain. Cayu Cloud names an Agent's address only to a signed-in person. Once signed in, `cayu cloud hosts --application AGENT` looks up the Agent domain from that Agent's address.
```

It lists the Cloud the other commands would act on (`--context`, `CAYU_CLOUD_CONTEXT` or
`CAYU_CLOUD_API_URL`; production without one): its own address, and the sign-in host it names
as `workos_api_hostname` at `GET /v1/portal-config`, the request `cayu cloud login` starts with.
Cloud serves each Agent at a host of its own under one Agent domain, which it names only in the
sign-in it opens for a person on an Agent; so once signed in, `--application AGENT` opens one on
that Agent, ends it at once, and adds `*.DOMAIN` for `cayu cloud agent call`. When every host
listed shares a parent domain, the command names the one wildcard entry that covers them.
`--json` prints the JSON envelope instead.

A lookup that fails doesn't stop the others. The command lists what it learned, says what it
couldn't learn and why, and exits `1`; a connection failure names the host it couldn't reach,
as `cayu cloud login` does.

## Organizations

A person can belong to several Cayu Cloud Organizations; a login acts in one of them.

```console
cayu cloud organizations
cayu cloud organizations use org_01...
cayu cloud login --organization org_01...
```

`organizations` lists yours, with your role in each, and `current_organization_id` names the one
this login acts in. `organizations use ORG_ID` makes the saved login act in another of them: the
refresh token is exchanged for one in that Organization, with no new browser sign-in, and Cloud
confirms it (`GET /v1/me`). An Organization that requires its own sign-in (for example SSO), or
one you aren't in, is refused with `organization_unavailable` and the login stays as it was.
`login --organization ORG_ID` signs in and then switches to it, whichever Organization the browser
chose; nothing is saved until the switch succeeds, so a refused Organization leaves the previous
login and context in use. Every later command acts in the chosen Organization; `cayu cloud whoami` shows it. An
Organization API key belongs to one Organization, so these commands need `cayu cloud login`.
With an install's context selected (`login --api-url`), they switch that install's login, and
its context stays selected.

`organizations use` changes the login for every command and session that shares it. To act in
another of your Organizations for one command, name it instead:

```console
cayu cloud --organization org_01... service status --application my-agent
CAYU_CLOUD_ORGANIZATION=org_01... cayu cloud env list --application my-agent
```

`--organization ORG_ID` (right after `cayu cloud`; a changing command takes it after itself too) or the
`CAYU_CLOUD_ORGANIZATION` variable makes a login act in ORG_ID for that command; the flag wins
when both are set. The login's own Organization stays as `organizations use` set it. The
command first checks that you are a member of ORG_ID (`GET /v1/me/organizations`); if not, it is
refused with `organization_unavailable`, naming the Organizations the login can act in, and
nothing changes. Otherwise the refresh token is exchanged for a token in ORG_ID, and the saved
login is saved back as it was but for its rotated refresh token. ORG_ID's access token (never a
refresh token) is kept beside the login until it is about to expire, so the next commands there
need no exchange; `logout` deletes it. An empty or malformed `CAYU_CLOUD_ORGANIZATION` is
refused (`invalid_input`) rather than ignored. Commands about the login itself (`login`,
`logout`, `organizations`, `context`) ignore the variable and refuse the flag; `organizations limits`, `organizations telemetry` and
`organizations tool-guards`
act in an Organization like any other command and take them. An Organization
API key can't act in another Organization: naming another one is refused with
`organization_mismatch`. The commands outside `cayu cloud` that take `--application`,
such as `cayu inbox`, `cayu session`, `cayu task`, `cayu knowledge` and `cayu eval`, take both too:

```console
cayu session list --application my-agent --organization org_01...
```

The follow-up commands they print name the Organization you named, by the flag or the variable, so
a copied one acts there too. `--organization` without `--application` is refused. The connector
tools of a process on your computer also act where the variable says.

### Getting access

Someone who isn't in an Organization yet asks the install's operator
([The install's operator](#the-installs-operator)), who creates an Organization with its first
admin; that Organization's admins then invite people with `team invite`.

### Members and invitations

`cayu cloud team` manages who is in the Organization the command acts in, so `--organization
ORG_ID` and `CAYU_CLOUD_ORGANIZATION` choose it as for any other command:

```console
cayu cloud team members
cayu cloud team roles
cayu cloud team invite --email ada@example.com --role developer
cayu cloud team invitations
cayu cloud team revoke INVITATION_ID
cayu cloud team set-role USER_ID --role admin
cayu cloud team remove USER_ID --membership-id MEMBERSHIP_ID
```

`members` lists one page of members (`--limit`; Cloud decides the page when it is left out)
with each one's `user_id`, role and
`membership_id`; pass the answer's `next_cursor` as `--cursor` for the next page. `roles` lists
the role slugs that `invite` and `set-role` take. `invite` emails an invitation; inviting an
email that already has a pending invitation with the same role answers that invitation instead
of sending another, and one with a different role is refused until it is revoked. `revoke`
revokes a pending invitation, and revoking it again answers the same. `set-role` and `remove`
refuse a change to yourself and any change that would leave the Organization without an admin.
`remove` takes the member off the Organization's Agents too; `--membership-id`, from `members`,
makes sure the membership removed is the one you listed, and Cloud requires it where removing a
member also retires their Gateway access. `members` and `roles` need a signed-in member, and the
rest a signed-in Organization admin (`cayu cloud login`): an Organization API key is refused,
with `login_required` or `organization_admin_required`. Each change says where it acts first,
like any other change ([Where an Agent deploys](#where-an-agent-deploys)). Cloud's reason for a
refusal (a role that doesn't exist, a member it can't find, the last admin) is in the error's
message.

### An Agent's people

An Agent's people are the members who work with it: they see it, open it and get its approvals
and questions. They are chosen from the Organization's people:

```console
cayu cloud team people
cayu cloud team agent-people --application my-agent
cayu cloud team set-agent-people --application my-agent --user-id USER_ID --user-id USER_ID
cayu cloud team set-agent-people --application my-agent --no-one
```

`people` lists everyone in the Organization who can work with an Agent, with their role.
`agent-people` lists the Agent's people, whether each is still in the Organization
(`in_organization`), and whether you may change them (`can_choose`). `set-agent-people` makes
exactly the given people the Agent's, replacing the ones it had; `--no-one` leaves it with none,
and one of the two is required so that a forgotten `--user-id` never clears the list. Anyone
not in the Organization is refused with `person_unknown`, whose message names them, and nothing
changes; `organization_people_unavailable` means Cloud can't read the Organization's people
right now, so try again. `set-agent-people` changes an Agent, so it is refused outside the
Organization the Agent deploys to, like the commands in
[Where an Agent deploys](#where-an-agent-deploys). An Agent reads the same directory from its
own code with `cayu.cloud_people` ([The Organization's People](#the-organizations-people)).

### Limits and ceilings

The Cayu Cloud install, an Organization's plan or an override for it may set quotas on what
the Organization's Agents use, and an admin of the Organization may set ceilings over what its
enrollments and its Agents' runs ask for:

```console
cayu cloud organizations limits show
cayu cloud organizations limits set --compass-mission-budget-usd 50
cayu cloud organizations limits set --remove-compass-mission-budget
cayu cloud organizations limits set --run-max-steps 40
cayu cloud organizations limits set --remove-run-max-steps
```

`show` reads `GET /v1/organization/limits` in the Organization the command acts in: each limit the
install sets (CPU in millicores, memory in MB and running Agents; `none` where it sets none), what
the Organization's Agents use against it, each Agent that counts with its processes and runs, and
the ceilings with who set them last and when. A Cloud that lists the Organization's quotas
(`quotas`) gets that list in place of the limits table, in Cloud's order: each quota's title, its
value with what is used of it ("1.5 of 4 vCPU used", "512 MB of 8 GB used", "3 Agents used, no
limit") or the value itself ("included", "not included"), with CPU in vCPU and memory in MB or GB as
the portal shows them, and where the value comes from (`override`, `plan`, `install`, or `default`
where none of them sets it). A quota this CLI doesn't know shows the same way; an item it can't read
is skipped, and a Cloud from before the list prints the limits as before. `--json` prints Cloud's
answer in the JSON envelope. It needs a developer or an admin, or an API key that can read; a member
is refused with `developer_required`. A Cloud from before ceilings answers no `ceilings`: `show`
prints its limits and "Ceilings: not offered by this Cayu Cloud", and `result.ceilings` is null; one
from before the ceiling on a run's steps prints "Steps per run: not offered by this Cayu Cloud". A
Cloud without the limits route at all gives `organization_limits_unsupported`.

`set` sets the ceilings it names (`PUT /v1/organization/limits/ceilings`) and leaves the others
as they are; it needs at least one option. `--compass-mission-budget-usd` sets the highest mission
stop limit a person or Compass can request in US dollars. See [Compound missions](#compound-missions).
`--remove-compass-mission-budget` removes the ceiling.
`--run-max-steps` is the most model steps one run of any of the Organization's Agents may take;
`--remove-run-max-steps` removes it. The JSON envelope's `changed` lists the ceilings `set`
named. A ceiling changes no enrollment and no setting; what Cloud does above the mission budget
depends on what asks:

- an enrollment, or a change to one, with a mission budget above it is refused with 422
  `over_organization_ceiling`; an enrollment saved above it before stays as it is;
- a mission a person or an API key starts (`cayu cloud compound start`) is refused with 422
  `over_organization_ceiling` when its `--budget` names a `max_cost_microunits` above it, or when
  it is `--unbounded`; one that names no cost limit uses this stop limit or a lower one.
- a mission Compass files is refused with 422 `over_organization_ceiling`, and nothing is
  recorded or started;
- a mission Compass made ready, which Cloud starts on its own, isn't started: it waits, and Cloud
  tries it again on its later passes, so it can start once an admin raises the ceiling to its
  budget.

Above the ceiling on a run's steps:

- a settings change (`cayu cloud settings set`) asking an Agent for more steps per run
  (`config.run.max_steps`) or a higher run ceiling of its own (`config.run.ceiling.max_steps`)
  is refused with 422 `over_organization_ceiling`, and nothing changes;
- an Agent whose Release runs Cayu 0.24.0 or later reads its run ceiling
  (`config.run.ceiling.max_steps`, see [managed settings](managed-settings.md)) as the lower of
  its own and the Organization's, so a run that asks for more steps, or names none, runs under
  it; values saved above it before stay as they are and are held under it the same way;
- a Release on an older Cayu can't hold it: `cayu cloud settings list` prints a note from Cayu
  Cloud saying so under "Notes from Cayu Cloud", and nothing else changes.

Only a signed-in
admin of the Organization sets it (`cayu cloud login`): anyone else, an Organization API key
included, is refused with `admin_required`, and an amount that isn't a positive number of
dollars or a number of steps Cloud doesn't take with `invalid_ceiling`. A Cloud from before
ceilings gives `organization_ceilings_unsupported`, one from before the ceiling on a run's steps
`organization_run_ceiling_unsupported`, and nothing changes. Like every change, `set` first says
which Organization it acts in.

### Agent telemetry

Where the Cayu Cloud install runs a telemetry collector, an admin of the Organization can have its
Agents send their traces and counts (tool calls, approvals, policy blocks, limit refusals, model
tokens and time) to it; the install forwards them to its monitoring:

```console
cayu cloud organizations telemetry show
cayu cloud organizations telemetry enable
cayu cloud organizations telemetry disable
```

`show` reads `GET /v1/organization/telemetry`: whether an admin turned it on, whether the install
offers it, whether the Agents send (both), and who changed it last. It needs a developer or an
admin, or an API key that can read. `enable` and `disable` set it (`PUT
/v1/organization/telemetry`) and need a signed-in admin of the Organization (`cayu cloud login`);
an API key is refused. Turning it on where the install runs no collector is refused with
`telemetry_not_offered`. Each Agent takes the change at its next publication (a deploy, a
rollback or an environment rollout): its web, worker and schedule processes get
`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME` and `OTEL_RESOURCE_ATTRIBUTES` naming the
Organization, the Agent and the Release. Nothing is sent unless the Agent's app builds an
OpenTelemetry sink and its exporters from those variables
([OpenTelemetry metrics](opentelemetry-metrics.md) shows the sink and the exporter); the install's
collector names the Organization, Agent and Release itself, whatever the Agent sends. A Cloud
from before the setting gives `organization_telemetry_unsupported`, and nothing changes. Like
every change, `enable` and `disable` first say which Organization they act in.

### Tool guards

An admin of the Organization can have Cayu Cloud refuse a Release that leaves a tool unguarded:

```console
cayu cloud organizations tool-guards show
cayu cloud organizations tool-guards dry-run
cayu cloud organizations tool-guards set --external-tools-guarded on --untrusted-sources-tainted on
cayu cloud organizations tool-guards exempt --application billing --tool send_email --reason "Sends only to the team's inbox."
cayu cloud organizations tool-guards unexempt --application billing --tool send_email
```

There are two guards. `external_tools_guarded` refuses a Release while a tool with an external
effect could run without a person's approval (`cayu check` reports `EXTERNAL_TOOL_UNGUARDED`, and a
tool decided by a custom policy counts too). `untrusted_sources_tainted` refuses one while a tool
that brings outside content into a session is not a taint source protecting those tools
(`UNTRUSTED_SOURCE_UNTAINTED`). Cloud runs `cayu check --tag security --json` in each Release's
image and decides from what it reports. A refusal fails the Release with `tool_guard_refused`,
naming each tool, its agent, the guard and who turned it on. A Release Cloud can't check for a
guard that is on (its check couldn't run, or its `cayu` can't report the guard's diagnostic) is
admitted with a warning instead, recorded as `admitted_unchecked` with the reason, on the
Release's activity and in the `tool_guard` field of its read by id.

`show` reads `GET /v1/organization/tool-guards`: which guards are on and who turned each on (an
admin, or the install's operator for every Organization), and each exemption with its reason and
who made it. It needs a developer or an admin, or an API key that can read. `set` turns guards on
or off (`PUT /v1/organization/tool-guards`); a guard it doesn't name keeps its setting, and one
the operator requires can't be turned off (`tool_guard_required_by_install`). Releases already
running keep running; each Agent's next Release is checked. `exempt` exempts one tool of one Agent,
with a reason, replacing an earlier exemption of that tool, and `unexempt` removes it
(`exemption_not_found` when there is none); an exemption doesn't lift a guard the operator
requires. `dry-run` changes nothing: it lists each Agent's selected Release and what the guards it
names (both, when it names neither) would do with it, from what Cloud kept when it admitted the
Release: `refused`, with each tool behind the refusal; `admitted unchecked`, with each guard Cloud
couldn't check and why; or `admitted`. One admitted before Cloud ran the check is `not checked`.
Everything but `show` needs a signed-in admin of the Organization (`cayu cloud login`). A Cloud
from before tool guards gives `tool_guards_unsupported`, and nothing changes.

### Where an Agent deploys

A command that changes something first says, on standard error, which Organization it acts in
and on which Cayu Cloud, for example
`cayu cloud: acting in Organization Cayu Demo (org_01...) on https://cloud.cayu.ai`, and its JSON
output carries the same as `organization` (`api_url`, `id`, and `name`, which is null for an
Organization API key). It asks Cloud (`GET /v1/me`) before it changes anything. These commands
are `deploy`, `applications archive`, `deployment promote|discard|retry|cancel|resume|destroy`,
`rollback`,
`service destroy|pause|redeploy|restart|resume|sleep|wake`, `env set|unset`,
`settings set|unset`, `schedule run`, `compass enroll|disable|verify|pass`,
`compass findings accept|dismiss`, `compass grants propose|approve|reject|revoked|keep`,
`compass model-runs allow|off`, `compass probe plan|run`,
`eval run|baseline`, `eval runs cancel`,
`api-keys create|revoke`, `team invite|revoke|set-role|remove|set-agent-people`,
`cases set-sealed-allowance|withdraw-sealed-allowance`,
`cases set-mission-policy|withdraw-mission-policy`,
`reach grant|end|rotate`, `cases enable|disable|write|retry-writers|check-output|confirm|discard|set-portable-allowance|withdraw-portable-allowance`,
`gateway keys create|rotate|restrict|revoke`,
`gateway models use|reset|set`, `gateway providers add|replace|sign-in|remove|on|off`,
`gateway limits set|alerts`, `organizations limits set`,
`organizations telemetry enable|disable`,
`email set`, `email senders add|remove|approve|deny`, `email sending set`,
`email held release|delete`, `email messages delete|delete-all`,
`notifications emails set`,
`notifications groups|destinations create|set|delete|test`,
`notifications agent-people|administrators`,
`organizations tool-guards set|exempt|unexempt` and
`connections add|connect|authorize|agents|binding|rotate|remove|bind|unbind|approve|decline` and
`connectors personal`. Commands that
only read say nothing.

Each Agent also remembers where it deploys. The first successful `cayu cloud deploy` of an Agent
from this machine records its Cloud and Organization in
`~/.config/cayu-cloud/agents/<slug>.json` (beside the context selection, so under
`CAYU_CLOUD_CONFIG`'s directory when that is set), and says so once in `warnings`; an Agent
deployed before this record existed gets it on its next successful deploy the same way. From
then on, a command above that changes that Agent is refused with `agent_organization_mismatch`
when the login or context in use acts in another Organization or on another Cloud, before
anything is changed. The command resolves its Agent reference (a slug, a name, or the slug of a
name) as it always does, and the Agent it resolves to is the one checked and then changed; an Agent that isn't
found where the command acts is explained by its record when this machine has one. The error
names both Organizations, and how to act where the Agent deploys: `--organization ORG_ID` for
another Organization of the same Cloud, or `cayu cloud login --api-url URL --organization
ORG_ID` for another install. This keeps a deploy meant for
staging from going to production only because no `--context` was given.

To act on the Agent in another Organization anyway, name that Organization with `--organization
ORG_ID`, either right after `cayu cloud` or after the command: the command acts there and the
record check accepts it. Only the flag on the command does this; `CAYU_CLOUD_ORGANIZATION`, which
a whole shell shares, chooses the Organization but leaves the check in place. With
`--organization`, a command, a read or `doctor` included, also says where it acts. A `deploy` with it
moves the record to the new Organization and says so in `warnings`; the other commands act once
and leave the record as it was. The follow-up commands a command prints (`deployment status`,
`rollback`, `eval baseline` and so on) carry its `--organization`, like `--context`. A record
that can't be read (`agent_record_invalid`) names its file; delete it and the next deploy records
it again. An Organization name with control characters is never printed; its id names it
instead. Records are kept per machine and per user, so CI and a teammate's laptop keep their own.

## Candidate releases

`cayu cloud deploy --no-promote` stages a candidate release: Cayu Cloud builds and smoke-tests
it and stops there, so nothing about the Agent changes. Use it for a change someone evaluated,
for example a Compound candidate a person approved, that a person should publish later.

> **Changed:** `--no-promote` used to skip only the CLI's own promote request. Cayu Cloud
> selects and publishes every smoke-tested release itself, so the release was published
> anyway. It now stages a candidate release, which needs a Cayu Cloud with candidate
> releases and names the release the change was evaluated against (`--evaluated-against`).
> An older Cayu Cloud refuses the request: the command exits `2` with category
> `candidate_unsupported`, and nothing is deployed. Deploy without `--no-promote` to publish
> a release.

```console
cayu cloud deploy . --no-promote --evaluated-against dep_live \
  --snapshot-root 5f0c...e1 --brief brief-monthend-cost --requirement req-1 \
  --receipt evaluation-7c1d=a3b9...04
cayu cloud deployment status DEPLOYMENT_ID --application my-agent
cayu cloud deployment promote DEPLOYMENT_ID --application my-agent
cayu cloud deployment discard DEPLOYMENT_ID --application my-agent
```

- `--evaluated-against` (required) names the release the change was evaluated against, or
  `none` when the Agent had no selected release. The CLI never fills it in, so Cloud records
  only an evaluation that happened. Cloud refuses the candidate, and later its promotion,
  while another release is selected, so a change is never published over a release it
  wasn't compared with.
- `--expires-in-seconds` bounds how long it can be promoted; left out, Cloud decides. Cloud then
  discards it.
- `--snapshot-root` (the evaluated Cayu `AgentSnapshot` root, lowercase hex SHA-256),
  `--brief`, `--requirement` and `--receipt RECEIPT_ID=FINGERPRINT` (both repeatable) record
  the evaluation. Cloud returns them with the release, also after promotion, and never deploys
  what they name: the release is built only from this source, so the evaluation's trial
  history and knowledge stay out of the Agent.

These flags are refused without `--no-promote`. The deploy waits until the candidate is
smoke-tested (or returns at once with `--no-wait`) and reports `result.deployment`, whose
`candidate` holds the statement and `expires_at`. Nothing it does publishes the candidate: it
never promotes it, never retries its publication and never starts its service, whatever
state Cloud reports.

Running it again with the same source and flags replays the same candidate, also after a
client timeout. When Cloud answers that the source already has a release, for example
because the acknowledgement or session flags differ, the deploy takes that release up only
if it is a candidate with the same baseline, evaluation and expiry (any expiry when
`--expires-in-seconds` is left out); otherwise it exits `2`
with category `candidate_conflict` naming the release, and nothing is promoted. An
acknowledgement or session choice the candidate found again doesn't carry is reported in
`result.not_applied`; as for any deploy, a kept session choice more permissive than the one
given makes it exit `2` with category `session_choice_not_applied`. A plain `deploy` given
`--acknowledge-breaking` or a session flag, which looks for an earlier release of its source,
stops with `candidate_conflict` when that release is a candidate, with the `deployment
promote` and `deployment discard` commands for it, because only a person's promotion
publishes a candidate. Without those flags it reports Cloud's version conflict (HTTP 409),
as before.

The deploy exits `2` without promoting anything when the candidate can't be promoted:

- `candidate_baseline_changed`: the Agent no longer selects the release the candidate was
  evaluated against, whether Cloud refuses to stage it or the deploy finds it again.
- `candidate_discarded`: the candidate was discarded or expired, before this deploy or while
  it waited, so it can't be published or retried.
- `candidate_invalid`: Cloud rejected the statement under rules newer than this CLI's.
- `candidate_unsupported`: the Cayu Cloud predates candidate releases.

In each case, stage the change again from changed source or a new `version` in
`cayu-cloud.toml` once it can be promoted.

`deployment promote` publishes a candidate: Cloud's deployment worker checks the serving
release's [unfinished sessions](#unfinished-sessions), prepares the database, selects the
candidate and publishes it, so the command returns the Agent before its selection changes.
Follow it with `deployment timeline` or `service status`. A repeated promote does not publish
it twice. Promoting an expired candidate, or one whose evaluated-against release is no longer
selected, fails with HTTP 409, Cloud's reason and `error.code` `candidate_expired` or
`candidate_baseline_changed`. `deployment discard` cancels a candidate so
it is never published, and refuses any other release with category `not_a_candidate`. While
Cloud publishes a promoted candidate, discard fails with HTTP 409 and Cloud's reason; once
that publication fails or is refused, the candidate can be discarded.

## Cancelling, resuming and destroying a release

```console
cayu cloud deployment cancel DEPLOYMENT_ID --application AGENT
cayu cloud deployment resume DEPLOYMENT_ID --application AGENT
cayu cloud deployment destroy DEPLOYMENT_ID --application AGENT --wait
```

Each sends Cloud's lifecycle request for one release (`POST
/v1/applications/AGENT/deployments/DEPLOYMENT_ID/cancel`, `/resume` or `/destroy`) and prints the
release's workflow as Cloud answers it: `requested_action`, `current_phase`, `completed_phases`,
`paused_at`, `last_error` and its deadline. Cloud then acts on it in the background.

- `cancel` stops a release that is still being built or checked (`accepted` or one of its build
  phases, `smoke_tested` included); Cloud retires what it made and the release ends `cancelled`.
  Cloud refuses a promoted, failed or destroyed release, or one being published to the Agent's
  service, with HTTP 409 and its reason.
  A candidate is cancelled with `deployment discard`, which checks first that it is one.
- `resume` continues a release whose workflow Cloud paused (`paused_at` set), from its current
  phase. Cloud refuses one that isn't paused, or whose deadline has passed. Follow it with
  `deployment wait`.
- `destroy` removes a promoted, failed or cancelled release and its runtime resources for good,
  and it ends `destroyed`: it can't be promoted or rolled back to afterwards. Cloud refuses the
  release the Agent selects, any release in another status (cancel one still in progress
  first), and the releases of an archived Agent, which keeps them. There is no confirmation prompt, so check the id with `deployment list` first.

Asking again for a cancel or destroy Cloud already has does nothing more, so neither takes an
idempotency key; asking for one while the other is pending is refused with HTTP 409. These
commands change an Agent, so they say which Organization they act in, like `deployment promote`.

`cancel --wait` and `destroy --wait` follow the release until Cloud reports it `cancelled` or
`destroyed`, saying on standard error what they wait for whenever its status changes, and riding
out brief API outages. `--poll-seconds` (default 5) and `--wait-seconds` (default 900) set the
pace and the limit. A cancel whose release ends `failed`, `destroyed` or `promoted`
instead stops with category `deployment_not_cancelled`; a wait that runs out stops
with `wait_timeout` and the last status, while Cloud keeps working on the release. The output
adds the release as Cloud last read it as `release`.

## Breaking storage revisions

Some Cayu releases move the Agent database across a breaking storage revision. Cayu
0.9.0 and later move it from revision 114 to 115. Cloud migrates the database when it
publishes a release, and for a breaking revision it needs the owner's acknowledgement,
because the migration changes how the Agent runs:

- Cloud stops the previous release (web, worker and schedules) while the database
  migrates, and the Agent address shows its starting page until the new release starts.
  If the migration doesn't complete and Cloud can confirm the database is unchanged, it
  starts the previous release again.
- Releases built with the older Cayu can't open the migrated database, so you can't roll
  back or promote them afterwards.

An empty database, such as a new Agent's, needs no acknowledgement. Acknowledge the
revision when you deploy:

```bash
cayu cloud deploy . --acknowledge-breaking 115
```

`--acknowledge-breaking REVISION` can be repeated. Each value must be a whole number from
1 to 1,000,000, and at most 32 distinct revisions can be given; anything else fails with
`invalid_input` before the CLI signs in or uploads. The CLI sends the revisions, sorted and
without duplicates, as the release's `acknowledge_breaking` field. Without the flag the
field is omitted and the deploy's idempotency key is the same as in earlier CLI releases;
with it the key also covers the revisions. The automatic retry of a replayed failed attempt
sends the acknowledgement too, and Cloud keeps a release's acknowledgement on its retries.
Cloud only acknowledges breaking revisions on the actual migration path, so acknowledging
one the database has already passed does nothing.

Without the acknowledgement, Cloud refuses the publication before it stops anything: the
previous release keeps serving. `deploy` and `deployment wait` exit `2` with category
`service_publication_failed` and `error.code`
`storage_breaking_acknowledgement_required`. The message names the revisions, says what the
migration stops and that rollback can't cross it afterwards, and gives the exact command to
proceed. `error.acknowledge_breaking` lists the revisions and `error.commands.retry` adds
them to the same release:

```bash
cayu cloud deployment retry DEPLOYMENT_ID --application AGENT_SLUG --acknowledge-breaking 115
```

Running `cayu cloud deploy --acknowledge-breaking 115` again with unchanged source and
version also works: the CLI finds the release with the same source and deployment
settings, follows any build retries, and adds the acknowledgement to the release whose
publication failed (`result.retry` records it). This also works when the earlier submission
acknowledged different revisions; Cloud retains those acknowledgements and adds the new
ones. Different source or deployment settings are refused with Cloud's HTTP 409 reason;
give the changed deployment a new version.

Cloud reports three other breaking-migration failures the same way, each with its
`error.code`, Cloud's message, detail and hint, `error.publication_error`, and `status` and
`timeline` commands:

- `storage_writers_not_stopped`: the previous release did not stop in time, so the
  migration did not start and Cloud restarted the previous release. `error.commands.retry`
  retries the release after you fix the process that ignores shutdown.
- `storage_migration_state_unknown`: the migration failed and Cloud can't confirm the
  database is unchanged, so it left the services stopped. `error.commands.retry` resumes the
  migration of the same release.
- `storage_newer_than_release`: a rollback, promotion or deploy selected a release whose
  Cayu predates the database. The running service is not changed. There is no retry
  command; select or deploy a release whose Cayu supports the current revision. Use
  `rollback --wait` to see this refusal from the rollback itself.

`deployment timeline` also carries these failures, with phase `database_migrated`.

## Unfinished sessions

Before Cloud replaces the release serving an Agent with another one (after a deploy's
smoke test, a promotion, a rollback, or a publication retry), it reads the serving
release's unfinished Cayu sessions through the Agent's own control plane API. A session
that is mid-interaction, or paused on a tool approval, user input or another pending
action, may not resume on the new release, so it blocks the replacement. A session interrupted with
nothing pending can adopt the new release at its next interaction and doesn't block.
Agents without the Cayu control plane API are published as before.

An Agent can declare standing consent for exact approval pairs in its root
`cayu-cloud.toml` (schema version 2):

```toml
[[session_replacement.approvals]]
agent_name = "issue_filer"
tool_name = "file_issue"
reason = "The application can raise a new approval request if continuation is lost."
```

This accepts possible loss of continuation; it does not guarantee recovery or replay
an approval. Cloud uses the declaration admitted from the **serving release's source**.
A new release cannot authorize replacing the old release retroactively. The first
adoption may therefore need an explicit acknowledgement of its blocking sessions.
Removing a declaration takes effect once that release is serving.

The table accepts only `approvals`, with 1 to 20 entries containing exactly
`agent_name`, `tool_name`, and `reason`. Agent/tool pairs must be unique. Names are
exact, case-sensitive, printable strings of 1 to 128 characters, without surrounding
whitespace or `*`; they are not patterns. Reasons are printable strings of 1 to 512
characters without surrounding whitespace. Unicode is retained without normalization.
Invalid or unknown fields are rejected. `cloud init` declares no consent; `cloud init
--force` preserves an existing valid declaration in canonical pair order while
regenerating unrelated descriptor fields, even if those fields are invalid. Invalid
consent or unreadable TOML stops initialization before any files change; repair the
file or explicitly remove it to regenerate without preserving its consent.

Without explicit session flags, Cloud may apply this consent to matching
approval-paused sessions. Other pending action kinds, unmatched approvals, unreadable
session evidence, active interactions and held tasks retain their existing protection.
Consent does not bypass migration acknowledgements, worker stopping or storage safety.
Cloud records accepted replacement consent as `session_preflight.state = "consented"`
when it permits publication. An explicit `wait` or `block` overrides standing consent.
The declaration travels only in the root source file, never as a CLI-generated
`proceed` choice or wildcard acknowledgement; `--manifest` cannot select another file
containing it or hide a root declaration.

You choose what Cloud does about blocking sessions, per release:

- `wait` (the default) holds the publication until no session blocks, for at most
  `--session-wait-seconds` (60 to 3,600; Cloud's default is 900), then refuses. The
  previous release keeps serving while it waits.
- `block` refuses at once.
- `proceed` publishes once every blocking session is acknowledged with
  `--acknowledge-session SESSION_ID`. The flag can be repeated, and `'*'` acknowledges
  every unfinished session, including ones Cloud could not read. It implies
  `--session-policy proceed`.

The same check lists the tasks the serving release's worker has claimed or is running
(`session_preflight.tasks`). Replacing the worker interrupts them, so each blocks like a
running session: `wait` waits for it to finish, `block` refuses, and `proceed` publishes
only when `--acknowledge-session` names it by its task ID (or `'*'`). The release then
records the tasks it interrupted as `session_preflight.interrupted_tasks`. A worker that
drains ([above](#draining-the-worker-a-deploy-replaces)) finishes them instead.

```bash
cayu cloud deploy . --session-policy block
cayu cloud deploy . --session-wait-seconds 1800
cayu cloud deployment retry DEPLOYMENT_ID --application AGENT_SLUG --acknowledge-session SESSION_ID
cayu cloud rollback DEPLOYMENT_ID --application AGENT_SLUG --wait --acknowledge-session '*'
```

`deploy`, `deployment promote`, `deployment retry` and `rollback` take the three flags and send them as
`session_policy`, `session_wait_seconds` and `acknowledge_sessions`. An invalid
combination (`proceed` without sessions, sessions with `wait` or `block`,
`--session-wait-seconds` without `wait`, more than 200 sessions, or an empty or
whitespace-padded session ID) fails with `invalid_input` before the CLI signs in or
uploads. Without the flags, the requests are unchanged: a new release gets Cloud's default
`wait` choice with any applicable serving-source consent, and a retry or rollback keeps
the release's current choice. Every explicitly supplied choice, including
`--session-policy wait`, is sent to Cloud and included in the deploy's idempotency key.
Omission and explicit default wait have distinct identities because only omission
allows standing consent. Cloud's returned `session_policy.source = "explicit"` confirms
that a default wait choice came from an operation rather than the implicit default.

While Cloud holds a publication, the release keeps its `smoke_tested` or `promoted` status
and its `session_preflight.state` is `waiting`; `waiting_for` says whether Cloud waits for
`sessions` to settle, for a `session_read`, or for a sleeping Agent to wake
(`agent_wake`), and `deadline_at` says until when. `deploy`, `deployment wait` and
`rollback --wait` write Cloud's message and deadline to standard error when they change,
and keep waiting so the publication that follows has its usual time. Each time Cloud
reports a new check, a wait is extended to that check's `deadline_at` plus its own
`--wait-seconds`, counted from when the CLI sees the check. The time left until
`deadline_at` is measured on Cloud's clock and capped at 3,600 seconds per check, and a
wait is extended only while Cloud keeps checking, so a stalled preflight can't hold it
forever. Each of `deploy`'s waits (for the build, for a promotion that raced Cloud's own,
for the service, and on a rerun the extra waits described below) is extended on its own.
If a wait still ends first, the `deployment_still_running` or `service_still_starting`
result carries the last message as `last_issue`.

If Cloud selects another release while this one waits, it doesn't publish this one, and
its `session_preflight.state` becomes `superseded`. A release that was never selected stays
`smoke_tested`, and Cloud won't retry it. One that `deploy`'s promote selected before Cloud
held it stays `promoted`. `deploy`, `deployment wait` and `rollback --wait` exit `2` with
category `release_superseded`, Cloud's message, and `status` and `timeline` commands when
the release is `smoke_tested`, or `promoted` while the Agent has another release selected
(a `promoted` release that is still selected, for example after a rollback, isn't
affected). To serve that source anyway, change `version` in `cayu-cloud.toml` and deploy
again, or, for a `promoted` release, select it again with the `commands.rollback` given.

When Cloud refuses, the previous release keeps serving and the commands exit `2` with
category `service_publication_failed` and `error.code` `unfinished_sessions` (Cloud read
the blocking sessions), `held_tasks` (only tasks the worker holds block) or
`sessions_unreadable` (it could not read them all). For `held_tasks`, `error.commands.retry`
acknowledges the tasks by ID, and the message says to let them finish first.
`error.publication_error.acknowledge_sessions` is Cloud's list of the blocking sessions
the release's choice doesn't acknowledge yet (`["*"]` when Cloud could not read them). A
retry replaces the release's choice, so `error.acknowledge_sessions` and
`error.commands.retry` also name the sessions an earlier `proceed` choice of the release
acknowledged. `error.commands.retry_wait` waits for the sessions again, with the
release's own `--session-wait-seconds` when it was longer than the default:

```bash
cayu cloud deployment retry DEPLOYMENT_ID --application AGENT_SLUG \
  --acknowledge-session SESSION_ID --acknowledge-session OTHER_SESSION_ID
cayu cloud deployment retry DEPLOYMENT_ID --application AGENT_SLUG --session-policy wait
```

Cloud lists at most 100 sessions. When its `session_preflight` says the list is
`truncated` (or the CLI can't confirm it isn't), or naming every session would take more
than 200, a retry naming them can't pass, so the CLI offers no `commands.retry` and keeps
Cloud's hint next to the wait alternative. It doesn't suggest `'*'` for you: that would
acknowledge sessions nobody has looked at. Check `deployment status` for the release's
`session_preflight` and decide, or retry with `--acknowledge-session '*'` yourself.

Answering or finishing the sessions and retrying with `--session-policy wait` publishes
the release once nothing blocks. A refused rollback or promotion that had already selected
the release (as `deploy`'s promote can) returns the Agent's selection to the serving
release. The release keeps `promoted`, and only its `publication_error` says it was
refused. When Cloud checked first, the selection never changed. Either way, the retry
publishes it: Cloud checks the sessions again, prepares the release and selects it.

`deployment retry` returns as soon as Cloud has queued the retry, before any of that,
and the release's status (`promoted`, say) doesn't mean the Agent's service runs it. So
the command writes to standard error, and returns as `message` and `commands.wait`, the
command that follows the release until the service runs it (for a failed release's
retry, the new attempt Cloud answered with):

```bash
cayu cloud deployment wait DEPLOYMENT_ID --application AGENT_SLUG --live
```

A staged release's retry that is still building (a failed `deploy --no-promote`
release's new attempt) is published only once someone promotes it, so for that one
`commands.wait` waits for the build without `--live` and `commands.promote` is the
promotion that publishes it.

Promoting the release again doesn't help: it was already promoted, and Cloud answers with
what applies instead.

Running `cayu cloud deploy` again with unchanged source and any of the three flags (even
`--session-policy wait` alone, which has its own create request and key) gives the
release that choice. The CLI finds the release, as for `--acknowledge-breaking`, and
retries it with the choice when its publication was refused or is waiting
(`result.retry` records it). A retry of a waiting publication takes only the session
choice, so an `--acknowledge-breaking` given with it is listed in
`result.retry.acknowledge_breaking_not_applied` instead of `acknowledge_breaking`, and in
`result.not_applied`. A release that was still building is followed until it is built: if
Cloud then holds or refuses its publication (also when the refusal arrives just after
that check), the CLI retries it with the choice, and otherwise the choice goes with
`deploy`'s promote request.

Cloud can't always take the choice: the release may already be selected or published, a
promote may race Cloud's own, `--no-wait` may stop the deploy first, or
Cloud's finalize may already have checked the sessions under the earlier choice when the
promote stores the new one. After a promote that carried the choice, the CLI therefore
reads the release's recorded check and compares it with the choice: a check that found
nothing blocking agrees with any choice, and one that published by acknowledging sessions
agrees only if the choice acknowledges them too. Cloud records the check's mode
(`session_preflight.policy`) and which listed sessions it acknowledged, not the whole
choice. When it has recorded no check (the deploy didn't wait, or Cloud doesn't check this
Agent's sessions), or the list was truncated, the CLI can't tell.

`result.not_applied` reports what Cloud didn't take: `session_policy` is the choice given,
`release_session_policy` the one the release kept, `checked_session_policy` the choice its
recorded check passed under when that differs, `confirmed` is `false` when the CLI can't
tell, `more_permissive` says whether the release can publish over sessions the requested
choice would protect, and `acknowledge_breaking` lists revisions that weren't applied.
When the release has a recorded check, the check decides `more_permissive`: a check that
found nothing blocking, couldn't read sessions, or refused can't strand a session, and one
that published by acknowledging sessions can only if the requested choice doesn't
acknowledge them (or the list was truncated, or the state is one the CLI doesn't know).
Without a check yet, or while one holds publication, Cloud decides later under the kept
choice, so the kept choice is compared with the requested one: `block` and `wait` never
publish over a blocking session and rank the same, `proceed` ranks above them, and between
two `proceed` choices the one acknowledging a session the other doesn't (or `'*'`) is more
permissive. Nothing is more permissive than a requested `'*'`.

When `more_permissive` is `true` and the release wasn't already published before the
command, the command exits `2` with category `session_choice_not_applied`,
`not_applied`, and `status` and `timeline` commands, because this command let the release
publish over sessions it asked to protect. Otherwise it exits `0` and writes the message
to standard error. A `promoted` release counts as already published only if its recorded
check had passed when the command found it, or the Agent's service already ran it (the
CLI reads the service only then, and an unreadable service counts as not running it); a
`promoted` release can still be mid-check, and then this command's outcome matters.
`deployment retry` reports the same way, with `not_applied` next to `result`, when
Cloud's answer doesn't carry the session choice or an `--acknowledge-breaking` revision it
was given (for example because the publication was waiting, or because a new attempt was
already running).

<a id="agent-operator-credentials"></a>

## Agent Developer dashboard credentials

Cayu Cloud gives every Agent its own login for its `/cayu/` Developer dashboard and injects it
into the web process, worker, and schedules as `CAYU_OPERATOR_USERNAME` and
`CAYU_OPERATOR_PASSWORD`. Read it with:

```console
cayu cloud service credentials --application my-agent
```

```json
{
  "ok": true,
  "operation": "service.credentials",
  "result": {
    "env": {"password": "CAYU_OPERATOR_PASSWORD", "username": "CAYU_OPERATOR_USERNAME"},
    "password": "...",
    "username": "operator"
  }
}
```

The output contains a live credential. It is printed to standard output only: the command
writes no local evidence record, and nothing else stores it. Only the Organization that owns
the Agent can read it.

An Agent that Cayu Cloud has not published since it started issuing these credentials exits
`2` with code `operator_credentials_not_provisioned`; deploy it again and the next
publication creates them. A Cayu Cloud that predates per-Agent credentials exits `2` with
category `operator_credentials_unsupported`. To use a different login, set the same names
with `cayu cloud env set` (the password as a `--secret`); Agent values win over Cloud's.
The older environment-wide `AUTH_USER`/`AUTH_PASS` pair Cloud also injects is deprecated.

## Redeploying an Agent's service

A service keeps the bindings it was published with: the variables and credentials Cloud gave
its processes then. When the install changes what it binds, for example when it turns on its
Gateway after the Agent was deployed, `service status` shows the issue `gateway_key_unbound`
("The Agent runs without this install's Gateway"). `service restart` replays the old bindings,
and a `deploy` of unchanged source reuses the Release without publishing it again. Publish the
selected Release again instead:

```console
cayu cloud service redeploy --application my-agent
```

`service redeploy` asks Cloud for a forced publication of the Agent's selected Release
(`PUT /v1/applications/<agent>/service?force=true`), as the portal's **Redeploy service**
does. Cloud queues it and its deployment worker publishes it shortly after, with the bindings
it gives Agents now, so the command returns at once: `status` is `queued`, `result` is Cloud's
answer (the service as `deploying`), and `commands.status` is the `service status` command to
watch the service until it runs again, with the issue gone. Cloud replaces the service's
processes as it does for a deploy.

An Agent with no selected Release exits `2` with `no_selected_release`, one deleted meanwhile
with `application_not_found`, and Cloud's other refusals (such as for an archived Agent) are
reported as for any request. A Release that runs no web process, worker or schedule gets a
warning that nothing will run.

## Reading an Agent's state from the CLI

Read commands that inspect durable state take `--application NAME` to read an Agent on
Cayu Cloud instead of a local store, for example `cayu task list --application my-agent`
([inspecting tasks](project-workers.md#inspect-tasks)) and `cayu knowledge list
--application my-agent` ([kept knowledge](control-plane.md#kept-knowledge)). The CLI signs in as `cayu cloud`
does (`cayu cloud login`, `--context PATH`, or `CAYU_CLOUD_API_KEY`), asks Cloud for the
Agent's Cayu address and its [Developer dashboard login](#agent-developer-dashboard-credentials),
and reads the Agent's own Cayu API with that login, so the same people who can read the
login can use these commands. It reads `/cayu/api/` first and `/api/` when the Agent runs
`cayu serve`. A sleeping Agent is woken by the read, and the command waits for it: it says
once on stderr that the Agent is waking and for how long it waits (`--wake-timeout-seconds`,
default 180), then answers. `--no-wait` fails at once with `starting` instead (the wake still
starts, so a later command finds it awake); `cayu task wait --no-wait` fails too rather than
reading through the wake. The `cayu eval` commands that take `--application` take both
options as well. `--timeout-seconds` stays the bound on each request. Nothing is stored
locally.

A failure names its cause in `error.category`: `not_serving` when the Agent's service is
stopped or failing, `no_address` when it serves no Cayu address (an Agent without a `[web]`
process), `credentials_rejected` when the Agent doesn't accept its Developer dashboard
login (HTTP 401), `forbidden` when it accepts the login but refuses the request (HTTP 403,
with the route's own reason and, when it gives one, its code, such as `role_forbidden`),
`not_served` when it doesn't serve Cayu's API, and `unsupported` when its Cayu is older
than the command needs. A refused `cayu task` or `cayu knowledge` action prints the
route's reason too, and its JSON error carries `category`, `status_code`, `detail` and
`code`.

`cayu session list|show|interactions|usage|tools|events|transcript|output --application
my-agent` reads the Agent's sessions the same way; see
[Session inspection](session-inspection.md#sessions-of-a-cloud-agent). `cayu task wait
TASK_ID --application my-agent` waits for one of its tasks to end.

`cayu session start --application my-agent --agent assistant --message TEXT` starts a
session on the Agent with a first message, and `cayu session send SESSION_ID --application
my-agent --message TEXT` continues one; each waits for the run to end and prints how it
ended and the agent's reply. See [Talking to a deployed
Agent](session-inspection.md#talking-to-a-deployed-agent).

`cayu task show` and `cayu task wait` print one field of the task with `--field PATH`, a
dotted path into the task as `--json` shows it under `task` (a number picks a list item).
The value is printed as JSON; add `--raw` to print a text value as plain text, such as a
Markdown brief a task returned:

```console
cayu task show TASK_ID --application acme-courier --field result.markdown --raw
```

A path the task doesn't have fails and names the first part that is missing.

### Reading a deployed Agent from the project's own commands

A project's own commands can read a deployed Agent through the same sign-in, with no
routes or client of their own. `cayu.storage.open_cloud_agent_readers(APPLICATION)` returns
read-only task and session readers for the Cloud Agent, and
`cayu.storage.open_store_agent_readers(target)` the same readers for a local store, so one
command reads either. An Agent can read other Agents of its Organization this way too:

```python
from cayu.storage import TaskListRequest, open_cloud_agent_readers
from cayu.tasks.records import TaskStatus

async with open_cloud_agent_readers("acme-courier") as agent:
    rows = await agent.tasks.list_tasks(
        TaskListRequest(type="digest", status=TaskStatus.COMPLETED, limit=1)
    )
    digest = await agent.tasks.load_task(rows[0]["id"]) if rows else None
```

`agent.tasks.list_tasks` lists newest-updated first without results (`TaskListRequest`
takes `type` for one task type or `types` for several, and `input` and `metadata` mappings
of top-level values, such as `metadata={"run": RUN}` for one run's tasks), and `load_task` returns one task with its `result`, in the shape of the Cayu server's task API (what
`cayu task show --json` prints under `task`). `agent.sessions` reads sessions as `cayu session
--application` does, for example `query_events(EventQuery(...))` and
`query_transcript(TranscriptQuery(...))`. The open function takes `context=` for
`--context`, `timeout_seconds=` and `wake_timeout_seconds=`; a read that can't be answered
raises `cayu.storage.AgentReadError`, whose `category` is one of those above. The open
function only signs in and finds the Agent; a stopped Agent fails its first read. The readers
only read.

Tasks are read through Cloud's `agent-read` route (`GET
/v1/applications/{id}/agent-read/api/tasks`, `api/tasks/latest` and `api/tasks/{id}`), which
forwards the read to the Agent with its Developer dashboard login on Cloud's side and never
hands that login out. So an [Organization API key](#organization-api-keys) with only the `read`
scope can read another Agent's tasks. A Cloud that predates the route answers its plain
route-not-found 404, and the readers then read with the Developer dashboard login, as the CLI
does. Any other refusal from the route is reported, not retried with the login: an Agent whose
Cayu doesn't serve tasks is `not_served` (code `agent_read_not_served`), an Agent that refuses
Cloud's login `credentials_rejected` (HTTP 502), one that failed to start `not_serving`, and an
answer Cloud won't forward `too_large` or `not_cayu`; a 401 always means the caller's own login
or key. Session reads, and task reads filtered by `input` or `metadata`, always use the
Developer dashboard login, which is fetched on the first read that needs it.

The readers also say what waits on a person and how the Agent runs:
`await agent.inbox_counts()` is the waiting items by kind (`approval`, `question`,
`recovery`, `knowledge`), `await agent.oldest_inbox_item_at()` when the oldest of them was
asked (read only when one page of the inbox holds them all, otherwise `None`), and `await
agent.service()` Cloud's service record: `status`, `deployment_id`, `paused`,
`last_request_at`, and `cayu_version` when Cloud reports it. Cloud answers the inbox counts and
the service record for a `read` key. For a local store, `inbox_counts()` counts the store's
pending approvals, questions and recovery items when it keeps a native count, and `service()`
is `None`. `AgentReaders(status=...)` takes any `cayu.storage.AgentStatusReader` for other
sources.

### An Agent's health

`cayu.storage.agent_health(readers, since=...)` sums up an Agent's health from any
`AgentReaders`, local or on Cloud:

```python
from datetime import UTC, datetime, timedelta

from cayu.storage import agent_health, open_cloud_agent_readers

async with open_cloud_agent_readers("acme-support") as agent:
    health = await agent_health(agent, since=datetime.now(UTC) - timedelta(hours=24))
for task_type, task in health.tasks.items():
    if task.failure_streak >= 3:
        print(task_type, task.last_failed_at, task.last_failure_reason)
```

For each task type of the tasks updated since `since` (or each of `task_types=` when given), it
reports `last_completed_at`, `last_failed_at`, `failure_streak` (the tasks that failed since the
last completion, counted up to 50) and `last_failure_reason`, the last failure's summary on one
line, at most 200 characters, with anything that looks like a credential masked. A type's last
completion and failure are its latest, however long ago. `inbox`, `oldest_inbox_item_at` and
`service` are what the readers above answer. A part that can't be read doesn't fail the call:
it is left empty and listed in `unavailable` as `{"part", "category", "message"}`, for example
`{"part": "inbox", "category": "access_limited", ...}`; a part the source doesn't have, such as
a local store's service, is empty without being listed. `AgentHealth` is a frozen dataclass, and
`health.to_dict()` gives it as JSON-ready values.

`cayu cloud service health --application AGENT` prints the same summary, with `--since SPAN`
(`30m`, `24h`, `7d`; 24 hours by default) and `--json` for the JSON envelope the other `cayu
cloud` commands print. It needs only a `read` key where Cloud offers `agent-read`, and changes
nothing:

```console
$ cayu cloud service health --application acme-support --since 7d
```

## Reading an Agent's logs

`cayu cloud service logs --application AGENT` prints the output of the Agent's web process,
worker, schedules, database migrations and `/data` audit, newest lines last, each with its time
(UTC), process and release:

```text
$ cayu cloud service logs --application my-agent --process worker --since 2026-10-28T21:00-07:00 --grep Error
2026-10-29T04:06:00.123Z worker dep_6c1f0e2a9b8d4c7e8f0a1b2c3d4e5f60 AttributeError: 'list' object has no attribute 'items'
```

The web process and the worker write the Agent's own log records at INFO and above, as
`LEVEL:logger.name:message`. Set the Agent's `LOG_LEVEL` environment variable to change the
level (`cayu cloud env set LOG_LEVEL=debug --application AGENT`; `warning` keeps only warnings
and errors).

- `--process web|worker|migrate|storage-audit|schedule:NAME` keeps one process's lines; all of
  them by default. Lines of a Release deployed before Cloud named each process's logs have no
  process (`-`) and are left out by `--process`; deploying again names them.
- `--release DEPLOYMENT_ID` keeps one Release's lines, and with `--process` reads only that
  Release's process, which is quicker on a busy Agent.
- `--since` and `--until` take a span back from now (`90s`, `15m`, `1h`, `2d`) or an ISO 8601
  time; one without an offset is local. A read spans at most 7 days.
- `--grep TEXT` keeps lines containing the text, plainly and case-sensitively.
- `--event NAME` keeps JSON log messages whose top-level `event` field is exactly that string.
- `--field KEY=VALUE` matches a literal top-level JSON field. Repeat it to require every field;
  it also combines with `--event` and the other filters. Values are JSON scalars or plain text:
  `--field status=ok`, `--field count=2`, `--field ready=true`, `--field reason=null`.
  Use `--field 'count="2"'` for the string `"2"` instead of the number `2`. Numbers compare
  numerically (`2` equals `2.0`); booleans, strings and null stay distinct. A missing field
  does not match null. Keys containing dots are literal keys, not nested paths.
- `--limit N` prints up to N lines (100 by default, at most 1000).

For example, to inspect a worker's structured events during a deploy window:

```bash
cayu cloud service logs --application my-agent --process worker \
  --event worker.completed --field status=ok --since 1h --until 5m
```

Structured filters inspect the JSON object in each line's redacted `message`, locally in the
CLI. Plain text, malformed JSON, JSON values that are not objects, and truncated messages do
not match. Nonstandard JSON constants such as `NaN` and `Infinity` are rejected. Matching
lines retain their original message and metadata in both readable and `--json` output.

Without `--since` the command prints the newest lines, up to 7 days back. With it, it prints the
first lines after that time, oldest first, and when more follow it ends with
`More lines follow; go on with --cursor CURSOR`: run it again with that `--cursor` (and the same
filters) for the next lines. To read a failed worker task's traceback, find the time with
`--process worker --grep Traceback`, then read from there with `--since`.

A wide search, such as a `--grep` over a day or more of a busy Agent's lines, takes Cloud more
than one request: it answers each page with what it found in a few seconds and the span it
searched. While a page comes back with fewer lines than `--limit` and more to read, the command
follows its cursor itself, for up to `--search-for` (`2m` by default; `90s`, `10m`, or `0` for
one page), and prints the lines of every page it read. When it stops before the end of the
window, it ends with `Searched FROM to TO; more may follow. Go on with --cursor CURSOR`, so the
part it covered is never in doubt; Ctrl-C stops the search early the same way.

For `--event` or `--field` without `--since` or `--cursor`, the CLI scans forward through that
seven-day window and retains the newest N matches, oldest first. The window ends at the earlier
of `--until` and the time the command starts. This may require several requests even after N
matches have been found. `--search-for` bounds this scan too; when it stops early, the output
warns that newer matches may remain, and `--json` includes the warning alongside the available
`searched`, `more` and `next_cursor` evidence. Continue with that cursor and the same filters
to read subsequent matches, or increase `--search-for` to complete a new newest-match search.
With an explicit `--since` or `--cursor`, the command collects the first N matching lines,
continuing past nonmatching pages. A backend that cannot report its searched span retains
`searched: null`; the CLI does not manufacture coverage evidence.

`--follow` prints the lines, then asks Cloud every two seconds for the lines after the last one
printed, until Ctrl-C, which ends it without an error. It shows each line once. Cloud holds back
the last 10 seconds of lines, so a line that reaches it late is still shown. With `--until`, it
stops once that time has been read.

`--json` prints the usual envelope, whose `result.lines` carry `id`, `timestamp`, `process`,
`release`, `instance` (the ECS task or Kubernetes pod) and `message`, with `next_cursor`,
`more` and `searched` (`from` inclusive, `to` exclusive, of every page read; `null` for the
newest lines). With `--follow`, it prints one envelope per page that has lines, then one with the
cursor to go on from. A partial initial structured scan also prints its warning when it has no
matches. If interrupted before a structured follow read has obtained a cursor, the final result
can instead contain `next_since`; readable output gives the corresponding `--since` command.
This includes the transition after a completed initial snapshot: continuation starts one
millisecond after its inclusive end. The normal seven-day bound applies when resuming with
`--since`. Follow otherwise keeps the original `--until`, including a future time.

Cloud redacts credential-shaped text (`[redacted]`) and removes terminal control sequences
before a line leaves it, and cuts a line longer than 8,192 characters; `--grep` matches the
redacted text. A filter Cloud can't read is refused with its reason (`log_query_invalid`). A
Cloud from before line times prints the newest lines without times or processes, and refuses
any option rather than ignore it (`service_logs_filters_unsupported`).

## Checking an Agent's database

`cayu cloud service database --application AGENT` shows where the Agent's database time goes,
for anyone who may see the Agent. It reads Cayu Cloud's database health for the Agent and
changes nothing:

```text
$ cayu cloud service database --application my-agent --window 1h
Agent database: my-agent
  Observed: 2026-11-06 18:30Z
  Window: 2026-11-06 17:30Z to 2026-11-06 18:30Z

Round trips from Cloud to the instance (direct):
  Connect: 21.4 ms
  SELECT 1 x 10: median 0.62 ms, min 0.51 ms, max 1.9 ms

Connections of the Agent's role now:
  TOTAL  ACTIVE  IDLE  IDLE IN TX  OTHER  WAITING ON LOCKS
  7      1       6     0           0      0

Server connections now (every database): 41 of 600, warning at 360

PgBouncer: this Agent goes through PgBouncer; Cloud doesn't read PgBouncer's figures here (agent_uses_pgbouncer).

Shared db.t4g.small (every Agent of the install):
  CPU: average 18.5%, max 61.0%
  CPU credits: now 140.2, lowest 132.0
  Connections: at most 88 of 600
```

- The round trips are measured by Cloud as it answers, from its API in the Agent's network
  straight to the instance: connecting, then ten `SELECT 1`. Agents reach the database through
  PgBouncer where the install runs it, so a round trip the Agent sees as much slower than this
  is spent in PgBouncer, its load balancer, or the Agent's own CPU.
- The connections are the Agent role's connections to its database now. Through PgBouncer they
  are its server connections; the Agent's direct `LISTEN` connections count too.
- The server connections are the database server's connections now, every Agent's database
  together, of its `max_connections`, and the line Cayu Cloud warns at. `cayu cloud service
  status` reads this count alone (waiting at most 5 seconds in all, or `--timeout-seconds` if
  shorter) and warns with both numbers when it is at or above that line, or when the server
  refused Cloud's check for want of connections; below the line, or against a Cayu Cloud that
  doesn't report the count, it adds nothing. When the server is full, the line reads
  `unavailable (the server has no connection left)`.
- The PgBouncer line says which address the Agent's running processes were given, with Cloud's
  code: `agent_uses_pgbouncer` (through PgBouncer), `agent_uses_direct_address` (PgBouncer runs
  but the install doesn't route Agents through it), `agent_not_republished_since_routing` (the
  Agent moves to PgBouncer at its next publication), `agent_address_mixed` (a publication stopped
  part-way; deploy again), `agent_not_running` or `agent_address_unknown`. Where the install runs
  no PgBouncer it says so. Where Cloud reports PgBouncer's own figures, they cover the window:
  how many queries ran and the average query and transaction time it measured for the Agent's
  database, how long clients waited for a server connection (on average and the longest), and
  the most waiting clients and server connections in any minute.
- The instance's figures cover the window too. Every Agent of the install shares the instance;
  CPU credits apply only to burstable classes (`db.t*`), whose CPU slows down when they run out.

`--window` takes a span such as `15m` or `2h`; Cloud decides the window when it is left out,
and shows one it refuses in its own words. A part Cloud can't read is shown as unavailable
with the reason, for example `no PgBouncer lines for this Agent in the window` for an idle Agent.
`--json` prints the JSON envelope the other `cayu cloud` commands print. Its result keeps only
the fields above, each checked (numbers stay numbers), so it never carries a host or credential.

## Snapshots, dumps and queries of an Agent's database

`cayu cloud database` works on an Agent's whole PostgreSQL database, the Runtime's tables and
the Agent's own, through Cayu Cloud: no database credential reaches your machine. Use it to
keep a copy before a risky change (a reset, a migration, a bulk delete), to take a dump for
`pg_restore`, to put an Agent back as it was, and to look inside or repair it in an emergency.
Changes with rules of their own, such as withdrawing an Agent's learnings, stay with the
Agent's own routes. The commands need an organization administrator signed in with
`cayu cloud login` (`admin_required` otherwise; an Organization API key is refused).

```bash
cayu cloud database snapshot --application my-agent       # waits; prints the snapshot's id
cayu cloud database snapshots --application my-agent      # newest first
cayu cloud database dump --application my-agent --output my-agent.pgdump
pg_restore --list my-agent.pgdump
cayu cloud database restore --application my-agent --snapshot SNAPSHOT_ID --stop
cayu cloud database delete-snapshot SNAPSHOT_ID --application my-agent
```

- A snapshot is one of the Agent's [exports](#export-and-import-an-agents-data): its database,
  dumped as the Agent's own role, and its `/data` files in one archive in the install's
  storage, kept until you delete it. `snapshot` waits until it is stored (`--wait-seconds`,
  `--no-wait`). Deleting one that is still being taken is refused with `export_not_finished`,
  and one a restore is using with `export_in_use`.
- `dump` takes a snapshot, or uses `--snapshot ID`, and writes its database to `--output` as a
  `pg_dump --format=custom` file. Cloud gives the CLI a short-lived link to the archive, which
  holds its manifest, then the database, then the files; the CLI streams it and stops once the
  database is written, so the files are never downloaded. `--include-files` writes the whole
  archive instead (a tar of `manifest.json`, `database.pgdump` and `files.tar.gz`). Each size
  is checked against what Cloud recorded, and nothing is written when it differs
  (`database_dump_incomplete`). An existing file is replaced only with `--force`.
- `restore` replaces the Agent's database and `/data` with a snapshot's. Before it does, Cloud
  takes a snapshot of what the Agent holds and the result names it (`safety_snapshot_id`):
  restoring that one undoes the restore. Cloud restores only a stopped Agent and refuses a
  running one with `target_not_stopped`. `--stop` deletes the Agent's service the way
  `cayu cloud service destroy` does, restores, and publishes its selected Release again, which
  checks and migrates the restored database. If the restore fails, the Agent stays stopped and
  the command names `service redeploy` to start it.

`query` runs one SQL statement on the Agent's database as its own role and prints the rows:

```console
$ cayu cloud database query --application my-agent "SELECT id, status FROM cayu_sessions LIMIT 2"
id     status
s_one  completed
s_two  NULL
(2 rows; SELECT 2)
```

- A query is read-only: a statement that writes fails with `read_only` and changes nothing.
  Cloud runs one statement, bounds the time to the CLI's request timeout and the answer's size;
  a cut answer says so (`truncated`), and `--max-bytes` asks for less.
- `--write --yes-write` is the break-glass write: the statement runs read-write and is
  committed if it succeeds. `--write` alone is refused, so it can't be typed by accident.
- Cayu Cloud records every statement, read or write, with who ran it, before it runs.
  `cayu cloud database statements --application my-agent` lists the record, newest first.
- A refused statement exits `2` with Cloud's `code` (`statement_failed`, `statement_timeout`,
  `statement_not_supported` for `COPY`, `statement_invalid`) and message, and its
  `statement_id` and PostgreSQL's `sqlstate` when Cloud gives them.

Every command takes `--json` for the JSON envelope the other `cayu cloud` commands print, and
passes Cloud's refusals through with their `code` and message. A Cayu Cloud that doesn't serve
one of these yet fails with `database_commands_unsupported`. They work on the Organization's own
Agents, in the Organization the command acts in.

`snapshot`, `delete-snapshot`, `dump`, `restore` and a write are checked like other changes: when
this machine records that the Agent deploys to another Cayu Cloud or Organization, they are
refused with `agent_organization_mismatch` ([Where an Agent deploys](#where-an-agent-deploys)).

## Reading an Agent's /data files

`cayu cloud data ls|cat|get|stat --application AGENT PATH` reads the files the Agent keeps in
its [`/data`](#files-under-data), such as a run's record after the run failed:

```console
$ cayu cloud data ls --application my-agent reports/runs
$ cayu cloud data cat --application my-agent reports/runs/RUN/run.json
$ cayu cloud data stat --application my-agent reports/runs/RUN/run.json
$ cayu cloud data get --application my-agent reports/runs/RUN
Wrote RUN.tar.gz (48211 bytes).
```

- `ls [PATH]` lists a directory in name order, 200 entries a page (`--limit` up to 1000); when
  more follow it ends with `More entries follow; go on with --after NAME`. A symbolic link is
  listed as one, not followed.
- `stat PATH` shows an entry's type, size and modification time.
- `cat PATH` prints a file of at most 16 MiB. Piped or redirected, its bytes come out as they
  are; a terminal gets UTF-8 text only, with control characters shown as `\xNN`.
- `get PATH` downloads a file of at most 256 MiB, or a directory as one `NAME.tar.gz` archive,
  to the path's own name in the current directory (`--output FILE` to choose, `--force` to
  replace an existing file). An archive holds at most 10,000 entries and 64 MiB of files,
  compresses to at most 16 MiB and is read within 20 seconds; symbolic links and special files
  are left out and named. Get a larger directory's files one by one.
- `--json` (except for `cat`) prints the JSON envelope the other `cayu cloud` commands print.

PATH is relative to `/data`, for example `reports/runs/RUN/run.json`; `ls` without one lists
`/data` itself. Absolute paths, `.` and `..` names are refused, and so is a path that leads out
of `/data` through a symbolic link: links are followed only while they stay inside it. The
commands only read. There is no `rm` or `put`: changing `/data` stays with the Agent's own code
and the web app.

The Agent's own Cayu server serves these reads, the way `cayu task --application` reads its
state ([how](#reading-an-agents-state-from-the-cli)): the CLI asks Cloud for the Agent's
Developer dashboard login, which Cloud records as an `agent_operator_credentials_read` audit
event naming who asked, and the Agent's server writes one `cayu.data_volume.read` line per read
to its web log (`cayu cloud service logs --process web --grep cayu.data_volume.read`), naming the
path, the outcome and the bytes returned, never what a file holds. So the Agent must be serving:
a failed run is readable, but an Agent whose web process is down, or one without a `[web]`
process, isn't. It also needs a release built with a Cayu that serves these reads, deployed on a
Cloud that sets `CAYU_DATA_VOLUME`; an older one fails with `unsupported`, or with a message
saying to deploy the Agent again.

## Running an Agent's data moves

`cayu cloud data-move run|resume|runs --application AGENT` runs the [data moves](data-moves.md)
the Agent's project declares in `[tool.cayu.data_moves]` on the Agent, through the Agent's own
Cayu server and with its Developer dashboard login, as `cayu cloud data` does, and reads their
run records, which the Agent keeps in `/data/data-moves`. See
[On a deployed Agent](data-moves.md#on-a-deployed-agent).

## Running an Agent's evals

`cayu cloud eval` runs a Release's own evaluation or a suite from a portable
[eval corpus](evals.md#portable-corpus-documents) and reads the results. A Release's own
evaluation always runs isolated. A corpus suite can run in either place.

- **Isolated** (the default): Cayu Cloud's evaluation service runs the suite against one of the
  Agent's Releases, in allocations of their own, so nothing it does reaches the live Agent's
  sessions, tasks, inbox, knowledge or usage. See [Isolated eval runs](#isolated-eval-runs).
- **Live** (`--on live`): the run executes on the Agent's own eval worker, in the release it runs
  now, with its secrets, sandboxes and stores, and lands in the Agent's eval history beside the
  runs its Developer dashboard starts. Use it for suites that only drive ordinary sessions and
  write nothing that matters; the command says on standard error that the run writes into the
  live Agent's stores. See [Live eval runs](#live-eval-runs).

```console
cayu cloud eval run --application my-agent --corpus evals.json --suite refund-regressions \
  --output receipt.json
cayu cloud eval runs list --application my-agent
cayu cloud eval runs show --application my-agent evl_...
cayu cloud eval runs cancel --application my-agent evl_...
cayu cloud eval environment show --application my-agent
```

### Isolated eval runs

To run the evaluation declared by the Release, name its target and omit both `--corpus` and
`--suite`.

```console
cayu cloud eval run --application my-agent --target evals.agent:build_eval --output receipt.json
```

The command states the allocation count, concurrency, environment and any `--max-run-cost`
before it starts. Each of its `--trials` runs the whole plan, so a plan that sets several
[trials per case](evals.md#several-trials-per-case) multiplies them.
The Release determines the cases and timeouts. Both forms use the same
Release selection, operation ID, continuation command and receipt handling.

With `--corpus` and `--suite`, the command reads the corpus file (at most 8 MiB),
checks that it has the suite, and states the
run's bound on standard error and as `bound`: cases × trials per case × `--trials` (each a run
of the whole suite in its own allocation, default 1) = total trials,
`--max-concurrency` (cases at once in each allocation), each trial's timeout, and
the eval environment it asks for. It then submits the corpus and one evaluation of the Agent's
selected Release, or `--release RELEASE`, under an idempotency key: `--operation-id ID`, or a
fresh one it prints in a continuation command that repeats the same request with the same
Release, so it starts nothing new and continues with the same evaluation.

Cloud runs the suite through an eval target the Release declares: `--target MODULE:ATTRIBUTE`
when it names one of its improvement eval targets or its `[tool.cayu].eval_target`, and that
configured target otherwise. Each allocation runs the Release's own image with none of the
Agent's secrets (model keys reach it only through virtual credentials Cloud brokers). Where the
Cayu Cloud installation offers it, each allocation also gets a PostgreSQL database of its own,
migrated by the Release's own `cayu storage migrate` and dropped when the allocation ends:
`--database postgres|none` chooses, and `--isolation run` shares one database across the run's
allocations instead (`trial`, a fresh one each, is the default). A Release can declare a seed
that sets the database up before the suite runs:

```toml
[tool.cayu.eval_environment]
seed = "evals.seed:load_demo_book"   # no arguments, sync or async
fixtures = ["demo-data/"]            # files only evaluations get, never the deployed Agent
```

A seed that fails fails the evaluation as `seed_failed` before any case runs.

`--max-parallel-trials N` lets up to N of the `--trials` allocations run at once (default 1),
as far as the installation allows; the next ones start when those end, and a failed one ends
the run once the others running beside it have. A run that shares one database
(`--isolation run`) still runs its allocations one at a time.

`--max-run-cost AMOUNT` caps what the whole run may spend on model calls, in USD (such as
`5.00`; above 0, sent as given). It needs a Cayu Cloud whose
trials call its own Gateway, and a Cayu Cloud that can't hold the cap refuses the run with
`run_cost_unsupported`. There, each evaluation calls the Gateway with a key of its own, so its
spend shows apart from the Agent's, and the cap is held at the Gateway: calls past it are
refused, the running trial stops, and the evaluation fails as `run_cost_exceeded`. A capped
run's trials get only that key, no other model credential. `--max-cost`, by contrast, is a live
run's cap on each trial.

`eval environment show` says what an isolated run of the selected Release, or
`--release RELEASE`, would get: its eval targets and the default one, the database each
allocation gets, the declared seed and fixtures, the Agent's eval-only variables (names and
whether secret, never a value), the model keys brokered to its trials, and the installation's
limits. A Cayu Cloud that doesn't describe it yet answers with the eval targets alone.

The command waits for the evaluation, prints its cases' outcomes, and with `--output FILE`
writes its receipt: case ids, outcomes and counts, never outputs or reference answers. An
evaluation that fails or is cancelled exits `2` with `eval_run_failed` (and its failure code
and message) or `eval_run_cancelled`; one still running at `--wait-seconds` exits `2` with
`eval_run_still_running` and its `runs show` and `runs cancel` commands. `--no-wait` returns
once it is started. `--max-cost`, `--currency` and `--execution-profile-revision` are live
only; `--max-parallel-trials` and `--max-run-cost` are isolated only.

`runs list` lists the Agent's isolated evaluations, newest first; `runs show` and `runs cancel`
take an isolated run's id (`evl_...`), and any other id as the live Agent's own run.
`runs list --release RELEASE` lists only that Release's. Each run shows its trials finished of
those requested and, for a run with a runner (a Compound mission's evaluations have an `arena`
one), each finished run's runner exits from its receipt, such as `arena: exit -9 (1 of 1
failed)`: Cloud decides no verdict from a runner's exit, so such a run can be `completed` with
every runner failed. `--json` gives them as `trials`, `trials_finished`, `runner_kind` and
`runner_results` (each trial's `exit_code` and `timed_out`; null for a run without a runner, one
not finished, or one whose receipt couldn't be read).

`completed` says only that every trial produced a result, so the status line also counts the
incomplete cases (`completed, 2 of 3 cases incomplete`), and each case with incomplete trials
gets a line per reason Cayu Cloud names: the trial's status, failure category, limit or code,
the model provider call that failed (provider, HTTP status and error code) and the error it
raised, with how many trials it holds for. Where Cloud records the
evaluation's model spend, a `Spend:` line gives what settled calls spent (measured) and what
unsettled ones still hold (reserved), and whether the figure is final; a reserved amount left
on a final spend is held for calls whose outcome is unknown, not for calls still running.

An evaluation can end `completed` with no trial that produced a result: its runner was killed
or timed out, or left no report. Then the status line ends `no trial produced a result`, and
from what the receipt holds the view adds a `Trials:` line (how many of those requested
produced a result, how many started, their run time), a line for each runner that failed or
left an output missing or empty (its trial, exit code, whether it timed out, and under it each
such output by kind and path; a negative exit code is the signal that ended it, so `-9` is
signal 9), and a line for each trial Cloud records an error code for. A `Ran on:` line names
the provider and the Cayu version of the image the runner ran, when the receipt has them. A
receipt from a Cloud that records none of this shows as before.
`--json` returns Cloud's answers as they are, under `result.run` and `result.receipt`.

`runs show` of an isolated run exits `2` once the run has ended without a result, as `eval
run` does for a failed or cancelled one: when it `failed` or was `cancelled`, or `completed`
with no trial that produced a result. It still prints the run, and with `--json` the receipt,
as for any other run. It exits `0` while the run is queued, running or cancelling, and for a
completed run in which at least one trial produced a result, even when other runners failed or
cases are incomplete; the `Trials:` and `Case` lines, or the receipt, say which.

### Live eval runs

With `--on live` the commands reach the Agent as
[reading an Agent's state](#reading-an-agents-state-from-the-cli) does, with its Developer
dashboard login, and fail with `evals_unavailable` when the Agent's Cayu serves no eval API
(it predates it, or runs without a durable store). `runs list --on live` lists its runs.

```console
cayu cloud eval run --application my-agent --on live --corpus evals.json \
  --suite refund-regressions --output run.json
cayu cloud eval runs list --application my-agent --on live
cayu cloud eval compare --application my-agent BASELINE_RUN_ID CURRENT_RUN_ID
cayu cloud eval baseline --application my-agent RUN_ID
```

A live `eval run` reads the corpus file (at most 8 MiB) and checks the suite against the eval target
the corpus names, as the Agent's current release publishes it (`GET /api/evals/targets`).
Before importing anything it refuses a target the release doesn't have, naming the ones it
has; a target whose execution profile isn't ready; and a suite the target can't run: more
trials per case, cases or seconds per trial than the target allows, or a `--max-concurrency`
(default 1) above the target's limit or the suite's trial policy. A live run takes no
`--trials`: the trial count is part of the suite's content, so a different count is a second
suite in the corpus.

It then states the run's bound on standard error, and in the JSON result as `bound`: cases ×
trials per case = total trials, how many run at once, and each trial's model-step limit and
timeout. The trials of one run execute in one process on the Agent, so past about four at
once each trial slows down; see [how many trials one process runs
well](evals.md#how-many-trials-one-process-runs-well). `--max-cost AMOUNT` (with `--currency CODE`, `USD` by default) is a per-trial
candidate cost threshold, `bound.candidate_cost_threshold`: it interrupts a trial's agent once
its observed cost reaches the amount, and one model call can cross it before its cost is known.
A target that publishes no pricing refuses `--max-cost`. It doesn't bound AI judges: when the
suite has model-judge assertions, `bound.judges` lists each judge profile the suite uses, how
many evaluations the run asks of it, and the limits its profile publishes on each one (cost,
tokens and timeout, when the target's catalog states them), and the stated bound names them.
A judge's cost limit is a stop threshold too: one judge call can exceed it before its cost is
known.

The command imports the corpus (importing the same content again changes nothing) and admits
one run under an idempotency key: `--operation-id ID`, or a fresh one. Before admitting, it
prints a continuation command that repeats the admission exactly, with that key and
`--execution-profile-revision REV`, the eval target's execution-profile revision the request
names. The Agent binds the key to the whole request, so when the command stops before it names
the run, for example because the Agent's answer was lost (`outcome_unknown`), the continuation
admits nothing new and continues with the run the first one admitted, also after a deploy has
changed the target's current revision. A continuation skips the pre-admission checks and sends
the admission first; it imports the corpus, and admits again under the same key, only when the
Agent answers that it doesn't store the corpus, so a release that would refuse the corpus now
still replays a run it admitted before. Errors carry the continuation as `commands.continue`,
and the JSON result carries `execution_profile_revision`.

When the key already admitted a different request, because the corpus file or an option changed
since, the command fails with `operation_id_conflict`: that run still exists, and
`commands.list` lists the eval target's runs. When the Agent's current release refuses the
request and the key admitted nothing, the continuation fails with `eval_release_changed`: there
is no run to continue, so start a new one without `--operation-id`.

It waits for the run and prints its progress on standard error when it changes (`Run
eval-...: running, 3/10 trials finished`), riding out reads the Agent can't answer for a
while, as during a deploy. When the run completes it downloads the run's report and prints
its status, score and trial outcomes; `--output FILE` writes the report, the JSON report the
Developer dashboard downloads and a file `cayu eval compare` reads. A run that fails or is
cancelled exits `2` with `eval_run_failed` (and the run's `failure_code`) or
`eval_run_cancelled`. `--no-wait` returns once the run is admitted. A wait that reaches
`--wait-seconds` (six hours by default, read every `--poll-seconds`, 5 by default) exits `2`
with `eval_run_still_running`, the run id and the `runs show`, `runs cancel` and `continue`
commands; the run goes on in the Agent.

`runs list` lists the runs of all the Agent's eval targets, newest first, with each run's
target, or only `--target-key KEY`'s, filtered by `--status` and limited by `--limit` (20 by
default, at most 200). `runs show` shows a run's status, trial progress and result, how the candidate's run
failed in the trials of its first five failing cases, and for a scenario run each trial's phase
and the approval checkpoint a trial waits on; `runs cancel` asks the Agent to stop it. `compare`
compares two completed runs of the same suite on the Agent and
lists the current run's regressions; for a pass/fail exit in CI, compare the downloaded
reports with `cayu eval compare`. `baseline` approves a completed run's result as its suite's
baseline, the result the Developer dashboard compares later runs with, over the baseline's
current generation; approving the run that is already the baseline changes nothing. When its
answer is lost, the error's `commands.continue` repeats the same decision with
`--operation-id ID --expected-generation N`: the Agent answers the approval it already applied,
or, when the baseline has moved past generation `N` since, refuses with
`eval_baseline_conflict` instead of overriding the later approval. Each command prints text, or
the JSON envelope with `--json`.

`cayu eval suites`, `cayu eval add-session`, `cayu eval calibrate`, `cayu eval scenario` and the
same `runs` and `baseline approve` commands take `--application NAME` too, to list and open the
Agent's suites, add its sessions to them, calibrate its AI judges, check, prepare, run and
approve its production scenarios and download its runs' reports (`cayu eval runs report`); see
[Curating evals from the CLI](evals.md#curating-evals-from-the-cli).

## Signing in to an Agent

`ProxyIdentityAuth` lets an Agent trust a sign-in proxy that authenticates people
and supplies a signed identity header. Declare Cloud sign-in and public paths in
[`cayu-cloud.toml`](#sign-in-and-home-page). The deployment proxy applies those
settings; Runtime verifies the identity supplied to it.

For Cloud sign-in, the router must authenticate the person and add an
`X-Cayu-Identity` header to protected requests over HTTP, SSE and WebSocket. The
header is a JWT of at most two minutes, signed by Cloud, naming the person (`sub`),
their Organization (`org`), their role for this Agent (`role`: `admin`, `developer`
or `member`) and the Agent's public `origin`, which the Agent compares with the
browser's `Origin` on writes. The token may also carry the person's `name` and
`email`; Cayu Cloud sends them when the person's identity provider supplies them. The router must remove any
`X-Cayu-Identity` a client supplied. Public routes must not receive a signed
identity; their access policy belongs to the Agent and proxy configuration.

Cloud sets these on every Agent that uses Cloud sign-in, and an Agent can't override
them:

| Variable | Value |
| --- | --- |
| `CAYU_PROXY_IDENTITY_ISSUER` | Cloud's sign-in issuer |
| `CAYU_PROXY_IDENTITY_AUDIENCE` | `cayu-agent:<application id>` |
| `CAYU_PROXY_IDENTITY_JWKS_URL` | Cloud's published sign-in keys, reachable from the Agent |

With them set, `cayu.server.environment_auth:OPERATOR_BASIC_AUTH`, the
`[tool.cayu.serve].auth` target `cayu new` and `cayu cloud init` write, is a
`ProxyIdentityAuth` that verifies the header and falls back to the
[Developer dashboard login](#agent-operator-credentials) when there is none. So
the Developer dashboard login, webhooks, scripts and Cloud's own reader keep
working, and a header that doesn't verify is refused rather than ignored.

On the Developer dashboard, `admin` and `developer` can do everything. A `member`
can read sessions, tasks, artifacts, pending knowledge proposals and the inbox, and
decide: approve, deny or answer approvals and questions, settle inbox items, and
approve or reject knowledge proposals. Everything else answers 403. The
[runtime contracts](runtime-contracts.md#trusted-proxy-identity) list every route a
member may use.

Members decide the existing proposal: approval and question decisions cannot carry
replacement arguments, an approval revision, or execution overrides (`max_steps`,
`limits`, `budget_limits`, `retry_policy`, `structured_output`, or `thinking`).
Admin and developer access may still supply these fields. Protected host routes
outside the control plane require their own product policy; only the packaged
browser client and dashboard receive the built-in read exception.

The Agent's own app can get the person too. Build the same dependency from the
environment, read the person with `authenticate`, or limit a route to some roles
with `product_dependency`, which also serves `AuthenticatedProductAccess`:

```python
from typing import Annotated

from fastapi import Depends

from cayu.server import AuthContext, BasicAuth, ProductPrincipal, ProxyIdentityAuth

auth = ProxyIdentityAuth.from_environment(fallback=BasicAuth.from_environment())


@app.get("/me")
async def me(person: Annotated[AuthContext, Depends(auth.authenticate)]) -> dict:
    return {"id": person.subject, "role": person.claims["role"]}


admins = auth.product_dependency(roles=("admin",))


@app.post("/close-month")
async def close_month(principal: Annotated[ProductPrincipal, Depends(admins)]) -> None: ...
```

`principal.name` and `principal.email` are the person's name and email when Cloud
has them, for display only. Cloud's `org` is the Organization the Agent was created
in, not the person's own, so an app with customers of its own keeps their
membership in its own tables.

An app with a login of its own needs no change: it never reads the header. The
header's format and the server's checks are in the
[runtime contracts](runtime-contracts.md#trusted-proxy-identity).

### Calling an Agent's own routes as you

`cayu cloud agent call` sends one request to a route of the Agent's own, such as its web
app's `/app` routes, as the person signed in to `cayu cloud`, with the identity and role
their browser gets at the Agent's address. An app that checks who may retry a run or close a
month sees the same person either way:

```console
cayu cloud agent call --application my-agent POST /app/runs/7/retry --json '{"reason": "rerun"}'
cayu cloud agent call --application my-agent GET '/app/runs?state=failed'
```

The CLI asks Cayu Cloud for a sign-in on that one Agent for two minutes and sends the call to
the Agent's address with it, so Cloud adds the person's identity on the way. The sign-in goes
only to the Agent's address and is never printed. It is kept beside the login, in
`auth-agent-sign-ins.json` next to `auth.json` (readable only by you), for that person,
Organization and Agent, so later calls reuse it until its two minutes are over instead of
signing in again. The router refusing it (it ended, or you were taken off the Agent) makes
the CLI sign in once more and send the call again. `cayu cloud logout`, `login` and
`organizations use` end every kept sign-in.

`--batch` reads requests from standard input, one per line as `METHOD PATH [JSON body]`
(blank lines and lines starting with `#` are skipped), sends them over one connection with the
kept sign-in, and prints one JSON line per request as it comes back: `line`, `method`,
`path`, `status`, `content_type`, `json` or `text`, and `role`, or an `error` for a line it
couldn't send. It exits 1 when any request failed:

```console
printf 'GET /app/whoami\nGET /app/runs?state=failed\n' | cayu cloud agent call --application my-agent --batch
```

A single call prints the Agent's answer (JSON indented) and exits 1 when the Agent
answered with anything but a success, saying the status on standard error; `--envelope`
prints the status, content type and answer as JSON instead. `--json` takes a JSON body, or
`@FILE` to read one; `--timeout-seconds` bounds the wait (default 60). `PATH` is a path on
the Agent's address with any query; another host, a `.` or `..` segment and the router's own
`/.cayu/` paths are refused.

`--file FIELD=PATH` sends a file to a route that takes an upload, as the form part `FIELD`,
and `--form NAME=VALUE` a plain field beside it; repeat either for several. The body is then
`multipart/form-data`, each part with its file name and a content type guessed from that name
by Python's `mimetypes` (`application/octet-stream` when the name says nothing). The file is
read from disk as it is sent, never whole into memory. Without `--file`, `--form` fields go
URL-encoded, as a browser sends a form with no file. A form and `--json` can't be given
together, nor with `--batch` or `GET` and `HEAD`. `PATH` must be a regular file you can read,
checked before anything is sent. The command sets no size limit of its own: a limit in front
of the Agent or in the Agent's route answers as it would to a browser, such as `413`, and the
command prints that answer and exits 1:

```console
cayu cloud agent call --application my-agent POST /app/documents --file file=./march.pdf --form title=March
```

It needs a person's sign-in (`cayu cloud login`): an Organization API key acts for the
Organization, not as a person, and Cloud refuses it (`person_required`). The Agent must
use Cloud sign-in (`[sign_in] mode = "cloud"`, [sign-in and home page](#sign-in-and-home-page));
Cloud refuses one on its own sign-in (`agent_sign_in_required`), and a member who isn't one
of the Agent's people (`agent_not_yours`). This needs a Cayu Cloud that opens Agent sign-ins
for a person's own client; an older one answers 404, which the command reports as
`agent_call_unsupported`. Cloud and the CLI's own failures exit 2.

`cayu cloud agent routes` lists the routes there are to call, as the Agent's application
declares them:

```console
$ cayu cloud agent routes --application my-agent
METHOD  PATH                      ACCESS  SUMMARY
GET     /app/runs                 read    List runs
POST    /app/runs/{run_id}/retry  write   Retry a run
```

`ACCESS` is `read` for `GET` and `HEAD` and `write` for every other method. `--json` prints
the Agent's whole OpenAPI document under `result.openapi`, with each route's parameters,
request body and answer, for a tool that builds calls from it. The list comes from the
Agent's own Cayu (`GET /api/project-routes`, [the project's own
routes](project-server.md#describe-the-projects-own-routes)), read through the same sign-in
as `agent call`. Where Cloud opens no person's sign-in on the Agent (an Organization API
key, an Agent on its own sign-in), it is read with the Agent's operator login instead, as
`cayu session` reads are. It describes the routes; each route still decides whether your
role may call it.

### The Organization's People

The signed-in person comes from the request. To know who else is in the
Organization, for example to share a record with a colleague or list who can
approve, read Cloud's People directory with `cayu.cloud_people`. It uses the
Agent's own Cloud credential, so the Agent needs no Organization API key:

```python
from cayu.cloud_people import agent_people, find_person, people_directory

directory = people_directory()  # Cloud's on Cayu Cloud, the local stand-in elsewhere
everyone = await directory.list_people()  # Person(user_id, role, name, email, on_agent)
on_this_agent = await agent_people(directory)
reviewer = await find_person(directory, reviewer_user_id)  # a user_id from list_people()
```

`role` is the person's Organization role (`admin`, `developer` or `member`), and
`on_agent` says whether they are one of the Agent's people. Cloud gives `name` and
`email` only for the Agent's own people; everyone else has `None` there and is known
by `user_id` and `role`. Each call reads Cloud afresh, so cache the list if the app
reads it often. Who the Agent's people are is chosen with `cayu cloud team
set-agent-people` ([An Agent's people](#an-agents-people)).

On Cayu Cloud the directory is read at `CAYU_PEOPLE_URL` with
`CAYU_ATTENTION_HANDOFF_TOKEN`, which Cloud binds on every Agent process. This
needs a Cayu Cloud that serves the People directory to Agents: on one that
doesn't, `people_directory()` and `list_people()` raise
`PeopleDirectoryUnsupported` rather than falling back to the stand-in. A refused
credential, an unreadable directory or a network failure raise
`PeopleDirectoryUnavailable`, with Cloud's error code in `code` when it gave one.

Outside Cayu Cloud, such as under `cayu serve --dev`, `people_directory()` returns
a `StaticPeopleDirectory` of the people in `[tool.cayu.serve.identity_proxy]`, the
ones `--identity-proxy` signs in as, each marked as working with the Agent. Pass
`local=StaticPeopleDirectory([...])` to use other people, for example in tests.

## Runs and human touches

An Agent reports its runs and the decisions people made on them to Cayu Cloud
through the versioned `cayu.cloud-agent` contract, which Cloud reads with a
bearer token of its own. When the Agent's environment has
`CAYU_CLOUD_READER_TOKEN_SHA256`, the SHA-256 digest of that token, its web
process serves the contract at `{api}/cloud`: `/cayu/api/cloud` when the
application mounts the control plane with `mount_cayu`, `/api/cloud` under
`cayu serve`. The Agent holds only the digest.

The token is not the Developer dashboard login. It reads three routes and nothing else:

- `GET {api}/cloud/contract` names the contract, the versions the Agent
  serves and `store_id`, the identity of the Agent's session store.
- `GET {api}/cloud/v1/activity?cursor=...` returns the summaries of the runs that
  changed after the cursor and the human touches that settled in the same range,
  and `task_health`: how many tasks are fenced after their worker was lost, such
  as by a deploy during a task that can't be restarted, and wait for the Agent
  to reconcile them.
- `GET {api}/cloud/v1/schedule` returns when the Agent next has work it
  scheduled: when its next delayed task becomes claimable or expires, how many
  tasks are scheduled or due, the earliest deadline of an external-event wait,
  and how many delivered events still wait for the Agent to service them. A
  host reads it before putting the Agent to sleep, to wake it in time, and
  backs off when a wake leaves a signal unchanged.

A run summary has the run's status, including what it waits on (a person, a
subagent, or an outside event with its source and deadline), when it started
and ended, its estimated cost, the Release it ran on, the agent and who started
it. A touch is an approval, edit, denial, expiry, answer, recovery, interruption
or steering message, with who made it, the reason they gave and whether a person
stepped in. Neither carries conversation content: no messages, tool arguments,
questions or answers. The conversation stays in the Agent and opens in its
Developer dashboard.

A reader stores the cursor of each page it accepted and continues from it, so
neither its own restart nor the Agent's leaves a gap, and it keeps the latest
summary per run and one record per touch. A cursor names the store it came
from. When the Agent's database is replaced, or restored from a backup and
written past it, the Agent answers 410 with code `activity_cursor_stale`, and
the reader reads again from the beginning. After restoring an Agent's database,
also discard the reader's cursor yourself: a restore the Agent has not written
past yet cannot be detected. Measures leave out forked sessions, such as the
copies Compass makes, even though their `root_run_id` names the run they were
copied from, and eval sessions (`eval: true`): the trials of the eval cases the
Agent runs, and everything under them. A Runtime older than the contract answers 404 there, which a
reader reports as too old for the contract. The wire format, the cursor rules
and how Cloud's four measures are computed are in the
[runtime contracts](runtime-contracts.md#cayu-cloud-agent-contract).

To read it from a local server:

```bash
token=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
export CAYU_CLOUD_READER_TOKEN_SHA256=$(printf %s "$token" | shasum -a 256 | cut -d' ' -f1)
cayu serve
curl -H "Authorization: Bearer $token" http://127.0.0.1:8000/api/cloud/v1/activity
```

### Cloud's activity reader

`cayu cloud activity status --application NAME` shows where Cloud's reader for an Agent
stands, for anyone who may see the Agent:

```bash
cayu cloud activity status --application my-agent
cayu cloud activity status --application my-agent --json
```

It prints:

- `availability`: `ready`, `catching_up` (more pages wait), `stale` (no page for five
  minutes), `not_active` (no reader activated yet), or the last read's reason code, such as
  `runtime_unavailable` for an Agent that timed out or answered with an error;
- the event position the cursor names (`after event N`, or `before the first event`) and
  when an accepted page last moved it on. A page that arrives without new activity leaves
  it where it was, so `cursor advanced` can be older than `last page`;
- the last read: whether a page arrived, timed out or failed (with its reason code), how
  long it took, how many runs it asked for, and how many runs and touches it got;
- the last ten reads that ran out Cloud's ten-second deadline;
- how many runs the next page asks for, between 10 and 200. After a page read times out,
  Cloud asks for a quarter as many runs and grows the size again as pages arrive. The size
  is the one the Cloud process that read last left; a restarted one starts at 200 again.

It prints a table by default; `--json` prints the JSON envelope the other `cayu cloud`
commands print, with `schema_version` in its result and `reader: null` for an Agent Cloud
has no reader for yet. Nothing in it is a credential: it carries no token, digest or URL,
and only the cursor's event position, never the cursor. A Cloud without the route answers
with category `activity_status_unsupported`. The command reads
`GET /v1/applications/{id}/activity/reader`; `cayu.cli._cloud_activity.read_activity_reader_status`
reads it with any signed-in `CloudApiClient`.

### Setting up and restarting the activity reader

Cloud sets the reader up itself. An admin of the Agent's Organization reads its configuration,
runs that setup now, or restarts it after the Agent's store was restored:

```bash
cayu cloud activity reader show --application my-agent
cayu cloud activity reader setup --application my-agent
cayu cloud activity reader restart --application my-agent
```

`show` prints its configuration and revision (`GET /v1/applications/{id}/activity-reader`),
`setup` runs Cloud's setup now, and `restart` reads the Agent's store again from its beginning,
at the revision it just read (`PUT` on the same route): `activity_reader_changed` means it
changed since, so run it again, and an Agent without a reader yet is refused with
`activity_reader_not_set_up` before anything changes. `result.rollout_required` says when the
Agent's next publish binds the reader's credential. Cloud refuses anyone but a signed-in admin
of the Organization, an Organization API key included, with `organization_admin_required`.
`setup` and `restart` change the Agent, so they say which Organization they act in and are
refused outside the one it deploys to, like the commands in
[Where an Agent deploys](#where-an-agent-deploys).

### An Agent's runs and their cost

`cayu cloud activity runs --application NAME` lists the runs Cloud has read from an Agent,
newest first, with each run's model cost summed over the runs it started, and totals them by
the UTC day each run started and overall, per currency. Anyone who may see the Agent can read
it:

```bash
cayu cloud activity runs --application my-agent
cayu cloud activity runs --application my-agent --since 7d --total
cayu cloud activity runs --application my-agent --session SESSION_ID
cayu cloud activity runs --application my-agent --show failed --json
```

```text
STARTED               SESSION    AGENT    STATUS     STEPS  TOOLS  COST
2026-12-03 22:00:00Z  session-b  support  completed  3      2      0.50 USD
2026-12-02 23:30:00Z  session-a  support  completed  7      4      at least 1.25 USD

By UTC day the run started:
DAY         RUNS  INCOMPLETE  COST
2026-12-02  1     1           at least 1.25 USD
2026-12-03  1     0           0.50 USD

Total: 2 runs, at least 1.75 USD (1 runs without a complete cost)
```

A run's cost is incomplete when one of its model calls had no price. Its priced part still
counts, and every total names how many such runs it holds and reads "at least", so a partial
sum is never shown as the whole. Amounts are decimals, summed per currency.

The command reads every page Cloud offers, each the size Cloud gives, and
stops early only at `--limit N` runs, printing the `--cursor` to go on from (the totals then
say "so far"). `--show waiting|failed|person` and `--session ID` are Cloud's own filters, one
at a time. Cloud lists the Agent's top-level runs, leaving out forks and eval trials; with
`--session` it lists every run of that session instead, child runs included, and a run that
another listed run started is counted once, in that run's cost. Cloud's route has no time
range, so `--since` and `--until` (`15m`, `1h`, `2d` or ISO 8601) are applied by the CLI:
reading stops at the first run older than `--since`, while the runs newer than `--until` are
still read to get past them. When Cloud's reader for the Agent isn't `ready`, the output says
so, since runs it hasn't read yet aren't listed (`cayu cloud activity status`).

`--total` prints only the totals; `--json` prints the JSON envelope with `schema_version`,
the runs as Cloud lists them, `next_cursor`, `complete` and `totals` (`runs`,
`runs_cost_incomplete`, `cost_complete`, `cost`, `runs_within_another` and `by_day`). A Cloud
without the route answers with category `activity_runs_unsupported`, and one that lists runs
without their cost with `activity_runs_cost_unsupported`. The command reads
`GET /v1/applications/{id}/activity/runs`; `cayu.cli._cloud_activity_runs.list_runs` reads it
with any signed-in `CloudApiClient`.

### Session chain hashes kept by Cloud

Each session's events are chained by hash in the Agent's own database (`cayu session
verify-chain`). A Cayu Cloud that keeps the hashes reads each session's latest one from the
Agent and keeps it where the Agent's credentials can't write, so a rewrite of events up to a
hash Cloud recorded no longer matches it, even with the chain recomputed after it. An
Organization admin reads and checks them:

```bash
cayu cloud sessions chains --application my-agent                  # what Cloud recorded
cayu cloud sessions chains --application my-agent --session SESSION_ID
cayu cloud sessions chain-check --application my-agent              # check every point
```

`chains` lists each recorded session, sequence and hash, in the order Cloud recorded them, and
when Cloud last read the Agent. `chain-check` has Cloud ask the Agent to recompute its chain
through each recorded point, and names each session where one no longer matches: the hash
differs (rewritten and recomputed), the chain breaks, the event or the session is gone, or the
chain no longer reaches back to it. It checks every point, not only each session's latest,
since a point Cloud read after a rewrite matches the rewritten chain. It wakes the Agent, and
exits `0` when every point matches, `5` when a session doesn't, as `verify-chain` does, and `1`
when the Agent's Cayu keeps no chain. Events written since Cloud last read the Agent are covered
only by the chain in its database until Cloud reads it again. `--json` prints the JSON envelope;
a Cloud without the routes answers with category `session_chains_unsupported`. The commands
read `GET /v1/applications/{id}/session-chains` and `.../session-chains/check`.

## Local deploy check

Cayu Cloud starts a public service (a project with `[tool.cayu] service_factory`) with
`cayu serve`, which refuses to start a production service while `cayu check --deploy`
reports a `PUBLIC_SERVICE_*` finding: placeholder or development product or Developer
dashboard access, or non-durable identity, session or task storage. The web process would exit 1
on Cloud and keep restarting.

Before uploading a local directory whose `cayu-cloud.toml` declares `[web]`, `cayu cloud
deploy` runs the same check in-process, in production mode. If it reports any of those
findings, the deploy exits `2` with category `deploy_check_failed` and nothing is
uploaded. The JSON error has `error.deploy_check.blocking` (each finding's `code`,
`severity`, `path`, `message`, `hint` and `documentation_anchor`, for example
`cayu guide diagnostics#public-service-product-access-unsafe`), the command to rerun,
and a `hint`. Other check findings don't block the deploy. A successful deploy reports
`result.deploy_check.status` as `passed`, `skipped` or `unavailable`.

The check uses the environment of the shell running `cayu cloud deploy`; it can't read
Cayu Cloud secrets. If access or storage is configured through `cayu cloud env`, set the
same variables locally for the deploy, the way the service scaffold's own verification
command does:

```console
PRODUCT_AUTH_TOKENS_JSON=... CAYU_OPERATOR_BEARER_TOKEN=... cayu cloud deploy .
```

Pass `--skip-deploy-check` to upload anyway when you know Cloud supplies what the local
check can't see, or when you intentionally deploy a release that won't start.

The check runs in the Python environment running `cayu`, so run the deploy from the
project environment (for example `uv run cayu cloud deploy .`). If the project can't be
booted there, for example because its dependencies aren't installed, the deploy continues
with `result.deploy_check.status` `unavailable` and the reason, since Cloud builds the
release in its own environment. Source diagnostics that prevent safely importing the
service also report `unavailable`, never `passed`. Other source findings, such as a
missing README, do not suppress the service safety checks. Repository sources are not
checked, and neither are projects without a public service, a `[web]` process or a
`cayu worker` `[worker]` command.

When the manifest's web command is `cayu serve`, the deploy also checks that
`cayu serve` can start outside `--dev`, for any project, not only a public service.
The command's arguments are parsed with `cayu serve`'s own parser, and the auth
target checked is the one `cayu serve` would load: `--auth MODULE:ATTRIBUTE` when the
command passes it, otherwise `[tool.cayu.serve].auth`. These checks read project files
and don't need `cayu[server]` installed locally:

| Code | Blocks when |
| --- | --- |
| `SERVE_SERVER_EXTRA_MISSING` | `[project].dependencies` has no `cayu` requirement with the `server` extra or an extra that includes its dependencies (`all`, `server-settings`, or `oidc`). |
| `SERVE_LOCK_MISSING_SERVER_EXTRA` | `pyproject.toml` declares server dependencies through one of those extras but `uv.lock` doesn't; Cloud installs from `uv.lock`. Run `uv lock`. |
| `DEPLOY_LOCK_OUT_OF_DATE` | `uv.lock` no longer matches `pyproject.toml`: it was written for a project of another name (after `[project].name` changed), or `[project].dependencies` names a package it doesn't. Cloud builds with `uv sync --frozen`, which fails on the first and leaves out the second. Run `uv lock`. The deploy, `cayu cloud init` and `cayu check --deploy` report it for every Agent, whatever processes it runs. |
| `SERVE_COMMAND_INVALID` | `cayu serve` would reject the web command's arguments, for example `--dev` with `--auth`, `--as` without `--identity-proxy`, an unknown option, or an unclosed quote. |
| `SERVE_RELOAD_MODE` | The web command passes development-only `--reload`. Remove it before deploying; Cloud must not run the file watcher or restart on source edits. |
| `SERVE_DEV_MODE` | The web command passes `--dev`. `cayu serve` refuses it on a non-loopback host such as `0.0.0.0`, and on loopback it is unauthenticated and unreachable from Cloud. |
| `SERVE_IDENTITY_PROXY_MODE` | The web command passes `--identity-proxy`, the local development sign-in. Cayu Cloud's router signs people in; `cayu serve` would also refuse the proxy identity variables Cloud sets. |
| `SERVE_IDENTITY_PROXY_INVALID` | `[tool.cayu.serve.identity_proxy]` is malformed. Every `cayu serve` reads it, with or without `--identity-proxy`, so the web process would exit at startup. |
| `SERVE_AUTH_MISSING` | Neither `--auth` nor `[tool.cayu.serve].auth` names a target and there is no `service_factory`, or `[tool.cayu.serve].auth` is not a non-empty string (which `cayu serve` rejects even with `--auth`). |
| `SERVE_AUTH_TARGET_UNRESOLVABLE` | The effective target's project module or attribute doesn't exist, it isn't callable, or it is the ready-made target and the declared runtime may not ship it: the `cayu` requirement allows 0.8.1 or older, or the `[tool.uv.sources]` entry for `cayu` isn't an uploaded path source inside the project that contains the module. The message names which. |
| `SERVE_AUTH_WITH_SERVICE_FACTORY` | A public service also sets `[tool.cayu.serve].auth` or `--auth`, which `cayu serve` rejects. |

Any callable auth dependency is accepted, not only Basic auth. The ready-made
`cayu.server.environment_auth:OPERATOR_BASIC_AUTH` target is accepted by name without
reading `CAYU_OPERATOR_USERNAME` or `CAYU_OPERATOR_PASSWORD`, because Cloud provides
them, but only when the declared `cayu` requirement excludes 0.8.1 and older, or a
`[tool.uv.sources]` path source inside the project, which the deploy uploads, ships the module. The
unmodified `server_auth.py` that `cayu cloud init` writes is accepted by name for the
same reason. Any other target is imported in the project context; if it can't be loaded here
for another reason, such as an environment variable or package only Cloud has, the
check reports `unavailable` with the reason instead of failing.

`cayu cloud init` runs the same checks. When it finds a problem, for example public
service access that is still a placeholder or a `uv.lock` to refresh after init added
the `server` extra, or can't run, the result includes `deploy_check` and a `warnings`
entry describing what to fix before deploying.

After initialization, `cayu check --deploy --fail-on warning --json` also reads the
project's `cayu-cloud.toml` and includes the same `SERVE_*` findings for its
`cayu serve` web command. Ordinary `cayu check`, worker-only manifests, and other
web commands do not run this serve preflight. Tag filters still apply. If the
manifest cannot be read, or auth cannot be checked and no blocking finding is
available, the standalone command returns an invocation error instead of claiming
success. If scaffold source checks block
imports, their findings take precedence and custom auth is not imported.

When the manifest's `[worker]` command is `cayu worker NAME`, `cayu check --deploy` also
resolves how many processes it would start, as `cayu worker` does: `--processes`, then
`CAYU_WORKER_PROCESSES` in `[env]`, then `[tool.cayu.worker_processes]`, then one per
CPU, which counts as several since the CPUs Cloud gives the worker aren't known locally.
`WORKER_SINGLE_PROCESS_REQUIRED` is an error when the worker's entrypoint passes
`reconcile_abandoned_after_s` and the command doesn't run one process: the worker would
exit at startup and keep restarting. Add `--processes 1` to the command or set
`NAME = 1` under `[tool.cayu.worker_processes]`. `WORKER_COMMAND_INVALID` is an error
for a command `cayu worker` would refuse, such as an undeclared worker name. The check
reads the entrypoint's source without importing it; see
`cayu guide diagnostics#worker-single-process-required` for what it sees. From the same
source it reports a command without `--until-idle` for a worker init would write it for
(`WORKER_RUNS_CONTINUOUSLY`, information) and one with the flag whose entrypoint doesn't
(`WORKER_UNTIL_IDLE_UNSUPPORTED`, a warning). A command with the flag also gets
`WORKER_UNTIL_IDLE_STRANDS_WORK`, a warning, when the entrypoint creates tasks outside its
task handler, or in it with a type the worker's query doesn't claim, that no pause creates, as above, and `WORKER_UNTIL_IDLE_UNVERIFIED`, information, when the check
can't read the entrypoint. `cayu cloud deploy` blocks on none of these.
A command without the flag in a manifest that declares `[worker] until_idle = true` gets
`WORKER_UNTIL_IDLE_FLAG_MISSING`, a warning, instead of these, and doesn't block either.

`cayu cloud deploy` and `cayu cloud init --check` run the same worker check before
uploading anything, with the same codes and hints, for worker-only Agents too. Either
error refuses the deploy with `deploy_check_failed`, the findings under
`deploy_check.blocking`, and "Nothing was uploaded"; `--skip-deploy-check` uploads
anyway. Like `cayu check --deploy`, it reads only `[env]` from the manifest, not this
shell or Cloud environment variables and secrets, and the refusal's `hint` says so: a
count set with `cayu cloud env set CAYU_WORKER_PROCESSES=1` isn't seen, so set it in
`[env]` or the `[worker]` command instead.

## Agent environment variables

Cloud-managed variables belong to the long-lived Agent, not to one immutable release.
They override same-named values from `cayu-cloud.toml` and are applied to the web
process, worker, and schedules when the Agent service rolls forward.

Plain values may be supplied as an assignment:

```console
cayu cloud env set MODE=demo --application my-agent
```

Secrets are write-only and must come from a file or standard input. The value is never
accepted as a command-line argument and is never returned by the API:

```console
cayu cloud env set VAPI_API_KEY --secret \
  --value-file /private/path/vapi-key \
  --application my-agent

printf '%s' "$VAPI_API_KEY" | \
  cayu cloud env set VAPI_API_KEY --secret --value-file - --application my-agent
```

Each `env set` or `env unset` call is one change, and a change restarts a live Agent.
To set several values with one restart, give them in one call. Plain values stay
`NAME=value`; each secret is a bare `NAME`, and with `--secret` every secret `NAME`
takes its own `--value-file`, in the same order as the names (at most one of them may be
`-`, standard input). Give every assignment first and the options after them; a name after
an option is refused as an unrecognized argument:

```console
cayu cloud env set \
  MODEL_ENDPOINT=https://models.example.test/v1 \
  MODEL_PROVIDER=openai \
  MODEL_API_KEY \
  --secret --value-file /private/path/model-key \
  --application my-agent
```

Cloud applies all of the values or none of them. The CLI reads every value file first,
so a missing or empty one stops the command before Cloud is asked to change anything.
Setting several values needs a Cayu Cloud with the batch environment route; an older
Cloud refuses it with `environment_change_unsupported` and nothing changes. Set the values
one per call there instead. The CLI doesn't fall back to that on its own, since it would
restart the Agent once per value and could leave only some of them set.

List or remove configuration with:

```console
cayu cloud env list --application my-agent
cayu cloud env unset VAPI_API_KEY --application my-agent
cayu cloud env unset OLD_ENDPOINT OLD_KEY --application my-agent
```

Several names in one `env unset` are likewise one change and one restart. Set and unset
responses include the Agent service rollout status when a live service is being updated.
With several names, `configuration` lists the variables set (never a secret's value) and
`unset` the names removed.

Unchanged-source deploys follow the most recent retry with the same manifest and
policy, including nested `-retry-N-retry-M` versions made by earlier releases. An
active or successful retry is reused. When the newest attempt failed with a
Cloud-retryable failure, the CLI retries the original Release with a deterministic
submission key derived from the source and that failed attempt. Cloud adds each new
attempt as `VERSION-retry-N` beside the original and answers any retry of the same
family, from the CLI, the portal, or `deployment retry`, with the one live attempt.
If submission loses its response, the CLI reports `deployment_id` and
`retry_idempotency_key` for `cayu cloud deployment retry DEPLOYMENT_ID
--idempotency-key KEY`. Agent process health failures, on either smoke provider, and
other nonretryable failures require repairing the source.


### Eval-only values

`--scope eval` keeps values only the Agent's [isolated eval runs](#isolated-eval-runs) get:
a sandbox key for a service the suite calls, a test data token, a stub service's URL. Cayu
Cloud keeps them apart from the Agent's own variables; its service never reads them, so a
change restarts nothing.

```console
cayu cloud env set STUB_URL=https://stub.example.test --scope eval --application my-agent
cayu cloud env set SANDBOX_KEY --secret --value-file key.txt --scope eval --application my-agent
cayu cloud env list --scope eval --application my-agent
cayu cloud env unset SANDBOX_KEY --scope eval --application my-agent
```

Each isolated run's allocations get them over the Agent's plain values, secrets included, as
ordinary variables; a value named like one of the Agent's own secrets replaces it there, and
the Agent's own secret never reaches the run. Model keys aren't eval-only values: the run's
model calls use the Agent's own keys through Cloud's brokering. Several assignments are set one
after another, not as one change. A Cayu Cloud installation may keep only plain eval-only values;
it refuses a `--secret` with `evaluation_secrets_unsupported`.

## Organization API keys

CI, Compass and other automated callers reach Cayu Cloud with an Organization API key instead
of a person's login. A signed-in Organization admin creates, lists and revokes them; Cloud
refuses an API key, whatever its scopes, so sign in with `cayu cloud login` first:

```console
cayu cloud api-keys create --name github-actions --purpose ci --key-file ~/.config/cayu/ci-key
cayu cloud api-keys list
cayu cloud api-keys list --json
cayu cloud api-keys revoke key_0123456789abcdef
```

`create` generates the key locally and writes it to `--key-file`, a new file only you can
read; it refuses a path that already exists. Cloud receives only the key's SHA-256 digest, and
neither the key nor the digest is printed. `--purpose` gives the key the narrowest scopes for
its use: `verifier` (read and report, for Compass and evaluation runners), `ci` (read and
deploy candidates), `release` (also promote, roll back and operate the service) or `developer`
(a developer's whole access). `--scope read|report|deploy|operate|sandboxes|developer`, repeatable, names
the scopes instead. If Cloud answers that it refused the key, the file is removed. If the
answer is lost, unreadable or a server error, Cloud may have kept the key, so the file stays:
run the same command with `--retry`, which sends the key in `--key-file` again and gets the key
Cloud kept (or keeps it now), or check with `cayu cloud api-keys list`.

No purpose includes `sandboxes`, which lets a key run an Agent's child sandboxes as the Agent does:
create and destroy them, run commands in them and copy files. Name it with `read`, which waiting
for a sandbox to be ready needs:

```console
cayu cloud api-keys create --name sandbox-check --scope read --scope sandboxes --key-file <file>
```

The CLI sends the scopes as you name them. Cloud refuses one it doesn't know with
`api_key_invalid`, whose message names the scopes it has, and creates no key.

`--expires-at` sets when the key stops working: a date, such as `2027-01-31`, means through that
day UTC, and a date-time needs its offset, such as `2027-01-31T18:00:00Z`. It must be in the
future; without it, the key works until it is revoked. The CLI refuses a malformed one before
asking Cloud. A Cayu Cloud installation that doesn't set expiries yet refuses any with
`api_key_expiry_held`, and an older one that doesn't know them with
`api_key_expiry_unsupported`; either creates no key.

To rotate a key, create its replacement, move its holder to the new key file, then revoke the
old key. A revoked key stops working at once and stays listed as revoked.

`list` prints a table: each key's id, name, scopes, who issued it (`user:<id>` or `operator`),
when it was created and when it expires (UTC, to the minute), the day it was last used (`never`
when it doesn't expire or hasn't been used), and whether it is active, expired or revoked
(revoked wins over expired). A column an older Cayu Cloud doesn't report shows `-`. Scripts pass
`--json` for the JSON envelope, whose
`result.items` report each key's `id`, `name`, `scopes`, `active` and `created_at`, and, from a
Cayu Cloud that records them, `issued_by`, `expires_at` and `last_used_on`; never the key.
`create` and `revoke` print the JSON envelope.

## Gateway keys, models, limits and usage

Agents and people call models through the install's Gateway with Gateway keys. `cayu cloud
gateway` manages them, the models they may use, spending limits and usage, through the Gateway
management API that a Cayu Cloud serves when its operator turns it on (where the Gateway runs
and people sign in through WorkOS or OIDC). Every command needs a signed-in person
(`cayu cloud login`); an Organization API key can't manage the Gateway.

| | Admin | Developer | Member |
|---|---|---|---|
| Keys for the Organization and its Agents: create, list, show, audit, rotate, restrict, revoke | yes | no | no |
| Organization, Agent and key models and limits; alert budgets; the policy timezone | yes | no | no |
| Catalog, usage, requests | yes | no | no |
| Members' personal-key delegations: show, grant, revoke | yes | no | no |
| Personal keys, within an admin's allowance, where the install offers them | yes | yes | no |

Personal keys are offered only where the install's operator turns them on; `cayu cloud whoami`
says whether this one does (below). Where it doesn't, `keys create --personal`, `keys list
--mine` and `keys allowance` are refused with `personal_keys_unavailable`, and an admin creates
a key for an Agent or a service key instead.

### The public address

```console
cayu cloud whoami
```

`whoami` prints Cloud's answer about you as `result`, and beside it `gateway`: where a Gateway
key calls models from outside the install, and whether you can make a personal key there. Both
come from Cloud's own settings; the CLI never guesses an address, and it sends your Cayu Cloud
sign-in only to Cayu Cloud, never to the Gateway's address.

| `gateway` field | Values |
|---|---|
| `public_base_url_state` | `configured`; `disabled` (the install has no public address: only Agents inside it reach the Gateway); `unavailable` (a Cayu Cloud older than public addresses, which doesn't say); `invalid` (Cloud's answer isn't an HTTPS origin, so it isn't used) |
| `public_base_url` | the origin, such as `https://gateway.example.com`, when `configured`, else null: the base Claude Code and Anthropic clients take |
| `openai_base_url` | the base Codex and OpenAI clients take (the origin with `/v1`) |
| `personal_keys` | `available`, `unavailable`, `unknown` (an older Cayu Cloud) or `needs_sign_in` (you used an Organization API key, which holds no personal keys) |
| `personal_key_limits` | `true` when the install enforces personal-key limits (`gateway_personal_key_limits` in Cloud's answer); `false` when it doesn't, or is a Cayu Cloud older than them |

The two are separate: an install can have a public address and no personal keys (an admin's
service key then works from outside), or personal keys without a public address (they work only
inside the install). If Cloud refuses your sign-in, `whoami` (with or without `--organization`)
fails with `login_required` and discovers nothing; if it refuses an Organization API key
(revoked, expired, or made for another Cayu Cloud, so check the API URL), the error keeps
`api_request_rejected` and says to make a new key.

### Keys

```console
cayu cloud gateway keys create --name ci-evals --model claude-sonnet --model claude-haiku \
  --expires 30d --application my-agent --key-file ~/.config/cayu/ci-evals-key
cayu cloud gateway keys list --application my-agent
cayu cloud gateway keys show KEY_ID
cayu cloud gateway keys audit KEY_ID
cayu cloud gateway keys restrict KEY_ID --model claude-haiku --expires 7d
cayu cloud gateway keys rotate KEY_ID --key-file ~/.config/cayu/ci-evals-key-2
cayu cloud gateway keys revoke KEY_ID
cayu cloud gateway keys allowance
```

`create` makes a service key for the Organization, or for one Agent with `--application`;
`--personal` makes your own key instead, where the install offers personal keys, which must
fit the allowance an admin gave you (`keys allowance` shows it, with its maximum per key as
`max_key_lifetime_limit_usd`, a plain USD amount such as `1000.00` that `--lifetime-cap`
takes back, and, where Cloud counts them, the personal keys you hold active as
`active_keys`). Where the install enforces personal-key limits (`whoami`'s
`personal_key_limits`), the command checks them before Cloud is asked: when you already hold
as many active keys as the allowance's `max_active_keys`, it refuses
(`gateway_active_keys_at_limit`). To get a new token for a key you hold, rotate it (`keys
rotate KEY_ID`), which keeps its place; otherwise revoke one you no longer use (`keys list
--mine`, then `keys revoke KEY_ID`), but on a company (OIDC) sign-in revoking your last key
can disconnect that sign-in, so rotate there instead; or ask an admin to raise the limit. `--lifetime-cap USD` caps what the key may ever spend; Cloud sets
it as it issues the key, so the key never works without it. The command requires it for a
personal key, with no default, whether or not the install does, and at most the allowance's
maximum per key where the install enforces it: a larger one is refused before Cloud is
asked (`gateway_key_cap_above_maximum`), and an install that enforces the limits refuses it
too (`personal_key_limit`, in Cloud's words). The cap is the key's own:
each key a person makes has its own cap, within the Agent and Organization caps. `--model` (repeat it) names the models the key may call and
`--expires` when it stops working, as a duration (`30d`, `12h`) or a time with its offset.
`--scope inference|receipts` (repeat it) says what it may do; the default is `inference`.

A key's token is shown once: `create` and `rotate` print it in the result as `token`, or, with
`--key-file` (as for `api-keys create`), write it to a new file only you can read and report its
path as `key_file` instead. An existing path, or a link, is refused before Cloud is asked, and
so is a directory the command can't write in or that doesn't take hard links (some shared or
removable volumes). The token is written to a hidden private file beside the path
(`.cayu-key-….partial`), flushed to disk and only then linked at the path, which it never
replaces: an interrupted or failed write leaves no file there. A new key whose token isn't
written is revoked, and the error says so. A rotation has already stopped the old token, so if
only the last step fails (a name the folder doesn't take, say) the new token stays in that
private file and the error gives its path: move it into place, or rotate again. A process killed while writing can leave that hidden partial
file, readable only by you and holding the token: delete it, and revoke that key (`keys list`
or `keys list --mine` finds it). No command takes a token as an argument or prints one again. If
the answer to `create` or `rotate` is lost, Cloud may have made the key without the token
reaching you; the error says so, and `keys list` (`keys list --mine` for a personal key) or
`keys audit` finds the key to revoke by its id. If Cloud answers `key_publication_unknown`, it couldn't confirm whether
the key was published: the error names the key to check with `keys audit` and revoke before
making a replacement, and after a rotation the old token may already have stopped working.

If Cloud's answer to a key made with `--lifetime-cap` names another cap, or an expiry later than `--expires`, the key is
revoked by its id at once and its token is never written or printed
(`gateway_key_cap_unconfirmed`). The command never falls back to a key without the cap.

`--cap PERIOD=USD` on `create` (repeat it per period) also caps a new service key's spend per
period, and needs `--key-file`. Cloud sets those caps once the key exists, so the command
keeps the token back until they are set: if they are refused, the key is revoked by its id and no token is delivered
(`gateway_key_caps_not_set`). A personal key can't take `--cap`; give it `--lifetime-cap`. `restrict` only narrows a key (fewer models or scopes, an earlier expiry); what it isn't
given is kept. A model or scope the key doesn't have, or a later expiry, is refused before
asking Cloud with `gateway_key_widening`: create a new key instead. `rotate` issues a new key
with the same models, scopes, expiry and limits, and the old token stops working. `revoke` stops
a key at once; requests it already started run to settlement. Revoking a revoked key succeeds
with `already_revoked`, and `restrict` or `rotate` of one is refused with `gateway_key_revoked`.
Each change reads the key first and sends its current revision, so a key changed in between is
refused with `key_conflict`: run the command again.

Cloud keeps some keys for itself (an Agent's own Gateway key, an evaluation's, Console's). They
are listed and can be revoked, but not made, rotated or restricted here.

### Delegations

```console
cayu cloud gateway delegations show --user dev@example.com
cayu cloud gateway delegations grant --user dev@example.com --file policy.json --expected-revision 0
cayu cloud gateway delegations revoke --user dev@example.com --expected-revision 1
```

A delegation is what an Organization admin allows one member to make personal keys for: the
models, the Agents (or keys bound to no Agent), the scopes and the latest expiry. It carries no
money; each key's own `--lifetime-cap` and the Agent and Organization caps bound its spend.
`--user` is the member's user id or email as `cayu cloud team members` lists them; the command
reads every page of the members and refuses a selector no one, or more than one member, answers
to.

`show` prints the member, their membership, the delegation and its revision (0 when they have
none), its limits ("no admin maximum" and "no admin limit" when it names none), and its state
(`--json` prints the envelope). A delegation that stores limits also says whether the install
enforces them (`limits_enforced`: true, false, or null when that couldn't be read); limits an
operator has turned off stay stored but bind nothing, and the text says so beside each one.

- `active`: in force;
- `none`, `disabled` or `expired`;
- `member_absent`: the member has no active membership;
- `stale`: it names an earlier membership (the member left and joined again), which no key can
  use until it is granted again;
- `role_ineligible`: the member's role holds no personal keys;
- `no_maximum`: it names no limits, and the install enforces them (below), so no new personal
  key is issued under it; where the install doesn't enforce them it is `active`;
- `limits_unknown`: it names no limits, and whether the install enforces them couldn't be read.

`grant` publishes the next revision from a JSON policy file:

```json
{
  "allowed_models": ["claude-sonnet", "claude-haiku"],
  "allowed_agents": [],
  "allow_unbound": true,
  "scopes": ["inference"],
  "expires_at": "2027-01-31T00:00:00Z",
  "max_key_lifetime_limit_usd": "20",
  "max_active_keys": 3
}
```

`allowed_agents` (Agent ids) defaults to none and `scopes` to `inference`; with no Agents,
`allow_unbound` must be true. Two limits on the member's personal keys go together, both or
neither, with no default:

- the maximum per key, the most one personal key under the delegation may carry as its
  lifetime cap, as `max_key_lifetime_limit_usd` (a USD string, converted exactly) or
  `max_key_lifetime_limit_nano_usd` (whole nano-USD), one of the two;
- `max_active_keys`, from 1 to 256: how many personal keys the member may hold active (not
  revoked and not expired) at once.

Both are issuance limits, not a spend cap: they bound how many live keys a member may have and
how large each new key's cap may be, not what a member spends. Revoking a key frees its place at once,
while requests it already started run on and keep their holds, so a replacement can spend
beside them; a new key gets a fresh cap of its own; and lowering the maximum per key doesn't
change the caps of keys already issued. A revoked key's held and settled spend stays counted
where it was. Set the Agent and Organization caps for the total you accept: they are what
bounds a member's spending.

Whether an install enforces them is its operator's choice, and `cayu cloud whoami` reports it
as `personal_key_limits`:

- **Limits on.** Every personal key needs a lifetime cap, and Cloud issues one only under a
  delegation with both limits, within them. `grant` refuses a policy file without them before
  anything is sent (`delegation_limits_required`). A delegation without them (written before)
  still reads and revokes and its keys keep their own caps, but no new personal key is issued
  under it until you grant it again with both. Cloud refuses a key past a limit with
  `personal_key_limit` and says which.
- **Limits off** (as before they existed), or a Cayu Cloud older than them. A lifetime cap is
  optional for Cloud, and nothing checks a maximum or counts active keys. A grant that names
  the limits is refused before anything is sent (`delegation_limits_not_kept`): grant it
  without them. The command then
  warns that nothing an admin set limits the member's personal keys; each key's own cap, where
  it has one, and the Agent and Organization caps bound their spend.

Without limits, `grant` reads whether the install enforces them first: if that read fails it
changes nothing and says to run it again, and on a Cayu Cloud that doesn't report them its
warning says so. The file gives nothing else: the command binds the delegation to
the member's current membership and sets it on. A file Cloud would refuse is refused before
anything is sent. `revoke` publishes the current delegation again, turned off, with its
models, Agents, scopes and expiry kept and without its limits, which Cloud doesn't keep on a
delegation turned off. Cloud retires the member's personal keys of
that membership in the same change, so their next request is refused. A member who has left can still be revoked by user
id. Revoking a delegation that is already off, or that doesn't exist, changes nothing
(`changed` is false).

Both name the revision they replace with `--expected-revision`, as `show` printed it: 0 for a
member's first delegation. When the delegation is at another revision, nothing is sent, or
Cloud refuses it (`delegation_conflict`), and the error gives the revision it is at and which
fields differ, so that you decide again. `grant --membership-id` (from `team members`) also
refuses when the member's membership has changed since you listed it. Before sending, each
command says on standard error where it acts and what it publishes; afterwards it reads the
delegation back and reports `verified` only when the read shows the revision and restrictions
it sent (otherwise `delegation_changed`). If Cloud's answer is lost (a timeout or a server
error), the command reads the delegation back: it reports success, with `answer_lost`, only when
the read shows exactly what it sent, and otherwise `delegation_outcome_unknown`. It never sends
the change again on its own. Cloud refuses a grant with one answer whether you aren't an admin,
the membership changed, the member's role holds no personal keys or an Agent or the expiry is
refused; the command reads the member again and says which it finds (`delegation_refused`).

### Use the Gateway from Claude Code or Codex

An admin grants a member a delegation; the member makes a capped, expiring personal key into a
private file and points their client at the public address `whoami` printed. The examples use
`https://gateway.example.com`; use your install's own.

```console
cayu cloud whoami
cayu cloud gateway keys allowance
cayu cloud gateway keys create --personal --name laptop --model MODEL_ID \
  --expires 30d --lifetime-cap 20 --key-file ~/.config/cayu/gateway-key
```

`GET https://gateway.example.com/v1/models` with the key lists the models it may call, and
each model's `wire_apis` says which clients' APIs serve it.

Send a Gateway key only in a header (`Authorization` or `x-api-key`), never in a URL. A load
balancer may log the URL before the Gateway refuses it, so the Gateway's public address revokes
a valid key it receives in a URL; make a new one if that happens.

Keep a client's own sign-in out of the profile you use with the Gateway (a saved login can take
precedence over the key, and then another account pays). Every answer carries
`X-Cayu-Request-Id`; an Organization admin reads its key, cost and settlement with `cayu cloud
gateway usage request REQUEST_ID`. Revoking the delegation, or the key, refuses the next request,
also from a client session already open.

#### What the server enforces

Whatever the client does, the Gateway:

- refuses a request with no key, a revoked or expired key, a model the key doesn't allow, or a
  charge past a cap, before anything is sent to a supplier;
- holds a key with a lifetime cap to it from its first request, and every key to the Agent and
  Organization caps above it;
- where the install enforces personal-key limits (`personal_key_limits` in `whoami`), issues a
  personal key only with a lifetime cap of at most the admin's maximum per key, and only while
  the member has fewer than `max_active_keys` active keys (see Delegations above for what these
  limits don't bound), and refuses requests with a personal key that has no lifetime cap;
- for clients that send an `Idempotency-Key`, runs a request that ran once: a resend under the
  same key and body gets the first one's outcome instead of running again. A request refused
  before it ran (over a cap, say) holds nothing, so a resend under the same key is checked
  afresh and runs, and is charged, once it fits.

It doesn't recognize a resend without an `Idempotency-Key`, and it never matches requests by
their prompt or body: every POST is a new request, admitted, sent to the supplier and charged
on its own. A request whose connection drops after the supplier accepted it has run and is
charged. Neither Claude Code nor Codex sends an `Idempotency-Key`, so **with their default
retries, each resend after a dropped connection or an unknown outcome is a separately charged
execution.**

#### Tested client configurations

These are settings you apply in the client; the Gateway can't apply them for you. They were
measured with Claude Code 2.1.284 and Codex 0.177.4 against a Gateway whose answers were cut
before their headers, mid-stream or before their last event, replaced by `409 outcome_unknown`,
or failed by the supplier, counting each interrupted request's POSTs, admissions, supplier
calls and settlements. Measure other versions again before relying on them.

Claude Code takes `public_base_url` from `whoami` (the origin, without `/v1`) as its base, and
the key from the environment:

```bash
export ANTHROPIC_BASE_URL=https://gateway.example.com
export ANTHROPIC_API_KEY="$(cat ~/.config/cayu/gateway-key)"
export ANTHROPIC_MODEL=MODEL_ID               # one the key may call that serves anthropic_messages
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=N        # at most the route's max_output_tokens (/v1/models)
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_MAX_RETRIES=0
export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
export CLAUDE_CODE_NO_MODEL_FALLBACK=1
```

`CLAUDE_CODE_MAX_OUTPUT_TOKENS` must be at most the route's `max_output_tokens`; Claude Code
otherwise asks for more than the route serves and every request is refused.

Codex takes an explicit provider whose base ends in `/v1`, speaking Responses, with the key read
from an environment variable it names:

```toml
model = "MODEL_ID"                # one the key may call that serves openai_responses
model_provider = "cayu"
web_search = "disabled"           # a hosted tool, which the Gateway refuses

[model_providers.cayu]
name = "Cayu Gateway"
base_url = "https://gateway.example.com/v1"
env_key = "CAYU_GATEWAY_API_KEY"
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
```

```bash
export CAYU_GATEWAY_API_KEY="$(cat ~/.config/cayu/gateway-key)"
```

Supplier executions per interrupted request, as measured:

| Client | Configuration | Executions per interrupted request | Funded use |
|---|---|---|---|
| Claude Code 2.1.284 | `CLAUDE_CODE_MAX_RETRIES=0`, `CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1` and `CLAUDE_CODE_NO_MODEL_FALLBACK=1` (above) | at most 1 | tested |
| Claude Code 2.1.284 | `CLAUDE_CODE_MAX_RETRIES=0` only | 2 after a mid-stream drop (it asks again without streaming) | avoid |
| Claude Code 2.1.284 | defaults | 2 after a dropped connection; 9 in two minutes while it kept dropping | avoid |
| Codex 0.177.4 | `request_max_retries = 0` and `stream_max_retries = 0` (above) | at most 1 | tested |
| Codex 0.177.4 | only one of the two at zero | 2, and 5 or 6 while failures repeat | avoid |
| Codex 0.177.4 | defaults | 2; 6 on a repeated `409` (it ignores `x-should-retry: false`); 30 while connections kept dropping | avoid |

A tested configuration doesn't resend. An interrupted turn may end with an error, or, when
only the stream's final event was lost, Claude Code can report success with the answer cut
short. Run it again yourself if you want, knowing it is a new, separately charged request. Don't set a
fixed `Idempotency-Key` in `ANTHROPIC_CUSTOM_HEADERS` or a Codex provider's headers: the Gateway
refuses every later, different request under it (`idempotency_conflict`). A stream cut short is
charged for what the supplier ran; a supplier failure the Gateway can't settle keeps its hold
until it is reconciled.

### Models

```console
cayu cloud gateway models list --application my-agent
cayu cloud gateway models use openai/gpt-6-luna --application my-agent
cayu cloud gateway models catalog
cayu cloud gateway models providers --application my-agent
cayu cloud gateway models providers --api openai_responses
cayu cloud gateway models fallback openai off
cayu cloud gateway models pin --application my-agent --model openai/gpt-6-luna --provider cayu
cayu cloud gateway models pin --application my-agent --model openai/gpt-6-luna --provider auto
cayu cloud gateway models show
cayu cloud gateway models show --application my-agent
cayu cloud gateway models set --model claude-sonnet --model claude-haiku --default claude-sonnet
cayu cloud gateway models set --application my-agent --default claude-haiku
cayu cloud gateway models set --follow-catalog
cayu cloud gateway models set --application my-agent --follow-catalog
```

On installs with provider fallback enabled, `providers` previews the configured order.
An Agent defaults to Chat Completions. A pin selects one enabled provider for that model.
A pin applies across APIs to every call by this Agent for that exact model. Changing
the default model leaves the pin in place for sessions still using the original model.
Use `auto` to remove it. `fallback` takes an own provider, such as `openai` or `bedrock-role`,
and `pin --provider` takes one too, or `cayu` or `auto`; Cayu Cloud refuses a provider it doesn't
serve (`unsupported_request`), so a provider it adds needs no new CLI. An own provider's
`fallback` switch defaults to `on`. Turning it off prevents automatic paid Cayu backup for
that provider's enabled models, even after quota exhaustion. Another own provider may still
serve them. A pin to Cayu allows Cayu billing even when automatic backup is off. Which
providers there are, and whether each is on, is [`gateway providers`](#providers).

`list`, `use` and `reset` read and choose the models an Agent names in its code; see
[Model slots](#model-slots).

`catalog` lists the models the Gateway serves, with their prices. `show` reads the model policy
at Organization scope, or for an Agent (`--application`) or key (`--key KEY_ID`) beside the
Organization's: each policy's models and default, the models the scope may use (those every
policy allows), its default and whether the Organization locks every Agent to its default.
An Organization's policy may follow the install's catalog instead of listing models: it then
allows whatever the catalog serves, so a model the catalog adds needs no change. `show` reports
that as `follows_catalog`, with `allowed_models` the models the policies list and
`admitted_models` the models the scope may use now, which it reads from the catalog while a
policy follows it. `set` changes the Organization's policy, or an Agent's with
`--application`: `--model` (repeat it) replaces the models it allows with a fixed list the
catalog no longer changes, `--follow-catalog` lets the Organization's follow the catalog again,
`--default MODEL` or `--no-default` its default, and `--lock`/`--unlock` the Organization's
lock. What isn't given is kept. While the Organization follows the catalog, Cloud decides
which defaults it takes. An Agent's policy follows the catalog with `--application my-agent
--follow-catalog`: it then names no models of its own, and the Agent may use whatever the
Organization's policies allow, as they change, while its own caps and default stay. `show`
reports that as `follows_organization` and lists the policy's models as "(the Organization's)";
`follows_catalog` stays about the Organization's policy. An Agent's policy may follow on any
current Cayu Cloud; the Organization's follows only once the Cloud's operator turns that on.
Where a Cloud doesn't allow it (or is too old for it), the edit is refused with
`unsupported_request` and nothing changes; the error says which part was refused and what to
do instead. A scope with no policy gets one, from `models set` or `limits set`: an Agent's new
policy follows the Organization's models unless `--model` names fewer, so models the
Organization gains later reach it. A `--default` given to an Agent's policy that follows
must be among the Organization's models, or it is refused before anything changes. On a
Cloud too old for an Agent's policy that follows, `limits set` and `models set --default` say to give the Agent its
models with `--model` first. A key's new policy, which can't follow, copies the models
allowed above it. An existing policy keeps its models when only its caps or default change.
When a scope has several policies, `--policy POLICY_ID` names the one to change. A key's models
are its own (`keys restrict`).

### Providers

A provider serves the Gateway's models: Cayu, which is always there, and the Organization's own
accounts, one of each kind: `anthropic`, `openai`, `openai-subscription` (a ChatGPT
subscription) and `bedrock-role`.

```console
cayu cloud gateway providers list
cayu cloud gateway providers add anthropic --key-file ~/.config/cayu/anthropic-key
cayu cloud gateway providers add bedrock-role \
  --credential role_arn=arn:aws:iam::123456789012:role/cayu --credential region=eu-west-1
cayu cloud gateway providers add openai-subscription
cayu cloud gateway providers replace openai --key-file ~/.config/cayu/openai-key-2
cayu cloud gateway providers sign-in openai-subscription
cayu cloud gateway providers off cayu
cayu cloud gateway providers on cayu
cayu cloud gateway providers remove anthropic
```

`list` prints one row per provider: whether it is on (`-` for a kind with no switch), how many
of its models are on out of those it serves (none while the provider is off; `--json` keeps each
model's own `on`), and its account's status, with the error's code when it is `error`; `--json`
prints the providers with their models and the accounts. Developers and admins read it; only an
admin changes a provider.

`add KIND` adds the Organization's account of that kind. Its credential comes from a file, as
[`connections add`](#connections) takes one: `--key-file` for an API key and `--credential
FIELD=@PATH`, or `FIELD=VALUE` for a field that isn't secret (a Bedrock role's `role_arn` and
`region`). A kind that signs in (`openai-subscription`) takes no credential: the command opens
the link where you approve it and waits until it is connected, with
`--wait-seconds`, `--no-browser` and `--port` as `connections add` takes them. A second account
of a kind is refused (`model_connection_exists`): `replace KIND` gives the account a new
credential, and `sign-in KIND` starts its sign-in again. A Bedrock role stays `error` with
`not_checked` until the Gateway has checked it; the command succeeds with that as a warning.
`remove KIND` removes the account and the credential Cayu Cloud keeps for it. Cayu has no account,
so it is never added or removed; turn it off instead.

`on PROVIDER` and `off PROVIDER` turn a provider that has a switch (`cayu`, `openai`,
`bedrock-role`, as `list` shows them) on or off; any other is refused before anything changes.
The command reads the provider settings, writes them back with that one switch turned at the
revision it read, and checks Cloud's answer, so a change made in between is refused. Turning
Cayu off stops Agents on models only Cayu serves until it is on again. Which provider serves each
model, its backup and an Agent's pins are [`gateway models providers`, `fallback` and
`pin`](#models).

An Organization's own model accounts are no longer added with `connections add`, which refuses a
model kind and names the `gateway providers add` command to use. On a Cayu Cloud from before the
provider routes, `gateway providers` reads and changes the same accounts, kept there as connections
(`/v1/connections`), one account of each kind as above: `add` refuses a kind the Organization
already has. Where older data holds more than one connection of a kind, `list` shows them all
and names them in a warning, and the other commands refuse and name them, to manage with
`cayu cloud connections`.

### Limits

```console
cayu cloud gateway limits show
cayu cloud gateway limits set --cap monthly=500 --cap daily=50
cayu cloud gateway limits set --application my-agent --cap weekly=100 --remove-cap daily
cayu cloud gateway limits set --key KEY_ID --cap monthly=25
cayu cloud gateway limits set --key KEY_ID --lifetime-cap 200
cayu cloud gateway limits alerts --budget monthly=400 --thresholds 50,80,100
```

Caps (`--cap PERIOD=USD`, daily, weekly or monthly, at most 9007199.254740991, the largest
amount Cloud takes) refuse requests past them; zero forbids
spend, and `--remove-cap PERIOD` removes one. Other periods' caps are kept. Organization caps
apply to everything in the Organization, an Agent's to the Agent and a key's to the key.
`limits alerts` sets alert budgets (`--budget PERIOD=USD`, `--remove-budget PERIOD`): admins
are alerted as spend crosses each `--thresholds` percentage, which defaults to 50, 80 and 100
for a new budget. `limits show` lists the scope's caps beside the Organization's, and its alert
budgets. A key that has no lifetime cap can be given its first with `--key KEY_ID
--lifetime-cap USD`: it counts what the key has already spent, so one below that refuses the key's
next request. A key's lifetime cap is set once, whoever sets it (an evaluation's spend limit is
the Gateway's own): `limits set` never changes, lowers or removes one, and sets one on no other
scope. On a key issued before keys kept a lifetime total, Cloud refuses it and says to issue a new
key.

Each change reads the policy first and names what it read, so Cloud refuses it if the policy
changed in between; run the command again. If Cloud can't say whether a change was applied,
the error names its operation and says to read the policy back before changing it again.

### Timezone

```console
cayu cloud gateway timezone show
cayu cloud gateway timezone set Europe/London
```

The Organization's policy timezone decides when its daily, weekly and monthly caps and alert
budgets begin and end. `show` prints the timezone in force and any change waiting to take
effect; `set` takes an IANA name (checked before Cloud is asked) and schedules it for the next
midnight in the timezone in force, not at once: until then the current timezone's windows stay
in force, and `show` and the `pending` field of `--json` name the new timezone and the instant
it takes effect (`effective_at`). Setting another timezone while one is pending replaces it; a
pending change can't be cancelled, so setting the timezone in force then is refused, and setting
the one already in force, or already pending, changes nothing (`changed` is false). Only an
Organization admin signed in with `cayu cloud login` reads or sets it. If Cloud can't say
whether the change was scheduled, the error names its operation and says to read it back with
`timezone show`.

### Usage

```console
cayu cloud gateway usage agent --application my-agent
cayu cloud gateway usage agent --application my-agent --since 2026-11-01T00:00:00Z
cayu cloud gateway usage request REQUEST_ID
cayu cloud gateway usage month 2026-10
cayu cloud gateway usage agent-month --application my-agent 2026-10
```

`usage agent` lists the Agent's settled requests with their cost, and totals by model, model
level and model slot, a page at a time (`--limit`, `--cursor`). `--all` reads every page
and totals them, and stops with `api_response_invalid` if Cloud's pages repeat a cursor;
`--since` and `--until` keep the requests made in that time, at or after
`--since` and before `--until`, and imply `--all`.
Cloud takes the window as the route's `since` and `until` query parameters and seeks to it, so
a window long ago reads only its own pages; the command stops when Cloud says the listing is
`complete`. A Cloud older than that refuses the parameters, and the command then reads its
pages without them, newest first, keeps the window itself, and stops at the first page whose
requests all came before `--since`: the same totals of the Agent's requests, read more slowly.
A page can be empty and still have more after it, so a command that stops at the page limit
with a cursor remaining has totals only so far: `complete` is false, the text says "Total so
far" and why it stopped, and `--cursor` goes on. An evaluation's requests, made with its own
key, count apart as `by_evaluation`. When Cloud keeps the window they are windowed too
(`evaluations_windowed: true`); an older Cloud gives them no times, so they cover every page read
(`evaluations_windowed: false`). `usage request` shows one request (`X-Cayu-Request-Id`) and its
settlement, or with `--evidence` its retained evidence.

`usage agent-month` is one Agent's settled requests and cost for one UTC calendar month
(`YYYY-MM`, the current month by default), summed per day and per model
(`GET /v1/gateway/agents/{id}/usage/summary`). Cloud reads a bounded number of the month's
requests for one summary; when the Agent has more, `complete` is false, the totals leave some
out, and the text says so (`usage agent` with `--since` and `--until` lists them). An install
older than the summary answers `gateway_usage_summary_unavailable`.

`usage month` is the Organization's usage and cost for one UTC calendar month (`YYYY-MM`, the
current month by default), counted by the time the Gateway received each request. It has one row
per model and price, and per evaluation for an evaluation's own key, each with its requests,
input, output and cache tokens, the price it was admitted at, and its cost; then the
Organization's totals, the part made with evaluations' own keys, and, apart from the total,
what the Organization's own provider accounts cost, which it pays its provider for itself. A
request that reached the model without measured usage is counted in `unmetered_requests`. Every
number comes from the request's own record, so a past month's report doesn't change. It is
measured usage, not an invoice (`reconciliation: "not_verified"`). Unlike the rest of `gateway`
it comes from Cloud's billing routes (`GET /v1/billing/usage`), so it doesn't need Gateway
management; it needs an Organization admin and covers the Organization the command acts in
(`cayu cloud --organization ORG_ID gateway usage month` for another one you administer). Cloud
answers `billing_usage_unavailable` (HTTP 503) when the install doesn't keep monthly usage or
couldn't read it; run it again later.

### When Cloud refuses

- A Cayu Cloud that doesn't serve Gateway management, or one part of it, answers with category
  `gateway_management_off`, and one older than Gateway management with
  `gateway_management_unavailable`; `gateway_management_unknown` means the check itself failed.
- `personal_keys_unavailable` (HTTP 403): the install offers no personal keys; an admin creates
  a key for an Agent or a service key instead.
- `not_enrolled` (HTTP 503): the Organization or Agent isn't set up in the Gateway yet, which
  Cloud does within seconds; nothing was changed, so run the command again shortly.
- `no_models` (HTTP 409): the Organization allows no models, so an Agent can't have keys until
  an admin chooses them with `gateway models set --model`.
- `forbidden` (HTTP 403): the message says why: you aren't an admin, the personal key is outside
  your allowance, or the key is one Cloud keeps. For a key named by id, Cloud refuses a key that
  doesn't exist and one you may not manage alike, so the message says it wasn't found or isn't
  yours to manage.
- `cayu_models_not_in_plan` (HTTP 403): the Organization's plan doesn't include Cayu's models,
  so pinning an Agent to `cayu` (`gateway models pin`) is refused and nothing was changed; an
  existing pin stays so it can be removed. Add the Organization's own model provider with
  `gateway providers add`, or ask the install's operator to change the plan.
- Other refusals keep Cloud's own code and message. A 403 that names no code, such as Cloud's
  sign-in check refusing an Organization API key, is reported like the admin check's
  `forbidden`: as needing a signed-in Organization admin.

## Built-in features

Cayu Cloud can run some features for an Organization as built-in Agents: continuous improvement
(Compass alone at level `compass`, or Compass, Compound and Arena at level `full`) and Console.
`cayu cloud features` shows them and turns them on or off:

```console
cayu cloud features list
cayu cloud features show improvement
cayu cloud features enable improvement --level compass
cayu cloud features disable improvement --expected-revision 3
```

`list` shows every built-in feature, the ones the Organization never asked for included, and
`show` one of them. For each it prints the status, what the Organization asked for and at which
level, the feature's levels, its revision and the revision Cloud last carried out, each built-in
Agent with the version it runs, and the last error when there is one; `--json` prints the JSON
envelope instead. The status is `not_requested` (never asked for), `pending` (asked for, not yet
carried out), `applied`, or `failed` (the last attempt failed and `last_error` says why; the
request still stands).

`enable` and `disable` ask Cloud for a change and print the feature, which stays `pending` until
Cloud has carried it out; run `show` to see it applied. A feature with levels needs `--level` the
first time it is turned on; later, leaving it out keeps the level it had. `disable` stops the
feature's Agents and keeps their data, so turning it on again resumes them. `--expected-revision
N` makes the change only if the feature is still at revision `N` (0 for one never asked for);
otherwise Cloud refuses with `builtin_feature_conflict` and the error says the revision it is at
now.

Turning continuous improvement off pauses the Agents enrolled in the Organization's Compass and
their grants, and turning it on again brings them back as they were, with nothing to enroll
again. Meanwhile Cloud refuses every Compass call, enrolling included, with `compass_paused`;
`compass agents` and `compass show` answer from Cloud's own records and say that each enrollment
is paused and since when ([Compass](#compass)), and `reach list` shows its grant as paused
([Reach between Agents](#reach-between-agents)). An older Cayu Cloud doesn't pause them: it
refuses `disable` with `compass_enrollments_active` while Agents are enrolled, and the Agents have
to be disabled in Compass first (`cayu cloud compass disable AGENT`). On `enable`,
`compass_enrollments_active` means Agents are enrolled in the install's shared Compass, which
turning the feature on would move the Organization away from; disable those enrollments first.

The commands send the feature and level names as given, and report Cloud's refusal of one it
doesn't have (`builtin_feature_unknown`, `builtin_feature_level_invalid`,
`builtin_feature_level_required`), so they work with features a newer Cloud adds. Cloud's other
refusals of a change come through with their code and message too, such as
`builtin_feature_unavailable` for a feature this Cloud can't run yet, or
`compass_enrollments_active` as above. Reading needs a developer or an admin, or an API key that
can read; `enable` and `disable` need a signed-in Organization admin and take `--organization`
like every change, since Cloud refuses an API key there. A Cayu Cloud older than built-in
features answers that it doesn't support them (`builtin_features_unsupported`).

## Arena case review for an Agent

Where the Organization runs its own Arena case service (the `case_review` built-in feature, which
an admin turns on with `cayu cloud features enable case_review`), a developer or admin turns case
review on or off for each Agent:

```console
cayu cloud cases status --application example-agent
cayu cloud cases enable --application example-agent
cayu cloud cases disable --application example-agent --yes
```

A signed-in developer or admin can check the submission limits. A signed-in
Organization admin can set a sealed submission floor from 1 to 1,000 or withdraw
it. The higher of the floor and the derived allowance applies. Withdrawal restores
the derived allowance. Neither change refunds used submissions. API keys cannot
change allowances.

An Organization admin can separately approve or withdraw a lifetime portable total. The evaluator
for this Agent sees the full development roster and may infer which groups are held out.
A new confirmed-case mission needs two free submissions under both limits, one for
the original and one for a candidate. Each admission permanently spends one, even
if the run fails. An exact replay spends nothing extra.

```console
cayu cloud cases allowance --application example-agent
cayu cloud cases set-sealed-allowance --application example-agent --raised-to 6
cayu cloud cases withdraw-sealed-allowance --application example-agent
cayu cloud cases set-portable-allowance --application example-agent --raised-to 6
cayu cloud cases withdraw-portable-allowance --application example-agent
```

Changes ask first. Pass `--yes` to skip the prompt. Setting the portable total
also requires `--accept-full-development-roster` when using `--yes`. If the answer
is lost, check the allowance before deciding whether to change it again.

On a Cloud with self-service confirmed-case missions enabled, an Organization admin
can approve a target, Gateway model and USD cap per observation. Read the current
version and install maximum first. Use the version you read in place of 3 below.
Both policy changes require `--yes`. Check the version again before withdrawing.

```console
cayu cloud cases mission-policy --application example-agent
cayu cloud cases set-mission-policy --application example-agent --eval-target evals:run --model example --cap-usd 0.05 --version 3 --yes
cayu cloud cases withdraw-mission-policy --application example-agent --version 4 --yes
```

Saving the policy runs no evaluation and changes neither allowance.
Portable approval still requires the roster disclosure.

`enable` has Cayu Cloud enroll the Agent's current Release at the case service and bind the
Agent to it, and, where the Organization's Compass watches the Agent, grant Compass the right to
propose cases for it. `disable` ends that grant and unbinds the Agent; its cases stay at the case
service and come back when case review is turned on again. `disable` asks first unless `--yes`.
Each step is safe to repeat. A turn-on or turn-off that stopped part way stays `enabling` or
`disabling`: the same command again finishes it, and `disable` also turns off an Agent whose
turn-on stopped. On an Agent that is already on, `enable` enrolls nothing again and only makes
Compass's grant, for instance after Compass started watching the Agent. Both wait up to 400
seconds for Cloud's answer, what one change may take there (waking the case service and six
exchanges with it); when the answer is lost, the error says the change may have gone on and
names the command that finishes it.

`status` prints the state (`off`, `on`, or turning on or off and stopped before it finished, with
the command that finishes it and, for a stopped turn-on, the one that turns it off), who turned
it on and when, the Agent's id at Arena, whether Compass watches the Agent, whether Compass
proposes cases from the Agent's sessions (or, while case review is on and Compass watches the
Agent without a grant yet, the `enable` command that lets it), the case service's state
(`not_enabled`, `setting_up`, `ready` or `paused`, with Cloud's sentence whenever it sends one),
and the last refusal as Cloud's sentence and code. `--json` prints the JSON envelope with Cloud's
answer as `result`, and the commands `again_command`, `off_command` and `grant_command` (each
null when it doesn't apply).

`status` needs a developer or an admin, or an API key that can read. `enable` and `disable`
need a developer or an admin signed in with `cayu cloud login`, since Cloud records who turned
case review on; Cloud refuses an API key with `person_required`. Cloud's other refusals come
through with its sentence and code: the Organization's feature is off (`case_review_not_enabled`),
being set up (`case_review_setting_up`) or turned off (`case_review_paused`); another change of
the same Agent is under way (`case_review_changing`); the Agent has no current Release
(`case_review_no_release`), or Cloud can't send its source (`case_review_source_unreadable`,
`case_review_source_too_large`, `case_review_source_unsupported` for a link that leads out of
it); Arena refused the change (`case_review_refused`, with Arena's code, such as
`declaration_invalid` for an improvement declaration it can't read); the case service didn't
answer (`case_review_unavailable`), can't be used by this Cloud (`case_review_incompatible`), or a
step's outcome is unknown (`case_review_outcome_unknown`); the install has no case service per
Organization (`case_review_unconfigured`) or can't make Compass's grant (`reach_unavailable`);
the Agent isn't one of the Organization's (`agent_not_found`), is a built-in (`builtin_agent`) or
is quarantined (`agent_quarantined`). After `case_review_changing`, `case_review_unavailable` or
`case_review_outcome_unknown` the error names the command that finishes the change. A Cayu Cloud
without the route (a 404 without a code) answers that it doesn't offer case review per Agent yet
(`case_review_unsupported`).

### Writing an Agent's cases with Compass

While case review is on for an Agent and the Organization's Compass watches it and may propose its
cases, a developer or admin asks Compass to write eval cases from the Agent's sessions over a
window and propose them for review:

```console
cayu cloud cases write --application example-agent --dry-run
cayu cloud cases write --application example-agent --since 7d
cayu cloud cases write --application example-agent --at-most-usd 5 --yes --wait
cayu cloud cases writes show --application example-agent JOB_ID --wait
cayu cloud cases writes list --application example-agent
```

Each case writer is a fork of one of the Agent's sessions that runs its model under the model-run
allowance (`cayu cloud compass model-runs allow`), so `write` first prints Cloud's estimate: the
window (in UTC, as every `cayu cloud` command prints times), what writing cases there can spend, up to about, and what bounds it, which
is the least of what the allowance has left of its total and the forks Compass's enrollment has
left at the per-fork cap. The Agent checks its caps before each model step, so a fork can pass its
cap by its last step. `write` then asks before it starts anything. `--yes` starts without asking
and needs `--at-most-usd`, the most you agree to spend: nothing starts when the estimate is above
it. The start carries the figure you confirmed (`--at-most-usd`, or else the estimate's figure you
said yes to), and Cloud starts no job whose figure has grown past it; it refuses with
`case_writes_cost_changed` and the new estimate, which `write` shows and asks about again (with
`--yes`, it stops with `case_writes_over_ceiling`). `--dry-run` prints the estimate and the command
that starts it, and starts nothing.

`--since` and `--until` take a time with its zone (`2026-12-01T00:00:00Z`) or a duration back from
now (`3d`, `12h`, `30m`). Left out, the window ends now and reaches back as far as Compass's passes
read; it is at most 90 days and can't end in the future (`invalid_case_window`). `--agent` names
the watched agent when Compass watches several of the Agent's (`agent_required` lists them).

The start sends the estimate's own window. When Cloud's estimate reports `guarded_start` true,
`write` sends a guarded return-mode start (`if_running` `"return"`) with the estimate's
`estimate_binding`, resolved watched `agent`, and a deterministic `confirmation_id` derived from
the exact terms without the spending ceiling — API URL, Organization, person, application,
enrollment, watched agent, exact UTC-second window, binding, and predecessor (`--after-job`) — in
both terminal and `--yes` modes. Repeating the same agent and exact window therefore replays the
first job on any computer regardless of ceiling while Compass retains its receipt, a fresh too-low
ceiling is still refused before buying, and changing `--after-job` selects another request. When
Cloud's estimate reports `guarded_start` null (Cloud could not check how this install starts Write
cases just now), `write` stops before prompting or sending anything (`case_writes_mode_unknown`,
exit 2) without changing kept entries so you can run the command again. Each guarded confirmation
is stored under `pending_guarded_writes` before sending (an older CLI will not re-send a kept
guarded entry by itself, though its own explicit `--yes` does not read `pending_guarded_writes` and
can still start a job while the entry is pending; this CLI keeps the entry and blocks afterwards).
A job started with an earlier CLI version (or before the install served guarded starts) and the
identical command repeated with this version (or the reverse, repeating a guarded start with an
earlier CLI version) use two different receipts for one week, so that one repeat can buy once more;
check the job list (`cayu cloud cases writes list`) first, and pass `--after-job JOB_ID` when you
deliberately want another job for the same window.
When `guarded_start` is false or absent (an older Cloud), `write` keeps the request beside
the CLI's config under a unique local id (`unverified_writes`) before it sends it, and drops it
once Cloud answers cleanly. Only answers on an explicit closed list that prove Compass was not
asked to start a job (connect-stage transport errors, unstructured 422 schema
validation, and registered pre-dispatch refusals such as `case_review_off`, `forks_used_up`,
`model_runs_used_up`, `case_writes_cost_changed`, `case_writes_target_mismatch`,
`invalid_case_window`, `agent_required`, `case_writes_unconfigured`, `case_review_unavailable`, or
`case_writes_running_unknown`) drop a kept entry. Every other failure — including a timeout or cut
connection after sending, an invalid 2xx answer, unstructured 404/405 on the start request, `409
request_unresolved`, `409 case_writes_recovery_unresolved` (except `predecessor_unverified` on a
guarded purchase), `422 invalid_request`, `502 invalid_compass_record`, `503 compass_unavailable`,
`504 compass_outcome_unknown`, and any unknown or unregistered error code —
says the job may still start or may already have run (`case_writes_outcome_unknown`) and keeps the
entry. A kept purchase is never sent again automatically: the next `write` for the Agent checks
kept unverified records first across windows, stopping with `case_writes_unverified_pending` when
`--yes` is passed or standard input is not a terminal, and at an interactive terminal asking to
dismiss them before fetching a fresh estimate and asking to confirm again. Kept guarded
confirmations (`pending_guarded_writes`) are looked up with `resolve_only: true` (never starting a
new job): a verified replay (`replayed` true) drops the kept confirmation and returns without
buying in the same run (one run either recovers or buys). When the command repeats the earlier
request (matching resolved `--agent`, `--after-job`, and window bounds floored to whole seconds or
equivalent durations such as `3d` vs `72h`), `write` reports that job as this request's and `--wait`
follows it; otherwise it reports that an earlier request was still open and started that job
(exiting 3 with `started` false, `replayed` false, `checked_earlier_only` true, an empty `result`,
and the earlier job under `earlier_requests` alone), does not poll or adopt the earlier job's
failure exit code, and asks you to run the command again to start it. When `--after-job` is given
with no kept confirmations pending, `write` reads the predecessor first: a default window adopts
the predecessor's exact window and agent, while an explicit relative bound, differing fixed bound,
or conflicting `--agent` stops before estimating or buying and prints the exact fixed-window
command; a foreign, unreadable, or windowless predecessor stops before estimating or buying without
printing a repeat command. Any unresolved lookup keeps the confirmation and stops
without buying (`--dry-run` neither looks up nor dismisses kept records). Kept records do not
expire automatically, and an unreadable, unsupported-version, or mismatched kept-state file fails
closed (`case_review_state_unreadable`) without sending anything.
`cayu cloud cases write --application AGENT --forget` clears all kept requests for this Agent on
this computer without asking Cloud (this cannot cancel work already started): it only reads and
changes this computer's own record, so it works while Cloud can't answer, and takes the Agent's id
or a name it was written to by. The kept file is updated under a lock, so concurrent starts keep
and drop only their own entries; legacy `pending_writes` entries written by an older CLI are moved
into `unverified_writes` under the lock on first read so an older binary cannot re-send them. An
answer that names a job asked for before says the request was already started and prints the
exact-bounds command with `--after-job JOB_ID` (`started` false, `replayed` true). When Cloud
answers `start_unknown` true, Compass accepted the job but Cloud couldn't confirm whether this
request started it. When an unfinished job blocks the start (`held` true), nothing new is queued:
the command prints the blocking job's starter and window without `--wait` following it or adopting
its exit status.
What is kept belongs to the person and Organization the command signs in as, read from the saved
login or CLI sign-in without renewing it, so `--forget` works offline too, and two people signed in
on one computer never send or drop each other's requests or decisions.

`--wait` follows the job until it succeeds or fails, reading it every 3 seconds (`--poll-seconds`)
and backing off to 30 seconds after network or server errors, for up to 30 minutes
(`--wait-seconds`). It says on standard error when the job's status changes, and once a minute
that it is still under way; Compass says nothing more about a job's progress until it finishes.
Ctrl-C stops waiting, not the job. `writes show` reads one job: who asked, its window, and once it
finished, what came of it: the cases proposed for review, or waiting to be proposed, or that no
case came of it, with Cloud's sentence and code for why (`agent_refused`, `case_writers_failed`,
`suite_not_chosen`, `reach_not_granted`, `fork_budget_used` and the like), or why the job failed.
It also prints, where the job carries them, the writers run and failed and the sources left
unwritten. When the job includes individual writer results, the CLI shows each source session,
the case count and any error or dropped case reason. For missing details, check the writer's
Compass probe with `cayu cloud compass probe show`. Cayu Cloud has no route
that lists an Agent's jobs, so `writes list` reads again each job this computer started or was
answered (the newest 20); a job started in the portal or on another computer is read by its id.
A job that failed, or finished with no case proposed or waiting, exits 1, as a job that achieved
nothing (a held start or an earlier-only recovery run where the requested start was not sent exits
3; on a hold, `result` and `outcome` belong to the blocking job, while on `checked_earlier_only`
`result` is empty and the earlier job is under `earlier_requests` alone). A finished job whose
result Cayu Cloud couldn't read (`status` `succeeded`, `outcome` `unknown`) exits 4 and stops
`--wait`: `outcome` `unknown` on a finished job is final (do not poll it again), whereas `outcome`
`unknown` with `status` `unknown` or missing means Cayu Cloud couldn't read the status yet (exit 0,
and `--wait` keeps polling). For a `succeeded` job, the CLI reads `outcome` from Cloud's own
`job.outcome` (falling back to Agent-wide `case_proposals.cases` when the field is missing or
isn't a recognized finished outcome); a
`failed` job always reports `outcome` `failed` and exits 1 whatever `job.outcome` Cloud reports.
`--json` prints the JSON
envelope with Cloud's answer as `result` (empty when `checked_earlier_only` is true, with the
earlier job under `earlier_requests` alone), the job's `outcome` (`unknown`, `running`, `failed`,
`cases_proposed`, `cases_waiting` or `no_cases`), and for `write` whether this request `started` a
job, whether Cloud answered a job asked for before (`replayed`), couldn't confirm start attribution
(`start_unknown`), or held behind an unfinished job (`held`), `follow_command` and `again_command`
(null while `held`). "Asked by" prints
Cloud's own label for the person (`user:...`), as every `cayu cloud` command prints who did
something.

| Exit | `write`, `writes show`, `writes list` |
| --- | --- |
| 0 | A job proposed cases or has cases waiting; a job still under way (including `status` `unknown` or missing with `outcome` `unknown`, without `--wait`, or after Ctrl-C stopped the wait, with `stopped_waiting` true); a dry run (`started` false, no job); `--forget`; `writes list` |
| 1 | The job failed (whatever `job.outcome` Cloud reports) or finished with no case proposed or waiting (`outcome` `failed` or `no_cases`); the JSON envelope is `ok` with the job as Cloud gave it |
| 2 | A refusal, a usage error, `wait_timeout` (the job goes on), a lost answer (`case_writes_outcome_unknown`), unverified kept requests (`case_writes_unverified_pending`), an unknown start mode (`case_writes_mode_unknown`), an unreadable kept-state file (`case_review_state_unreadable`), an estimate above `--at-most-usd`; the error envelope, whose `category` tells them apart |
| 3 | Your request was not started: an unfinished job blocked the start (`held` true; `result` and `outcome` belong to the blocking job), or the run only checked an earlier kept request (`checked_earlier_only` true; `result` is empty and the earlier job is under `earlier_requests`) |
| 4 | The job finished (`status` `succeeded`), but Cayu Cloud couldn't read what came of it (`outcome` `unknown`, final; `--wait` stops); the JSON envelope is `ok` with the job as Cloud gave it |

All three routes need a developer or admin signed in with `cayu cloud login`; Cloud refuses an API
key with `person_required`. Cloud's other refusals come through with its sentence and code, and
nothing starts: case review is off for the Agent (`case_review_off`) or the case service isn't on
(`case_review_paused`, `case_review_setting_up`, `case_review_not_enabled`); Compass doesn't watch
the Agent (`compass_not_watching`), may not propose its cases (`case_proposals_not_granted`, which
`cayu cloud cases enable` grants) or is too old to write cases (`case_writes_unsupported`); model
runs aren't allowed (`model_runs_not_allowed`) or the allowance or forks are used up
(`model_runs_used_up`, `forks_used_up`); the cost can't be priced (`case_writes_unpriced`,
`cost_budget_unpriced`); or the install doesn't run both Compass and case services per Organization
(`case_writes_unconfigured`). When Compass didn't answer (`compass_unavailable`, or
`compass_outcome_unknown` for a start), the job may still start or may already have run, and the
request is kept on this computer without sending a new purchase again automatically (guarded
confirmations are looked up with `resolve_only: true` on the next `write`). A Cayu Cloud without the
routes answers that it doesn't offer writing cases yet (`case_writes_not_offered`).

### Checking a structured-output field

An agent that returns structured output submits no final answer, so no case writer can write a
case for it. Read the session, then say what one field should have been. Put the session's one
user message, exactly as it was sent, in a file:

```console
cayu cloud cases check-output --application example-agent --session review-41 \
  --field /verdict --expected drop < request.txt
cayu cloud cases check-output --application example-agent --session review-41 \
  --field /result/safe --expected-json false < request.txt
```

`--field` is a JSON pointer. `--expected` gives a string and `--expected-json` a number, `true` or
`false`. A string also needs `--exact`, because other wording can be equally right, unless the
output's schema limits the field to a fixed list of values. The command drops the final
line ending of the file and nothing else.

The Organization's Compass checks that the session started from one user message, completed in one
run and returned that field, and that its Release has a portable adapter for this output
(`cayu guide evals-production#portable-trials`). It then puts your value into the session's own
output and runs the schema check production runs. A value that check refuses is refused.
Compass can't read the message, so check it when you
review the case. It runs no model and spends nothing. When your value differs from what the session
returned, the returned value becomes the case's private wrong example. Otherwise add one with
`cases add-wrong-example`. Follow the job the command prints, then confirm the case like any other.

### Retrying case writers

A case writer whose run ended without a usable result (no case of its answer could be used, its
fork is gone, its run's outcome is unclear, or its run stopped before any model call), or that the
Agent refused for good, isn't run again by a later `cases write` unless someone asks. Only one the
Agent refused, or whose run stopped at the fork cap, also runs again by itself, once the Agent
answers Compass's check differently (a new model-run allowance, other caps or tools). A developer
or admin marks such writers to run again, then starts Write cases for the same watched agent over
a window that holds their sessions:

```console
cayu cloud cases retry-writers --application example-agent
cayu cloud cases retry-writers --application example-agent --agent support
cayu cloud cases write --application example-agent --agent support --since 30d
```

`retry-writers` only marks the writers: it runs nothing, spends nothing and reserves no fork. It
prints Cloud's sentence, the writers marked (their probe ids, none when no writer was waiting for a
retry) and a `cases write` command for the same watched agent. A marked writer runs at a later
Write cases whose window holds its session, with one fresh fork as the enrollment's forks and the
model-run allowance permit; one outside that window stays marked. The command printed asks for the
default window, which ends now and reaches back as far as Compass's passes read, so give `--since`
and `--until` for older sessions. That start prints its estimate and asks first, as any start.
`--agent` names the watched agent when Compass watches several of the Agent's (`agent_required`
lists them, each as it is typed); an agent Compass no longer watches is refused
(`agent_not_watched`), never taken for another, and an empty name or one over 256 characters is
refused before anything is sent. The request carries an idempotency key, `--idempotency-key` or a
fresh one, which the output and every error from Cloud or the network name (`idempotency_key`):
sent again by the same person under the same key, it is answered as the first was and marks
nothing twice. When the answer may be lost (a timeout or cut connection after sending, a server
error without Cloud's code, or `compass_outcome_unknown` or `compass_unavailable`), the error
(`case_writer_retry_outcome_unknown`) gives the command that sends the same request again under
that key. When Cloud answers that the Organization's Compass is starting, even after the CLI has
sent the request again for as long as it waits, the request reached no Compass: the error says
nothing was marked and gives the same command to send in a minute. A command the CLI suggests joins
a value that begins with a dash to its flag (`--agent=-canary`), so it runs as printed, and
suggests none for text from Cloud that the terminal filter would change.

`writes show`, `writes list` and `write` print, for a job with writers that won't run again by
themselves, Cloud's sentence about them ("Retry writers") and, when a retry would reach them, the
`cases retry-writers` command for the job's own Agent and watched agent, taken from the call Cloud
names for them (`retry_command` in `--json`), with the `cases write` that runs them once marked:
over the job's own window again (`--since`, `--until`) and after this job (`--after-job`), since a
request for a window already asked for answers its first job (`retried_write_command`). A job
that doesn't give its window gets the condition in words and no command. When Cloud names no
call, only its sentence is printed, which says why: Compass no longer watches that agent or is
off for the Agent, the job is of an earlier enrollment or doesn't say which watched agent it is
of, a retry would be refused now, or Cloud couldn't ask Compass then.

`retry-writers` exits 0 when Cloud answered, whether or not a writer was marked, and 2 on a
refusal, a lost answer or a usage error. It needs a developer or admin signed in with
`cayu cloud login`; Cloud refuses an API key with `person_required` and a member with
`developer_required`. Cloud's other refusals come through with its sentence and code, and nothing
is marked: the Organization's Compass serves an API too old to retry case writers
(`case_writer_retry_unsupported`; its message says what it serves, what is needed and that Cloud
upgrades it, and until then such a writer stays as it is and every job reports it), Compass
doesn't watch the Agent (`compass_not_watching`), or the key was used for another request
(`idempotency_key_reused`). Where Cloud's sentence doesn't say what to do next, the CLI adds it:
name an agent Compass watches (`agent_not_watched`), give a valid key or none
(`idempotency_key_required`), or ask the install's operator (`case_writes_unconfigured`). When
Compass's enrollment of the Agent is disabled (`disabled`), the error says to enroll the Agent
again with the settings it has, which `cayu cloud compass show AGENT` prints (its agents, fork
limit, budgets and, where set, window and runs per finding), since `compass enroll` sets the whole
enrollment and an option left out takes Cloud's default. When Cloud couldn't read Compass's answer
(`invalid_compass_record`), Compass may or may not have marked writers: the error gives the same
request under the same key, which marks nothing twice, and a `cases write` that runs any marked.
Retrying needs neither case review on nor a model-run allowance; the start that runs the writers
does. A Cayu Cloud without the route answers that it doesn't offer retrying case writers yet
(`case_writer_retry_not_offered`).

### Reviewing proposed cases

Cases proposed for an Agent, by Compass's case writers or from the Agent's own eval suite, wait at
the Organization's case service until a developer or admin confirms each one (storing it in
development or held-out) or discards it with a reason. Confirmation alone does not add cases
to a mission or eval. On a Cloud that supports it, a signed-in person can use
`cayu cloud compound start --require-confirmed-cases` to require confirmed cases alongside
the Release's own tests. Check `confirmed_cases` in mission readiness for availability.
If Cloud cannot attach them, it refuses the start. On installs supporting
selection, `cayu cloud compound readiness --application example-agent` shows
eligible cases by ID, confirmation date and title. When only one is eligible
Cloud chooses it. Otherwise add `--case-id CASE_ID` to the start command with
`--require-confirmed-cases`. Repeat the same selection when retrying a start.

On a Cloud with candidate limits enabled, add `--confirmed-case-candidate-limit 3`
to `--require-confirmed-cases` to check up to three candidates. The original
uses a separate submission. Omit the option to use the Cloud default. If the
Cloud refuses the limit, the CLI shows its reason and keeps the request key.

If the selected Release has no observed suite, run the target separately with
an explicit whole-run model spend cap, for example
`cayu cloud eval run --application example-agent --target evals:run --max-run-cost 0.50`.
This is a paid action. Check readiness again after the receipt arrives.

```console
cayu cloud cases list --application example-agent
cayu cloud cases show --application example-agent CASE_ID
cayu cloud cases confirm --application example-agent CASE_ID [CASE_ID ...] --note "Looks right."
cayu cloud cases discard --application example-agent CASE_ID --reason "Duplicate of another case."
```

On a Cloud with confirmed-case missions enabled, confirmation can report that
an incorrect example is missing. The case stays confirmed but cannot gate a
mission until the wrong answer fails only the answer check and the expected
answer passes every check. Supply a distinct incorrect answer from a private
file when confirming one case, or use the decision ID from your receipt later.

```console
cayu cloud cases confirm --application example-agent CASE_ID --wrong-example-stdin < answer.txt
cayu cloud cases add-wrong-example --application example-agent --decision DECISION_ID < answer.txt
```

The example is sent separately after confirmation. It never replaces a fixed
answer. If that step fails, retry only the example as the original confirmer.

`list` prints the counts waiting for review, stored in development and stored in held-out, mission coverage
(`A mission uses the Release's own tests. It runs 0 cases from review.` when Cloud reports
`declared_only`, eligible development and held-out counts when `checked`, or `Coverage not checked`
otherwise), and a page of
proposals (`--limit`, 20 by default, sent as given; `--cursor` for the next page, whose command it
prints): each case's id, when it was proposed, its suite, and where it came from. For a case drawn
from a session it looks the session up in the Agent's activity (its runs, or the source run when
the case names one) and prints the session's agent and when it started, or else the session id
when the activity doesn't know it. `list --development` lists the cases stored in development
instead: each one's id, when it was confirmed and by whom (CONFIRMED BY prints the case service's
own name for the reviewer, as Cloud gives it), its suite and where it came from. The case service
shows a stored development case's content to no one, so there is no `show` for it. The route gives
no preview of a case's input; `show` prints
it: the input and the assertions the case expects, or a portable case's input and assertions as
JSON, as the portal's review shows them. `show` finds the case's content revision in the list,
unless `--revision` gives it.

For a portable case that checks the first `submit_answer` call, copy both revisions from
`show`. Supply the exact expected answer as text so formatting such as trailing zeros survives.

```console
cayu cloud cases edit --application example-agent CASE_ID --revision REVISION --history-revision HISTORY --expected-answer "1.20"
cayu cloud cases show --application example-agent CASE_ID --revision NEW_REVISION
cayu cloud cases confirm --application example-agent CASE_ID --revision NEW_REVISION
```

The edit leaves the case pending. If the reply is lost, repeat the same edit with the
original revisions. Confirm an edited proposal separately with its new `--revision`.
You can also discard it with a reason. Both decisions accept `--revision` for one case.

By default, `confirm` and `discard` decide each unedited case on the revisions the list shows now; a case that no
longer waits is refused before anything is decided (`case_not_proposed`). `discard` needs
`--reason`; `confirm` takes an optional `--note`. Each decision is sent under an idempotency key
made from the person, the Agent and the decision, and kept beside the CLI's config, with the case
service's receipt once it answers, until every decision of the command is answered. So when an
answer is lost the same command finishes the whole command: a case recorded before it is answered
from its kept receipt (it no longer waits, so it isn't looked for in the list), the decision whose
answer was lost is sent again and the case service answers the decision it recorded, and the rest
are decided. A decision on a case whose kept decision is a different one (the other decision, or
another note or reason) is refused (`case_decision_pending`) with the command that finishes the
kept one, and nothing is decided. A decision on other cases goes ahead and says on standard error
which kept decisions still wait and the command that finishes them (`earlier_decisions` in
`--json`); it neither sends nor drops them. A kept decision stays until it is answered: the case
service keeps the decision recorded under a key for good, so sending it again always settles it.
It is dropped when the case service refuses it with `case_review_refused` as a conflict (409),
which it gives only after finding no decision under the key; a refusal that can come before it
looked (Cloud's own, or the case service's other ones) keeps it. When a case among several is
refused, the error names it and the ones recorded before it. `--json` prints the JSON envelope
with Cloud's answers as `result`
(`summary` and `proposals`, or `development_cases`, for `list`, with `source_sessions` and
`next_command` beside it; the
snapshot for `show`; each case's `receipt` for a decision). Times are printed in UTC. `list` and
`show` look each distinct source up once, at most 40 activity reads in all, and stop after the
first read Cloud doesn't answer; a row past that shows its session id. A session's start is its
earliest run, read through up to two pages of its runs (its share of the 40 reads, which are two
for each row of a default page); past that the row says "started by" the earliest run read. `list`, `show`, `confirm` and `discard` exit 0 on success and 2 on a refusal or
a usage error. Decisions outlive their command only when an answer of that command may be lost
(a timeout after sending, a server error without Cloud's code, or `case_review_outcome_unknown`).

The review routes need a developer or admin signed in with `cayu cloud login`; Cloud refuses an
API key, which the CLI reports as `person_required`. Cloud's other refusals come through with its
sentence and code: the Agent's cases aren't set up at the case service (`case_review_not_set_up`,
which `cayu cloud cases enable` sets up), the case service refused the decision or the proposal
changed (`case_review_refused`), the request was malformed (`invalid_case_review`), case review is
paused, unconfigured or unavailable, or a decision's outcome is unknown
(`case_review_outcome_unknown`, which the same command resolves).

## Reach between Agents

One Agent reaches another of its Organization's Agents, to read and fork its sessions, only
through the reached Agent's fork controller, a grant a signed-in person made. A Compass
enrollment is one such grant; a grant made on Cloud's general fork controller route is the
other kind. `cayu cloud reach` lists them all and the calls made under them, makes one, ends
one and rotates one's token:

```console
cayu cloud reach list
cayu cloud reach calls --application month-end-close --since 7d
cayu cloud reach grant --application my-agent --caller example-agent --name auditor --agent support
cayu cloud reach end --application example-agent
cayu cloud reach rotate --application example-agent
```

`list` prints, for each of the Organization's active Agents that may be reached, the calling
Agent when Cayu Cloud knows it, the controller's name, the agents it may read, its mode, the
host tools and whether it may run the model (and each fork's cap), who granted it and when, and
the command that ends it, with the same `--context`, `--api-key-file` and `--organization` the
list was read with, so a copied command acts in the same Cloud and Organization; `--json` prints
the JSON envelope with Cloud's entries as they are, each with that command as `end_command`.
Reading needs a developer or an admin, or an API key that can read; Cloud refuses a member
(`developer_required`). Cloud answers no token or digest.

A grant whose calling Agent is a built-in paused with its feature, such as a Compass enrollment
while continuous improvement is turned off ([Built-in features](#built-in-features)), is listed
as paused: why, since when and who changed the feature. It is kept as it is, and works again
once an Organization admin turns the feature on, or, for one paused because the feature is at a
level without the calling Agent, sets a level that includes it. The list prints that command
with the same `--context` and `--organization` as `end_command`, but never `--api-key-file`,
since only a signed-in Organization admin changes a feature, and `--json` gives it as
`resume_command` (null for a grant that isn't paused). Meanwhile Cloud refuses the
calling Agent's fetch of its token with `reach_paused`. `--json` passes each grant's `paused`
through as Cloud gives it; a Cayu Cloud older than pausing sends none, and the grant is listed as
before.

`calls` lists the calls one Agent made to another under a grant, newest first: each request or
WebSocket Cloud's Agent router routed to an Agent with a grant's token as its bearer. The table
shows when, the calling and called Agents, the grant (its id and kind), the method and path
(never its query), the status (`left` where the caller left before an answer, and `(router)`
where the router answered itself), how long it took, and whether the router checked the calling
Agent's pod and found the grant's caller. `--application` keeps the calls made by or to that
Agent, or proposing its cases, and `--grant` those under one grant; `--since` and `--until` take
a duration back from now (`7d`) or a time with its offset, and Cloud reads the 24 hours before
`--until`, or before now, when `--since` is left out. A page holds at most `--limit` calls
(Cloud's default 100, at most 500); where more follow, the command prints the whole command that
reads the next page, with the same filters, the window as the instants Cloud read and the cursor,
in the same Cloud and Organization: it names the context and API key file this command used by
their absolute paths, even where `CAYU_CLOUD_CONTEXT`, `CAYU_CLOUD_API_KEY_FILE` or the
persisted context chose them, and names the variables it still relies on, never their values:
`CAYU_CLOUD_API_URL` or `CAYU_CLOUD_API_KEY`, and, where it names no context,
`CAYU_CLOUD_CONFIG`, `CAYU_CLOUD_AUTH` or `XDG_CONFIG_HOME`.
`--json` prints the JSON envelope with Cloud's page as it is (`items`, `next_cursor`, `since`,
`until`, `retention_days`), that command as `next_command` and those variables' names as
`next_command_relies_on`.
Cloud keeps a call as long as its install keeps connections' activity, 30 days by default, and
records only calls whose token it made: a call with a token a person or an older Compass
enrollment minted isn't there. Reading needs a developer or an admin, or an API key that can
read; Cloud refuses a member (`developer_required`). Against a Cayu Cloud older than these
records, the command says that Cloud doesn't record them (`reach_calls_unsupported`). Nothing printed is a credential:
Cloud answers no body, header, token or digest.

`grant` lets the calling Agent (`--caller`, another active Agent of the Organization) reach the
Agent (`--application`), to read and fork the sessions of the Cayu agents named with `--agent`
(repeat it for each), as the fork controller `--name`. Cloud makes the grant's token, keeps only
its digest on the Agent, and rolls the Agent's service out again; the calling Agent fetches the
token with its own credential, and the command never prints it. The grant is the observe mode,
with no host tools and no model runs. An Agent has one fork controller: running `grant` again
with the same caller and name keeps the grant and its token and sets what it reads to the agents
named now, while another caller or name replaces the grant, and the old token stops working. The
command prints the grant as `list` does, then the service's status; `--json` gives it as one of
`list`'s entries with `service`. It needs a signed-in developer or admin and takes
`--organization`; Cloud refuses an API key with `person_required`, the controller of a Compass
enrollment or Compass's own name with `fork_controller_conflict`, a built-in Agent as the caller
with `builtin_agent`, and an install that can't make tokens with `reach_unavailable`. A Cayu
Cloud older than grants between Agents refuses the caller, and the command says so.

`end` removes the Agent's fork controller and its token's digest, and Cloud rolls the Agent's
service out again without them, so no Agent reaches it through the controller any more. It needs
a signed-in developer or admin and takes `--organization` like every change; Cloud refuses an
API key with `person_required`. A Compass enrollment is ended with
`cayu cloud compass disable AGENT`, and Cloud refuses `end` for one with
`fork_controller_conflict`; both refusals come through with Cloud's message. A Cayu Cloud older
than the list answers that it doesn't list them (`reach_grants_unsupported`).

`rotate` gives the grant on an Agent a new token: Cayu Cloud raises the grant's generation,
replaces the token's digest the Agent holds, and rolls the Agent's service out again, so the old
token stops working. The command prints the Agent, the new generation and the service's status,
never the token: Cloud doesn't answer it. The calling Agent fetches the new token from Cloud with
its own credential, as it fetched the old one; for a Compass enrollment whose token Cloud makes,
Compass fetches it once the Agent refuses the old one. `--json` prints the JSON envelope with the
Agent's `fork_controller` (its `generation` and `caller` among the rest) and `service`. Like
`end`, it needs a signed-in developer or admin and takes `--organization`; Cloud refuses an API
key with `person_required`. Cloud's other refusals come through with their code: an Agent with no
grant is `reach_not_granted` (`reach list` shows the grants there are), a grant whose token Cloud
doesn't make is `reach_not_derived`, or `fork_controller_conflict` for a Compass enrollment whose
token Compass made, an install that can't make tokens is `reach_unavailable`, and a grant that
changed while it was being rotated is `fork_controller_changed`, which a second `rotate` settles.

## Connections

An app is a kind of outside service, such as Slack, GitHub or Snowflake. A connection is one of
the Organization's authorized accounts on an app, such as a Snowflake key pair, under a name the
Organization picks. Agents use it through Cayu Cloud and never hold the credential. `cayu cloud
connectors` lists the apps this install can connect to. An Agent's model is chosen under
[`cayu cloud gateway models`](#model-slots), not here.

```console
cayu cloud connections add snowflake --name warehouse --agent my-agent \
  --credential account=acme --credential user=cayu --credential private_key=@~/.keys/sf.p8
cayu cloud connections list
cayu cloud connections bind warehouse warehouse --application my-agent
cayu cloud connections bound --application my-agent
cayu cloud connections unbind warehouse --application my-agent
cayu cloud connections agents warehouse --all
cayu cloud connections rotate warehouse --credential account=acme --credential user=cayu \
  --credential private_key=@~/.keys/sf-2.p8
cayu cloud connections remove warehouse
```

Credentials come from files: `--key-file` for an API key and `--credential FIELD=@PATH` for
any other field; `--credential FIELD=VALUE` is refused except for the one-line fields that aren't
secret, as Cayu Cloud's `GET /v1/connectors` describes each app's fields (Snowflake's
`account` and `user`, a GitHub App's `app_id`). `--agent` and `--application` take an Agent's id or name. No result
prints a credential. Developers and admins add connections and bind them to an Agent's slots; a
developer names the Agents a new connection is for with `--agent`, and an admin who names none
makes it available to every Agent. Only an admin changes which Agents may use one (`agents`),
rotates its credential or removes it, and Cloud refuses removing one while any Agent is bound to
it. Removing a connection signed in through an app other installs share ends Cayu's access, but
the account's grant to that app stays at the provider: `remove`, and `remove --own`, then say so
with the provider's page where the person removes the app (`grant_kept_at_provider` with
`--json`). Members see only the connections the Agents they work with use.

SAP S/4HANA comes as three apps on one system: `sap` signs in with OAuth client
credentials, `sap-certificate` with a client certificate, and `sap-sandbox` reaches SAP's public
sandbox with an API key. Their plain fields are `base_url`, `token_url`, `client_id`,
`oauth_scope` and `sap_client`; `client_secret`, `client_certificate`, `client_key`, `ca_bundle`
and the sandbox's `api_key` come from files. Each scope is one OData service an Agent may read,
such as `API_SUPPLIERINVOICE_PROCESS_SRV.read`.

```console
cayu cloud connections add sap --name erp --scope API_SUPPLIERINVOICE_PROCESS_SRV.read \
  --credential base_url=https://my-s4.example.com --credential token_url=https://my-s4.example.com/oauth/token \
  --credential client_id=CAYU_READER --credential client_secret=@~/.keys/sap-secret
cayu cloud connections add sap-sandbox --name sap-demo --key-file ~/.keys/sap-sandbox-key
cayu cloud connections check erp
```

`connections check NAME` (admins) asks Cloud to test the connection now: that its credential
signs in, and one small read of each service it holds. It prints the connection's status, then
each service's result (`ok`, `not_authorised`, `not_found` or `failed`) with its detail; `--json`
prints the JSON envelope. A service that answers `not_authorised` usually lacks its communication
arrangement or role in SAP. When the check itself fails, it prints why in words
(`check_message`) with its code (`check_error`). Only an unreachable SAP host or token URL
(`host_unreachable`, `token_url_unreachable`) leaves the connection's status unchanged, to try
again later; a rejected credential or certificate (`auth_failed`, `certificate_rejected`) or a
host this install doesn't allow (`host_not_allowed`) sets it to `error` until an admin fixes it.

Cloud checks a connection the same way when `add` or `rotate` gives it a credential, and answers
all three even when the check failed, so the command judges the answer. When it leaves the
connection `error`, the command fails with exit status 2 and `connection_check_failed`: the
error's `code` is `check_error`, or the connection's own `error` where the connection was already
in error and this check only couldn't finish (a stored `code: message` gives its code alone),
its `message` says why in words, naming both reasons where there are two, and its `result` is
the connection Cloud answered, with each service's result; without `--json`, `check` prints its
usual report on standard error instead. When only the check couldn't finish
(`check_error` on a connection that isn't `error`, such as `host_unreachable`), the command
succeeds with exit status 0 and the reason as a warning: in the envelope's `warnings`, and on
standard error (`Warning: ...`) beside the JSON, or, for `check` without `--json`, in its report.
A sign-in that completes with the connection in error fails the same way.

A connection whose check hasn't run yet isn't a failure: Cloud's Gateway, not its API, checks a
Bedrock role (`bedrock-role`), so `rotate` answers it `error` with `not_checked` until the
Gateway has. The command succeeds and warns "Waiting for Cayu Cloud's Gateway to check the
role; read the connection again in a few minutes."; `connections show` reads it again. `check`
of such a connection fails with Cloud's refusal, `checked_by_gateway`. A Bedrock role is added
with [`gateway providers add bedrock-role`](#providers).

Cloud also checks each bound, `ready` connection it can check in the background, once each
interval (a day unless the install sets another).

A GitHub App comes as `github-app`: its plain `app_id` (or client id, `Iv...`) and its
unencrypted `private_key` from a file, the `.pem` GitHub generated. Cloud reads the App with
the key when it is added, and its scopes are the App's repository permissions
(`issues:write`, `contents:read`, ...). A binding names the repositories the slot may call with
`--repository OWNER/NAME` (the same as `--resource repository=OWNER/NAME`), or `OWNER/*` for
every repository of an owner the App is installed on; it needs at least one, and no other
app takes them. `check` reads the App with the kept key again.

```console
cayu cloud connections add github-app --name my-github-app \
  --credential app_id=123456 --credential private_key=@~/.keys/my-github-app.pem
cayu cloud connections repositories example-app
cayu cloud connections bind github my-github-app --application my-agent \
  --scope issues:write --scope pull_requests:write --scope contents:read \
  --repository acme/widgets --repository 'acme-labs/*'
cayu cloud connections check my-github-app
```

`connections repositories NAME` (developers and admins) lists the repositories the App is
installed on, the ones a binding may name, and whether each is private; `--json` prints the
JSON envelope, with Cloud's `items` (`name`, `private`) and `complete`. When `complete` is
false, Cloud stopped at its limit and the command says the App reaches more. It fails with
Cloud's reason: `too_many_calls` when GitHub limits the App's calls (the message says how long
to wait), `upstream_failed` when GitHub couldn't be reached, `credential_invalid` when GitHub
refuses the App's key (an admin replaces it with `rotate`), `connection_not_ready` for a
connection that isn't ready yet (such as one still `pending`), and `repositories_unavailable`
for a connection that isn't a GitHub App. A Cayu Cloud from before this list fails with
`repository_listing_unavailable`.

`connections github-events enable NAME` (admins, as a person) sends the App's events, such as a
pull request opened, to the Agents whose handlers take them; see
[GitHub App events](#github-app-events).

```console
$ cayu cloud connections repositories example-app
NAME              PRIVATE
acme/widgets      no
acme-labs/engine  yes
```

`bind` checks the repositories with GitHub: Cloud refuses a binding naming one the App isn't
installed on with `repositories_not_installed`, whose message names them (the command repeats
the first five and counts the rest), and the command adds how to list those it reaches. When GitHub can't be asked, Cloud binds the slot anyway and the
command prints its `repositories_warning` on standard error (`Warning: Bound, but the
repositories weren't checked: ...`), beside the usual JSON envelope.

An app that `cayu cloud connectors` lists with `"auth": "none"`, such as one whose facts
Cloud answers itself, takes neither a credential nor a sign-in: `add` reads that from the
catalog and prints the connection ready, with no link, loopback port or wait, with or without
`--no-wait`.

An app that signs in, such as Slack where the install has its Slack app, takes no
credential: an admin adds it, and the command opens the link where the connection is approved
and waits until it is connected.

```console
cayu cloud connections add slack --name example-slack --scope chat:write --scope channels:read
cayu cloud connections authorize example-slack
```

Approve it in the browser that opens (or open the printed link,
`http://127.0.0.1:<port>/cayu-cloud/sign-in/start?k=<secret>`, on the same computer); you don't
need to be signed in to the Cayu Cloud portal there. Slack sends the browser back to the portal,
which sends it on to the command, listening on a loopback port (`127.0.0.1`) for the sign-in it
started and no other. The command completes the sign-in as you and prints the connection and the
account it connected, for Slack the workspace (`example-slack is connected to Example
Workspace.`); the browser tab says the same and can be closed. `--json` prints the JSON envelope
instead, with the connection as `result` and `"sign_in": "completed"`. If the sign-in fails, the
command exits with Cloud's reason as the error's `code` (for example `access_denied` when the
approval was refused, `state_expired`, or `account_changed` for another workspace than the
connection's); a new connection is then `error`, with that reason in `error`, and a ready one
keeps working.

The command waits up to `--wait-seconds` (600, as long as a link works), on any free port unless
`--port` names one (`sign_in_port_unavailable` if it is in use); the waiting message names it.
`--no-browser` only prints that link. When the time is up (`sign_in_timed_out`) or you press
Ctrl-C (`sign_in_interrupted`), the connection stays as it was, `pending` for a new one;
`authorize` starts again with a new link, to finish a pending connection, retry one in error or
reconnect a ready one, which keeps working meanwhile. No output prints the code Slack sends
back, and the browser ends on a page (`/cayu-cloud/sign-in/done`) whose address holds neither
the code nor the state.

On a terminal on another computer than the browser, such as over SSH, the browser's `127.0.0.1`
isn't the command's: forward a port and name it, `ssh -L 8765:127.0.0.1:8765 host` and then `cayu
cloud connections add slack --name example-slack --port 8765 --no-browser`, and open the printed
link in your browser. Or use `--no-wait`, which prints Slack's approval link and returns at once,
also for scripts. Then open that link in a browser where you're signed in to the Cayu Cloud portal
as the same person, in the same Organization, that started it, and approve it; the portal finishes
connecting it. Anyone else's portal refuses it (`sign_in_not_yours`). With `--json` the link is
the result's `authorization_url`. A Cayu Cloud from before command-line sign-ins can't finish one
from the terminal: a waiting command says so and prints its link to finish in the portal, as with
`--no-wait`. A connection that signed in shows the account it connected as `account` (`id` and
`name`) in `list` and `show`.

An app that the install signs in to through its Nango completes by poll instead: Cloud's
answer says `"completion": "poll"`, and nothing comes back to the command, so there is no
loopback port or start page. The command prints the approval link (`authorization_url`) and
opens it unless `--no-browser`, on any computer, then asks Cloud to complete the sign-in
(`POST /v1/connections/sign-in/complete` with the sign-in's state alone) while Cloud answers
`"sign_in": "pending"` (HTTP 202), pausing 1 second before the first ask and up to 5 seconds
between the next, within `--wait-seconds`; an ask that can't reach Cloud is tried once more at
once. A ready connection being reconnected keeps working meanwhile. `--port` isn't used, and the
command says so. A `--port` in use doesn't stop an app that `cayu cloud connectors` lists
with `"completion": "poll"`, and refuses any other (`sign_in_port_unavailable`) before it
starts. It ends as above: the connected account, or with `--json` the envelope with
`"sign_in": "completed"`.

An app that signs in with a device code completes by poll and answers its `user_code` too. The command prints
the link and the code before it opens the link (unless `--no-browser`): open the link, enter the
code there and approve it, while the command waits and completes the sign-in as above. The code
and the link go to standard error, also with `--json`, whose envelope carries neither, nor the
sign-in's state.

```console
$ cayu cloud connections add example-chat --name example-chat --no-browser
To connect example-chat, open this link and enter the code below; this command finishes connecting it.

  https://connect.example.com/device

  Code: WXYZ-1234

Waiting for the sign-in. Ctrl-C stops waiting.
example-chat is connected to Example Workspace.
```

Cloud's refusal stops a polled sign-in with its code and what to do next:
`state_expired` (a sign-in lasts 10 minutes), `state_reused`, `state_unknown`,
`connection_removed` (add it again), `access_denied`, `exchange_failed`, `account_changed`, or
`sign_in_not_yours` (only the person who started it completes it). When the time is up or you
press Ctrl-C, the connection stays as it was, and `cayu cloud connections authorize NAME`
starts again.

Only the waiting command completes such a sign-in, and starting one replaces any other still
waiting, so `--no-wait` refuses an app that `cayu cloud connectors` lists with
`"completion": "poll"` before starting anything (`sign_in_needs_wait`), and says to run the
same command without `--no-wait` or connect it in the portal. Where the catalog doesn't say, the
sign-in starts, and the command prints that instead of a link: `--json` carries neither the
link, the device code nor the state. A Cayu Cloud whose answer has no `completion` signs in through the loopback
port, as above.

A waiting command never prints or opens the sign-in's state, and `--json` doesn't carry it
either. The state leaves the command only through the start page, and only to a visit with the
start link's secret (`k`), which is shown only in your terminal; a visit without it gets "Not
this sign-in's link." and changes nothing, so finding the port is not enough. The first visit
with the secret is sent on to Slack's approval link with a one-time cookie for `127.0.0.1`, and
the command takes the sign-in back only from the browser carrying that cookie, refusing any
other (the wait goes on). A second visit with the secret means someone else has the link: if no
sign-in has come back yet, the command stops at once with `sign_in_link_reused` ("Another
browser opened this sign-in's link, so the command stopped. Nothing was connected. Run it
again."); if one already has, it can't be undone, and the command fails with
`sign_in_link_shared`, saying the connection may be connected to someone else's workspace and
to check it with `cayu cloud connections show NAME`, and remove it and connect again from a
computer only you use if it isn't yours.

With `--no-browser` (and over SSH) only you have the link. When the command opens the browser
itself, other users of a shared Linux host can read the browser command's arguments, as with
any command-line sign-in that opens one (`gh auth login`, `gcloud auth login`), and so the link.
On a shared host use `--no-browser`, or `--no-wait` and finish in the portal, where only your
own session completes it.

A binding names what its slot reaches of each kind of resource its app has, with `bind
--resource KIND=VALUE`, repeated. Cayu Cloud's catalog describes each app's kinds:
`cayu cloud connectors` lists them as each app's `resource_kinds`, with a title, the rule
and pattern for one, the most a binding names, examples, whether one is required and whether
"All" is a choice. Two kinds come with Cayu Cloud: a GitHub App's `repository`
(`repository=OWNER/NAME`, the same as `--repository`) and Slack's `channel`. A kind left out
grants none of it. `KIND=*`, given alone, names every resource of a kind, and only where the
catalog says the kind allows it; those two never take it, and a GitHub App binding names every
repository of an owner as `OWNER/*` instead. Binding the slot again replaces what it names.

The command sends `repository` and `channel` as `repositories` and `channels`, which every Cayu
Cloud that has those kinds takes. Any other kind it sends as `resources`, once it has read the
connection's entry in the catalog; `KIND=*` where the kind has no "All", or beside other
values, is refused first (`resource_all_not_allowed`), sending nothing. Cloud checks every
value against the kind's rule and limit, and refuses a kind the app doesn't have with
`resource_kind_unknown`. A Cayu Cloud whose catalog doesn't describe kinds, or that refuses
`resources`, predates resources of other kinds, and the command fails with
`resources_unavailable`; one from before channel claims refuses `channels`, and the command
fails with `channel_claims_unavailable`. `--repository` and `--resource repository=...` add to
one list.

A Slack binding claims the channels whose mentions of the app its Agent hears with `--resource
channel='#name'` or the channel's ID (in Slack, the channel's details show it); a Slack binding
that claims none hears no mentions, though its scopes still govern which Slack calls its Agent
makes. Within an Organization each channel belongs to one Agent's slot. Cloud checks each
channel with Slack: the app must be in it (`/invite` it first). For now only public channels are
claimed, and only by an admin's own binding, which is kept at once: Cloud refuses a private
channel, or `groups:read` in the binding's scopes, with `private_channels_held`
(`channel_private_unchecked` from a Cloud before that hold), and a binding that would wait for
an admin's approval with `channel_requests_held`, keeping nothing; leave the channels out to ask
for one that claims none, or ask an admin to bind the slot with them directly; the error names,
in words, the Organization and Cloud the command acted in, the Agent, slot and connection, and
every scope and resource asked for, for the admin to bind with `cayu cloud connections bind`.
Once Cloud takes them, a request keeps its channels as given, and Slack names them only as an
admin approves it. Unbinding the slot frees its channels.

```console
cayu cloud connections bind slack example-slack --application my-agent \
  --scope chat:write --scope channels:read \
  --resource channel='#support' --resource channel=C0123456789
```

A channel another Agent or slot of the Organization claims is refused with `channel_claimed`
(HTTP 409), whose message names the Agent and slot that hold it: unclaim it there first. Cloud's
other refusals say what to fix: `channel_not_found`, `channel_not_joined`, `channel_archived`,
`channel_private_unchecked`, `channel_private_shared`, `channel_refused_by_slack`,
`channel_invalid`, `channels_too_many` for more than 20, `channels_not_allowed` for a connection
that isn't Slack, `channels_unavailable` for an install that can't check channels,
`connection_scopes` and `connection_not_ready` for a connection that can't read channels,
`channels_unchecked` (HTTP 409) for a connection that stopped needing approval as you bound
(run it again), and `slack_unavailable` when Slack can't be reached.

`bound` and `requests` show what each binding names in a RESOURCES column, `KIND: values` for
each kind (a Slack binding's channels by name, a request's as asked for, unchecked). `--json` prints
Cloud's answer as it came, with `resources` beside `repositories` and `channels` from a Cloud
that has them.

`connections activity NAME` (developers and admins) lists the calls the Organization's Agents
made through the connection, newest first: the time, the Agent (its name, its id for one Cayu
Cloud no longer has, or `connection check` for a call a check made), the slot, the method and
path, the app's status or the code Cloud refused the call with, and how long it took; never
a query, body or credential. `--since` takes a duration back from now (`30m`, `24h`, `7d`) or a
time with its offset (`2026-11-19T09:00:00Z`); `--limit N` caps a page; Cloud decides both
when they are left out, and shows a value it refuses in its own words. When more follow the
command prints the `--cursor` and the
`--since` instant that read the page, which the next page needs so it reads the same window
(a relative `--since` would move with the clock). `--json` prints the JSON envelope, with Cloud's
`items`, `next_cursor`, `since`, `until` and `retention_days`. A Cayu Cloud from before paging
answers no `next_cursor`; `--cursor` then fails with `activity_paging_unavailable` instead of
printing the first page again. Cloud keeps each call for its install's retention,
30 days by default, and deletes older ones.

```console
cayu cloud connections activity warehouse --since 7d --limit 50
```

An install with connections turned off doesn't serve their routes, nor those of an Agent's
models. When `cayu cloud connectors`, `cayu cloud connections` or `cayu cloud gateway models
list|use|reset` gets a plain HTTP 404, it asks Cloud's `GET /v1/connections-status` whether
connections are on: when they are off, the command fails with `connections_disabled` and says "Connections are turned off in this Cayu
Cloud installation." A Cayu Cloud without that route is older; the command then fails with
`connections_unavailable` and says connections are turned off there or it predates them.

### People's own connections

A person's own connection is their own account on an app that takes one (`"personal":
true` in `cayu cloud connectors`, such as Snowflake with the person's own user and key pair).
Only they see it, and an Agent uses it only while they are the one asking. Any person of the
Organization connects theirs, one per app, and Cloud names it:

```console
cayu cloud connections connect snowflake --own --credential account=acme-xy12345 \
  --credential user=ADA --credential private_key=@~/.ssh/snowflake.p8
cayu cloud connections list --own
cayu cloud connections activity snowflake --own --since 7d
cayu cloud connections remove snowflake --own
```

`connect APP --own` takes the credential as `add` does and is checked as `add` is; for an
app that signs in it takes none, and the command opens the link and waits as `add` does
(`--no-wait`, `--port`, `--no-browser`, `--wait-seconds`), completing the sign-in as you. `--own`
on `list`, `authorize`, `activity` and `remove` reads, reconnects or removes your own connection,
named by its app (`/v1/me/connections`). Cloud refuses an app that takes no person's
own account (`connector_not_personal`), one an admin turned off (`connector_personal_off`), a
second own connection to the same app (`own_connection_exists`), and an API key
(`person_required`); `own_connection_missing` when you have none to read or remove. A Cayu
Cloud from before people's own connections answers these commands with a bare 404, which the
command reports as `own_connections_unavailable`.

A developer binds an Agent's slot to the asking person's own connection instead of a named one:

```console
cayu cloud connections bind warehouse --asker --connector snowflake --application my-agent
```

`--asker --connector APP` binds SLOT to each asking person's own connection to APP,
with `--scope` for fewer of its scopes; it takes no CONNECTION, `--repository` or `--resource`. `bound` shows
such a slot's connection as `each person's own snowflake`, and its `--json` item has `"owner":
"asker"` with `connection` null.

A call through such a slot uses the own connection of whoever is asking, and only while they
ask: when Cayu's server serves a request whose `X-Cayu-Identity` its `ProxyIdentityAuth`
verified (an Agent with sign-in on), the Agent forwards that identity, unchanged, on its calls to
Cloud's connection broker and on its connector package tool runs, and on nothing else. A
session's tool forwards it only when it names the person who started the session: someone
else approving, resuming or retrying it forwards nothing, so the call is refused rather than
run on their connection. It is never forwarded once the response is sent (nor from a
background task the response runs), nor from a worker, a schedule, a queued task or recovery,
and never logged. Cloud's router signs an identity for about two minutes from the request, and
nothing refreshes it: a tool call later in a longer turn, stream or WebSocket is refused with
`asker_expired`, and the person asks again. Cloud refuses a call it can't serve for the person asking with 403
and sends nothing, which a toolkit's tool answers as a tool error with Cloud's message and
these codes:

| Code | Why |
| --- | --- |
| `asker_required` | Nobody is asking: a schedule, a worker, a request without a signed-in person, or someone other than the session's person approving or resuming it |
| `asker_expired` | The person's identity is past its two minutes from their request (a long turn or stream); they ask again |
| `asker_invalid` | An identity Cloud didn't sign, or signed for another Agent |
| `asker_not_member` | The person is no longer in the Organization |
| `own_connection_missing` | The person hasn't connected their own account to the slot's app |
| `connector_personal_off` | An admin turned people's own connections to the app off |

`ConnectionCallError.code` carries the same codes (`cayu.connections.ASKER_REFUSALS`), and none
of them is `ambiguous`: Cloud sent nothing.

An admin turns people's own connections to an app off, and on again:

```console
cayu cloud connectors personal snowflake --off
cayu cloud connectors personal snowflake --on
```

Off, nobody adds or reconnects one, and calls through those there are get
`connector_personal_off`; each person can still remove theirs.

### Who may bind a connection

The admin who adds a connection chooses who may bind it to an Agent's slot. With `approval`,
Cayu Cloud's default, each developer's binding waits for an admin's approval; with `free`,
developers bind it directly, and only an admin chooses that (`binding_free_admin_only`). An
admin's own binding takes effect at once, and an Organization API key's binding always waits.
A connection added before this rule existed binds freely, as before.

```console
cayu cloud connections add github-app --name my-github-app --binding approval \
  --credential app_id=123456 --credential private_key=@~/.keys/my-github-app.pem
cayu cloud connections binding my-github-app free
cayu cloud connectors personal snowflake --asker-binding approval
```

`connections binding NAME free|approval` (admins) changes it later; bindings already waiting
keep waiting. `connectors personal APP --asker-binding free|approval` sets the same rule
for slots bound to people's own connections (`bind --asker`), alone or with `--on` or `--off`.
A provider account has no rule (`binding_not_applicable`).

A binding that waits binds nothing yet. Cloud answers it 202 with the request, and `bind`
prints that the slot isn't bound, the request id and how an admin decides it, then exits 3,
so a script never takes it for a binding. With `--json` the envelope's `result` is the request,
with `"status": "pending_approval"` and `"bound": false`. A binding bound at once exits 0 and
prints its envelope as before.

```console
$ cayu cloud connections bind github my-github-app --application my-agent --scope issues:write \
    --repository acme/widgets
Not bound yet: the binding of github to my-github-app waits for an admin's approval (request breq_...).
...
$ cayu cloud connections requests
$ cayu cloud connections approve breq_...
$ cayu cloud connections decline breq_...
```

`connections requests` lists the Organization's bindings that wait, newest first: each one's
request id, Agent, slot, connection (or `each person's own APP`), the scopes and
resources it would grant by kind, as asked for, unchecked (a RESOURCES column; `-` for none),
who asked (`an API key` for a key's;
members don't see who), when, and the earlier request it replaced. `--application AGENT` lists
one Agent's, `--state approved|declined|withdrawn|all` other states, and `--json` the envelope.

`approve REQUEST_ID` reads the request, shows its exact grant and asks; on yes it sends that
grant, and Cayu Cloud binds only it, checking the binding again (a GitHub App's repositories
with GitHub too). A request's resources are first reviewed as the service names them now
(`GET .../resources`): a Slack channel `#name (ID)`, private ones said to be, a repository as
asked for, another kind `name (id)`, with any asked for by another name. The approval shows and
sends exactly those: repositories and channels as `repositories` and `channels`, any other kind
as `resources`, and Cloud refuses one whose values aren't the request's
(`binding_request_changed`). A review that names no resources of a kind the request asks for
approves nothing (`resource_review_unavailable`: decline it, or review it in the portal).
`--yes` approves without asking, still sending the grant it read
and the resources as reviewed; without a terminal and without `--yes` the command approves
nothing (`confirmation_required`). A request that changed answers `binding_request_changed`; a
resource the service names otherwise by the time Cloud binds it (a channel's other name,
privacy or channel) answers `channel_changed_since_request` for a channel and
`resource_changed_since_request` for another kind, and the command prints Cloud's message, which
names them as the service does now, binds nothing and doesn't retry: run `approve` again to
review them. One already decided, withdrawn or replaced
by a newer request answers `binding_request_decided`; the command fails with exit status 2 in
each case and nothing is bound. `decline REQUEST_ID` leaves the slot as it was. Only an admin
signed in as a person decides: the command refuses an Organization API key with
`person_required` before it reads or shows anything, as Cloud does, and Cloud refuses a
developer with `admin_required`. A Cayu Cloud from before binding approvals answers
these commands with a bare 404, which the command reports as `binding_approvals_unavailable`,
and refuses `--binding` and `--asker-binding` (`binding_rules_unavailable`). A request without
resources approves as before on any Cayu Cloud. A Cayu Cloud from before `.../resources` reviews
a request's repositories as asked for and its channels through `GET .../channels`; one that
can't name its channels fails with `channel_review_unavailable`, approving nothing: approve it
in the portal.

### Connection slots

An Agent declares the connection slots it calls through, so the people binding its slots pick
from them instead of typing a name, with the connectors each one expects and the scopes its
calls need. A connector toolkit's tools declare theirs, so nothing more is written:

```python
app.register_agent(spec, tools=sap.tools(slot="erp"))
```

A slot called through a `ConnectionClient` directly is declared with `require_connection`,
which also gives a toolkit's slot a description or other connectors:

```python
app.require_connection("mailbox", connectors=("gmail",), scopes=("gmail.readonly",))
```

The Release publishes them when it registers, and `cayu cloud connections bound` shows the ones
nobody bound yet (see [An Agent's slots](#an-agents-slots)); with `--json` it answers them as
`declared` beside the bound slots (`items`), each with its `description`, `connectors`,
`scopes` and whether it is `bound`. A declaration only informs:
the binding's connection and scopes decide what calls through the slot may do, and a slot
nobody declared can still be bound.

`register_agent` declares the slots of every tool in `tools` and `proposal_tools`
(`Tool.connection_slots`). One slot from several tools takes their scopes together, the connectors
they all accept (none accepts any) and the description of the first tool registered with it;
tools whose connectors share none are refused, naming both, so such toolkits need slots of their
own. For a slot tools declare too, `require_connection`'s connectors and description win where it
gives them, and its scopes are added. A slot takes at most 16 connectors and 64 scopes (each 1 to
128 printable characters without spaces) and a description of one line of at most 200 characters;
an application declares at most 64 slots, from tools and declarations together, and a slot name is
declared once across connection and model slots. A declaration holds no credential, and one that
contains a secret is refused. The app manifest lists them as `connection_slots`.
`cayu check --json` reports them under the same name, as the registration sends them: an empty
list when the application declares none, and no field when it couldn't be loaded.

`settings` is a JSON object that belongs to the slot's connector, on a slot whose `connectors`
name exactly one:

```python
app.require_connection("feed", connectors=("example",), settings={"topics": ["orders"]})
```

Cayu carries it as given and doesn't read it; the connector says which keys it takes. Only
`require_connection` gives settings, also for a slot a toolkit's tools declare. A slot given none
has no `settings` field in the manifest or the registration. When Cayu Cloud refuses a slot's
settings, or is from before them, the Release registers without the slots that have settings,
never with their settings removed, logs which ones it left out and declares them again at its
next start.

### Connector package tools

A connector package can also define the Agent tools for its connectors, by toolset (`ramp`).
Cayu Cloud runs them on the slot's binding, so a new tool or a fix reaches Agents without a
`cayu` release. The application names the toolset:

```python
import cayu.connections as connections

app.register_agent(spec, tools=connections.tools("ramp"))
```

See [Connector package tools](connector-toolkits.md#connector-package-tools) for the slot,
writes and approval. In Cayu Cloud the Agent reads the toolset's catalog with its own
connections token. Locally, a process reads it as you, with the context `cayu cloud` commands
use, and runs each tool on the binding of the Agent the project's `cayu-cloud.toml` names
(`application`); every run is recorded as a local run by you. `cayu serve` prints which Cloud and
Agent its tools come from:

```console
Toolkits: ramp 0.1.0 from https://cloud.example.com, Agent example-agent
```

```console
cayu cloud connectors tools ramp
cayu cloud connectors tools ramp --json
cayu cloud connectors tools ramp --save
cayu cloud connections run-tool --application example-agent ramp ramp_list_bills \
  --arguments-file arguments.json
```

`connectors tools TOOLSET` prints the toolset's package and version, its connectors and default
slot, then each tool with its effect, the scopes it needs and its approval reason; `--json`
prints Cloud's whole catalog (`cayu.connector-tools/v1`). It refreshes the copy kept in your
cache directory. `--save` also writes it to the project as `.cayu/connector-tools/TOOLSET.json`,
so CI can load the tools without a credential: set `CAYU_CONNECTOR_TOOLS=snapshot` there to
read only the snapshot (then the cache) with no network. Tools loaded that way answer
`no_connection_client` when run; a signed-in process uses the snapshot only while Cloud is
unreachable, and its tools still run through Cloud. A toolset this Cloud doesn't offer is refused with
`connector_unavailable`.

`connections run-tool --application AGENT SLOT TOOL --arguments-file F` runs one tool, named as
its package names it, on the Agent's binding of SLOT with the JSON object in F, and prints
Cloud's answer: `result` (`content`, `structured`, `truncated`) or the tool's `error`. Developers
and admins can run them, as they can deploy code that makes the same calls. A refusal keeps its
code: `connection_unbound`, `connector_mismatch`, `tool_unavailable`, `scope_not_allowed`, and
`tool_changed` when the tool's effect, scopes or approval changed since the catalog was read.

### Model slots

Gateway model IDs use `author/model`. New Gateway projects default to
`openai/gpt-6-luna`, the default of the `primary` slot every preset declares. The coding
preset's reviewer uses that slot too, unless `REVIEWER_MODEL` in `agents/reviewer.py` names a
model of its own.

Upgrading the CLI leaves existing project files unchanged. Check any model IDs in
your code and `CAYU_MODEL` against the models your Organization approves.

An Agent declares the models it needs as named model slots, each with a default, and the
Organization chooses one of its approved models for each without a redeploy:

```python
app.require_model("primary", default="openai/gpt-6-luna", label="Primary model")
app.register_agent(support_spec, model_slot="primary")
```

```console
cayu cloud gateway models list --application my-agent
cayu cloud gateway models use anthropic/claude-opus-5-5 --application my-agent
cayu cloud gateway models reset --application my-agent
```

`gateway models list` prints each of the Agent's models by its name in the code (`NAME`), the
model new sessions use, whether it was `chosen`, is the code's `default` or has `none`, whether
the model is approved and whether the running Release declares it, then the approved models;
`--json` prints the JSON envelope, with Cloud's `source` (`bound`, `default` or `unbound`).
`gateway models use MODEL` chooses an approved model for new sessions and `gateway models reset`
goes back to the code's default, answering `{"application_id", "slot", "reset": true}`. Both
take `--slot NAME`, the model's name in the code. Without it they read the Agent's models first:
an Agent whose serving Release declares exactly one model changes that one, and one with several
or none fails with exit status 2, naming them and asking for `--slot`. When Cloud doesn't know
which Release serves the Agent, it lists only the models someone chose: `reset` then resets the
one it lists, and `use` needs `--slot`. When Cloud can't read the models (`models_unavailable`,
`models_unreadable`), `reset` fails with Cloud's reason and asks for `--slot`, which doesn't need
that read. An Agent that calls its own model
provider rather than the Gateway isn't gated by approvals: its models show `not gated` and the
approved models `not checked` (this needs a Cayu Cloud that reports the Agent's model provider;
an older one shows `unknown`). Below the approved models, a table shows what the Gateway serves
each approved or slot model with: its input and output token bounds, the wire APIs that serve it
and its features, read as the person signed in, with no Gateway key. Set an Agent's output
length within that bound. `--json` has them in `result.models` (`id`, `max_input_tokens`,
`max_output_tokens`, `wire_apis`, `features`, `reasoning_efforts`); `models` is null when Cayu
Cloud couldn't read the Gateway's catalog or the Agent uses its own provider, and absent from
a Cayu Cloud that doesn't serve model bounds yet, where the table says so. Developers choose the
models of Agents they can change; Cloud refuses a model that isn't approved
(`model_not_approved`). The Agent reads its chosen models in the background and resolves its slot
when a session starts, so a choice changes new sessions only; resumed sessions keep their model.
A slot nobody chose a model for uses its declared default. If the chosen model is later no longer approved, new sessions are refused rather than moved to
another model. Context compaction summarizes with the session's model too, unless the
application names another summary model or sets `ModelCompactor(pin_model=True)`.
`session.started` records the slot and where its model came from (`bound`,
`default`, or `unread` when the bindings could not be read since the process started).

`require_model(slot, *, default, label=None)` takes a model id as `default`, or None when the slot
needs a binding; an application declares at most 64 model slots. An agent naming a slot the
application doesn't declare is refused by `cayu check`, when the application registers and when a
session starts. A new session's model is, in order: a queued durable child's prepared model,
`RunRequest.target`, the agent's slot (its binding, else its default), then `AgentSpec.model`.
Nothing falls back to another model: a slot whose model isn't approved refuses new sessions with
`ModelSlotUnavailable` (`model_not_approved`), and one with neither binding nor default with
`model_slot_unbound`. A session whose model came from its slot keeps `{"slot", "source", "model"}`
in its runtime-owned `cayu:model_slot` metadata, and while its requests use that model the
Gateway provider sends the slot name for attribution only. Outside Cayu Cloud there is no
broker, so a slot uses its default, recorded as `default`.

### An Agent's slots

This is what `connections bound` prints. `connections bound --application AGENT` prints a
table of the Agent's bound slots (the connection, scopes and the resources of each by kind, such
as a GitHub App's repositories), the bindings that wait for an admin's approval, as "Waiting for an admin's approval
(not bound yet)" with each one's request, then the connection slots its serving Release
declares that nobody bound or asked to bind yet, with the connectors each expects and the
scopes it needs. A long list in a cell shows its first items
and how many more (`... (+7 more)`), and a long description is cut at about 60 characters.
`--json` prints the JSON envelope with Cloud's whole answer: `items`, `pending`, `declared` (`slot`,
`description`, `connectors`, `scopes`, `bound`) and `release_id`. Until this release the
command printed that envelope by default; scripts that read it pass `--json`. A Cayu Cloud
from before declared slots answers only `items`, and the command prints only the bound slots.
When Cloud doesn't know which Release serves the Agent (none runs, or it can't be read), its
`release_id` is null and the command says the declared slots aren't shown.

```console
$ cayu cloud connections bound --application example-agent
SLOT    CONNECTION   SCOPES        RESOURCES
github  example-app  issues:write  repository: acme/widgets, acme-labs/*

Declared by release dep_example1 but not bound:
SLOT       EXPECTS    NEEDS  DESCRIPTION
warehouse  snowflake  read   Sales figures
Bind one with `cayu cloud connections bind SLOT CONNECTION --application AGENT`.
```

## Retained runtime artifacts

Cloud retains the immutable runtime artifacts an Agent's Releases ran on. `runtimes list|status`
show them, for anyone who may see the Agent:

```console
cayu cloud runtimes list --application my-agent
cayu cloud runtimes status rta_123 --application my-agent
```

Cloud retires a runtime artifact when the last Release that runs it is destroyed, and deletes its
image 30 days later, unless a hold placed with an earlier CLI still keeps it. To keep a Release
you can still roll back to, don't destroy it. To destroy one and wait until it is gone, use
`cayu cloud deployment destroy DEPLOYMENT_ID --application my-agent --wait`
([Cancelling, resuming and destroying a release](#cancelling-resuming-and-destroying-a-release)).

## The install's operator

`cayu cloud` acts in the Organizations you belong to. What spans the install is its operator's,
who runs the install's own tool (`cayu-install`) with the install's cluster and cloud access:
approving access requests, creating and renaming Organizations, moving an Agent to another
Organization or importing another Organization's export, reading and correcting an Agent's
runtime record, listing Arena's case enrollments, Gateway usage across Organizations, confirming
that work blocking a lease or an archive has ended, and which revision of Cayu Cloud the install
runs. Cayu Cloud no longer serves these to the CLI.

## Agent settings

Managed settings change how an Agent runs without a new deploy. The Release gives
each setting its value, and a value set in Cloud (from the portal, the API or this
command) wins until it is unset. Each setting is in one of two namespaces:
`platform` settings are how Cloud runs the Agent, such as `web.sleep` or
`web.resources`; `agent` settings are the ones the Agent's own parts declare, and
Cloud knows them once the Release has started.

```console
cayu cloud settings list --application my-agent
cayu cloud settings set web.sleep=always_on --application my-agent
cayu cloud settings set web.sleep=3600 agent.reviewer.max_steps=60 --application my-agent
cayu cloud settings unset web.sleep --application my-agent
```

`--application`, here and in every `cayu cloud` command, takes the Agent's id or its
name. The id is the `application` slug in its `cayu-cloud.toml`, and Cloud gives it to the
Agent's processes as `CAYU_CLOUD_APPLICATION_ID`, so an app that shows the command to change
one of its settings can print `--application` with that value and the command works as
shown.

`list` shows each setting's effective value, its source (`release`, `cloud`, or
`organization_ceiling` where an Organization admin's ceiling is lower than the Agent's own) and
its status (`applied`, `applying`, `conflict` or `refused`). A value too long for the
table is shortened between items (`owner/a, ... (+38 more)`) and printed whole
below it. For an Agent setting it
also shows how many of the Agent's processes adopted it, and lists the reasons a
process refused one. Values Cloud keeps but can't apply to the selected Release, for
example a setting the Release no longer declares, are listed as conflicts. What Cloud says
about the Release that isn't a value, such as an Organization ceiling its Cayu can't hold (see
[Limits and ceilings](#limits-and-ceilings)), is listed under "Notes from Cayu Cloud".

`set` takes one or more `KEY=VALUE` assignments and sends them as one change: either
all of them apply or none does. A value is read as JSON when it parses as JSON and as
a string otherwise, so `60` is a number, `true` a boolean,
`'{"cpu_millis": 512, "memory_mb": 1024}'` an object and `always_on` a string; write
`'"60"'` to send the string `60`. A list or map setting (see
[managed settings](managed-settings.md#lists-and-maps)) takes its text:
`app.repositories=owner/a,owner/b` or `app.merge_modes=owner/a=approve`. When
Cloud's settings carry the descriptor's `format`, `set` also takes a JSON list or
object for one, and checks every item before it writes anything, naming any item
that doesn't fit. Otherwise the Agent refuses a bad value when it reads it, and
`list` shows the reason. The command reads the current settings first to
find each key's namespace and the revision to write against. A key that both
namespaces have needs a prefix, `platform:KEY` or `agent:KEY`, and a prefixed key is
sent as written, which also reaches an Agent setting before the Release has
published its settings.

Each change carries an operation id, which the output names. If the answer to a
change is lost, run the same command with `--operation-id ID`: Cloud answers a
repeated id with its first answer instead of changing anything again.

`unset KEY` clears the value set in Cloud, so the Release's value applies again. It
also clears a value listed as a conflict.

Cloud refuses a change, and changes nothing, when:

- someone else changed the Agent's settings after the command read them (`code`
  `settings_revision_conflict`, with the current `revision`). Check them with `list`
  and run the command again;
- a value isn't valid for its setting (`code` `invalid_setting`). `errors` lists each
  setting's `namespace`, `key`, `reason` and, when Cloud offers them, the `allowed`
  values;
- the setting needs an organization admin, such as `web.sleep=always_on` (`code`
  `organization_admin_required`, with the `key`).

Unlike the other `cayu cloud` commands, `settings` prints a table, and its errors go
to standard error. Add `--json` for the same JSON envelope the other commands print:
`result` is Cloud's settings document, and `set` and `unset` add the keys they
changed and, for `set`, the `operation_id`.

These commands need a Cayu Cloud release with the settings API; an older one answers
`settings_unsupported`.

## Sandboxes for an Agent's tools

Where the install runs a sandbox broker, Cloud gives the Agent's processes
`CAYU_CLOUD_API_URL`, `CAYU_CLOUD_APPLICATION_ID` and `CAYU_CLOUD_SANDBOX_TOKEN`.
The Agent has no cloud-provider permission of its own, so its tools run code in
a sandbox Cloud allocates, leases and destroys for it:
`BrokeredSandboxCodingEnvironmentFactory` in `cayu.sandbox_broker`
([coding in a sandbox brokered by Cayu Cloud](environment-factories.md#coding-in-a-sandbox-brokered-by-cayu-cloud)).
A project made with `cayu new --preset coding` selects it automatically when
those variables are set, and Docker when they aren't
([choosing a coding backend](environment-factories.md#choosing-a-coding-backend)).
Set `CAYU_CODING_BACKEND=cayu-cloud` on the Agent to make a missing sandbox
credential fail at startup instead.

Cloud limits how many sandboxes run at once, per Agent, per Organization and
optionally per install. `SandboxBrokerClient.capacity()` reads what is free
under each limit right now, from Cloud's `GET .../sandboxes/capacity`. A create
with `queue_seconds` waits in Cloud's queue instead of being refused, and
`SandboxBrokerClient.queue_position()` says where it stands. A create with
`keep_free` is admitted only if that many places stay free beside it, and is
refused with `SandboxPlacesKeptFreeError` otherwise. The coding factory
takes `queue_seconds` and `keep_free` as well and reports a waiting
session's queue position in its lifecycle progress events
([limits and capacity](environment-factories.md#coding-in-a-sandbox-brokered-by-cayu-cloud)).

A create with `memory_mib` asks for a sandbox with that much memory, up to the
`max_memory_mib` that `capacity()` reports. The coding factory and the
`cayu-cloud` coding backend's options take it as well. It needs a Cayu Cloud
that supports sandbox memory.

### Reading an Agent's sandboxes

`cayu cloud sandboxes` reads the sandboxes Cloud brokers for an Agent, with
the `cayu cloud login` (anyone who may see the Agent) or a context's API key
with the `read` scope. It changes nothing; only the Agent creates, renews and
destroys its sandboxes.

```sh
cayu cloud sandboxes list --application my-agent                 # newest first
cayu cloud sandboxes list --application my-agent --status ready --limit 200
cayu cloud sandboxes list --application my-agent --timing --since 2h
cayu cloud sandboxes list --application my-agent --window-start 2h --window-end 1h
cayu cloud sandboxes list --application my-agent --session ses_41  # one session's
cayu cloud sandboxes list --application my-agent --task task_7 --since 2h
cayu cloud sandboxes list --application my-agent --label mission=m-17 --label role=builder
cayu cloud sandboxes show --application my-agent sbx_7f2c...      # with its events
cayu cloud sandboxes archives --application my-agent             # copy-in archives kept
cayu cloud sandboxes logs --application my-agent sbx_7f2c...      # the broker's lines about it
cayu cloud sandboxes logs --application my-agent --event sandbox_egress_refused --since 1d
```

`list` starts with the Agent's capacity now (how many places are held under
its limit, and whether a create would wait or be refused) and shows each
sandbox's status, when its lease ends, why and when it ended, and the Release,
session and task it was created for. A sandbox that still holds a place for a
Release the Agent no longer selects is marked `*`: a redeploy's leftover keeps
its place until its lease runs out. `show` adds its audit events: who asked,
each command's program and outcome, renewals, egress hosts and its end. Both
print a table, or the JSON envelope with `--json`. A sandbox created by an
older Runtime, or without provenance, shows `-` for its Release, session and
task.

`show` reports timing for one sandbox. Use `list --timing` to include timing
totals across all matches. This reads event history even for matches beyond
`--limit`. Use filters to narrow the work. An ordinary list skips that scan.
For allocations overlapping a time range, give both `--window-start` and
`--window-end` instead of `--since`. This requests timing automatically and
includes earlier sandboxes still open at the start. The end is exclusive.
Older servers may lack this query, in which case the command refuses the
window. Missing transfer starts leave exact gaps unknown. A gap means no
recorded command or transfer and cannot prove safe disposal.

`--session`, `--task`, `--label KEY=VALUE` (repeat it; all must match) and
`--since` (`15m`, `2h`, `2d` or an ISO 8601 time) list only the sandboxes
created for that session or task, with those labels, or since then. Cloud
judges each filter, and its refusal is shown in its own words.
`--limit N` (50 by default) may be any positive number: the command follows
Cloud's pages, each the size Cloud gives, and says so when more remain. Cloud
filters and pages them, so finding one session's sandbox doesn't read the
Agent's whole history. Both commands also say what each sandbox did: how many
commands it ran, how many failed (a non-zero exit, a timeout or a command
Cloud couldn't run), how many were cancelled or still run, their run time
summed, and its file transfers in (archive uploads and staged copies in, with
their bytes and files) and out (archive downloads and staged copies out).
`list` ends with the same summed over every sandbox that matches, not only
the ones it shows. In `--json` that's each sandbox's `activity`, `totals`
(`{"sandboxes", "activity"}`) and the `filters` asked for. The filters and
the activity need a Cayu Cloud that supports sandbox filters. An older Cloud
would ignore the filters, so `list` refuses them there
(`sandbox_filters_unsupported`) instead of listing every sandbox; without
filters it lists as before and reports no activity. The commands need a Cayu
Cloud that lets the Agent's people read its sandboxes; an older one refuses
the login on these routes.

`archives` lists the copy-in archives Cloud keeps for the Agent. Once a staged
copy in is extracted, Cloud keeps its archive for a while, and the Agent's next
copy in of the same archive (same size and SHA-256) into any of its sandboxes
starts from it without an upload (the copy says `reused`). The command shows
each kept archive's id, status (`ready`, or `storing` while the broker writes
it), size, SHA-256, when it was kept, its last use and when it lapses, and the
install's setting (how long after the last use, how many per Agent, how big).
It never shows where an archive is stored, and it changes nothing: Cloud lets
archives lapse on its own, and nothing gives one up on request. It reads up to
`--limit` (default 50), newest first; `--cursor` starts from an earlier list's
`next_cursor`. It needs a Cayu Cloud that keeps copy-in archives; an older
one answers `sandbox_archives_unsupported`.

`logs` prints the sandbox broker's own lines: egress it refused and why,
preflights that failed, sandboxes that became ready, failed or were destroyed,
and commands it couldn't run. Each line shows its time, level, event, sandbox
and fields, such as `host=pypi.org reason=connect_failed status=502`. With a
sandbox id it reads that sandbox's lines over its life, oldest first, until 15
minutes after it was destroyed; without one, the Agent's newest lines from the
last 7 days. `--since`, `--until` (`15m`, `2h`, `2d` or an ISO 8601 time, at
most 7 days apart) and `--event` choose lines, `--limit` says how many
(Cloud decides when it is left out), and `--cursor` goes on from an earlier page's
`next_cursor` with the same `--until` and `--event`. When Cloud's read stops a
page short, the command reads on, for up to two minutes: up to `--limit` lines,
or without it until a page has lines. A value Cloud refuses is shown in its
own words. `--follow` keeps
printing new lines every two seconds until the read ends or Ctrl-C, then says
where to go on. Cloud keeps the lines credential-safe: it redacts URLs,
addresses and internal names, and never shows the broker's own task, worker
or MicroVM ids. An install that doesn't keep its broker's log where Cloud can
read it refuses the read (HTTP 503), and so does a Cloud that can't reach its
log store right now or runs no sandbox broker; an older Cloud answers that it
has no such sandbox.

Cloud also logs every create it refuses for a full limit, with the limit, how
many held a place and when the soonest lease runs out (`sandbox_quota_refused`
in its API log).

## Fixed process resources

`cpu_millis` and `memory_mb` at the top of `cayu-cloud.toml` apply to all Agent
processes. Optional overrides belong under `[web]`, `[worker]`, or each
`[[schedules]]` entry. For example:

```toml
[web]
command = "python -m agent.web"
port = 8000
cpu_millis = 4000
memory_mb = 8192

[worker]
command = "python -m agent.worker"
cpu_millis = 250
memory_mb = 512
```

Cloud rounds these to supported static process sizes. `4000`/`8192` becomes
4096 ECS CPU units (4 vCPU) / 8192 MiB; `1000`/`2048` becomes 1 vCPU / 2 GiB.
Memory can require rounding CPU up as well. Deployment creation rejects requests
above the environment's configured ceiling and names valid sizes.

A Python process runs the runtime's own work for all of its sessions on one CPU
core, however many vCPUs its task has, and past a few concurrent sessions each
of them slows down. So `cayu worker NAME` can start several worker processes.
Cloud doesn't pick how many; `cayu worker` does, from the first of these that
is set:

- `--processes N` (or `auto`) in the `[worker]` command;
- the `CAYU_WORKER_PROCESSES` environment variable (`N` or `auto`), in `[env]`
  or set on the Agent with `cayu cloud env set`;
- `NAME = N` (or `"auto"`) under `[tool.cayu.worker_processes]` in
  `pyproject.toml`;
- otherwise `auto`: one process per CPU the worker's container can use.

A worker run with `--until-idle` or `--reconcile-abandoned-after-seconds` starts
one process.

`cpu_millis` doesn't decide the `auto` count. `auto` counts the CPUs the
container can be scheduled on, lowered to a container CPU limit only when the
container has one. Depending on how the Cloud install runs the Agent, the
process size can be a share of a machine with more CPUs rather than a CPU limit
on the container, so the worker sees more CPUs than its `cpu_millis`: an Agent
with `cpu_millis = 1000` has started two worker processes. The worker prints the
count it starts ("Worker 'NAME' is starting 2 processes (one per CPU)") in its
logs. When the count matters, set it with one of the settings above rather than
through `cpu_millis`; `--processes 1` runs one.

Some workers need exactly one process: a worker whose entrypoint passes
`reconcile_abandoned_after_s` to `run_task_worker` exits at startup in more than
one. `cayu check --deploy` reports a `[worker]` command that wouldn't run such a
worker in one process as `WORKER_SINGLE_PROCESS_REQUIRED`, and treats `auto` as
several; see `cayu guide diagnostics#worker-single-process-required`. Pin it with
`cayu worker NAME --processes 1` in the `[worker]` command or `NAME = 1` under
`[tool.cayu.worker_processes]`.

The processes share the Agent's PostgreSQL database, whose claims keep them from
taking the same work. Sessions a web process runs itself are bound
the same way, so move them to the worker. See [one process is one CPU
core](project-workers.md#one-process-is-one-cpu-core); a worker logs a warning
when its process stays saturated.

The deploy result and `cayu cloud service status --application AGENT_SLUG` retain
`service.resources`, with requested millis/MiB and effective ECS CPU units/MiB for
each web, worker and schedule. Omitted overrides inherit the top-level values.
Sizing is fixed for a release. Existing manifests are honored on their next deploy,
so an Agent previously using the hardcoded 0.5 vCPU / 1 GiB may incur a higher
running cost; the 1000/2048 example approximately doubles its compute allocation.

Resource values at both the top level and per-process level, along with
`timeout_seconds`, `port`, and `idle_timeout_seconds`, must be TOML integers; quoted
numbers and floats are rejected rather than converted. Unknown keys in `[web]`,
`[worker]`, and `[[schedules]]` are rejected so a misspelled override cannot silently
fall back to the default; a schedule error names the schedule, or its position when
it has no name.

When a declared size is above the environment ceiling or the largest supported
size, Cloud returns HTTP 422 with `detail.code = "manifest_invalid"` and
`detail.valid_pairs`: one to three `{"cpu_millis": ..., "memory_mb": ...}` pairs in
manifest units, within the ceiling, that are accepted as written. The CLI prints
these as copyable values, for example:

```text
Cayu Cloud API returned HTTP 422: Agent resources exceed supported sizes. Valid manifest pairs: cpu_millis = 4000, memory_mb = 8192; cpu_millis = 4000, memory_mb = 9216; cpu_millis = 4000, memory_mb = 10240.
```

The CLI never prints Cloud's free-text `detail.message`. If a `manifest_invalid`
rejection carries no usable `valid_pairs` (for example from an older Cayu Cloud
release), it prints `Cayu Cloud rejected the manifest resources.` instead.

## Local file acknowledgements

Cayu Cloud's source admission blocks code that keeps durable application state in
local database files under `/data` (`durable_file_state_detected`). A cache or
rebuildable index that legitimately lives there can be acknowledged in
`cayu-cloud.toml`, which turns a matching finding into a reviewed warning:

```toml
[storage]
local_files = [
  { path = "/data/cache/*.sqlite", reason = "Rebuildable embedding cache" },
]
```

`[storage]` may contain only `local_files`, an array of at most 50 tables. Each entry
needs a `path` glob of 1-256 characters and a `reason` of 1-500 characters (both
measured after trimming whitespace); other keys are rejected. `cayu cloud deploy`
applies the same rules as Cloud and fails locally with `manifest_invalid` instead of
uploading a source that Cloud would reject with `storage_acknowledgement_invalid`.
The table is accepted in schema versions 1 and 2, because Cloud scans every uploaded
source. It is not sent in the deployment request: Cloud reads it from the uploaded
`cayu-cloud.toml`, which matches findings by source file, database file name, or the
runtime path under `/data`, and also uses it for the post-deploy `/data` audit shown
as `storage_audit` in `cayu cloud service status`.

Nonempty `local_files` acknowledgements must be in the deployment root's
`cayu-cloud.toml`. A custom `--manifest` path containing acknowledgements is rejected
with `manifest_invalid` before upload, for both local and repository sources. Move
the manifest to the root as a regular file and deploy without `--manifest`. Custom
manifests with no acknowledgements (including an empty `local_files` array) remain
supported.

## Compass

Compass watches how an Agent runs and where people step in, and proposes
findings: an agent change a Compound mission can make, or an autonomy grant. A
person accepts or dismisses each one; Compass changes nothing on the Agent by
itself. It judges every finding by the objectives the Agent's Release declares
under `[tool.cayu.improvement]`, so declare them first (`cayu guide
evals-production#objectives-for-compass`, checked with `cayu objectives
validate`). Cloud refuses an Agent whose Release declares none with
`no_objectives`.

```console
cayu cloud compass enroll my-agent --agent my-agent
cayu cloud compass verify my-agent --wait
cayu cloud compass show my-agent
cayu cloud compass pass my-agent --wait
cayu cloud compass findings list my-agent --status proposed --limit 20
cayu cloud compass findings list my-agent --status proposed --limit 20 --cursor CURSOR
cayu cloud compass findings list my-agent --summary
cayu cloud compass findings accept my-agent FINDING --note "Worth trying"
cayu cloud compass findings dismiss my-agent FINDING --note "Expected behavior"
cayu cloud compass findings dismiss my-agent --rule repeated_tool --note "Paging, not repeats"
cayu cloud compass findings sessions my-agent FINDING
cayu cloud compass grants propose my-agent FINDING
cayu cloud compass grants list my-agent --status proposed
cayu cloud compass grants approve my-agent PROPOSAL
cayu cloud compass passes list my-agent --all
cayu cloud compass missions my-agent
cayu cloud compass model-runs allow my-agent --fork-budget-usd 2.50 --total-budget-usd 20
cayu cloud compass probe plan my-agent --start 2026-12-01T00:00:00Z --end 2026-12-08T00:00:00Z
cayu cloud compass probe run my-agent SESSION --kind variant --cursor 12 \
  --instructions "Check the ledger before filing." --fixed-if "ledger" --wait
cayu cloud compass probe show my-agent PROBE
cayu cloud compass model-runs off my-agent --note "Done probing"
cayu cloud compass disable my-agent
```

The commands call Cloud's `/v1/compass/agents/...` routes, and its paged
`/v1/compass/findings` and `/v1/compass/passes`, with your `cayu cloud
login` (or the selected context's API key), and Cloud answers only for your
Organization's Agents. They need a developer or organization administrator; a
member is refused with `code` `developer_required`. They mirror Cloud's operator
`compass` commands, except that waits take `--poll-seconds` and
`--wait-seconds` like the rest of `cayu cloud`.

- **A finding's sessions.** A finding cites at most 10 sessions. `findings show`
  says how many it cites of how many (`sessions_cited`, from `session_count`), and
  `first_seen_at`/`last_seen_at` with `last_seen_release_id` show whether it still
  happens. `findings sessions` lists every session behind it across every pass,
  latest first, with when each last showed it and its Release; `--limit N` keeps the
  latest N. A Cloud or Compass from before this answers
  `finding_sessions_unavailable`.
- **Enrolling.** `--agent` names a Cayu agent inside the Agent that Compass
  watches; the Agent must register it, or it won't start with Compass's fork
  controller. Repeat it to watch several. Each `enroll` sets the whole
  enrollment: options left out (`--max-forks`, `--min-runs`, `--lookback-days`,
  and `--mission-budget-usd`) use defaults where available. The mission amount is the highest
  stop limit Compass can request for one [mission](#compound-missions). Set `--monthly-budget-usd`
  to at least one mission's budget. Compass checks whether another mission budget fits
  this calendar month. `compass show` prints the settings. An agent
  left out is no longer watched. `--release` picks the Release whose objectives judge
  findings (the selected one by default), and `--api-path /cayu/api` is for an
  Agent that mounts Cayu with `mount_cayu` instead of running `cayu serve`.
- **No model runs.** An enrollment lets Compass read the Agent's sessions and
  prepare findings and missions, never run the model: a person starts a fork
  that runs the model, and `enroll` has no option for it. An enrollment saved
  before may still show `allow_model_runs` and its fork budget in `show` and
  `agents` until it is saved again; the commands print what Cloud answers.
- **The Organization's ceiling.** An admin of the Organization may set a
  ceiling for an enrollment's mission budget
  ([Limits and ceilings](#limits-and-ceilings)). `--mission-budget-usd` above
  it is refused with `over_organization_ceiling`, whose message names the
  ceiling and who can raise it; left out, Cloud decides the mission budget
  within the ceiling.
- **Idempotency.** `enroll`, `verify`, `pass`, `findings accept`,
  `findings dismiss`, the `grants` decisions and `probe plan|run` take `--idempotency-key`. Without one the command chooses a
  key and prints it as `idempotency_key`, on an error too, so a write whose
  answer was lost (`compass_outcome_unknown`) can be repeated with it.
- **Jobs.** `verify` and `pass` print the first job Compass queued, with one per
  watched agent in `jobs`; `--agent` queues only that agent's. With `--wait`
  they wait until every job succeeds or fails, retrying brief API outages, and
  exit `2` with `wait_timeout` and a `compass job` command once
  `--wait-seconds` pass. A job that failed fails the command too: it exits `2`
  with `compass_job_failed`, a message naming each failed job, its agent and
  Compass's error, and every finished job in `jobs`.
- **Reading findings.** `findings list` prints a table (`--json` prints the
  JSON envelope) of the findings, strongest first. `--agent NAME`, `--rule`,
  `--dimension`, `--min-score N` and `--tool NAME` narrow them, and
  `--limit N` keeps the N strongest (correctness, then cost, time and
  attention; the highest score first). A finding's tool is the tool its
  ledger row is about: its calls, or the approval gate on it. `--summary`
  counts the matching findings by rule and tool, with how many of each are
  proposed, accepted and dismissed. Cloud filters the findings when it can; a
  Cloud release from before that answers every finding, and the CLI filters
  them itself.
- **Paging findings.** Narrowed by no more than `--status` and `--kind`
  (`agent_change`, `autonomy_grant` or `platform_issue`), `--limit N` reads
  Cloud's paged listing: the same N strongest, with `total` and a
  `next_cursor`. The table ends with "More findings follow: pass --cursor
  CURSOR"; pass it with the same options for the next N. `--cursor` without
  `--limit` lists every finding after it. Cloud pages findings by status and
  kind only, so `--cursor` and `--kind` can't be combined with `--agent`,
  `--rule`, `--dimension`, `--min-score` or `--tool`, nor `--cursor` with
  `--summary`; with those filters `--limit N` keeps the N strongest that match,
  with no cursor. A Cloud release from before paged findings carried their
  `score` leaves the SCORE column `-` for them. Without `--limit`, `--cursor` or `--kind` the command
  reads the Agent's findings as before. A cursor Cloud doesn't recognize is
  refused with `invalid_cursor`, and a Cloud release from before paging answers
  `compass_paging_unavailable` to `--cursor` and `--kind` (a plain `--limit`
  still works there).
- **Passes.** `compass show` gives an Agent's recent passes; `passes list`
  lists every one, newest first: when it ran, its window, the sessions it read,
  the findings it proposed and left waiting, and the mission it made ready or
  why it made none. `--limit N` lists N (20 by default), `--cursor` goes on
  from an earlier listing's `next_cursor`, and `--all` follows the cursors to
  the oldest pass. The table ends with how many it shows of Cloud's `total`
  ("20 of 57 passes."), which `--json` prints as `total`; a Cloud release from
  before it counted passes sends none, and `total` is null. `--json` prints the
  JSON envelope. A Cloud release from before paging answers
  `compass_paging_unavailable`.
- **Dismissing findings in bulk.** `findings dismiss AGENT --rule RULE --note
  TEXT` dismisses every proposed finding of the rule, narrowed by the same
  options as `findings list`. It shows what it will dismiss and asks first;
  `--yes` skips the question, and without a terminal it refuses with
  `confirmation_required` unless `--yes` is given. Accepted and already
  dismissed findings are left as they are, so repeating it dismisses nothing
  more, and it reports how many it dismissed and how many it skipped. It
  sends the findings in one request, or in smaller parts when Cloud refuses
  that many at once, all under one idempotency key, from which
  Cloud derives one key per finding; a Cloud release without the bulk route
  gets them one at a time, and the command says so. If it stops partway, the
  error says how many it dismissed; repeating it with the same
  `--idempotency-key` dismisses the rest. `findings list` and `findings
  dismiss` print text; pass `--json` for the JSON envelope with
  `idempotency_key`.
- **Grant proposals.** An accepted `autonomy_grant` finding says people approve
  every call of one gated tool as proposed. `grants propose AGENT FINDING` asks
  Compass to turn it into a grant proposal; `--sample-rate-bps`, `--scope
  workspace|session`, `--expires-in-seconds` (or `--no-expiry`) and
  `--revoke-threshold` set its terms, and each one left out takes Compass's
  default. `grants approve` or `grants reject --note TEXT` decides a proposed
  one. Compass gives no grant itself: an approved proposal carries
  `grant_request`, the terms the Agent's owner approves the tool's next pending
  call with (`cayu inbox approve --remember`). Compass's next pass then marks
  the proposal `live`, and each later pass checks the grant's sampled reviews.
  When too many are corrected the proposal turns `revoke_recommended`, and
  `grants revoked` (after `cayu grants revoke` on the Agent) or `grants keep
  --note TEXT` records what the owner did. `grants list` lists the Agent's
  proposals, newest first, narrowed by `--status` (repeatable) and `--agent`;
  `grants show AGENT PROPOSAL` or `grants show AGENT --finding FINDING` reads
  one. A decision on a proposal that is no longer in the status it needs is
  refused with `proposal_changed` and the proposal's `status` as it is now. A
  Compass from before grant proposals answers `compass_revision_unsupported`,
  and a Cloud release from before them `compass_grants_unavailable`.
- **Model runs.** An enrollment never lets Compass run the model, and a probe
  does, so a developer or admin signed in with `cayu cloud login` allows it on
  one Agent as its own action: `model-runs allow AGENT --fork-budget-usd AMOUNT
  --total-budget-usd AMOUNT` sets the most one fork may spend and the most all
  of Compass's forks may spend together (US dollars, the fork's at most the
  total), and `--expires-in-hours N` how long it lasts, a whole number of hours
  above 0 that is sent only when given: left out, Cloud decides how long the
  allowance lasts. The CLI checks that each value is positive and that the fork
  budget is not above the total; Cloud checks its own limits, and when its
  validation refuses a value the CLI shows Cloud's own words and the fields it
  names.
  Allowing again replaces the allowance that is
  on. It ends on its own at its expiry or once its probes have spent the total,
  and `model-runs off AGENT [--note TEXT]` ends it now; with none on, nothing
  changes. Allowing and turning off each restart the Agent's live service once,
  and the Cayu runtime holds the caps that are set inside the Agent before
  every model step. `model-runs show AGENT` prints the allowance on now (`model_runs`, null
  when none is) and every allowance, newest first (`history`), with who allowed
  it, when it expires, what its probes spent as Cloud last read it
  (`spent_usd`), and how it ended (`end_reason`: `turned_off`, `expired`,
  `total_spent`, `replaced` or `enrollment_ended`). An API key may read the
  allowances but not change them.
  Each cap is optional to the CLI: a cap left out is not sent, never sent as
  zero, and the fork cap is compared with the total only when both are given.
  Without `--fork-budget-usd` no fork has a cap of its own, and without
  `--total-budget-usd` nothing caps all of them together; Cloud refuses a
  combination it doesn't take. `--reservation-input-tokens N` and
  `--reservation-output-tokens N` are the most tokens one model step of a fork
  may use, which the caps reserve before each step. Give them when Cloud can't
  read the Agent's models' limits; otherwise Cloud takes them from the models.
- **Probes.** A probe investigates one step of a session, or reruns it with a
  change in trials beside a control arm, in forks of the session. Every probe
  command needs a developer or admin signed in as a person: Cloud names that
  person to Compass as who started the probe, and refuses an API key or an
  Agent's credentials with `person_required`. `probe plan AGENT --start TIME
  --end TIME [--limit N]` ranks the steps in the window worth probing, with a
  suggested kind and question for each, and spends nothing. `probe run AGENT
  SESSION --kind investigation|variant` starts one, and needs model runs
  allowed on the Agent; it takes the options of Compass's own `compass probe
  run`: `--cursor` (the step's checkpoint, needed for a variant), `--question`
  (needed for an investigation), `--instructions`, `--model`, `--fact` and
  `--host-tool` (each repeatable), `--trials` (a variant's trials in each arm), one of `--fixed-if`, `--fixed-unless`, `--kept-if` and
  `--kept-unless` (the last two make it a guard), `--role failure|guard`,
  `--finish`, `--answer-format` and `--attach-to FINDING`, which attaches the
  probe to that finding once it has run. Both take `--agent NAME` for an
  enrollment that watches several agents (refused with `agent_required`
  without it). Compass plans and runs as a job (kind `probe_plan` or `probe`):
  both print Cloud's answer, the watched `agent` and the queued `job`, which
  `compass job AGENT JOB_ID` reads later. With `--wait` they follow the job, as
  `verify --wait` does (`--poll-seconds`, `--wait-seconds`, 30 minutes by
  default), and print the job's `result` once it succeeds: the plan's
  `checkpoints`, or the `probe` (with `attached` and `attach_refused` for
  `--attach-to`), with `agent` and `job_id` beside it. A job that fails exits
  `2` with `compass_job_failed`, Compass's error in the message, its
  `error_code` (such as `model_runs_not_allowed`, `model_unpriced` or
  `not_forkable`, when Compass's check before the first fork says no) and the
  job in `job`; one that outlasts the wait exits `2` with `wait_timeout`.
  `probe show AGENT PROBE` reads one probe, or one trial by its fork id: its
  state and result, who started it, what it cost, and each arm's trials for a
  variant; an id Compass doesn't know is `compass_probe_not_found`. Scheduled
  passes and missions never start a probe.
- **Missions.** `missions` lists the Compound missions Compass made ready and
  why Cloud starts none now, if it doesn't. Cloud starts them on its own, and
  each waits for a person to approve its plan before it spends anything.
- **While continuous improvement is off.** Turning the feature off pauses the
  Organization's Compass and its enrollments ([Built-in features](#built-in-features)).
  Cloud then refuses every Compass call, enrolling included, with `compass_paused`;
  an enrollment can still be disabled. `agents` and `show` answer from Cloud's own
  records, with `compass_error` `paused` and each enrollment's `paused` (`reason`,
  `feature`, `changed_by`, `changed_at`), which the JSON on standard output keeps as
  Cloud gives them. The commands also say on standard error, in plain words, that
  Compass is paused because the feature is off, since when each enrollment is
  paused, and that it comes back as it was when an Organization admin runs `cayu
  cloud features enable improvement` (with `--level LEVEL` for an enrollment paused
  because the feature is at a level without Compass), printed with the same
  `--context` and `--organization` the command was given (never `--api-key-file`:
  only a signed-in Organization admin changes a feature). A `compass_paused` refusal
  of a command given either of them names that command too. A Cayu
  Cloud older than pausing sends neither field, and the commands print what they
  printed before.

A refusal exits `2` with Cloud's `code` and message, for example
`no_objectives`, `invalid_settings`, `not_enrolled`, `fork_controller_conflict`,
`fork_budget_above_total`, `service_busy`, `invalid_probe_request`,
`enrollment_incomplete` (repeat the same enroll, or disable), `agents_required`,
`agent_not_watched`, `no_alias_keyring`, `compass_disabled`, `compass_paused` or
`compass_unavailable`.
Compass's own refusal of a request it couldn't take comes as `compass_refused`, with Cloud's
message saying what to check.
`verify` or `pass` on a disabled enrollment is refused with `disabled`: the message says the
enrollment is disabled and that `cayu cloud compass enroll AGENT --agent NAME` enables it again,
since enrolling a disabled Agent makes a new enrollment.
`model-runs` and `probe` say these refusals in their own words, keeping the `code`:
`person_required` (sign in with `cayu cloud login`; an API key can't),
`developer_required` (a member can't), `compass_not_enrolled` (enroll the Agent before
allowing model runs), `model_runs_not_allowed` (no allowance is on: the message gives the
`model-runs allow` and `model-runs show` commands, and `compass verify AGENT --wait` for one
Compass hasn't seen yet), `model_unpriced` and `not_forkable` (the Agent says the agent can't
be forked, with Cloud's reason), `cost_budget_unpriced` (the enrollment caps its cost in a way
Compass on Cloud can't price), `disabled` (enroll the Agent again), `invalid_request` (Compass
can't run the probe as asked, with Cloud's reason), `probes_unsupported` (the Organization's
Compass is too old to run probes) and `agent_required`. A Cloud release from before model runs
answers `model-runs` with `compass_model_runs_unavailable`, and a bare 404 on `probe plan|run`
says the Agent may be missing or not enrolled, or the Cloud may have no probes yet.

### While Compass or Compound starts

Compass and Compound are Agents themselves, so either may be asleep when a command needs it.
Cloud wakes it, and when it isn't up within the time Cloud holds a request, Cloud answers `503`
`compass_unavailable` or `compound_unavailable` with `Retry-After`, without having sent the
request on. The `cayu cloud compass` and `cayu cloud compound` commands then wait and send the
same request again, saying once on standard error that the product is starting; the JSON on
standard output is the command's answer as usual. Each wait is Cloud's `Retry-After`, at most 30
seconds, and the command stops sending after 2 minutes from its first send, or sooner when its
own wait (`--wait-seconds`) ends first. If the product still isn't up it exits `2` with the same
`code` and a message saying how long it waited; run it again a minute later.

Only reads and writes sent under an idempotency key are sent again, since sending a write again
under its key acts once, finishing whatever the first attempt began. Writes without a key
(`compass disable`, `compound stop`, `compound changes reject` and `compound evaluation set`)
are never sent again by themselves: they report Cloud's answer, and you run them again once the
product is up. Any other `503`, and the same codes without `Retry-After` (the product is off,
failed or not set up), fail at once as before.

Cloud may hold a read for up to a minute while it wakes the product before it answers, so a read
of Compass or Compound waits 60 seconds for Cloud's answer; every other request keeps the
default 30-second timeout, which covers how long Cloud holds a write. A read that still gets no
answer (it timed out, `read_timeout`, or the connection dropped while Cloud held it) counts as
finding the product starting: it is sent again within the same 2 minutes, and if no answer
comes the command exits `2` with category `agent_starting`, the product's `code`, and
`transport_error` and `request` saying how the read failed. A command that keeps polling
(`compound watch`, a Compass command with `--wait`) rides that out as it rides out Cloud being
briefly unavailable, and polls again until its own wait ends. A write that gets no answer is never
sent again, since what it did is unknown; it exits with `api_unavailable`. A `--timeout-seconds`
you give bounds every request, these reads included; below 60 a read can give up before Cloud
answers, and the message says so.

## Compound missions

A Compound mission improves one of an Agent's Releases against the Release's own evals and
objectives. It waits for a person to approve its plan before it spends anything, asks a
person when it needs an answer, and keeps changes a person approves or rejects. Compass
starts missions on its own ([Missions](#compass)); `cayu cloud compound` starts and runs
them from the CLI, with a developer or Organization administrator's login.

```console
cayu cloud compound readiness --application my-agent
cayu cloud compound start --application my-agent --brief brief.json --budget budget.json
cayu cloud compound status MISSION_ID
cayu cloud compound at-a-glance --application my-agent
cayu cloud compound obstacles --application my-agent --since 7d
cayu cloud compound production-results --application my-agent
cayu cloud compound approve-plan MISSION_ID --plan PLAN_FINGERPRINT
cayu cloud compound watch MISSION_ID
cayu cloud compound requests list MISSION_ID
cayu cloud compound requests answer MISSION_ID REQUEST_ID --message "Only EU customers."
cayu cloud compound changes list MISSION_ID
cayu cloud compound changes show MISSION_ID CHANGE_ID
cayu cloud compound changes approve MISSION_ID CHANGE_ID
cayu cloud compound changes pull MISSION_ID CHANGE_ID
```

- **Before starting.** `readiness` says whether a mission can start on the Agent's selected
  Release: the eval targets it declares, whether the host pauses for plan approval, the
  install's default spend limits and what would refuse a start. `evaluation show` and
  `evaluation set --setting NAME=VALUE` (repeated; none clears them) read and replace the
  plain-text settings every mission on the Agent gives its evaluation, so never a secret.
- **Starting.** `start` takes the brief as a JSON file and, with `--budget`, the mission's
  resources merged over the install's defaults (`max_cost_microunits`, `max_total_tokens`,
  `max_wall_seconds`; at least one stays). New work stops at the mission's cost limit.
  The final cost can be higher. A fresh baseline is charged
  separately and evaluations and model calls in progress can still add charges. A missing
  bill when the final record is written can leave the total permanently unknown.
  `--release` picks another Release than the
  selected one, `--eval-target` one of several declared targets, and
  `--acceptance-dimension correctness|cost|time|attention` what it improves. A start whose
  answer was lost is refused with `start_outcome_unknown` on a later try; `--adopt
  MISSION_ID` takes over the mission it submitted.
- **The brief.** A brief is a JSON object with a non-empty `title` and `requirements`, a list
  of one or more requirements, each an object with a `kind` and a non-empty `text`:

  ```json
  {
    "title": "Fewer manual accruals",
    "requirements": [
      {"kind": "improvement", "text": "Reverse last month's accruals before posting."}
    ]
  }
  ```

  A requirement's `kind` is `improvement`, judged by the Release's existing evals and its
  objectives, or `must_do`, which cites confirmed Arena case ids in `evidence.cases` (check
  `readiness` for `must_do_requirements` and `mission_coverage`; declared-only missions run only
  the Release's own tests). A requirement may also name its `source`, `evidence` and `finding`; one
  without a `source` is recorded as the starting person's. `agent_id`, the agent the brief is
  for, is the Agent's id when left out, and `schema_version` is 1, as the web app writes a
  brief; the CLI sends everything else as written. Instead of a file, `--title TEXT` with
  `--requirement TEXT` (repeated) writes a brief of improvements. The CLI refuses, before
  sending anything, a brief that isn't an object, has no `title` or `requirements`, or has a
  requirement that isn't an object, lacks a `kind` or `text`, or is a `must_do` without
  `evidence.cases`, naming the field (`invalid_input`). A `kind` it doesn't know is sent as
  written with a warning on standard error and in the answer's `warnings`, since Compound
  decides its kinds.
- **The budget.** Where the install sets no default spend limit (`readiness` shows every limit
  in `default_budget` null), a start needs `--budget` naming at least one of
  `max_cost_microunits`, `max_total_tokens` and `max_wall_seconds`, or `--unbounded` where
  `readiness` shows `allow_unbounded` true; otherwise it is refused with `budget_unbounded`.
- **Running.** `status` shows the mission and, while it waits for approval, the plan a
  person approves (`compound.approval.plan`, with its `plan_fingerprint`); `approve-plan
  --plan FINGERPRINT` approves that plan, and another fingerprint is refused with
  `plan_mismatch`. `watch` waits, saying on standard error what the mission is doing, until it needs
  a person (an open request, an unreviewed change, a pause or a root that keeps failing, below),
  or with `--until completed` until it ends; it rides out brief API outages and exits `2` with `wait_timeout` at
  `--wait-seconds` (6 hours by default), and running it again keeps waiting. `steer` sends a
  directive, `pause` and `resume` take an optional `--reason`, and `stop` ends the mission
  for good. `requests list` and `requests answer` read and answer what it asks; `--message`
  or `--message-file` gives the text.
- **Confirming a candidate count.** When Cloud reports confirmed-case capacity, `status`
  shows the candidate limit, candidates remaining and whether approval is pending on
  standard error. While approval is pending, the limit is the requested maximum.
  If you requested five and three remain, add `--confirmed-case-candidate-limit 3` to
  `approve-plan` to confirm the three you saw. If fewer fit, Cloud refuses with
  `confirmed_case_count_changed`. Check `status` again and approve only if you accept
  the new count. If no count is available, check again before approving. Omitting the
  option lets Cloud approve a lower count. After approval the CLI prints the approved
  limit on standard error when Cloud reports it.
- **Every mission at a glance.** `at-a-glance` lists the Organization's missions, newest
  first, or with `--application` one Agent's, each with the numbers Cayu Cloud's pages show
  for it: where it stands, the changes it kept and those waiting for a review, what its
  evaluations cost, and its seed's and current head's eval score (`seed_validation`,
  `current_head_validation`), each null where Compound doesn't say. A Cloud without this
  route answers `404`, which exits `2` like any other refusal.
- **What got in the way.** `obstacles` lists what got in the way of the Organization's
  missions, grouped by kind, component and error class, the one met last first. Each row says
  how often it was met and in how many missions, the time and evaluation cost it took (`-`
  where unknown), how often the work went on after it, did not or is undecided, and when it
  was last met. `REPORTED BY` (`reported_by`) is `code` for what the service itself recorded
  and `root` for what the mission's own root agent reported, and is blank when Cloud doesn't
  say. `--application` and `--mission MISSION_ID` narrow it, and `--since` and
  `--until` keep what was met from one time up to, not including, another: each a span back
  from now (`90m`, `12h`, `2d`) or an ISO 8601 time, in local time without an offset. Without
  `--limit` it lists every one; with it, `--cursor` goes on from `next_cursor` with the same
  options. Give the window as times when paging, since a span moves with the clock: when more
  follow, the table's last line gives the times to pass, and `--json` has the same ones in
  `window` (`since` and `until`, whichever were given) beside `result`. The table also says how
  many groups Cloud left out of this page because they name a mission it doesn't show in that
  scope (`withheld`), which `total` still counts, and which missions' records could not be
  read (`unread_missions`). `--json` prints the JSON document, with each group's missions and
  `cost_microunits` in millionths of a US dollar. A Compound from before obstacles were
  recorded is refused with `compound_obstacles_unsupported`, and a Cloud without this route
  with the category `compound_obstacles_unavailable`.
- **What production measured.** After a change is promoted, Compass compares its Release with
  the one before it on the Agent's real work. `production-results` lists what it measured for
  the Organization, the latest check first; `--application` and `--mission MISSION_ID` narrow
  it. There is one item for each check of a Release, each with `application_id`,
  `mission_id`, `change_id`, `release_id`, `filed_at` (when it was first filed) and `result`:
  the measurement as Compass filed it, with its `verdict` (`holds`, `rollback_recommended`,
  `inconclusive` or `insufficient_data`), the `target` it was judged on and `checked_at`. An
  empty list means Cloud has kept none yet. It reads Cloud's own records, so it doesn't wait
  for a sleeping Compound. A mission Cloud has no record of is refused with
  `compound_record_not_found`, and a Cloud without this route with the category
  `compound_production_results_unavailable`.
- **A failing root.** A running mission whose root's turns fail (its model calls never
  complete, its provider refuses them, or a limit stops a turn before its first step) stays
  `running` and tries again after a backoff. Its `hosted.root_failure` says why: the last
  turn's `error`, `consecutive_failures` since the last turn that succeeded, `failed_at`,
  `next_attempt_at`, and for a provider protocol error its `provider_protocol_reason` and
  `provider_protocol_stage`; it is null while turns succeed and for a mission that isn't
  running. `status` prints the mission's JSON as it is and names a failing root on standard
  error. `watch` says on standard error when the root starts failing and when it works again,
  and reports new guidance on standard error when it changes. With `--until waiting` it
  returns for three consecutive root failures, a closed reply window or a stalled check
  that needs attention. A scheduled retry alone keeps it watching. With `--until completed`
  it keeps polling until the mission ends, even when replies are closed. Its answer's `root_failing` is true when it returned with the root failing that
  long, whatever else the mission waits on, so a script can tell it from a request or a
  change waiting for review.
- **When a mission's evaluations fail.** A mission scores each candidate with Cayu Cloud
  evaluations of the Release it improves. When it makes no progress, `status MISSION_ID` gives
  its evaluation counts, and `requests list MISSION_ID` what it asks; their `evidence_refs` are
  Compound's own receipt ids, which `eval runs show` doesn't take. The status's
  `commands.evaluations` is the next step, `cayu cloud eval runs list --application AGENT
  --release RELEASE`: the Release's evaluations, newest first, each with its status, trials and
  runner exits. The mission's own are those with an `arena` runner created since its
  `created_at`; `cayu cloud eval runs show --application AGENT EVALUATION_ID` shows one. Cloud
  doesn't record which mission submitted an evaluation, so two missions open on the same
  Release can't be told apart this way.
- **Reviewing.** `candidates list|show` and `decisions` read what it tried and why it kept
  or dropped each. `changes list|show` reads the changes it kept; `changes approve` makes a
  candidate Release of one, promotable for `--expires-in-seconds` (7 days by default) with
  `cayu cloud deployment promote`, and `changes reject --reason TEXT` turns it down.
- **Taking a change into your source.** A kept change lives in Cayu Cloud until it reaches
  the Agent's source, and the next `cayu cloud deploy` from a checkout without it drops it;
  once the change is promoted, Cloud refuses that deploy until the change is in the source or
  a person drops it on purpose ([A deploy that would drop a promoted Compound
  change](#a-deploy-that-would-drop-a-promoted-compound-change)).
  `changes pull` records it in the git repository of the project directory (`--path`, `.` by
  default, as `cayu cloud deploy` takes it) as one commit on a new branch, `compound/` and the
  change id's first 12 characters unless `--branch NAME` says otherwise. The commit's parent
  is the commit you have checked out (`base_commit` in the answer), and the change is applied
  to the files as that commit holds them, so uncommitted work doesn't matter. The pull writes
  git objects and that branch and nothing else: your files, the index and the current branch
  stay as they are, nothing is checked out, and no git hook runs. The branch holds a change
  nobody has reviewed in this repository: review it before checking it out, merging or
  pushing it, as with any branch you didn't write. The answer lists the commands for that
  (`git log -p -1 BRANCH`, then `git merge BRANCH`, then `git push`). The commit is authored by
  your git identity (`git config user.name` and `user.email`; without one the pull is refused
  with `git_identity_missing` rather than guessed), and its message names the mission, the
  change, the Release it was evaluated against, the brief's title and the receipts acceptance
  rests on. It doesn't push, deploy or change anything in Cloud.

  A change is pulled while it is pending, approving or approved; a rejected one is refused
  (`change_not_pullable`). The checked-out commit must be at the source the change was made
  against: every hunk of Cloud's diff applies at its exact lines, and one that ends the
  change's file must end the commit's file too, or no branch is made
  (`change_does_not_apply`, naming each file and the evaluated Release). A commit that already
  has the change answers `already_present` and makes no branch; a file that fits the change
  both before and after it (it already has the line the change adds, say) is refused rather
  than guessed at. Cloud's diff covers UTF-8 text files only, so a change that touches a
  binary file or one whose diff is larger than Cloud shows is refused by name
  (`change_not_reproducible`), as is a file the repository's attributes or settings store
  differently from how it is checked out (a filter, `ident`, a working-tree encoding, or
  line endings converted to or from CRLF): Cloud's diff is over the checked-out file. A
  changed file keeps its mode, and an added file is a regular, non-executable file. Paths are
  checked before anything is written: absolute ones, `..`, `.git`, control characters, two
  that differ only in case, and any path through a link, a submodule or a file in the
  checked-out commit are refused (`unsafe_change_path`). An existing branch is never moved
  (`branch_exists`).

Review mandatory controls before approving a change. `status` warns about
possible effects on the controls in the plan. Plan approval covers the plan
only. `changes show` compares the tool registrations observed during inspection,
including the steps before and after and the reason for each change. Warnings
appear on standard error. The JSON result retains the evidence Cloud returned.

If Cloud could not verify who must review an action, sign in as a person with
`cayu cloud login`. Run `changes show` to see the full review diff and warning
on standard error. Showing the change records no consent. Inspect which actions
need approval and who can approve them. To accept the risk that the change
could bypass mandatory review, use the portal or run this in a terminal.

```console
cayu cloud compound changes approve MISSION_ID CHANGE_ID --acknowledge-unverified
```

The command reads the review again, displays the diff and warning, then asks
you to type `approve`. It sends the fingerprint from that reading. Cloud checks
it again before accepting. This creates a candidate Release. It approves no
action. Until approval, Cloud withholds the patch from `changes pull`.

Approval exits with 0 on success and 2 on refusal or cancellation. An API key
cannot consent. Use a person's login with both input and standard error on a
terminal, or use the portal. If validation is running, wait and review again.
If the fingerprint changed, read the new review before deciding. If the Agent
serves a different Release, start a new mission against it. For repository-built
Agents, reject an unverified change and request one with verifiable rules.

For an affected target, `deployment promote`, `rollback` and a `deployment retry`
that would select it repeat the warning. Sign in as a person and check the target
change. To accept that risk, repeat the command with `--acknowledge-unverified`.
The CLI reads the saved fingerprint from the target Release, even when the mission
is offline. An ordinary rollback target needs no extra acknowledgement.

An authorized key or a person can retry or redeploy an acknowledged selection
without the flag. If the selected Release has no matching decision, inspect it
and use `rollback --acknowledge-unverified` on that same Release to record your
decision before retrying. A change to the selection or fingerprint invalidates it.

For verified control changes, add `--approve-controls FINGERPRINT`
to `changes approve`. Use the exact `result.control_review.fingerprint` from
the review. Cloud checks it against the current proposal. Review again when
the proposal changes. Never use this flag to approve a particular action.
The host still enforces each action's approval rules.

`obstacles` prints a table, and its JSON document with `--json`. Apart from that one:
Every command prints one JSON document. Writes (`start`, `approve-plan`, `steer`, `pause`,
`resume`, `requests answer`, `changes approve`) take `--idempotency-key`; without one a fresh
key is chosen and printed, on an error too, so a write whose answer was lost can be sent
again with it. Changes say which Organization they act in, and `--organization` acts in
another of yours for one command ([Organizations](#organizations)). A refusal exits `2` with
Cloud's `code` and message, for example `compound_disabled`, `no_selected_release`,
`no_improvement_evals`, `invalid_brief`, `mission_not_sealed`, `plan_mismatch`,
`change_stale` or `compound_unavailable`. A start the Organization's own Compound can't take
yet is refused with `compound_setting_up` (it is still being set up),
`compound_gateway_required`, `compound_grants_required` or
`compound_run_settings_unavailable` (the install's operator has something to set), and one
the host has no room for with `too_many_open_missions`. Where the install brokers sandboxes,
a start, or a plan's approval, is refused with `sandbox_limit_below_mission` when the
Organization's Compound has no sandboxes for the mission: most often because another mission
is already open on it (waiting for its plan's approval, running or paused), and otherwise
because it may hold fewer sandboxes at once than a mission needs (at least 2: one its builder
keeps for its whole session, and one for each check or trial it waits on). Nothing is
started, and the CLI shows Cloud's message, which names the open missions and says to wait
for one to end or stop it with `cayu cloud compound stop MISSION`, or says who raises the
sandbox limit. When Cloud sends no message the CLI can show, it says in its own words who
raises the limit. Approving the plan of, resuming or answering a mission whose evaluation
grant has ended is refused with `mission_grant_ended`; its message says to stop the mission
and start it again. `sealed_cohort_spent` means the
Release's sealed eval cohort has too few submissions left, and `builtin_agent` that the Agent
is a built-in one, which no mission changes. A start whose cost limit is above the
Organization's ceiling for one mission, or an unbounded start under one, is refused with
`over_organization_ceiling`, and one on a Release whose eval target lacks what sealing a hosted
mission reads (a host scorer and a held-out split) with `mission_unsealable`; each message
says what to change. Compound's own refusal of a request it couldn't
take as sent comes as `compound_refused` (or Compound's code, such as `change_too_large`)
with Cloud's message saying what to check. A Compound that is asleep is waited for as
[a starting Compass is](#while-compass-or-compound-starts).

## Console projects

Console is Cayu Cloud's workspace where a person builds an Agent with a coding agent: each
project holds a conversation, the coding agent's steps, and the revisions of the Agent's source
it saved. `cayu cloud console` drives projects from the CLI. (`cayu console` is a different
command: a local Python console for a Runtime.)

```console
cayu cloud console create --name "Customer health"
cayu cloud console create --from-agent customer-health [--release RELEASE_ID]
cayu cloud console instruct PROJECT_ID --message "Build the first version"
cayu cloud console instruct PROJECT_ID --message "Address my review" \
  --comment "2:app/main.py:12:Use the shared queue names here"
cayu cloud console events PROJECT_ID --follow
cayu cloud console answer PROJECT_ID --message "The billing queue"
cayu cloud console show PROJECT_ID
cayu cloud console diff PROJECT_ID REVISION
cayu cloud console deploy PROJECT_ID --application customer-health
```

- **Projects.** `list`, `show`, `rename --name`, and `delete` (the project only; its Agent and
  Releases stay). `create` starts from Console's starting source, or with `--from-agent`
  opens an Agent's selected Release (or `--release`) as the project's first revision, linked
  to that Agent. `insights [--tz ZONE]` counts what the Organization built and published by
  month, and `activity [--limit N] [--cursor C]` pages through what happened in its projects.
- **Turns.** `instruct` sends the coding agent an instruction (`--message` or
  `--message-file`), with `--comment REVISION:PATH:LINE:TEXT` review comments; `answer`
  answers the question it paused on; `stop` stops the running turn and `retry` runs the latest
  instruction again. `wake` wakes or creates the project's workspace, and `preview` issues a
  short-lived URL that shows its preview.
- **Steps and revisions.** `events --after N --limit N` prints a page of the coding agent's
  steps with the `next_after` to read on from. `--follow` instead prints each new step as one
  JSON object per line, in order and once each, polling every `--poll-seconds` (1 by default)
  until the project's turn is no longer active, after its last steps; it rides out brief API
  outages with a growing backoff, and ends with the usual JSON error and exit `2` for a project
  that isn't there (`console_project_not_found`) or anything else. `diff PROJECT_ID REVISION`
  shows the per-file changes a revision made, `restore` makes a revision's source the latest
  again as a new revision, and `source --output FILE` downloads the latest source as a
  `.tar.gz`.
- **Deploying.** `deploy` publishes the latest revision as a Release of the project's Agent
  (`--application SLUG` names it for a project not yet linked to one; Cloud creates an Agent
  of that slug when none has it yet). Once built and
  smoke-tested, Cloud promotes it, so the Agent serves it; `--no-promote` stages it for
  `cayu cloud deployment promote` instead, and a Cloud that can't stage is reported as
  `staging_unsupported` with the Release's `deployment_id`. `deploy` takes
  `--idempotency-key`; without one a fresh key is chosen and printed, on an error too.
- **Agents built from a repository.** A project opened from such an Agent delivers its changes
  as a pull request rather than a Release (`deploy` is refused with
  `delivery_by_pull_request`). `pull-request` commits the latest revision (or `--revision N`)
  to the project's branch and finds or opens its pull request; delivering the same revision
  again answers the same pull request, and `--new-branch` starts a new branch from the same
  base after someone else changed it. `pull-request --status` reads the pull request's state
  from GitHub. Once it is merged, `deploy-merged` deploys the merge commit as a new Release of
  the same Agent, built from the repository; Cloud keys that deploy by the pull request, so
  running it again answers the same Release (`--idempotency-key` gives a key of your own).

Every command but a following `events` prints one JSON document. Changes say which
Organization they act in, and `--organization` acts in another of yours for one command
([Organizations](#organizations)). A refusal exits `2` with Cloud's reason, and its `code` for
coded ones such as `cayu_ai_limit_reached`, `pull_request_not_merged`, `branch_diverged` or
`connection_required`; where Console is off, every command reports `console_unavailable`.

### Working on a Console project locally

A local coding agent can change a project's source on your machine and record it as the
project's next revision, with the same history, diff, restore and deploy as a Console turn's:

```console
cayu cloud console pull PROJECT_ID --dir ./customer-health
cd customer-health
claude -p "Add a /health route and a test for it"      # or: codex exec "..."
cayu cloud console push PROJECT_ID --summary "Add a /health route"
```

`pull PROJECT_ID [--dir DIR] [--force]` downloads the latest revision and writes it into `DIR`
(default `.`), creating it when missing, and records the pull in `DIR/.cayu/console-pull.json`
(`project_id`, `revision`, `source_digest`), written last, so an interrupted pull leaves no
record to push from. A non-empty directory is refused (`console_directory_not_empty`);
`--force` replaces the source of an earlier pull of the same project only, removing the files
a push would record that the revision doesn't hold and leaving what a push leaves out
(`.git`, `.venv`, `.env` and the rest below). A file already there that a push leaves out,
such as your own `.env.local` or a file your `.gitignore` lists, is kept as it is even when the
revision holds one. Names are compared ignoring case, as macOS compares them, so a revision
that renames `Readme.md` to `README.md` replaces it. A pull never writes a path under a directory a push leaves out, in any
letter case, nor any path naming `.git` or `.cayu`, also as a filesystem that ignores some
characters reads it (on HFS+, `.g` U+200C `it` is `.git`): such a path is skipped. Those
characters are otherwise ordinary in names, such as an emoji's U+FE0F or a Persian U+200C, and
those files are written. It also refuses (`console_source_unsafe`),
before writing anything, a revision whose files would make a directory, the root included, a
bare git repository (a `HEAD` file beside `objects/` and `refs/`, or beside a `commondir`
file, which points git at another directory's, in any letter case or spelling of the
directory a filesystem reads as the same one, and counting what the
directory already holds), since git reads such a repository's `config` and runs the commands it
names; a lone file named `HEAD` is fine. Every path
is checked before anything is written: one that would replace a directory, write under a file
or through a symlink, or that another system reads differently (a drive such as `C:`, a name
ending in a dot or a space, a short name such as `GIT~1`) is refused
(`console_directory_invalid`) and the directory is left as it was. The answer lists `skipped`, the revision's paths a pull didn't write for that
reason, which a push then records deleted, `kept`, the files a forced pull left as they were,
and `not_pushed`, paths it wrote that a push leaves out, such as a `.env.local`. A revision stored by Console's previous builder can't be pulled
(`console_pull_unavailable`).

`push PROJECT_ID [--dir DIR] --summary TEXT` records the directory's source:

- What it records is the directory as a Console save reads it: the tree's own `.gitignore`
  rules apply (git lists the tree against a throwaway repository, so an enclosing repository
  and your global ignore rules don't change it; `git` must be installed). It leaves out
  `.git`, `.venv`, `.cayu`, `data`, `__pycache__` and `.pytest_cache` at any depth, local tool
  directories (`.hg`, `.svn`, `.mypy_cache`, `.ruff_cache`, `node_modules`, `venv`), and
  `.env`, `.env.*` other than `.env.example`, `.env.sample` and `.env.template`, `.DS_Store`,
  `*.pyc` and `*.pyo`. Unlike `cayu cloud deploy` it keeps `build/` and `dist/`; list them in
  `.gitignore` to leave them out. A symlink or other special file is refused
  (`source_invalid`), and every file is recorded as mode `0644`.
- The source must fit what a Console workspace can save, at most 4,096 files and 16 MiB as the
  tar archive a workspace snapshot of it is; a larger one is refused (`source_invalid`) before
  anything is sent.
- Before uploading, push reads the project and refuses (`console_push_conflict`) when a turn
  runs on it or its latest revision is neither the pulled one nor the pushed source. It packs
  the source as every Console revision is packed (a deterministic gzip tar under `source/`),
  uploads it as `cayu cloud deploy` uploads its source, and records it on the pulled revision.
- When the project's workspace is running, Console writes the source into it, restarts its
  preview and only then records the revision; push waits for that, saying so on standard
  error, polling every `--poll-seconds` (2) for up to `--wait-seconds` (900), and reports
  `console_push_pending` with the `job_id` if it hasn't settled by then.
- It answers `status: "saved"` with the new `revision`, or `"unchanged"` when the source is
  already the latest revision's. Either way the pull record then names that revision, so the
  next push continues from it.
- A refusal exits `2` with the pull record left as it was and the error's `pulled_revision`:
  `console_push_conflict` when the project changed since the pull (pull again into a fresh
  directory and reapply the change), a turn runs on it or its workspace is busy;
  `console_push_rejected` when Cloud refuses the source (its Agent slug, `cayu-cloud.toml`,
  the size limits); `console_push_refused` when writing it into the workspace failed;
  `console_checkout_missing` or `console_checkout_mismatch` when the directory holds no pull
  of that project.

A push runs no tests or evals; to check a change as a Console save would, run `uv run cayu
check --deploy`, `uv run pytest -q` and `uv run cayu eval run` in the directory first.
## The Organization's inbox

`cayu cloud inbox` lists and counts what waits on you across your Organization, decides an
Agent's item as you, and reads the decisions Cayu Cloud carried. It prints what Cayu Cloud's
Inbox page shows. An Agent's items live on the Agent ([Approvals in Cayu
Cloud](#approvals-in-cayu-cloud)); Cloud records that they wait, not what they ask.

```console
cayu cloud inbox count
cayu cloud inbox list
cayu cloud inbox list --unread
cayu cloud inbox list --fyi
cayu cloud inbox mark-read ID ID
cayu cloud inbox list --from-agents
cayu cloud inbox list --application my-agent
cayu cloud inbox list --application my-agent --from-records
cayu cloud inbox show ITEM_ID --application my-agent
cayu cloud inbox approve ITEM_ID --application my-agent --reason "Checked the totals."
cayu cloud inbox approve ITEM_ID --application my-agent --arguments-file changed.json
cayu cloud inbox deny ITEM_ID --application my-agent --reason "Wrong vendor."
cayu cloud inbox answer ITEM_ID --application my-agent --answer "It's a split shipment."
cayu cloud inbox recover ITEM_ID --application my-agent --reason "Checked Slack: the message is there."
cayu cloud inbox recover ITEM_ID --application my-agent --reason "Found it." --structured @effect.json
cayu cloud inbox dismiss ITEM_ID --application my-agent --reason "The run ended long ago."
cayu cloud inbox keep ITEM_ID --application my-agent
cayu cloud inbox drop ITEM_ID --application my-agent
cayu cloud inbox acknowledge ITEM_ID --application my-agent --reason "Rotated the key."
cayu cloud inbox decisions --application my-agent --since 2d --outcome failed --outcome refused
```

- **Listing.** `list` prints everything waiting on you, oldest first, from Cloud's own records,
  so it wakes no Agent, and `count` how many of them you decide (`waiting`). Each item has its `source`
  (`agent`, `cloud`, `console`, or a list of Compass, Compound or case review), `kind`, Agent
  (`application_id`), `since` and `title`, and the `page` that decides it when that isn't the
  Inbox. An `agent` item has no `title`: `show` its `item_id` to read what it asks, which wakes
  a sleeping Agent. `products` says when each product's list was last read.
- **For your information.** An item with `fyi` true has nothing for you to decide here and isn't
  counted, such as a budget that crossed a threshold (`budget` has its limit and what was spent).
  `list --fyi` lists only those.
- **Notices.** Where Cloud carries the decision on a notice an Agent raised, the notice waits for
  you like any item and `acknowledge` takes it out of the inbox. Where it doesn't, the notice is
  `fyi`, and `acknowledge` answers `notice_decisions_off`: acknowledge it in the Agent's own app.
  Read the notice with `show` first: acknowledging a [knowledge flag](inbox.md#notices) says the
  flagged entry is still correct. To say only that you have seen an item, use `mark-read`.
- **Read and unread.** Cloud keeps which items each person has opened, so an item says whether
  you have (`seen`), `count` says how many you haven't (`unseen`), and `list --unread` lists only
  those. Opening an item in the portal marks it; `mark-read` and `mark-unread` take one or more
  `id`s from the list and do the same from here. Marks are yours alone and decide nothing. An
  API key has none (`person_required`), and a Cloud that keeps no marks answers
  `inbox_marks_unsupported`.
- **Reading the Agents.** An Agent on an earlier Cayu doesn't hand Cloud its knowledge proposals
  and notices, so they aren't in that list; `unlisted` names such Agents. `list --from-agents` reads every active Agent you may see: each item with what it
  asks and the `decisions` it takes, `agents` saying which were read and why any weren't
  (`asleep`, `not_serving`, `unavailable` with a reason, or `unsupported`), and `complete` false
  when one couldn't be read whole. A sleeping Agent is read, and woken, only while one of its
  sessions waits for a person. `--application` reads one Agent's inbox, waking it if it sleeps.
  A Cloud without its own records answers `list` and `count` with `inbox_records_unsupported`.
- **One Agent, from Cloud's records.** `--application` with `--from-records` lists only that
  Agent's rows of Cloud's own records, its held mail and proposed senders among them, and wakes
  nothing. `--unread` and `--fyi` choose among the same rows.
- **Deciding.** `approve`, `deny`, `answer`, `recover`, `dismiss`, `keep`, `drop` and `acknowledge` settle one
  item in the Agent itself, so its own pages show it settled too, with you as the person who
  decided. `approve --arguments-file` approves with changes: a JSON object of the arguments
  the tool runs with instead. `answer` takes `--answer` or `--answer-file`, and `dismiss` (for
  a recovery item whose session won't continue) needs `--reason`, recorded as the session is
  abandoned. `recover` takes the same `--reason` and evidence as `cayu inbox recover`
  ([Inbox](inbox.md)): nothing for a lookup, `--structured JSON|@FILE` naming the effect, or
  `--outcome completed|failed --message TEXT`, with `--answer` for a call in a question's
  round; the item's `recovery` says which. Cloud waits up to 15 seconds for the Agent's check;
  one that takes longer is answered `decision_outcome_unknown`, and `show` reads how it
  settled. When the check leaves the call unknown (`evidence_rejected`,
  `outcome_still_unknown`), the error's `item` is the new item it waits as. A Cloud, or an
  Agent's Cayu, that can't recover yet is refused with `recover_unsupported`. Deciding needs a signed-in person, since the Agent records who
  decided: an Organization API key can list and read but not decide (`person_required`).
  Cloud decides only for an Agent on Cayu Cloud sign-in (`agent_sign_in_required` otherwise).
- **Mail.** Mail held for an Agent and a sender it proposed wait in `list` too, for an admin:
  `source` `cloud`, `kind` `held_mail` or `mail_sender`, and `mail` with the address that
  wrote (`from`, `sender_proven`) and why it is held (`reason`), or the one proposed
  (`address`). The sender's name and the Agent's reason for proposing are in `show`. `show` reads
  one, a proposed sender also once decided (`status` `settled`). `approve` releases held mail, and `deny` deletes it for good; for a proposed sender
  they allow or refuse the address. The answer's `kind` says which it was, and `result` is
  that of the [`email` command](#agent-email) that does the same. `approve` takes that
  command's `--add-sender` and `--confirm-unproven` for held mail. Both take `--reason`, one
  line here, and `--acting-agent`, and `decisions` lists them. They take no `--idempotency-key`.
- **Reading back.** `show` is one item's state wherever it was settled: `pending` with the
  item, `settled` with who decided and when, `superseded` or `unavailable`. `decisions` lists
  Cloud's records of the decisions it carried, newest first, and what each Agent answered
  (`pending`, `settled`, `replayed`, `refused` with its code, or `failed` when Cloud couldn't
  tell). `--since` and `--until` take a span back from now (`90m`, `2d`) or an ISO 8601 time,
  `--outcome` repeats, and `--item` and `--session` choose one item's or session's records.
  It answers one page (`--limit`; Cloud decides the page when it is left out); go on with the
  `next_cursor` it printed as
  `--cursor`, with the same filters.
- **Who decided.** Each decision also tells Cloud whether you made it or a coding agent did
  for you, and `decisions` prints it (`actor_type`, `acting_agent`, `acting_agent_session`)
  and chooses by it (`--actor-type`, `--acting-agent`). [Inbox](inbox.md) says how an agent is
  recognized and how one names itself.

Each decision takes `--idempotency-key`; without one a fresh key is chosen and printed, on an
error too. Sending the same decision again under its key acts once: the Agent answers with the
decision it recorded (`replayed: true`), so a decision whose outcome is unknown
(`decision_outcome_unknown`) can be retried safely, and a key reused for another decision is
refused (`idempotency_key_reused`). Decisions say which Organization they act in and are
refused outside the Organization the Agent deploys to; `--organization` acts in another of
yours for one command ([Organizations](#organizations)). A refusal exits `2` with Cloud's
`code` and message, for example `already_settled`, `superseded`, `conflict`, `agent_refused`,
`invalid_decision` or `agent_starting`; when the Agent gave the item's current state, the
error carries it as `item`.

**Which inbox command.** `cayu cloud inbox` works across your Organization's Agents and sends
each decision as given. `cayu inbox --application NAME` ([Inbox](inbox.md)) works with one
Agent's inbox in more depth: it pages an inbox of any size, reads an approval's or question's
protected review and decides with it, remembers an approval as a grant, and settles an
approval after the Agent's execution profile changed. An Agent with a human-review policy
refuses an approve, deny or answer that carries no review (`agent_refused`); its items say so
with `arguments_unavailable_reason: "quarantined"`, so decide those with `cayu inbox`.

## Agent email

An Agent whose code declares email has an address of its own ([An Agent's own
email](agent-email.md)). `cayu cloud email` works with it from here. It needs a Cayu Cloud that
serves agent email; one that doesn't is said as `agent_email_unsupported`. Every command prints
text, or the JSON envelope with `--json`, whose `result` is Cloud's answer. Times are in UTC.

### The address and who may write to it

```console
cayu cloud email show --application help-desk
cayu cloud email set --application help-desk --local-part help --display-name "Help desk"
cayu cloud email senders list --application help-desk
cayu cloud email senders add ana@example.com ben@example.com --application help-desk
cayu cloud email senders remove ben@example.com --application help-desk
cayu cloud email senders show PROPOSAL_ID --application help-desk
cayu cloud email senders approve PROPOSAL_ID --application help-desk
cayu cloud email senders deny PROPOSAL_ID --application help-desk --reason "Not a customer."
```

- **The address.** `show` prints the address and the name mail is sent under, for anyone who can
  see the Agent, or says that mail is off on this Cayu Cloud or that the Agent has no address.
  `set` changes `--local-part` (the part before the `@`), `--display-name`, or both at once;
  `--reset-display-name` goes back to the Agent's own name. The old address stays with your
  Organization. `address_taken`, `address_reserved`, `address_invalid` and `display_name_invalid`
  say why one was refused. `in_force` says whether the Release the Agent runs declares email:
  while it doesn't, the Agent keeps its address and mail to it waits, but it can't send or read
  any. It is null when Cloud can't tell just then.
- **Senders.** `senders list` prints who may write to the Agent and where that list is kept
  (`managed_in`): in `cloud`, where `add` and `remove` change it, or in the Agent's `code`, where
  they are refused with `senders_in_code`. It is null until a Release has declared email. A change
  counts for the mail that arrives after it, and releases nothing that is held. Someone the Agent
  wrote to can still answer that mail without being on the list, when their address is proven.
- **Proposed senders.** An Agent can ask to hear from someone, which waits in `proposals`.
  `senders show` reads one, also after it was decided, and `senders approve` or `deny` decides
  it. One that was decided before stays as it was: the answer
  says how (`proposal.state`), and the command exits `3` when that isn't what you asked for.
  `reason` is why the Agent asked. In the list it is null beside its size (`reason_bytes`) when
  it was left out for its length; `senders show` has it whole.

Reading the senders needs a signed-in developer or admin, and every change a signed-in admin of
the Organization.

### Held mail

Mail from someone the Agent doesn't take mail from, whose sender isn't proven, or that couldn't be
checked for spam and viruses, can be held: the Agent doesn't see it until an admin decides.

```console
cayu cloud email held list
cayu cloud email held list --application help-desk
cayu cloud email held show MAIL_ID --application help-desk
cayu cloud email held release MAIL_ID --application help-desk --add-sender
cayu cloud email held delete MAIL_ID --application help-desk
cayu cloud email held delete MAIL_ID --application help-desk --reason "Advertising."
```

- `held list` prints what waits across the Organization, or for one Agent, oldest first: who it
  says it is from, whether that is proven (`sender_proven`) and why it is held (`reason`:
  `not_on_list`, `not_proven` or `not_scanned`; more may come). `held show` prints what one says. Both need a signed-in developer
  or admin.
- `held release` makes it the Agent's mail, waiting for it like any other; `--add-sender` puts its
  sender on the senders list too. When nothing proves that the message is from the address it
  names, it is refused with `sender_not_proven`: read it, and pass `--confirm-unproven` to release
  it anyway. The list then lets in only their later mail that proves the address.
- `held delete` removes it for good. Deciding needs a signed-in admin. A message decided before
  answers `held_mail_not_found`.
- `held release|delete` and `senders approve|deny` take `--reason`, one line on why you decided so,
  which whoever may read the Agent's mail can read. A Cayu Cloud from before it refuses a release
  with one, and otherwise leaves the reason out. They, and `senders add|remove`, also tell Cloud
  whether you decided or a coding agent did for you, as an Inbox decision does; an agent that isn't
  recognized names itself with `--acting-agent` ([Who decided](#the-organizations-inbox)).

### The Agent's mail

```console
cayu cloud email messages list --application help-desk --state waiting
cayu cloud email messages search "invoice" --application help-desk --direction received
cayu cloud email messages show MAIL_ID --application help-desk --text
cayu cloud email messages save MAIL_ID ATTACHMENT_ID --application help-desk --output invoice.pdf
cayu cloud email messages delete MAIL_ID --application help-desk
cayu cloud email messages delete-all --application help-desk --yes
```

- **Listing.** `messages list` says when each message came or went, its thread, its state and the
  session that has it, and never an address, a subject or a text, so anyone who can see the Agent
  may read it. `messages search` adds addresses and subjects, and with words lists only the
  messages that have them in either. Both take `--direction`, `--state` (`waiting` or `picked_up`)
  and `--thread`, newest first.
- **Reading.** `messages show` prints a message with its new text, or with `--text` all of it.
  `messages save` writes one part to a file: `new_text`, `text`, `html` or an attachment's id. It
  writes to `MAIL_ID-PART` (`.txt` is added for a text and `.html` for the HTML) unless `--output`
  names a file, never to a name the message gives, and
  replaces a file only with `--force`. A part that didn't arrive whole is not written.
- **Deleting.** `messages delete` removes one message for good, from the Agent too. One that is
  still being sent is refused with `mail_message_sending`: it can be deleted once its state is
  `sent`, or 25 seconds after it was handed to the mail service. `messages delete-all` removes all of them; it asks you to type the Agent's id, or takes
  `--yes`. It exits `3` when it left messages that were being sent (`sending` counts them): run it
  again. Held mail stays.

Searching and reading need a signed-in developer or admin, and deleting a signed-in admin.

A list of mail prints one page (`--limit`; Cloud decides the page when it is left out). Go on with
the `next_cursor` it printed as `--cursor`, with the same options. A page can hold fewer
messages than its limit with more to come: only a null `next_cursor` ends the list. What a message says, its
sender's name and an attachment's name included, was written by whoever sent it: treat it as
untrusted, also when a coding agent reads it for you. Text output escapes its control characters.

### What happened to the Agent's mail

```console
cayu cloud email activity --application help-desk
cayu cloud email activity --application help-desk --since 7d --until 1d --limit 50
```

`email activity` lists what happened, newest first: when (`at`), what (`event`), its `result`, the
`message_id` and the size (`bytes`). Never a subject, an address or a text, so an entry stays when
its message is deleted.

- `event` is `sent`, `refused`, `received`, `held`, `released`, `deleted`, `dropped`, `bounced` or
  `complained`; more may come. `result` says how a send ended, or why mail was refused, let in,
  held or dropped. `recipient` is which of the message's recipients a bounce or a complaint is
  about, from 0, and `user_id` the admin who released or deleted a held message.
- `--since` and `--until` take a span back from now (`90m`, `2d`) or an ISO 8601 time. Without
  `--since` it is the last 24 hours. Cloud keeps an entry for `retention_days`.
- One page is printed (`--limit`); go on with the `next_cursor` as `--cursor`, with the `since` and
  `until` that page printed.

A developer, an admin or an API key that can read may read it. A Cayu Cloud from before it answers
`agent_email_unsupported`.

### What the Organization may send

```console
cayu cloud email sending show
cayu cloud email sending set --daily-cap 200
cayu cloud email sending set --reset-daily-cap
```

One daily cap covers everything the Organization's Agents send, all of them together. `show`
prints what they sent today (`sent_today`), the cap in force (`daily_cap`), the one an admin set
(`daily_cap_set`, null for the default), the ceiling over it (`daily_cap_ceiling`), when the count
starts again (`resets_at`), and why sending is paused when it is (`paused`: `bounces`,
`complaints` or `operator`). A developer, an admin or an API key that can read may read it. An
admin sets the cap, from 0; one over the ceiling is refused with `daily_cap_over_ceiling`, and
only the install's operator raises that.

## Your notification email

Cayu Cloud can email you about what happens in your Organization, such as an approval that waits.
Which kinds you get is your own choice, in each Organization:

```console
cayu cloud notifications emails show
cayu cloud notifications emails set --on approval question --off budget_alert
```

`show` lists each `kind` with its title and whether you get it by email (`email`), where your
Organization sends it to you. `set` turns the kinds it names on or off and leaves the others.
The choice is about your own notification email: an address you share with other people still
gets a kind until each of them has turned it off.
Where there is nothing to choose, `email_choice` is false and `kinds` is empty:
`email_available` says whether this Cayu Cloud sends notification email at all, and `set` is
refused with `notification_email_choice_unavailable` or `notification_email_not_configured`. Both
need a signed-in person, not an API key (`person_required`), and take `--json`. A Cayu Cloud from
before the choice answers `notification_emails_unsupported`.

## The Organization's notifications

An Organization's admins choose whom Cayu Cloud notifies about its Agents. A group hears some
kinds of notification, of every Agent or of the ones it names, and each destination, an email
address or a Slack channel, is in one or more groups.

```console
cayu cloud notifications show
cayu cloud notifications groups create --name "On call" --kind approval problem --agent help-desk
cayu cloud notifications groups set GROUP_ID --kind approval question problem --all-agents
cayu cloud notifications destinations create --email oncall@example.com --group GROUP_ID
cayu cloud notifications destinations create --slack-connection team --slack-channel "#alerts" --group GROUP_ID
cayu cloud notifications groups test GROUP_ID
cayu cloud notifications destinations test DESTINATION_ID
cayu cloud notifications destinations set DESTINATION_ID --group GROUP_ID GROUP_ID
cayu cloud notifications destinations delete DESTINATION_ID
cayu cloud notifications groups delete GROUP_ID
cayu cloud notifications agent-people --on
cayu cloud notifications administrators --off
```

- `show` prints the `kinds` a group can hear, the groups and destinations with their ids, and the
  latest notifications with how each went. A destination is `confirmed` when it is sent to and
  `lapsed` when it no longer is, with why (`lapsed_reason`) where Cloud knows.
- `groups set` changes what it names and leaves the rest; `--kind` and `--agent` replace the whole
  list. `groups delete` is refused with `notification_group_has_destinations` while a destination
  is in that group alone.
- `destinations create` takes `--email`, or `--slack-channel` with the name of one of the
  Organization's Slack [connections](#connections) as `--slack-connection`. The channel is a public
  one with the connection's app in it. An address that lapsed is used again by deleting and
  creating it, except one that bounced or complained (`notification_address_suppressed`).
- `groups test` sends a test to everything in the group: it is queued, and `show` says how it went.
  `destinations test` posts to one Slack channel at once.
- `agent-people` and `administrators` take `--on` or `--off`: whether Cloud emails each Agent's
  people about its approvals and questions, and the admins what only they may decide, without a
  group. Each person still chooses [their own kinds](#your-notification-email).

They need a signed-in admin of the Organization, take option names spelled in full, and take
`--json`, whose `result` is Cloud's answer. A Cayu Cloud that doesn't have them yet answers
`notifications_unsupported`.

## Tools and knowledge registration

When Cloud binds the Agent's `CAYU_CLOUD_REGISTRY_TOKEN`, the Runtime registers its
specialists' tools, their package or MCP-server source, and the active shared
knowledge, whichever kind of actor created it, then reports how often they are used.
It registers again when that knowledge or those tools change while it runs.
A specialist's note is sent only once a person's review approved it, and after a
correction only when a person kept that correction. Pending proposals
and conversation-derived knowledge are never sent. See
[Tools and knowledge registered with Cloud](cloud-inventory.md) for the privacy
boundary, routes and retry behavior.

## Sign-in and home page

An Agent says in `cayu-cloud.toml` how people sign in to its pages and which page they
land on when they open it from Cayu Cloud:

```toml
home = "/close"

[sign_in]
mode = "cloud"
public_paths = ["/vendor/", "/health"]
```

- `home` is optional and sits at the top level, before any table. It is a path on the
  Agent's own host. Without it, people land on the Agent's address as before.
- `[sign_in]` is optional. `mode = "cloud"` (recommended) has Cayu Cloud sign people in
  before they reach the Agent's pages. `mode = "own"` leaves sign-in to the Agent's own
  login. An Agent without a `[sign_in]` table keeps its own sign-in, exactly as before.
- `public_paths` is optional and allowed only with `mode = "cloud"`. Each entry is a path
  prefix that anyone can open without signing in, such as static assets or a health check.
  It holds at most 50 different prefixes. Paths that outside senders post to belong in
  [`[webhooks] paths`](#webhooks-to-a-sleeping-agent) instead: a webhook path listed only
  here loses every request that arrives while the Agent sleeps.

`home` and each `public_paths` entry start with `/` and are at most 1024 printable ASCII
characters. They may not contain a scheme or host (including a leading `//`), a query
(`?`), a fragment (`#`), a space, a backslash, or a `..` segment, also when
percent-encoded; percent-encode other characters. `mode` is required in `[sign_in]` and
must be `"cloud"` or `"own"`. Other keys in `[sign_in]` are rejected like those in
`[web]`. All of this requires `schema_version = 2`. `cayu cloud deploy` checks it before
uploading and fails with `manifest_invalid`.

These settings are not sent in the deployment request. Cayu Cloud reads them from the
uploaded `cayu-cloud.toml`, so `home` and `mode = "cloud"` must be in the deployment
root's file: a custom `--manifest` path that declares them is rejected with
`manifest_invalid` before upload. A custom `--manifest` deploy is also rejected when the
uploaded root `cayu-cloud.toml` declares `home` or a `[sign_in]` other than
`mode = "own"`, or cannot be read as TOML, because that deploy would get the root file's
settings rather than the ones in the selected manifest. Cayu Cloud's Agent router acts on
them where the install signs people in to Agents. On an install that doesn't, they are
accepted and the router passes every request through, as for `mode = "own"`.

`cayu cloud init` writes `[sign_in]` with `mode = "cloud"` when `cayu serve` uses the
ready-made `cayu.server.environment_auth:OPERATOR_BASIC_AUTH` or `OPERATOR_ONLY_AUTH`
target, and for a worker.
It writes `mode = "own"` for a project with a `service_factory`, whose product and
Developer dashboard access are its own, and for any other auth target; see
[Initialize an Agent project](#initialize-an-agent-project). It writes `home = "/"` when
`cayu serve` serves the project's web app there (`[tool.cayu.serve] ui`, as projects made
with the `web-app` capability have), and otherwise no `home`, because init cannot know a
page of the project's own. Add `home` yourself when the Agent serves one elsewhere; a
`home` already in the file is kept.

When a person's Cloud sign-in lapses while a page is open, the next background request
(a `fetch` or a stream, not a page load) gets Cayu Cloud's own `401` with
`X-Cayu-Sign-In: required`. The generated web app, the Developer dashboard and `client.js`
answer it by loading the page again, which goes through Cloud's sign-in: it renews the
session without asking, or shows the sign-in page when the person has to sign in. They
do this once until a request succeeds again (remembered in the tab's `sessionStorage`), so
a second such `401` right after the reload shows the page's own sign-in-again message
instead of reloading again; `connect({ renewSignIn: false })` turns it off for
`client.js`. A `401` from the Agent itself has no such header: with proxy identity
configured, a request that sent no credentials gets `WWW-Authenticate: ProxyIdentity`, not
a Basic challenge, so the browser never shows its own credential box.

## Webhooks to a sleeping Agent

An Agent's web process sleeps when it is idle. An Agent that receives webhooks lists their
path prefixes, and Cayu Cloud keeps a `POST`, `PUT`, `PATCH` or `DELETE` to one of them
while the Agent sleeps, answers the sender `202`, and delivers the request once the Agent
is ready:

```toml
[webhooks]
paths = ["/webhooks/"]
```

- `[webhooks]` is optional. Without it nothing changes: a request to a sleeping Agent
  wakes it and gets `503`.
- `paths` is required in `[webhooks]` and holds 1 to 20 different path prefixes. They
  match like `public_paths`: one ending in `/` covers everything under it, any other
  covers that path and everything below it. Each follows the same rules as `home` and
  `public_paths` (see [Sign-in and home page](#sign-in-and-home-page)).
- Other keys in `[webhooks]` are rejected like those in `[web]`. It requires
  `schema_version = 2`. `cayu cloud deploy` checks it before uploading and fails with
  `manifest_invalid`.
- With `[sign_in] mode = "cloud"`, webhook paths are also public: no one is sent to sign
  in and no identity is given, live or on delivery, so you don't list them again in
  `public_paths`. With the Agent's own sign-in they reach the Agent like any request.
- A delivered request is the kept one, unchanged, plus `X-Cayu-Cloud-Replayed: 1` and
  `X-Cayu-Cloud-Received-At`. Delivery is at least once, so verify signatures and
  deduplicate by the sender's delivery ID, as for
  [external event waits](external-event-waits.md).

Like `home` and `[sign_in]`, `[webhooks]` is not sent in the deployment request: Cayu
Cloud reads it from the deployment root's uploaded `cayu-cloud.toml`. A custom
`--manifest` path that declares it is rejected with `manifest_invalid`, and so is a custom
`--manifest` deploy whose root `cayu-cloud.toml` declares it. A Cayu Cloud that doesn't
keep webhooks yet ignores the table. `cayu cloud init` writes no `[webhooks]`, because it
cannot know which paths receive them.

## Webhooks Cayu Cloud verifies

An Organization admin can give the Agent a webhook endpoint on Cayu Cloud (a GitHub webhook, or
any sender that signs its body with HMAC-SHA256), and a connection slot can hear events through
the install's own app (a Slack mention in a channel the slot's binding claims). Cloud checks the
sender's signature itself, deduplicates and keeps each delivery, and sends it to the Agent at
`POST /.cayu/webhooks/...` with the sender's headers and body and an `X-Cayu-Cloud-Delivery`
token it signs for that send. No `cayu-cloud.toml` entry is needed. The Agent subscribes to each
source once, naming the task its deliveries become:

```python
from cayu.tasks.creation import TaskCreate

app.require_connection("slack", connectors=("slack",))
app.on_connection_event(
    "slack", events=["app_mention"], task=TaskCreate(type="reply", assigned_agent_name="helper")
)
app.on_webhook_endpoint(
    "github-issues", task=TaskCreate(type="triage", assigned_agent_name="triager")
)
```

`events` are the sender's: `app_mention` is the Slack event Cloud delivers. A slot may send
different events to different tasks, each event to one; an event may name an action
(`pull_request.opened`), and an event without one takes every action. The slot must be declared,
with `require_connection` or an agent's toolkit, by the time the service is built: one
that isn't stops `cayu serve` and `create_agent_service` with an error naming it. Subscribe
before `create_agent_service(...)`, which mounts the route.

`cayu serve` then serves `POST /.cayu/webhooks/{path}` outside `--auth`, since the token is
the authentication; every other route keeps its auth. Cloud sets
`CAYU_WEBHOOK_DELIVERY_ISSUER`, `CAYU_WEBHOOK_DELIVERY_AUDIENCE` and
`CAYU_WEBHOOK_DELIVERY_JWKS_URL` on every Agent. Without them, as on a laptop, the route isn't
served and one warning says so; `cayu serve --dev` also accepts a plain-HTTP loopback JWKS.
For each delivery the route:

- checks the token: ES256 with a key from the JWKS at `CAYU_WEBHOOK_DELIVERY_JWKS_URL`, `typ`
  `cayu-webhook-delivery+jwt`, `iss`, `aud` and live (it lasts five minutes);
- checks, before reading the body, that the Agent subscribes to the token's `endpoint_name` or
  `slot`, routing on the token and never the path;
- reads the body up to 5 MiB, the most Cloud keeps, and checks the token's `body_sha256` is
  its hash; then, for a connection, that the slot takes the body's event;
- creates one task per delivery (the token's `jti`, the same on every send of it), so a
  delivery Cloud sends again, or two sends racing, make one task.

Cloud sends a delivery again after a `5xx`, `408`, `425` or `429`, holding the Agent's later
deliveries behind it, and drops it after any other `4xx`. So the route answers `202` with
`{"task_id", "duplicate"}`, also for a delivery already taken; `401` for a missing, forged or
invalid token, or a body it doesn't name; `404` for an endpoint, slot, kind or event the Agent
doesn't take, since sending it again can't change that; `413` for a body over 5 MiB; `422` for
a delivery that can't become a task; and `503`, so Cloud sends it again with a new token, while
Cloud's keys can't be fetched, for a key the Agent hasn't fetched yet, or for a token Cloud
signed that is expired or not yet valid by the Agent's clock. No answer but `202` creates a
task.
A handler's own steps (`check` and `confirm`, below) add two answers: `404` when one refuses the
delivery and `503` when one fails. A `confirm` runs once the task is kept, so after its `404` or
`503` the task is there and runs.

A template's task gets `input` with `delivery_id`, `organization`, `kind` (`endpoint` or
`connector`), `endpoint` and `endpoint_name` or `connection`, `slot` and `event`, `sender`
(`github`, `hmac` or `slack`), `sender_delivery_id`, `received_at`, the sender's `headers`
(lower-case, without `Authorization`, `Cookie` or Cloud's token) and the `body` as text, or
`body_base64` for a body that isn't UTF-8 text. The sender's query string isn't in the token,
so it isn't kept. Pass a function instead of a template to build each task from the
`CloudWebhookDelivery` yourself, for example to pick its type or a `concurrency_key` per Slack
thread; the receiver still sets its `task_id`. A Slack mention's body is Slack's
`event_callback` JSON without Slack's verification `token`: `event` holds the `type`
(`app_mention`), the `channel`, the person's `user`, the `text`, `ts`, and `thread_ts` for a
mention in a thread.

To check a provider's signature yourself on a route of your own, without Cloud, use
`cayu.webhooks.verify_webhook_signature`.

### GitHub App events

An Agent bound to a [GitHub App connection](#connections) can start a task for each pull request
opened (or another event of the App's) in a repository its binding reaches. The handler is the
only place it names its events:

```python
import json

from cayu.server.cloud_webhooks import CloudWebhookDelivery
from cayu.tasks.creation import TaskCreate

app.require_connection("code", connectors=("github-app",), scopes=("pull_requests:read",))


def review_task(delivery: CloudWebhookDelivery) -> TaskCreate:
    pull = json.loads(delivery.body)["pull_request"]
    if pull["head"]["repo"]["fork"] or pull["author_association"] not in {"OWNER", "MEMBER"}:
        raise ValueError("Only the repository's own people's pull requests are reviewed.")
    return TaskCreate(type="review", assigned_agent_name="reviewer", input=delivery.task_input())


app.on_connection_event("code", events=["pull_request.opened"], task=review_task)
```

A task function can't wait for anything. A handler that has to look something up or tell another
service before the delivery is answered gives `on_connection_event` async functions of the
delivery: `check` runs before there is a task, so a refusal creates nothing, and `confirm` runs on
every send once the task is kept. Raising `cayu.server.cloud_webhooks.DeliveryRefused` answers
`404`, and Cloud drops the delivery. Any other exception answers `503`, and Cloud sends the
delivery again, which finds the same task. With `default=True` a handler takes only those of its
events that no other handler of the slot takes, whichever was added first.

The Release declares each slot's events from its handlers (`events` in the slot's declaration,
at most 32), so nothing else lists them. Cloud sends an event only to an Agent whose selected
Release declares it on a slot bound to the App's connection, whose binding reaches the event's
repository (`owner/name` or `owner/*`), and whose binding holds the scope that reads it:
`pull_requests:read` for `pull_request`, `pull_request_review` and
`pull_request_review_comment`, `issues:read` for `issues`, `contents:read` for `push`. No other
event reaches an Agent yet, nor one the App's own bot caused (a pull request the Agent opened
through the connection) or one without a repository. The portal's bind dialog, and
`cayu cloud connections bound --application AGENT --json` under `result.declared`, show the events each slot takes.

On a public repository anyone can open a pull request, and it wakes the Agent: treat its title,
body and code as untrusted. A task function that raises, as `review_task` does for a fork or an
outsider, makes the receiver answer `422`, and Cloud drops the delivery.

A Cayu Cloud from before slot events refuses slots that carry them. The Agent then declares its
slots without their events and logs a warning naming the slots whose events Cloud won't send;
once the install is upgraded, restart or redeploy the Agent.

An Organization admin turns the App's events on once, signed in as a person. First, in the
App's settings on GitHub, switch **Webhook: Active** on with a temporary URL: GitHub's API
can't turn an App's webhook on, and `enable` fails with `github_webhook_config_failed` until it
is. Then run `enable` with `--replace`, which is safe here because the temporary URL isn't a real
destination; without it, the command refuses to overwrite a webhook that's in use:

```console
$ cayu cloud connections github-events enable my-github-app --replace
The GitHub App of my-github-app now sends its webhook to https://api.cloud.example/v1/hooks/github/con_0123456789abcdef01234567.
In the App's settings on GitHub, grant the read permission each event needs and subscribe to those events; each installation's owner then accepts the new permissions.
```

Cloud sets the App's one webhook to that address with a new secret it keeps; nobody sees the
secret. Then, in GitHub:

1. Under **Permissions**, grant the read permission each event needs (Pull requests: Read for
   `pull_request`), and under **Subscribe to events** tick the matching events (Pull request).
2. The owner of each installation accepts the new permissions; until then GitHub sends those
   events for that installation to nobody.

Running `enable` again rotates the secret; deliveries signed with the one before still verify
until the run after it. `--json` prints Cloud's answer, `{"connection", "url"}`. The command
fails with:

| Code | Meaning |
| --- | --- |
| `github_webhook_in_use` | The App's webhook goes elsewhere. Check its current destination in GitHub before using `--replace`: moving it to Cloud stops deliveries to the previous destination. |
| `github_webhook_config_failed` | The App's webhook is off, so switch it on in GitHub with a temporary URL and run the command with `--replace`; or GitHub refused the webhook (422), or couldn't be reached or failed itself (502). The CLI shows GitHub's answer and the next step when possible, or a general explanation when the message contains an address. Fix the problem and run the command again. |
| `github_events_unavailable` | The connection isn't a GitHub App's, or this install can't take its events. |
| `connection_not_ready` | Cloud hasn't read the App yet: `cayu cloud connections check NAME`. |
| `connection_not_found` | The Organization has no connection by that name: `cayu cloud connections list`. |
| `person_required`, `admin_required` | Only an Organization admin signed in as a person turns events on, not an API key. |

A Cayu Cloud from before GitHub App events fails with `github_events_unavailable` too, saying it
predates them.

## Operator check

`cayu cloud service status` says whether the Agent's processes are up, not whether the Agent
works. An Agent can declare one route that checks that itself (its AI gateway answers, one live
workflow completes), and `cayu cloud service check` has Cayu Cloud call it after a deploy, with
the Agent's operator login, whatever the Agent's own sign-in:

```toml
[operator_check]
path = "/operator-check"   # required
method = "POST"            # optional: "POST" (the default) or "GET"
timeout_seconds = 30       # optional: 1 to 45
```

- `path` follows the same rules as `home` (see [Sign-in and home page](#sign-in-and-home-page)),
  and can't be under `/.cayu/`, which Cayu Cloud's Agent router serves itself, or under one of
  the `[webhooks] paths`, whose requests Cloud keeps while the Agent sleeps. Other keys are
  rejected like those in `[web]`. It requires `schema_version = 2`, and `cayu cloud deploy`
  checks it before uploading and fails with `manifest_invalid`.
- Like `[webhooks]`, it is not sent in the deployment request: Cayu Cloud reads it from the
  deployment root's uploaded `cayu-cloud.toml`, so a custom `--manifest` path that declares it,
  or a custom `--manifest` deploy whose root file declares it, is rejected.

Cayu Cloud calls exactly the declared route of the serving release and nothing else, through the
Agent router, with HTTP Basic `CAYU_OPERATOR_USERNAME` and `CAYU_OPERATOR_PASSWORD` (the login it
injects into every Agent process). The router passes that request on unchanged with either
`[sign_in]` mode. The app serves the route with `cayu.server.operator_check`:

```python
from cayu.server.operator_check import CheckFailed, OperatorCheck

check = OperatorCheck()


@check.step("ai_gateway")
async def ai_gateway() -> str:
    reply = await gateway.test_connection()
    if not reply.ok:
        raise CheckFailed(f"The gateway answered {reply.status}.")
    return f"Answered in {reply.elapsed_ms} ms"


app.include_router(check.router())  # POST /operator-check, operator login only
```

Steps run in order, plain or `async`, and a failed step doesn't stop the next. A step fails when
it raises: `CheckFailed` shows its message, any other exception only its type (the traceback
goes to the app's log). The route answers `200` with `{"ok": true, "summary", "checks": [{"name",
"ok", "detail", "duration_ms"}]}` when every step passes and `503` with `"ok": false` otherwise.
`router()` reads the operator login when it is called and raises `AuthConfigurationError` without
it; pass `path=`, `method=` and `auth=` (any server auth dependency) to serve it elsewhere or
protect it another way, and call `await check.run()` for the same report without a route. An app
that serves the route itself checks the same Basic login and answers the same JSON.

```bash
cayu cloud service check --application my-agent
cayu cloud service check --application my-agent --json
```

The command prints the verdict, the HTTP status, how long the check took, the summary and each
step, and a hint when the answer shows the route isn't set up for Cloud (for example `401`: the
route refused the operator login). `--json` prints the JSON envelope with `result.outcome`
(`passed` or `failed`), `http_status`, `duration_ms`, `deployment_id` and a bounded `body`. A
failed check exits `2` with `operator_check_failed` and the same result in the error. Cloud's
refusals exit `2` with their `code`: `operator_check_not_declared`, `service_not_running`,
`no_web_service`, `operator_check_timeout` (the check may still be running: read `service logs`
before running it again) or `agent_unreachable`.

A sleeping Agent wakes for the check. While Cloud reports `agent_starting` (the check wasn't
sent), the command asks again after Cloud's `Retry-After`, for up to `--wait-seconds` (300 by
default). It never sends a check twice otherwise, because a check can run a live workflow. Cloud
records who ran each check, on which Agent and release, when, and the result.

## Application database migration

An Agent that keeps its own tables beside Cayu's, such as a project generated with
`cayu new --with app-database`, declares the command that migrates them:

```toml
[database]
migrate = "alembic upgrade head"
```

- `[database]` is optional. Without it nothing changes: Cloud migrates only Cayu's own
  storage, and the deployment request is the same as before.
- `migrate` is required in `[database]`. It is a command, run from the project root
  without a shell, of at most 2048 characters. It reads the database from
  `CAYU_DATABASE_URL`, or from `CAYU_DATABASE_DIRECT_URL` when that is set.
  Other keys in `[database]` are rejected like those in `[web]`. It requires
  `schema_version = 2`, and `cayu cloud deploy` checks it before uploading and fails
  with `manifest_invalid`.
- The command is sent in the deployment request, so a custom `--manifest` path can
  declare it.
- A Cayu Cloud that doesn't run application migrations rejects the declaration.
  `cayu cloud deploy` then exits `2` with category `database_migration_unsupported`,
  and nothing is deployed. Deploy to a Cayu Cloud that runs them, or remove `[database]`
  and migrate the application's tables yourself.

`cayu cloud init` writes `migrate = "alembic upgrade head"` for a project generated with
`--with app-database` (`app-database` in `[tool.cayu.scaffold].capabilities`), and
reports it as `result.database.migrate`.
