"""The routes every Agent's web app reads, generated into `integrations/http/generated/`.

`GET /app/whoami`, `GET /app/settings`, `GET /app/overview`, `GET /app/task-runs` and
`/app/inbox`. Each file says `GENERATED.` in its first line: the generator owns it, and the
Agent supplies what only it knows (who a request's person is, its overview metrics, the
settings it reads from its environment, how its tasks group into runs) as arguments to
`build_generated_router`. A preset that has people composes them into its own `/app` router:
the `web-app` capability does with the Agent's operators (`scaffold_web_app.py`), and
the `organizations` capability (the b2b preset) with the organizations' members
(`scaffold_organizations.py`), who get no `/app/inbox`: theirs is Cayu's scoped inbox. The read routes the web app follows tag their
answer with Cayu's `cayu.server.etag`, so a read of an unchanged answer costs a 304.
"""

from __future__ import annotations

# The package the routes are generated into, relative to the project.
APP_ROUTES_PACKAGE = "integrations/http/generated"

_INIT_PY = '''"""GENERATED. The routes every Agent's web app reads, under /app, next to the Agent's own.

- `GET /app/whoami`: who is signed in and what their role allows (`whoami`);
- `GET /app/settings`: the Agent's managed settings (`settings`);
- `GET /app/overview`: the Agent's metrics and Cayu's inbox counts (`overview`);
- `GET /app/task-runs`: the Agent's Cayu tasks, one row per run (`task_runs`);
__INBOX_LINE__
The Agent supplies what only it knows, as arguments to `build_generated_router`: who a
request's person is and their role, its overview metrics, the settings it reads from its
environment, and how its tasks group into runs. Each module's `router` is usable on its
own, for an Agent that wants some of these routes and not others.

`settings`, `overview` and `task-runs` answer with an ETag (`cayu.server.etag`), so a read
of an unchanged answer costs a 304 with no body; the browser revalidates the page's reads.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from cayu import CayuApp
from fastapi import APIRouter

from integrations.http.generated import inbox, overview, settings, task_runs, whoami
from integrations.http.generated.overview import (
    Metric,
    OverviewContext,
    OverviewMetrics,
)
from integrations.http.generated.settings import FixedSetting
from integrations.http.generated.task_runs import RunKey, RunTitle, TaskReader
from integrations.http.generated.whoami import Person, PersonDependency


def build_generated_router(
    app: CayuApp,
    *,
    person: PersonDependency,
    application: str,
    overview_metrics: OverviewMetrics,
    fixed_settings: Callable[[], Sequence[FixedSetting]] | None = None,
    run_key: RunKey | None = None,
    run_title: RunTitle | None = None,
    read_tasks: TaskReader | None = None,
    inbox_page: str | None = None,
) -> APIRouter:
    """The generated routes, relative to /app. ``application`` is the Agent's name in Cayu
    Cloud, for the `cayu cloud settings` commands the Settings page shows.

__INBOX_COVERS__
    ``read_tasks`` reads the tasks `/app/task-runs` groups: by default as the person, through
    Cayu's resource-access policy; `task_runs.operator_tasks` reads every task, for an Agent
    whose people are its operators."""

    routes = APIRouter()
    routes.include_router(whoami.router(person))
    routes.include_router(
        settings.router(
            app, person=person, application=application, fixed=fixed_settings or tuple
        )
    )
    routes.include_router(
        overview.router(
            app,
            person=person,
            metrics=overview_metrics,
            inbox=inbox.counter(app, inbox_page),
        )
    )
__INBOX_ROUTES__    routes.include_router(
        task_runs.router(
            app,
            person=person,
            run_key=run_key or task_runs.default_run_key,
            run_title=run_title or task_runs.default_run_title,
            read_tasks=read_tasks or task_runs.scoped_tasks,
        )
    )
    return routes


__all__ = [
    "FixedSetting",
    "Metric",
    "OverviewContext",
    "OverviewMetrics",
    "Person",
    "PersonDependency",
    "build_generated_router",
]
'''

_CAYU_API_PY = '''"""GENERATED. Cayu's own API on this server, called in-process as the person behind a request.

What Cayu already serves (the inbox, its counts) is read through its own route instead of
being reimplemented: the request goes to this same server under `/api` without leaving the
process, with the person's credentials (Cayu Cloud's identity header, a cookie, or the
operator login), so Cayu checks them and applies its own rules, as on its dashboard.
"""

from __future__ import annotations

import os

import httpx
from fastapi import Request

# Where `cayu serve` serves Cayu's API.
CAYU_API_PATH = "/api"
# What the app says when Cayu doesn't let the person use its inbox, or doesn't answer.
INBOX_CLOSED = (
    "Cayu's inbox is open to this Agent's operators, not to you: they decide what waits on "
    "the Developer dashboard."
)
INBOX_SILENT = "Cayu's inbox didn't answer."
# What says who the person is, and where their request came from (Cayu refuses a
# cross-origin write from a signed-in browser).
FORWARDED_HEADERS = (
    "authorization",
    "x-cayu-identity",
    "cookie",
    "host",
    "origin",
    "referer",
    "sec-fetch-site",
)


def cayu_api_client(request: Request, *, timeout: float = 30.0) -> httpx.AsyncClient:
    """An HTTP client for Cayu's API on this server, as the person who sent ``request``.

    Close it after use (``async with``).
    """

    names = set(FORWARDED_HEADERS)
    configured = os.environ.get("CAYU_PROXY_IDENTITY_HEADER", "").strip().lower()
    if configured:
        names.add(configured)
    return httpx.AsyncClient(
        # Cayu's own 500 comes back as a response, as it would over the network, so the
        # routes' handling of a failed answer runs instead of the exception escaping.
        transport=httpx.ASGITransport(app=request.app, raise_app_exceptions=False),
        base_url=f"{request.url.scheme}://{request.url.netloc}{CAYU_API_PATH}",
        headers={
            name: value
            for name, value in request.headers.items()
            if name.lower() in names
        },
        timeout=timeout,
    )
'''

_WHOAMI_PY = '''"""GENERATED. `GET /app/whoami`: who is signed in, and what their role lets them do.

The web app's shell reads it once per page load for the profile menu, and hides actions a
role can't take (the server refuses them either way). The Agent decides who a request's
person is and which role they have: it passes a `PersonDependency` to
`build_generated_router`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

Role = Literal["admin", "developer", "member"]


@dataclass(frozen=True, slots=True)
class Person:
    """The person behind a request, as the web app shows them.

    `may_decide`: they may decide what waits for a person (approve, answer).
    `may_change`: they may change the Agent's state or settings, beyond their own work.
    """

    subject: str
    role: Role
    may_decide: bool
    may_change: bool
    name: str | None = None
    email: str | None = None


PersonDependency = Callable[[Request], Awaitable[Person]]


class PersonView(BaseModel):
    subject: str
    name: str | None
    email: str | None


class Whoami(BaseModel):
    person: PersonView
    role: Role
    may_decide: bool
    may_change: bool


def whoami(person: Person) -> Whoami:
    return Whoami(
        person=PersonView(subject=person.subject, name=person.name, email=person.email),
        role=person.role,
        may_decide=person.may_decide,
        may_change=person.may_change,
    )


def router(person: PersonDependency) -> APIRouter:
    routes = APIRouter()

    @routes.get("/whoami")
    async def get_whoami(signed_in: Person = Depends(person)) -> Whoami:  # noqa: B008
        return whoami(signed_in)

    return routes
'''

_SETTINGS_PY = '''"""GENERATED. `GET /app/settings`: the Agent's managed settings, and the ones that need a redeploy.

Every setting the application declares (`CayuApp.managed_settings()`: Cayu's own run
limits and retries, budget limits, and the Agent's `app.*` settings) with its value, where
the value comes from (set in Cayu Cloud, the setting's environment variable, or the
release's default), when a change applies,
and the `cayu cloud settings` commands that change it. A change is made in Cayu Cloud,
which checks the person's role and keeps who changed what; the web app shows the settings
and can't change them itself yet.

`read_only` lists what the Agent reads once when a process starts, from its environment
(`FixedSetting`): changing one needs a redeploy. The Agent names them.
"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from cayu import CayuApp
from cayu.managed_settings import ManagedSetting
from cayu.server.etag import tagged_json
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from integrations.http.generated.whoami import PersonDependency

Value = bool | int | float | str | None
Kind = Literal["bool", "int", "number", "choice", "text"]
Source = Literal["managed", "environment", "default"]

# Where a setting is listed, by the start of its key; the first match wins.
GROUPS = (
    ("config.run.limits.", "Run limits"),
    ("config.run.retry_policy.", "Model calls"),
    ("config.run.thinking.", "Model calls"),
    ("config.", "Runs"),
    ("budget.", "Budgets"),
    ("app.", "This Agent"),
    ("agent.", "Agents"),
    ("provider.", "Providers"),
    ("environment.", "Environments"),
)
APPLIES = {
    "live": "Right away, without a restart.",
    "next_session": "Sessions that start after the change.",
    "restart": "After the Agent next restarts.",
}
KINDS: dict[str, Kind] = {
    "bool": "bool",
    "int": "int",
    "number": "number",
    "enum": "choice",
    "string": "text",
    "secret_ref": "text",
}


@dataclass(frozen=True, slots=True)
class FixedSetting:
    """A setting the Agent reads from its environment when a process starts."""

    name: str
    label: str
    help: str
    # Why a change needs a redeploy.
    why: str
    env_var: str | None = None
    # The value in effect, as the code that uses it reads it.
    current: Callable[[], Value] | None = None
    # A check on the value in effect: a warning, or None.
    warn: Callable[[Value], str | None] | None = None


class LiveSettingRow(BaseModel):
    name: str
    key: str
    env_var: str | None
    group: str
    label: str
    help: str
    applies: str
    kind: Kind
    choices: list[str]
    minimum: int | float | None
    maximum: int | float | None
    blankOk: bool  # noqa: N815 (the web app's field name)
    # None when the setting has no value (an unset limit).
    # A list or map is its text, as Cayu Cloud keeps it: a,b or KEY=VALUE,KEY=VALUE.
    value: Value
    # managed (set in Cayu Cloud), environment (from env_var) or default (the
    # release's value).
    source: Source
    environment: str | None
    default: Value
    note: str
    error: str | None
    change: str
    reset: str


class FixedSettingRow(BaseModel):
    name: str
    env_var: str | None
    label: str
    help: str
    value: Value
    source: str | None
    needs: str
    why: str
    warning: str | None


class CloudState(BaseModel):
    # applied, stale (past its validity) or unreported (never read); None outside Cloud.
    state: str | None
    # What the last read did: ready, unavailable, schema_missing; None outside Cloud.
    status: str | None


class SettingsView(BaseModel):
    settings: list[LiveSettingRow]
    read_only: list[FixedSettingRow]
    managed: bool
    cloud: CloudState
    history: str


def settings_view(
    app: CayuApp, *, application: str, fixed: Sequence[FixedSetting] = ()
) -> SettingsView:
    controller = app.managed_settings_controller
    cloud = CloudState(
        state=None if controller is None else controller.state(),
        status=None if controller is None else controller.status,
    )
    return SettingsView(
        settings=[
            _live(app, setting, cloud, application)
            for setting in app.managed_settings()
        ],
        read_only=[_fixed(setting) for setting in fixed],
        managed=controller is not None,
        cloud=cloud,
        history=(
            f"cayu cloud settings list --application {shlex.quote(application)} "
            "shows each value and where it comes from"
        ),
    )


def router(
    app: CayuApp,
    *,
    person: PersonDependency,
    application: str,
    fixed: Callable[[], Sequence[FixedSetting]],
) -> APIRouter:
    # Only a signed-in person reads them; any role may.
    routes = APIRouter(dependencies=[Depends(person)])

    @routes.get("/settings")
    async def get_settings(request: Request, response: Response) -> SettingsView:
        # Unchanged settings cost a 304 with no body.
        return tagged_json(
            request,
            response,
            settings_view(app, application=application, fixed=fixed()),
        )

    return routes


def _live(
    app: CayuApp, setting: ManagedSetting, cloud: CloudState, application: str
) -> LiveSettingRow:
    controller = app.managed_settings_controller
    snapshot = None
    if controller is not None:
        # A restart setting applies the value read when the app was built.
        snapshot = (
            controller.build_snapshot
            if setting.applies == "restart"
            else controller.snapshot
        )
    reading = app.read_managed_setting(setting.key)
    source: Source = "managed" if reading.source == "cloud" else reading.source
    # A list reads as a tuple and a map as a dict; `validate_value` gives their
    # text, the form `default` already has. An unset one reads as empty: its
    # default says it is unset.
    value = (
        setting.default
        if source == "default"
        else setting.validate_value(reading.value)
    )
    errors = []
    if snapshot is not None and snapshot.values.get(setting.key) is None:
        # A refused value can be missing from `values`: Cloud reports it only as a conflict.
        errors += [
            f"The value set in Cayu Cloud is refused: {item.reason}."
            for item in snapshot.conflicts
            if item.key == setting.key
        ]
    if reading.refused is not None:
        errors.append(f"Refused: {reading.refused}.")
    quoted = shlex.quote(application)
    shown = (
        "VALUE"
        if value is None and setting.default is None
        else json.dumps(value if value is not None else setting.default)
    )
    return LiveSettingRow(
        name=setting.key,
        key=setting.key,
        env_var=setting.env,
        group=next(
            (label for prefix, label in GROUPS if setting.key.startswith(prefix)),
            "Other",
        ),
        label=setting.label,
        help=setting.description or "",
        applies=APPLIES[setting.applies],
        kind=KINDS[setting.type],
        choices=[choice.value for choice in setting.choices or ()],
        minimum=setting.minimum,
        maximum=setting.maximum,
        blankOk=setting.default is None,
        value=value,
        source=source,
        environment=None,
        default=setting.default,
        note=_note(setting, source, cloud),
        error=" ".join(errors) or None,
        change=f"cayu cloud settings set --application {quoted} "
        + shlex.quote(f"{setting.key}={shown}"),
        reset=f"cayu cloud settings unset --application {quoted} {shlex.quote(setting.key)}",
    )


def _note(setting: ManagedSetting, source: str, cloud: CloudState) -> str:
    if source == "environment":
        # The same whether or not Cloud answers; the view's `cloud` says that.
        return (
            f"From {setting.env} in the Agent's environment; a value set in "
            f"Cayu Cloud as {setting.key} takes its place."
        )
    if cloud.state == "unreported":
        why = (
            " (Cloud has no schema for this release yet)"
            if cloud.status == "schema_missing"
            else ""
        )
        return (
            f"Cayu Cloud's settings couldn't be read{why}, so {setting.key} as set there, if it "
            "is, doesn't apply yet; this is the value without it."
        )
    stale = (
        " Cayu Cloud hasn't answered for over five minutes; this is its last value."
        if cloud.state == "stale"
        else ""
    )
    if source == "managed":
        return f"Set in Cayu Cloud as {setting.key}.{stale}"
    if setting.default is None:
        return (
            f"Not set in the release; set {setting.key} in Cayu Cloud to set it.{stale}"
        )
    return f"The release's value; set {setting.key} in Cayu Cloud to change it.{stale}"


def _fixed(setting: FixedSetting) -> FixedSettingRow:
    problem = None
    value: Any = None
    if setting.current is not None:
        try:
            value = setting.current()
        except (RuntimeError, ValueError) as exc:
            problem = str(exc)
    return FixedSettingRow(
        name=setting.name,
        env_var=setting.env_var,
        label=setting.label,
        help=setting.help,
        value=value,
        source=None
        if setting.env_var is None
        else (
            "environment" if os.environ.get(setting.env_var, "").strip() else "default"
        ),
        needs="redeploy" if setting.env_var else "not a setting yet",
        why=setting.why,
        warning=problem or (setting.warn(value) if setting.warn else None),
    )
'''

_OVERVIEW_PY = '''"""GENERATED. `GET /app/overview`: the Agent's metrics and what waits for a person in Cayu's inbox.

- `metrics` come from the Agent's `OverviewMetrics` hook, the one function it writes for
  this page. It gets the signed-in person, so an Agent that several people or
  organizations share counts only what that person may see.
- `inbox` counts the items waiting in Cayu's inbox by kind, as far as Cayu lets the person
  see them (`inbox.py`). When it doesn't, or can't count them, `unavailable` says so instead
  of a total.

The answer carries an ETag (`cayu.server.etag`) of everything but `as_of`, which changes on
every read, so an overview that hasn't changed costs a 304 with no body. A client that gets
the 304 keeps the answer it has, `as_of` included: `as_of` is when that answer was built.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from cayu import CayuApp
from cayu.server.etag import tagged_json
from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel

from integrations.http.generated.whoami import Person, PersonDependency

_LOG = logging.getLogger(__name__)

INBOX_KINDS = {
    "approval": "Approvals",
    "question": "Questions",
    "recovery": "Interrupted sessions",
    "knowledge": "Knowledge proposals",
    "notice": "Notices",
}


@dataclass(frozen=True, slots=True)
class Metric:
    label: str
    value: str
    description: str | None = None


@dataclass(frozen=True, slots=True)
class OverviewContext:
    """What the Agent's metrics hook gets: its app, the person, and their request."""

    app: CayuApp
    person: Person
    request: Request


OverviewMetrics = Callable[[OverviewContext], Awaitable[Sequence[Metric]]]


class MetricView(BaseModel):
    label: str
    value: str
    description: str | None


class InboxKind(BaseModel):
    kind: str
    label: str
    count: int
    # Where to decide them: an app path, the Developer dashboard's (`/cayu/...`), or None.
    to: str | None


class InboxView(BaseModel):
    total: int
    by_kind: list[InboxKind]
    # What the empty table says.
    empty: str
    # Why there are no counts: the inbox isn't open to this person, or couldn't be counted.
    unavailable: str | None


class OverviewView(BaseModel):
    as_of: str
    metrics: list[MetricView]
    inbox: InboxView


InboxCounter = Callable[[Request, Person], Awaitable[InboxView]]


def inbox_view(answer: Mapping[str, Any], *, page: str | None, empty: str) -> InboxView:
    """Cayu's answer to an inbox count, as the Overview shows it. Each kind links to
    ``page`` filtered to it."""

    if not answer.get("complete"):
        reason = answer.get("unavailable_reason")
        return no_counts(
            "Cayu shows you only part of the inbox, so it gives no totals."
            if reason == "access_limited"
            else "Cayu couldn't count the whole inbox just now."
        )
    counts = answer.get("counts") or {}
    by_kind = [
        InboxKind(
            kind=kind,
            label=label,
            count=counts.get(kind, 0),
            to=None if page is None else f"{page}?kind={kind}",
        )
        for kind, label in INBOX_KINDS.items()
        if counts.get(kind)
    ]
    return InboxView(
        total=answer.get("total_count") or 0,
        by_kind=by_kind,
        empty=empty,
        unavailable=None,
    )


def no_counts(reason: str) -> InboxView:
    return InboxView(total=0, by_kind=[], empty=reason, unavailable=reason)


def router(
    app: CayuApp,
    *,
    person: PersonDependency,
    metrics: OverviewMetrics,
    inbox: InboxCounter,
) -> APIRouter:
    """`GET /overview`, relative to /app. ``inbox`` counts what waits for the person."""

    routes = APIRouter()

    @routes.get("/overview")
    async def get_overview(
        request: Request,
        response: Response,
        signed_in: Person = Depends(person),  # noqa: B008
    ) -> OverviewView:
        found = await metrics(
            OverviewContext(app=app, person=signed_in, request=request)
        )
        try:
            waiting = await inbox(request, signed_in)
        except Exception as error:
            # Whatever it fails with, the page keeps the Agent's metrics.
            _LOG.warning("The inbox couldn't be counted: %s", type(error).__name__)
            waiting = no_counts("What waits for you couldn't be counted.")
        view = OverviewView(
            as_of=datetime.now(UTC).isoformat(),
            metrics=[
                MetricView(
                    label=item.label, value=item.value, description=item.description
                )
                for item in found
            ],
            inbox=waiting,
        )
        # `as_of` changes on every read: tagged with it, the overview would never be unchanged.
        return tagged_json(
            request,
            response,
            view,
            tagged=view.model_dump(mode="json", exclude={"as_of"}),
        )

    return routes
'''

_TASK_RUNS_PY = '''"""GENERATED. `GET /app/task-runs`: the Agent's Cayu tasks, one row per run of its work.

The TaskRuns block in the web app lists these. A run is every task that did one piece of
the Agent's work: when a worker is lost and the work runs again as a new task, both tasks
are the same run. The Agent says which run a task belongs to with `run_key` (by default the
`run` its metadata names, else the task itself) and how a run is titled with `run_title`.

Tasks are read with `read_tasks`. By default that is as the signed-in person
(`await app.access(subject)`), so the list holds only the tasks Cayu's resource-access policy
lets them see. An Agent whose people are its operators, who see every task on the Developer
dashboard, passes `operator_tasks`. The list carries an ETag (`cayu.server.etag`), so a read
of unchanged runs costs a 304 with no body.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Literal

from cayu import CayuApp
from cayu.server.etag import tagged_json
from cayu.tasks import Task, TaskOrder, TaskQuery, TaskStatus
from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel

from integrations.http.generated.whoami import Person, PersonDependency

# How many of the newest tasks a listing groups.
TASK_WINDOW = 1000
# How many open tasks of one status a listing reads, the most one task query returns.
OPEN_TASK_READ = 1000

RunStatus = Literal[
    "queued",
    "scheduled",
    "running",
    "paused",
    "needs_attention",
    "completed",
    "partly_failed",
    "failed",
    # Every task read has ended, but not all of the run's tasks could be read, so it may
    # still have open work: never reported as ended.
    "partial",
]
_WAITING = {
    TaskStatus.PENDING,
    TaskStatus.WAITING_DEPENDENCIES,
    TaskStatus.WAITING_GROUP,
}
_ACTIVE = {TaskStatus.CLAIMED, TaskStatus.RUNNING}
_HELD = {TaskStatus.PAUSED, TaskStatus.BLOCKED}
_FAILED = {TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.DEPENDENCY_SKIPPED}
# Every status of a task that hasn't ended.
_OPEN = (*_WAITING, *_ACTIVE, *_HELD, TaskStatus.NEEDS_ATTENTION)

RunKey = Callable[[Task], str]
RunTitle = Callable[[Sequence[Task]], str]
# Reads the tasks a person may see: (app, subject, query) -> tasks.
TaskReader = Callable[[CayuApp, str, TaskQuery], Awaitable[Sequence[Task]]]


async def scoped_tasks(app: CayuApp, subject: str, query: TaskQuery) -> Sequence[Task]:
    """The tasks Cayu's resource-access policy lets ``subject`` see."""

    access = await app.access(subject)
    return await access.tasks.list(query)


async def operator_tasks(
    app: CayuApp, subject: str, query: TaskQuery
) -> Sequence[Task]:
    """Every task, for an Agent whose people are its operators: the person dependency has
    already checked who they are and their role."""

    if app.task_store is None:
        return []
    return await app.task_store.list_tasks(query)


def default_run_key(task: Task) -> str:
    run = (task.metadata or {}).get("run")
    return run if isinstance(run, str) and run else task.id


def default_run_title(tasks: Sequence[Task]) -> str:
    first = tasks[0]
    return first.title or first.type


class RunProgress(BaseModel):
    done: int
    total: int | None
    note: str | None


class TaskRun(BaseModel):
    id: str
    title: str
    task_type: str
    status: RunStatus
    started_at: str
    ended_at: str | None
    # Every task of the run, and every restart a worker gave one.
    attempts: int
    tasks: int
    # Not every task of the run could be read: `tasks`, `attempts` and `started_at` may
    # leave out older ones, and a status that would say it ended is `partial` instead.
    partial: bool = False
    # How far a running run's newest running task got, when its handler reports it.
    progress: RunProgress | None = None


async def run_progress(app: CayuApp, tasks: Sequence[Task]) -> RunProgress | None:
    store = app.task_progress_store
    active = [task for task in tasks if task.status in _ACTIVE]
    if store is None or not active:
        return None
    progress = await store.load_progress(active[-1].id)
    if progress is None:
        return None
    return RunProgress(
        done=progress.done,
        total=progress.total,
        note=app.redact_json(progress.note),
    )


def run_status(tasks: Sequence[Task], now: datetime) -> RunStatus:
    """What a run's tasks (oldest first) add up to: open while any task is."""

    statuses = [task.status for task in tasks]
    if any(status in _ACTIVE for status in statuses):
        return "running"
    if any(status is TaskStatus.NEEDS_ATTENTION for status in statuses):
        return "needs_attention"
    if any(status in _HELD for status in statuses):
        return "paused"
    waiting = [task for task in tasks if task.status in _WAITING]
    if waiting:
        later = all(
            task.available_at is not None and task.available_at > now
            for task in waiting
        )
        return "scheduled" if later else "queued"
    # Every task has ended.
    if all(status is TaskStatus.COMPLETED for status in statuses):
        return "completed"
    if all(status in _FAILED for status in statuses):
        return "failed"
    return "partly_failed"


def run_row(
    key: str,
    tasks: Sequence[Task],
    title: RunTitle,
    now: datetime,
    *,
    partial: bool = False,
) -> TaskRun:
    first = tasks[0]
    status = run_status(tasks, now)
    if partial and status in ("completed", "partly_failed", "failed"):
        # A task it didn't read may still be open.
        status = "partial"
    # Tasks that overlap may end in another order than they started: the run ends with the last.
    completed = [task.completed_at for task in tasks if task.completed_at is not None]
    ended = (
        max(completed, default=None)
        if status in ("completed", "partly_failed", "failed")
        else None
    )
    return TaskRun(
        id=key,
        title=title(tasks),
        task_type=first.type,
        status=status,
        started_at=_iso(first.started_at or first.created_at),
        ended_at=None if ended is None else _iso(ended),
        attempts=len(tasks) + sum(task.restart_count for task in tasks),
        tasks=len(tasks),
        partial=partial,
    )


async def list_task_runs(
    app: CayuApp,
    subject: str,
    *,
    task_type: str | None = None,
    limit: int = 50,
    run_key: RunKey = default_run_key,
    run_title: RunTitle = default_run_title,
    read_tasks: TaskReader = scoped_tasks,
    now: datetime | None = None,
    window: int = TASK_WINDOW,
) -> list[TaskRun]:
    """The newest runs first, of the tasks ``subject`` may see.

    It reads the newest ``window`` tasks; when that is all of them, every run is complete.
    When there are more, it also reads the open tasks of each status, so a run whose open
    task is older than the window still shows it as open. Those reads aren't one snapshot
    (a task can change status between them, and the task store has no cursor to read a
    status's tasks past one page), so then no run is reported as ended: a run whose tasks
    read have all ended says ``partial``, and every run sets ``partial``."""

    now = now or datetime.now(UTC)
    if app.task_store is None:
        # An Agent without a task store has no tasks.
        return []
    tasks = list(
        await read_tasks(
            app,
            subject,
            TaskQuery(type=task_type, order_by=TaskOrder.CREATED_AT_DESC, limit=window),
        )
    )
    partial = len(tasks) >= window
    if partial:
        seen = {task.id for task in tasks}
        for status in _OPEN:
            for task in await read_tasks(
                app,
                subject,
                TaskQuery(
                    type=task_type,
                    status=status,
                    order_by=TaskOrder.CREATED_AT_ASC,
                    limit=OPEN_TASK_READ,
                ),
            ):
                if task.id not in seen:
                    seen.add(task.id)
                    tasks.append(task)
    groups: dict[str, list[Task]] = {}
    for task in sorted(tasks, key=lambda item: item.created_at):
        groups.setdefault(run_key(task), []).append(task)
    rows = [
        run_row(key, items, run_title, now, partial=partial)
        for key, items in groups.items()
    ]
    rows.sort(key=lambda row: row.started_at, reverse=True)
    rows = rows[:limit]
    for row in rows:
        # One keyed read for each run that is running, and none for the others.
        if row.status == "running":
            row.progress = await run_progress(app, groups[row.id])
    return rows


def router(
    app: CayuApp,
    *,
    person: PersonDependency,
    run_key: RunKey = default_run_key,
    run_title: RunTitle = default_run_title,
    read_tasks: TaskReader = scoped_tasks,
) -> APIRouter:
    routes = APIRouter()

    @routes.get("/task-runs")
    async def get_task_runs(
        request: Request,
        response: Response,
        signed_in: Person = Depends(person),  # noqa: B008
        type: str | None = Query(default=None, min_length=1, max_length=200),  # noqa: A002
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[TaskRun]:
        runs = await list_task_runs(
            app,
            signed_in.subject,
            task_type=type,
            limit=limit,
            run_key=run_key,
            run_title=run_title,
            read_tasks=read_tasks,
        )
        # Unchanged runs cost a 304 with no body.
        return tagged_json(request, response, runs)

    return routes


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()
'''

_INBOX_PY = '''"""GENERATED. `/app/inbox`: Cayu's inbox for this application, as the signed-in person, for a
client of the Agent's own API that lists or decides what waits for a person.

- `GET /app/inbox` and `GET /app/inbox/counts` answer what Cayu's `GET /api/inbox` and
  `GET /api/inbox/counts` answer: what waits in the sessions of every agent the application
  registers, its knowledge proposals and its notices. `agent_name` narrows them to one
  agent's sessions, which leaves out proposals and notices: they belong to no agent.
  `role` narrows them to the notices the application raised for that role.
- `POST /app/inbox/{item_id}/settle` settles an item through Cayu's
  `POST /api/inbox/{item_id}/settle`; one Cayu doesn't show the person looks missing.

Each request goes to Cayu's own route in this process with the person's credentials
(`cayu_api`), so Cayu checks them and records the decision as theirs, exactly as on the
Developer dashboard. Nothing here widens what Cayu allows. When Cayu refuses the person
(a deployment whose `[tool.cayu.serve].auth` is `OPERATOR_ONLY_AUTH` refuses members),
these routes answer 403 with a message the app shows, never Cayu's 401, which the app
would take for an expired sign-in.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from cayu import CayuApp
from fastapi import APIRouter, Body, Depends, Query, Request
from fastapi.responses import JSONResponse

from integrations.http.generated.cayu_api import (
    INBOX_CLOSED,
    INBOX_SILENT,
    cayu_api_client,
)
from integrations.http.generated.overview import (
    InboxCounter,
    InboxView,
    inbox_view,
    no_counts,
)
from integrations.http.generated.whoami import Person, PersonDependency

logger = logging.getLogger(__name__)

# Where a person decides inbox items by default: the Developer dashboard's Inbox. An app
# with its own Inbox passes its path instead (`build_generated_router(inbox_page=...)`).
INBOX_PAGE = "/cayu/inbox"


def counter(app: CayuApp, inbox_page: str | None = None) -> InboxCounter:
    """The Overview's counts: Cayu's for the whole application, as the person may read them,
    so they are the ones `cayu inbox list` and the Developer dashboard show them."""

    async def counts(request: Request, person: Person) -> InboxView:
        try:
            async with cayu_api_client(request) as client:
                response = await client.get("/inbox/counts")
        except httpx.HTTPError as exc:
            logger.warning("%s %s", INBOX_SILENT, type(exc).__name__)
            return no_counts(INBOX_SILENT)
        if response.status_code in (401, 403):
            return no_counts(INBOX_CLOSED)
        if response.status_code >= 400:
            return no_counts(f"Cayu's inbox answered {response.status_code}.")
        return inbox_view(
            response.json(),
            page=inbox_page or INBOX_PAGE,
            empty=(
                "No approval, question, interrupted session, knowledge proposal or notice "
                "is waiting."
            ),
        )

    return counts


def router(*, person: PersonDependency) -> APIRouter:
    """The inbox routes, relative to /app."""

    # Only a signed-in person; Cayu decides what they may read and settle.
    routes = APIRouter(dependencies=[Depends(person)])

    @routes.get("/inbox")
    async def list_inbox(
        request: Request,
        limit: int = Query(50, ge=1, le=200),  # noqa: B008
        cursor: str | None = None,
        kind: str | None = None,
        q: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        role: str | None = None,
    ) -> JSONResponse:
        query = {
            "limit": limit,
            "cursor": cursor,
            "kind": kind,
            "q": q,
            "session_id": session_id,
            "agent_name": agent_name,
            "role": role,
        }
        return await _forward(request, "GET", "/inbox", params=_given(query))

    @routes.get("/inbox/counts")
    async def inbox_counts(
        request: Request,
        q: str | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        role: str | None = None,
    ) -> JSONResponse:
        query = {
            "q": q,
            "session_id": session_id,
            "agent_name": agent_name,
            "role": role,
        }
        return await _forward(request, "GET", "/inbox/counts", params=_given(query))

    @routes.post("/inbox/{item_id}/settle")
    async def settle(
        request: Request,
        item_id: str,
        body: dict[str, Any] = Body(...),  # noqa: B008
    ) -> JSONResponse:
        return await _forward(request, "POST", f"/inbox/{item_id}/settle", json=body)

    return routes


def _given(query: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in query.items() if value is not None}


async def _forward(
    request: Request, method: str, path: str, **kwargs: Any
) -> JSONResponse:
    """Cayu's answer to the same request, as the person behind ``request``."""

    status, content = await _call(request, method, path, **kwargs)
    return JSONResponse(content, status_code=status)


async def _call(
    request: Request, method: str, path: str, **kwargs: Any
) -> tuple[int, dict[str, Any]]:
    try:
        async with cayu_api_client(request) as client:
            response = await client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        logger.warning("%s %s", INBOX_SILENT, type(exc).__name__)
        return 503, {"detail": INBOX_SILENT}
    try:
        content = response.json()
    except ValueError:
        content = None
    # Cayu refuses the person outright: no sign-in it takes (401), or a role its inbox isn't
    # open to. Any other 403 keeps Cayu's own reason (an item for another reviewer, say).
    if response.status_code == 401 or _role_forbidden(content):
        return 403, {"detail": INBOX_CLOSED}
    if not isinstance(content, dict):
        content = {"detail": f"Cayu's inbox answered {response.status_code}."}
    return response.status_code, content


def _role_forbidden(content: Any) -> bool:
    detail = content.get("detail") if isinstance(content, dict) else None
    return isinstance(detail, dict) and detail.get("code") == "role_forbidden"
'''

_MEMBER_INBOX_PY = '''"""GENERATED. What waits for the signed-in person, for the Overview's counts.

An organization's member decides the approvals and questions of their own conversations.
Cayu's scoped routes list and settle those (`create_resource_router(inbox=True)`), so this
only counts them, by the same rule, and says whether the Agent's review policy wants them
read first (`GET /app/inbox-review`). Notices, knowledge proposals and interrupted sessions
are the operators', on the Developer dashboard.
"""

from __future__ import annotations

from cayu import CayuApp
from fastapi import APIRouter, Depends, Request

from integrations.http.generated.overview import InboxCounter, InboxView, inbox_view
from integrations.http.generated.whoami import Person, PersonDependency


def router(app: CayuApp, *, person: PersonDependency) -> APIRouter:
    # Only a signed-in person reads it.
    routes = APIRouter(dependencies=[Depends(person)])

    @routes.get("/inbox-review")
    async def review() -> dict[str, bool | str | None]:
        """Whether a decision needs the scoped human review, and the purpose to read it for."""
        return {
            "required": app.human_review_configured,
            "purpose": app.human_review_purpose,
        }

    return routes


def counter(app: CayuApp, inbox_page: str | None = None) -> InboxCounter:
    """The Overview's counts of what the person may decide. Without ``inbox_page``, a page
    of the app's own, they link nowhere."""

    async def counts(request: Request, person: Person) -> InboxView:
        access = await app.access(person.subject)
        answer = await access.inbox.counts()
        return inbox_view(
            answer.model_dump(mode="json"),
            page=inbox_page,
            empty="No approval or question is waiting in your conversations.",
        )

    return counts
'''

# What the package says and serves of the inbox: an Agent whose people are its operators
# forwards Cayu's; organizations' members have the scoped routes.
_OPERATOR_INBOX = {
    "__INBOX_LINE__": "- `/app/inbox`: Cayu's inbox for this Agent, read and settled as the person (`inbox`).\n",
    "__INBOX_COVERS__": """\
    `/app/inbox` and the Overview's counts cover the whole application: every agent it
    registers, its knowledge proposals and its notices, as far as Cayu lets the person see
    them. ``inbox_page`` is where the Overview sends a person to decide what waits: the
    app's own Inbox (for example `/inbox`), or by default the Developer dashboard's.""",
    "__INBOX_ROUTES__": "    routes.include_router(inbox.router(person=person))\n",
}
_MEMBER_INBOX = {
    "__INBOX_LINE__": "- `/app/inbox-review`: whether a decision needs a protected review first (`inbox`).\n",
    "__INBOX_COVERS__": """\
    The Overview counts what the person may decide: the approvals and questions of their own
    conversations, which `/app/resources/inbox` lists and settles. ``inbox_page`` is the app's
    page where they decide them; without one, the counts link nowhere.""",
    "__INBOX_ROUTES__": "    routes.include_router(inbox.router(app, person=person))\n",
}


_TASK_SERIES_PY = '''"""GENERATED. `/app/task-series`: the Agent's recurring work, as its task store keeps it.

A task series (`TaskStore.save_task_series`, or `reconcile_task_series` for the series the
Agent's configuration names) queues one task for each occurrence of its timetable. The
TaskSeries block in the web app shows them:

- `GET /app/task-series`: every stored series, by id, with its timetable, whether it is
  paused, its next occurrence and the task queued for it, and its last run and how it ended;
- `POST /app/task-series/{series_id}/pause` and `.../resume`: what `cayu task series pause`
  and `resume` do, for a role that may change things.

A series spans every task it queues, so these routes are for an Agent whose people are its
operators, who see every task on the Developer dashboard; Cayu's own `/api/task-series`
refuses a person whose task reads are scoped. The list carries an ETag (`cayu.server.etag`),
so a read of unchanged series costs a 304 with no body.

What a read costs: the store's list of series, then for each one a read of its next task,
a search of its own occurrences, newest first, for its last run, which usually ends on the
first page, a read for each retry of the occurrences shown, and a read of the series again
to check it didn't move on meanwhile.
"""

from __future__ import annotations

from typing import Literal

from cayu import CayuApp
from cayu.server.etag import tagged_json
from cayu.server.operator_sign_in import may_change_dependency
from cayu.tasks import (
    Task,
    TaskOrder,
    TaskQuery,
    TaskSeriesState,
    TaskStatus,
    TaskStore,
    task_occurrence,
)
from cayu.tasks.series import SERIES_PAUSED_CODE, SERIES_SKIPPED_CODE
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from integrations.http.generated.whoami import Person, PersonDependency

# Series read at a time: the most one `TaskStore.list_task_series` call returns.
SERIES_PAGE = 1000
# Occurrences read at a time while looking for a series' last run: the newest two are the
# occurrence queued now and the run before it. Occurrences withdrawn when the timetable
# changed can come between them, and the search reads on page by page.
OCCURRENCE_PAGE = 2
# What a series' store records on an occurrence it withdrew before it ran, when the
# timetable or the task changed (`save_task_series(requeue=True)`, `reconcile_task_series`).
WITHDRAWN = "task_series_occurrence_withdrawn"

_ENDED = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.DEPENDENCY_SKIPPED,
}

# How an occurrence ended. `skipped`: it started past its grace in a series that skips late
# occurrences, or a dependency was skipped; `not_run`: its series was paused or deleted
# before it ran (`series_task_handler` cancels it without running the work).
Outcome = Literal["completed", "failed", "cancelled", "skipped", "not_run"]


class Occurrence(BaseModel):
    # The task first queued for the occurrence; a retry has its own.
    task_id: str
    # When it was due: its time on the timetable, or the time a person moved it to.
    at: str
    # The status of its newest attempt.
    status: str
    attempts: int
    started_at: str | None
    ended_at: str | None
    # None while it hasn't ended.
    outcome: Outcome | None


class TaskSeriesView(BaseModel):
    id: str
    title: str
    task_type: str
    # Exactly one of `cron` (read in `timezone`) and `every_seconds`.
    cron: str | None
    every_seconds: int | None
    timezone: str
    paused: bool
    # Occurrences the series jumped over because nothing queued them in time.
    missed_occurrences: int
    last_missed_at: str | None
    updated_at: str
    # The occurrence queued now, while it hasn't ended.
    next: Occurrence | None
    # The newest occurrence before it, followed through its retries.
    last: Occurrence | None


def series_store(app: CayuApp) -> TaskStore | None:
    """The Agent's task store, if it keeps task series."""

    store = app.task_store
    return store if store is not None and store.supports_task_series else None


async def list_series(app: CayuApp) -> list[TaskSeriesView]:
    """Every stored series, in `series_id` order; none when the store keeps no series."""

    store = series_store(app)
    if store is None:
        return []
    states: list[TaskSeriesState] = []
    while True:
        page = await store.list_task_series(limit=SERIES_PAGE, offset=len(states))
        states.extend(page)
        if len(page) < SERIES_PAGE:
            break
    return [await series_view(store, state) for state in states]


async def series_view(store: TaskStore, state: TaskSeriesState) -> TaskSeriesView:
    """``state``'s row. Its reads aren't one snapshot: when the series moved on while they
    ran (an occurrence ended and the next was queued), the row is read again from the
    series as it is now, so a newly queued occurrence never shows as the last run."""

    while True:
        view = await _series_row(store, state)
        now = await store.load_task_series(state.series.series_id)
        if now is None or (now.revision, now.next_task_id) == (
            state.revision,
            state.next_task_id,
        ):
            return view
        state = now


async def _series_row(store: TaskStore, state: TaskSeriesState) -> TaskSeriesView:
    series = state.series
    recurrence = series.recurrence
    queued = (
        None
        if state.next_task_id is None
        else await store.load_task(state.next_task_id)
    )
    upcoming = None if queued is None else await _occurrence(store, queued)
    if upcoming is not None and upcoming.outcome is not None:
        # It has ended and nothing is queued after it: it is the last run.
        upcoming = None
    return TaskSeriesView(
        id=series.series_id,
        title=series.task.title or series.task.type,
        task_type=series.task.type,
        cron=recurrence.cron,
        every_seconds=recurrence.every_seconds,
        timezone=recurrence.timezone,
        paused=state.paused,
        missed_occurrences=state.missed_occurrences,
        last_missed_at=(
            None if state.last_missed_at is None else state.last_missed_at.isoformat()
        ),
        updated_at=state.updated_at.isoformat(),
        next=upcoming,
        last=await _last_run(
            store, state, after=None if upcoming is None else upcoming.task_id
        ),
    )


async def _last_run(
    store: TaskStore, state: TaskSeriesState, *, after: str | None
) -> Occurrence | None:
    """The newest occurrence other than ``after`` (the one queued now) that was not
    withdrawn before it started."""

    series_id = state.series.series_id
    offset = 0
    while True:
        page = await store.list_tasks(
            TaskQuery(
                # An occurrence's id is `<series>@<time>` (`occurrence_task_id`). Not
                # narrowed by the task type: a series' template may have changed since.
                q=f"{series_id}@",
                order_by=TaskOrder.CREATED_AT_DESC,
                limit=OCCURRENCE_PAGE,
                offset=offset,
            )
        )
        for task in page:
            found = task_occurrence(task)
            if found is None or found[0] != series_id or task.id == after:
                continue
            if task.retry_series is not None and task.retry_series.attempt > 1:
                continue
            if (
                task.status is TaskStatus.CANCELLED
                and (task.error or {}).get("code") == WITHDRAWN
            ):
                continue
            return await _occurrence(store, task)
        if len(page) < OCCURRENCE_PAGE:
            return None
        offset += OCCURRENCE_PAGE


async def _occurrence(store: TaskStore, first: Task) -> Occurrence | None:
    found = task_occurrence(first)
    if found is None:
        return None
    latest = first
    # A failed attempt of a series with a retry policy is retried as a task of its own.
    while latest.retry_series is not None and latest.retry_series.successor_task_id:
        successor = await store.load_task(latest.retry_series.successor_task_id)
        if successor is None:
            break
        latest = successor
    return Occurrence(
        task_id=first.id,
        at=(first.available_at or found[1]).isoformat(),
        status=latest.status.value,
        attempts=1 if latest.retry_series is None else latest.retry_series.attempt,
        started_at=None if first.started_at is None else first.started_at.isoformat(),
        ended_at=(
            latest.completed_at.isoformat()
            if latest.status in _ENDED and latest.completed_at is not None
            else None
        ),
        outcome=_outcome(latest),
    )


def _outcome(task: Task) -> Outcome | None:
    if task.status not in _ENDED:
        return None
    if task.status is TaskStatus.CANCELLED:
        code = (task.error or {}).get("code")
        if code == SERIES_PAUSED_CODE:
            return "not_run"
        if code == SERIES_SKIPPED_CODE:
            return "skipped"
        return "cancelled"
    if task.status is TaskStatus.DEPENDENCY_SKIPPED:
        return "skipped"
    if task.status is TaskStatus.COMPLETED:
        if task.result == {"series_paused": True}:
            return "not_run"
        if task.result == {"series_skipped": True}:
            return "skipped"
        return "completed"
    return "failed"


def router(app: CayuApp, *, person: PersonDependency) -> APIRouter:
    """The task series routes, relative to /app: every operator reads them, and a role
    that may change things pauses and resumes a series."""

    routes = APIRouter()
    changer = may_change_dependency(person)

    @routes.get("/task-series")
    async def get_task_series(
        request: Request,
        response: Response,
        signed_in: Person = Depends(person),  # noqa: B008
    ) -> list[TaskSeriesView]:
        # Unchanged series cost a 304 with no body.
        return tagged_json(request, response, await list_series(app))

    async def set_paused(series_id: str, paused: bool) -> TaskSeriesView:
        store = series_store(app)
        if store is None:
            raise HTTPException(404, "This Agent's task store keeps no task series.")
        try:
            state = await store.set_task_series_paused(series_id, paused)
        except KeyError:
            raise HTTPException(404, f"No task series {series_id}.") from None
        return await series_view(store, state)

    @routes.post("/task-series/{series_id:path}/pause")
    async def pause_task_series(
        series_id: str,
        signed_in: Person = Depends(changer),  # noqa: B008
    ) -> TaskSeriesView:
        """Pause a series: an occurrence that ends queues nothing more."""

        return await set_paused(series_id, True)

    @routes.post("/task-series/{series_id:path}/resume")
    async def resume_task_series(
        series_id: str,
        signed_in: Person = Depends(changer),  # noqa: B008
    ) -> TaskSeriesView:
        """Resume a series; its next occurrence is queued if nothing is."""

        return await set_paused(series_id, False)

    return routes
'''


def task_series_route_files() -> dict[str, str]:
    """`/app/task-series`, for an Agent whose people are its operators."""

    return {f"{APP_ROUTES_PACKAGE}/task_series.py": _TASK_SERIES_PY}


def app_route_files(*, members: bool = False) -> dict[str, str]:
    """The generated route modules, by their path in the project. With ``members``, the app's
    people are organizations' members, who can't use Cayu's operator API: nothing forwards
    to it, and the Overview counts each person's own inbox."""

    init = _INIT_PY
    for placeholder, text in (_MEMBER_INBOX if members else _OPERATOR_INBOX).items():
        init = init.replace(placeholder, text)
    return {
        f"{APP_ROUTES_PACKAGE}/{name}": text
        for name, text in (
            ("__init__.py", init),
            *(() if members else (("cayu_api.py", _CAYU_API_PY),)),
            ("whoami.py", _WHOAMI_PY),
            ("settings.py", _SETTINGS_PY),
            ("overview.py", _OVERVIEW_PY),
            ("task_runs.py", _TASK_RUNS_PY),
            ("inbox.py", _MEMBER_INBOX_PY if members else _INBOX_PY),
        )
    }


def cloud_application_slug(name: str) -> str:
    """The application slug `cayu cloud init` makes from a project's name, or the name itself
    when it makes none (init then asks for another name): the application the Settings page's
    `cayu cloud settings` commands name until Cayu Cloud says which it runs the Agent as."""

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_project import _application_slug

    try:
        return _application_slug(name)
    except CloudApiError:
        return name
