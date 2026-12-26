"""The `organizations` capability of ``cayu new``, which the ``b2b`` preset turns on.

It goes on top of the agent preset's files, the app-database convention and the web app, and
adds what an application serving several businesses needs: organizations and memberships
in its own tables, and a policy that turns a person's current membership into
Cayu resource-access grants. The application decides who belongs where; Cayu enforces the
result on every read, listing and background step.

The web app's people become the organizations' members. `served_app_files`
(`scaffold_web_app.py`) gives the app with the organizations layer and the generated routes;
this module gives the Agent's router (`integrations/http/__init__.py`), which signs members in
through `integrations/sign_in.py` (a demonstration login under `cayu serve --dev`, Cayu
Cloud's sign-in or an OIDC bearer token otherwise). The Developer dashboard reads every
conversation, so `[tool.cayu.serve].auth` becomes `OPERATOR_ONLY_AUTH`: the Agent's operators
keep it, and members reach their data only through `/app`.
"""

from __future__ import annotations

from cayu._operator_credentials import (
    ENVIRONMENT_OPERATOR_AUTH_TARGET,
    ENVIRONMENT_OPERATOR_ONLY_AUTH_TARGET,
)
from cayu.cli import scaffold_app_knowledge
from cayu.cli.scaffold_app_routes import cloud_application_slug
from cayu.cli.scaffold_app_web import ORGANIZATIONS as ORGANIZATIONS_LAYER
from cayu.cli.scaffold_plan import ORGANIZATIONS, ApplicationPlan
from cayu.cli.scaffold_web_app import served_app_files

_MODELS_APPEND = '''

class Organization(Base):
    """A business this application serves. Its ID has no '/', so it is one segment of the
    routes' paths, as in `/app/organizations/{organization}/members`."""

    __tablename__ = "organizations"
    __table_args__ = (CheckConstraint("strpos(id, '/') = 0"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))


class Membership(Base):
    """One person's membership of an organization."""

    __tablename__ = "memberships"
    __table_args__ = (
        UniqueConstraint("subject", "organization_id"),
        CheckConstraint("role in ('member', 'admin')"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    subject: Mapped[str] = mapped_column(String(200))
    organization_id: Mapped[str] = mapped_column(
        ForeignKey(f"{SCHEMA}.organizations.id", ondelete="CASCADE")
    )
    # `admin` may add, change and remove the organization's members. It is this application's
    # decision only: it never widens what Cayu lets anyone see.
    role: Mapped[str] = mapped_column(String(16), server_default="member")


class AccessRevision(Base):
    """Raised on every membership change, so Cayu rechecks access it admitted before it."""

    __tablename__ = "access_revision"

    id: Mapped[int] = mapped_column(primary_key=True)
    revision: Mapped[int] = mapped_column(BigInteger)
'''

_MIGRATION = '''"""Organizations and memberships.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "organizations",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.CheckConstraint("strpos(id, '/') = 0"),
        schema="app",
    )
    op.create_table(
        "memberships",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("subject", sa.String(length=200), nullable=False),
        sa.Column(
            "organization_id",
            sa.String(length=64),
            sa.ForeignKey("app.organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.UniqueConstraint("subject", "organization_id"),
        schema="app",
    )
    op.create_table(
        "access_revision",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("revision", sa.BigInteger(), nullable=False),
        schema="app",
    )


def downgrade() -> None:
    for table in ("access_revision", "memberships", "organizations"):
        op.drop_table(table, schema="app")
'''

_ORGANIZATIONS_PY = '''"""Organizations and memberships: who belongs where, owned by this application.

The tables are this application's (`database/models.py`, `migrations/`). `cayu.memberships`
reads and changes its memberships (`database/memberships.py`), turns a person's current
memberships into Cayu resource-access grants (`policies/access.py`) and gives a new
conversation its sharing labels (`conversation_labels`). What roles mean here is this
application's own decision, and so is any grouping of people inside an organization (teams,
projects): add its tables here and its rules in `policies/access.py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal


def app_role(roles: Iterable[str]) -> Literal["admin", "member"]:
    """The role the web app shows a person: `admin` when they are an admin of any of their
    organizations, else `member`.

    It only words the profile menu and hides what they can't do; every change is still
    checked against the one organization it touches (`role` on that membership).
    """

    return "admin" if "admin" in roles else "member"
'''

_MEMBERSHIPS_PY = '''"""This application's memberships, read and changed through `cayu.memberships`.

`memberships()` reads and writes the `memberships` and `access_revision` tables in the `app`
schema (migrations 0002 and 0003) over this application's own connection pool. Every change
raises the access revision, so Cayu refuses any decision read before it, and no change
leaves an organization without its last admin. `uv run --no-sync cayu memberships
list|add|remove` does the same from the command line.
"""

from __future__ import annotations

from functools import cache

from cayu.memberships import PostgresMemberships

from database.session import engine


@cache
def memberships() -> PostgresMemberships:
    """The store, which takes a connection from the application's pool for each read or
    change; nothing connects until the first one."""

    return PostgresMemberships(_connect)


def _connect():
    return engine().raw_connection()
'''


_ACCESS_POLICY_PY = '''"""Who may see and continue which conversations, from current membership.

`cayu.memberships`' policy over this application's memberships. Each person sees their own
conversations and those shared with an organization they belong to, and nothing of any
other organization. Only the owner continues, changes or deletes a conversation. Cayu
applies this to sessions, tasks and artifacts on every read, listing and background step,
asking the policy again each time, so a removed member loses access at their next step. For
other rules, such as sharing with groups of this application's own, write your own
`ResourceAccessPolicy` here. See `uv run --no-sync cayu guide b2b`.
"""

from __future__ import annotations

from cayu.memberships import MembershipAccessPolicy

from database.memberships import memberships


def build_access_policy() -> MembershipAccessPolicy:
    return MembershipAccessPolicy(memberships())
'''

_DEMO_SEED_PY = '''"""Demonstration organizations and people: `uv run --no-sync python -m operations.demo_seed`.

Two organizations share this one database and agent, for local development and tests only:
it refuses a database that already holds other organizations. Running it again adds no
duplicates.
"""

from __future__ import annotations

import asyncio

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from database import models
from database.memberships import memberships
from database.session import session

DEMO_ORGANIZATIONS = {"acme": "Acme", "globex": "Globex"}
# (subject, organization, role)
DEMO_MEMBERS = (
    ("alice", "acme", "admin"),
    ("carol", "acme", "member"),
    ("dave", "globex", "admin"),
    ("bob", "globex", "member"),
)


def seed() -> None:
    with session() as db:
        others = db.scalar(
            select(func.count())
            .select_from(models.Organization)
            .where(models.Organization.id.not_in(DEMO_ORGANIZATIONS))
        )
        if others:
            raise RuntimeError(
                "This database holds real organizations; seed demonstration data elsewhere."
            )
        for identifier, name in DEMO_ORGANIZATIONS.items():
            db.execute(
                insert(models.Organization)
                .values(id=identifier, name=name)
                .on_conflict_do_nothing()
            )
        db.commit()
    asyncio.run(_add_members())


async def _add_members() -> None:
    for subject, organization, role in DEMO_MEMBERS:
        await memberships().add(subject, organization, role=role)


def main() -> None:
    seed()
    print(
        f"Seeded {len(DEMO_ORGANIZATIONS)} organizations and {len(DEMO_MEMBERS)} members."
    )


if __name__ == "__main__":
    main()
'''

_CONFTEST_DOC = '''"""Fixtures shared by the PostgreSQL tests, and what a run without PostgreSQL left out.

The tests that read and write the application's tables need PostgreSQL
(`CAYU_TEST_POSTGRES_DSN`); among them are the ones that check one organization can't see
another's data. Without it they are skipped, and the run ends by naming them and saying how to
run them. `CAYU_REQUIRE_POSTGRES_TESTS=1` makes them fail instead, as in the generated CI.
"""
'''
# What tests/conftest.py imports for the PostgreSQL tests, and its summary of those skipped.
_CONFTEST_IMPORTS = """# `database` gives each test a fresh PostgreSQL database.
from test_app_database import SKIPPED, database  # noqa: F401
"""
_CONFTEST_HOOKS = """def pytest_terminal_summary(terminalreporter) -> None:
    skipped = [
        report
        for report in terminalreporter.stats.get("skipped", [])
        if SKIPPED in str(report.longrepr)
    ]
    if not skipped:
        return
    terminalreporter.write_sep(
        "=",
        f"{len(skipped)} tests that need PostgreSQL didn't run",
        yellow=True,
        bold=True,
    )
    for report in skipped:
        terminalreporter.write_line(f"  {report.nodeid}")
    terminalreporter.write_line(
        "They include the checks that one organization can't see another's data. "
        'Run `eval "$(uv run --no-sync cayu dev postgres up --export)"` for a throwaway '
        "PostgreSQL, or set CAYU_TEST_POSTGRES_DSN to a server where they may create "
        "databases, and run pytest again (README, Organizations and sharing). "
        "CAYU_REQUIRE_POSTGRES_TESTS=1 makes them fail instead of skipping."
    )
"""
_CONFTEST_PY = f"{_CONFTEST_DOC}\n{_CONFTEST_IMPORTS}\n\n{_CONFTEST_HOOKS}"

_TEST_ORGANIZATIONS_PY = '''"""Organizations share one database and agent; `cayu.memberships` decides who sees what.

Cayu's own suite tests the policy's rules. These check this application's wiring: its
policy is the library's, and its tables are the shape the library's store relies on
(`CAYU_TEST_POSTGRES_DSN`).
"""

from __future__ import annotations

import asyncio

import pytest
from alembic import command
from sqlalchemy.exc import IntegrityError
from test_app_database import ALEMBIC, requires_postgres

from cayu.memberships import (
    MembershipAccessPolicy,
    UnknownOrganization,
    check_membership_tables,
)
from database import models
from database.memberships import memberships
from database.session import engine, session
from operations.demo_seed import seed
from policies.access import build_access_policy


def test_the_access_policy_is_cayus_membership_policy() -> None:
    policy = build_access_policy()
    assert type(policy) is MembershipAccessPolicy
    # Cayu stores it with every piece of work it admits; another one refuses that work.
    assert policy.authority == "b2b-membership-v1"


@requires_postgres
def test_the_tables_are_the_shape_cayu_memberships_needs(database) -> None:
    command.upgrade(ALEMBIC, "head")
    connection = engine().raw_connection()
    try:
        check_membership_tables(connection)
    finally:
        connection.close()
    seed()
    seed()
    assert [
        item.subject for item in asyncio.run(memberships().of_organization("acme"))
    ] == [
        "alice",
        "carol",
    ]


@requires_postgres
def test_a_membership_is_of_an_organization_that_exists(database) -> None:
    command.upgrade(ALEMBIC, "head")
    seed()
    with pytest.raises(UnknownOrganization):
        asyncio.run(memberships().add("mallory", "initech"))
    # An organization's ID is one segment of the routes' paths.
    with session() as db, pytest.raises(IntegrityError):
        db.add(models.Organization(id="acme/eu", name="Acme EU"))
        db.commit()
'''


_ROLES_MIGRATION = '''"""Membership roles: `member` or `admin`.

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "memberships",
        sa.Column(
            "role", sa.String(length=16), server_default="member", nullable=False
        ),
        schema="app",
    )
    op.create_check_constraint(
        "memberships_role_check",
        "memberships",
        "role in ('member', 'admin')",
        schema="app",
    )


def downgrade() -> None:
    op.drop_constraint(
        "memberships_role_check", "memberships", schema="app", type_="check"
    )
    op.drop_column("memberships", "role", schema="app")
'''

_SETTINGS_APPEND = """

def configured_sign_in() -> str:
    \"\"\"How people sign in to the application's routes outside `cayu serve --dev`: `cloud`,
    Cayu Cloud's sign-in (the default), or `oidc`, a bearer token your identity provider
    issues (CAYU_OIDC_ISSUER and CAYU_OIDC_AUDIENCE).\"\"\"

    value = (os.environ.get("APP_SIGN_IN") or "cloud").strip()
    if value not in {"cloud", "oidc"}:
        raise ValueError("APP_SIGN_IN must be `cloud` or `oidc`.")
    return value
"""

_SIGN_IN_PY = '''"""How a request becomes a verified person: the one sign-in seam every route uses.

`build_authenticate` returns `authenticate(request) -> subject`.

- `cayu serve --dev` signs in the demonstration people of `operations/demo_seed.py` with a
  signed cookie, and nobody else. Nothing else serves it.
- Otherwise `APP_SIGN_IN` selects Cayu Cloud's sign-in (`cloud`) or a bearer token from your
  identity provider (`oidc`). The subject is that provider's ID for the person, so memberships
  are keyed on it. An organization claim is never trusted: membership comes from this
  application's tables.

Until a production sign-in is configured, every route answers 503 and lets nobody in.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, Request

from cayu.server.auth import AuthConfigurationError
from cayu.server.oidc import OidcBearerAuth
from cayu.server.proxy_identity import ProxyIdentityAuth
from configuration.settings import configured_sign_in
from operations.demo_seed import DEMO_MEMBERS

logger = logging.getLogger(__name__)

Authenticate = Callable[[Request], Awaitable[str]]
DEMO_COOKIE = "demo_session"
DEMO_SUBJECTS = frozenset(member[0] for member in DEMO_MEMBERS)


class DemoSignIn:
    """Development only: a signed cookie naming one demonstration person. Its key lives in
    this process alone, so a restart signs everyone out."""

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def cookie(self, subject: str) -> str:
        if subject not in DEMO_SUBJECTS:
            raise HTTPException(404, "No such demonstration person.")
        return f"{subject}.{self._signature(subject)}"

    async def __call__(self, request: Request) -> str:
        subject, _, signature = request.cookies.get(DEMO_COOKIE, "").partition(".")
        if subject in DEMO_SUBJECTS and hmac.compare_digest(
            signature, self._signature(subject)
        ):
            return subject
        raise HTTPException(401, "Sign in first.")

    def _signature(self, subject: str) -> str:
        return hmac.new(self._key, subject.encode(), hashlib.sha256).hexdigest()


def build_authenticate(*, development: bool) -> Authenticate:
    if development:
        return DemoSignIn()
    try:
        if configured_sign_in() == "oidc":
            return _oidc(OidcBearerAuth.from_environment())
        return _cloud(ProxyIdentityAuth.from_environment())
    except AuthConfigurationError as exc:
        return _unavailable(str(exc))


def _oidc(verifier: OidcBearerAuth) -> Authenticate:
    async def authenticate(request: Request) -> str:
        return (await verifier(request)).subject

    return authenticate


def _cloud(proxy: ProxyIdentityAuth) -> Authenticate:
    # Only the identity Cayu Cloud's router signed, never its operator fallback.
    person = proxy.product_dependency()

    async def authenticate(request: Request) -> str:
        return (await person(request)).subject_id

    return authenticate


def _unavailable(reason: str) -> Authenticate:
    # The reason names settings, so it goes to the log, not to whoever is calling.
    logger.warning("The application's sign-in isn't configured: %s", reason)

    async def authenticate(request: Request) -> str:
        raise HTTPException(503, "Sign-in isn't configured.")

    return authenticate
'''

_HTTP_PY = '''"""THE AGENT'S OWN. The application's HTTP API, which `cayu serve` serves under /app
([tool.cayu.serve] routers in pyproject.toml).

- /app/resources/...: Cayu's scoped routes for conversations, tasks and runs. Each answers
  only what the signed-in person may see; a foreign ID looks missing.
- /app/me and /app/conversation-labels: who is signed in, their memberships, and the labels a
  new conversation they share takes. The active organization a client shows is only a filter
  and a default: it never grants anything.
- /app/organizations/{organization}/members: the members, which an organization's admins
  add, change and remove.
- /app/whoami, /app/settings, /app/overview, /app/task-runs and /app/inbox: the routes every
  Agent's web app reads (integrations/http/generated/), given this application's people and
  roles (`person` below), its overview metrics (`overview_metrics.py`) and the settings it
  reads from its environment (`fixed_settings.py`).
- /app/dev/sign-in and /app/dev/people: the demonstration login and sign-out, served
  only by `cayu serve --dev`.
"""

from __future__ import annotations

import os
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from cayu import CayuApp
from cayu.memberships import (
    LastAdmin,
    Member,
    MemberChange,
    NotAnAdmin,
    RemoveMember,
    SetMember,
    Sharing,
    UnknownOrganization,
    conversation_labels,
)
from cayu.server.app_errors import AppErrorRoute
from cayu.server.resource_access import create_resource_router
from database.memberships import memberships
from domain.organizations import app_role
from integrations.http.fixed_settings import fixed_settings
from integrations.http.generated import Person, build_generated_router
from integrations.http.overview_metrics import overview_metrics
from integrations.sign_in import (
    DEMO_COOKIE,
    DEMO_SUBJECTS,
    DemoSignIn,
    build_authenticate,
)


# The length of `memberships.subject`.
MEMBER_SUBJECT_LENGTH = 200
# The agent the web interface starts conversations with.
AGENT_NAME = "__AGENT_NAME__"
# The Agent's application in Cayu Cloud when Cloud doesn't say (CAYU_CLOUD_APPLICATION_ID):
# the slug `cayu cloud init` makes from the project's name.
CLOUD_APPLICATION = "__CLOUD_APPLICATION__"


class DemoSignInRequest(BaseModel):
    subject: str


class LabelsRequest(BaseModel):
    organization: str
    sharing: Sharing


class MemberRequest(BaseModel):
    role: Literal["member", "admin"] = "member"


def build_router(app: CayuApp, *, development: bool) -> APIRouter:
    authenticate = build_authenticate(development=development)
    # Raising cayu.server.app_errors.NotFound, Forbidden, Conflict or Invalid answers 404,
    # 403, 409 or 422 with its message; see `cayu guide app-ui`.
    router = APIRouter(prefix="/app", route_class=AppErrorRoute)
    router.include_router(create_resource_router(app, authenticate=authenticate))

    async def signed_in(request: Request) -> str:
        return await authenticate(request)

    async def person(request: Request) -> Person:
        """The signed-in person for the generated routes. Their role is `admin` when they
        administer any of their organizations; changing members is still checked per
        organization.

        They decide Cayu's inbox items through `/app/inbox` only under `cayu serve --dev`,
        where Cayu's API is open. Deployed, `OPERATOR_ONLY_AUTH` refuses the members Cayu
        Cloud signs in, so the Agent's operators decide on the Developer dashboard; Cayu
        refuses or allows either way."""

        subject = await authenticate(request)
        role = app_role(
            record.role for record in await memberships().of_subject(subject)
        )
        return Person(
            subject=subject,
            role=role,
            may_decide=development,
            may_change=role == "admin",
        )

    router.include_router(
        build_generated_router(
            app,
            person=person,
            application=cloud_application(),
            overview_metrics=overview_metrics,
            fixed_settings=fixed_settings,
        )
    )

    @router.get("/me")
    async def me(subject: str = Depends(signed_in)) -> dict:
        records = await memberships().of_subject(subject)
        return {
            "subject": subject,
            "agent_name": AGENT_NAME,
            "memberships": [_member(item) for item in records],
        }

    @router.post("/conversation-labels")
    async def labels(body: LabelsRequest, subject: str = Depends(signed_in)) -> dict:
        record = await _membership(subject, body.organization)
        if record is None:
            raise HTTPException(403, "You aren't a member of that organization.")
        try:
            return conversation_labels(
                subject=subject, membership=record.membership, sharing=body.sharing
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/organizations/{organization}/members")
    async def members(
        organization: str, subject: str = Depends(signed_in)
    ) -> list[dict]:
        if await _membership(subject, organization) is None:
            raise HTTPException(404, "Organization unavailable.")
        return [
            _member(item) for item in await memberships().of_organization(organization)
        ]

    # A member ID is the identity provider's opaque subject, which may contain '/'.
    @router.put("/organizations/{organization}/members/{member:path}")
    async def put_member(
        organization: str,
        member: str,
        body: MemberRequest,
        subject: str = Depends(signed_in),
    ) -> dict:
        await _require_admin(subject, organization)
        _require_subject(member)
        await _change_members(subject, organization, SetMember(member, body.role))
        return {"subject": member, "organization": organization, **body.model_dump()}

    @router.delete(
        "/organizations/{organization}/members/{member:path}", status_code=204
    )
    async def delete_member(
        organization: str, member: str, subject: str = Depends(signed_in)
    ) -> Response:
        await _require_admin(subject, organization)
        _require_subject(member)
        await _change_members(subject, organization, RemoveMember(member))
        return Response(status_code=204)

    if isinstance(authenticate, DemoSignIn):
        demo = authenticate

        @router.get("/dev/people")
        async def demo_people() -> list[str]:
            return sorted(DEMO_SUBJECTS)

        @router.post("/dev/sign-in", status_code=204)
        async def demo_sign_in(body: DemoSignInRequest) -> Response:
            response = Response(status_code=204)
            response.set_cookie(
                DEMO_COOKIE, demo.cookie(body.subject), httponly=True, samesite="strict"
            )
            return response

        @router.delete("/dev/sign-in", status_code=204)
        async def demo_sign_out() -> Response:
            response = Response(status_code=204)
            response.delete_cookie(DEMO_COOKIE, httponly=True, samesite="strict")
            return response

    return router


def cloud_application() -> str:
    """The application the Settings page's `cayu cloud settings` commands name: the one
    Cayu Cloud runs this Agent as, else the one `cayu cloud init` would create. Never the
    specialist's name, which can differ from both."""

    return os.environ.get("CAYU_CLOUD_APPLICATION_ID", "").strip() or CLOUD_APPLICATION


def _member(record: Member) -> dict:
    return {
        "subject": record.subject,
        "organization": record.organization,
        "role": record.role,
    }


async def _membership(subject: str, organization: str) -> Member | None:
    records = await memberships().of_subject(subject)
    return next((item for item in records if item.organization == organization), None)


async def _require_admin(subject: str, organization: str) -> None:
    record = await _membership(subject, organization)
    if record is None:
        raise HTTPException(404, "Organization unavailable.")
    if record.role != "admin":
        raise HTTPException(403, "Only the organization's admins manage its members.")


def _require_subject(member: str) -> None:
    if not member or member != member.strip() or len(member) > MEMBER_SUBJECT_LENGTH:
        raise HTTPException(
            422,
            f"A member is a non-blank ID of at most {MEMBER_SUBJECT_LENGTH} characters.",
        )
    # A URL can't carry these segments as they are: clients resolve them first.
    if {".", ".."} & set(member.split("/")):
        raise HTTPException(422, "A member ID has no '.' or '..' path segments.")


async def _change_members(caller: str, organization: str, change: MemberChange) -> None:
    """Change the organization's members as `caller`: `cayu.memberships` locks its admins'
    rows, so the caller is still an admin when it happens and at least one admin remains
    afterwards."""

    try:
        await memberships().change_as_admin(caller, organization, change)
    except NotAnAdmin:
        raise HTTPException(
            403, "Only the organization's admins manage its members."
        ) from None
    except LastAdmin:
        raise HTTPException(409, "An organization keeps at least one admin.") from None
    except UnknownOrganization:
        raise HTTPException(404, "Organization unavailable.") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
'''


_FIXED_SETTINGS_PY = '''"""THE AGENT'S OWN. The settings this Agent reads from its environment when a process starts.

The web app's Settings page lists them under "Need a redeploy", next to the managed
settings Cayu Cloud changes while the Agent runs. Secrets (API keys, the database URL) are
left out: the page would show their values.
"""

from __future__ import annotations

from configuration.settings import (
    configured_model,
    configured_provider_choice,
    configured_sign_in,
)
from integrations.http.generated import FixedSetting


def fixed_settings() -> tuple[FixedSetting, ...]:
    return (
        FixedSetting(
            name="provider",
            env_var="CAYU_PROVIDER",
            label="Model provider",
            help="The provider the Agent's model calls go to. Unset, the Agent has none.",
            why="Chosen when each process builds the app; a change needs a redeploy.",
            current=configured_provider_choice,
        ),
        FixedSetting(
            name="model",
            env_var="CAYU_MODEL",
            label="Model",
            help="The default model, until Cayu Cloud binds the primary model slot.",
            why="The agent is built with its model when each process starts; a change needs a redeploy.",
            current=configured_model,
        ),
        FixedSetting(
            name="sign_in",
            env_var="APP_SIGN_IN",
            label="Sign-in",
            help="How people sign in to /app outside `cayu serve --dev`: cloud (Cayu Cloud's sign-in) or oidc (a bearer token).",
            why="Read when the routes are built; a change needs a redeploy.",
            current=configured_sign_in,
        ),
    )
'''


_OVERVIEW_METRICS_PY = '''"""THE AGENT'S OWN. The metrics on the web app's Overview, for the signed-in person.

Several organizations share this Agent, so every number counts only what the person may
see: their organizations and their members from the application's tables, and the
conversations and tasks Cayu's resource-access policy (`policies/access.py`) lets them read.
The generated `GET /app/overview` (integrations/http/generated/overview.py) calls
`overview_metrics`.
"""

from __future__ import annotations

from cayu.memberships import Membership
from cayu.sessions import SessionQuery
from cayu.tasks import TaskQuery

from database.memberships import memberships
from integrations.http.generated import Metric, OverviewContext

# Tasks counted at most; more shows as this many and a plus.
TASK_COUNT_LIMIT = 1000


async def overview_metrics(context: OverviewContext) -> list[Metric]:
    subject = context.person.subject
    organizations, members = await _people(subject)
    access = await context.app.access(subject)
    visible = await access.sessions.list_sessions(
        SessionQuery(limit=1, include_total_count=True)
    )
    own = await access.sessions.list_sessions(
        SessionQuery(limit=1, include_total_count=True, labels={"owner": subject})
    )
    tasks = (
        []
        if context.app.task_store is None
        else await access.tasks.list(TaskQuery(limit=TASK_COUNT_LIMIT))
    )
    return [
        Metric(
            label="Organizations",
            value=str(len(organizations)),
            description=", ".join(item.organization for item in organizations)
            or "No organization has added you yet.",
        ),
        Metric(
            label="Members",
            value=str(members),
            description="People in your organizations, you included.",
        ),
        Metric(
            label="Conversations",
            value=str(visible.total_count or 0),
            description=(
                f"{own.total_count or 0} started by you, the rest shared with your "
                "organization."
            ),
        ),
        Metric(
            label="Tasks",
            value=f"{len(tasks)}{'+' if len(tasks) == TASK_COUNT_LIMIT else ''}",
            description="Background work you can see. This Agent queues none of its own yet.",
        ),
    ]


async def _people(subject: str) -> tuple[list[Membership], int]:
    """The person's memberships, and how many people their organizations have together."""

    records = await memberships().of_subject(subject)
    people = {
        member.subject
        for record in records
        for member in await memberships().of_organization(record.organization)
    }
    return [record.membership for record in records], len(people)
'''


_TEST_GENERATED_ROUTES_PY = '''"""The generated web-app routes: whoami, settings, overview, task runs and the inbox.

These run without a database, on a stand-in person; `tests/test_http_api.py` checks them
with this application's own people and metrics.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.managed_settings import (
    ManagedSettings,
    ManagedSettingsChannel,
    ManagedSettingsConflict,
    ManagedSettingsSnapshot,
    ManagedSettingsUnavailable,
    list_setting,
    map_setting,
)
from cayu.server import ServerConfig, create_server
from cayu.server.auth import AuthContext
from cayu.server.config import OpenAccess
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.progress import InMemoryTaskProgressStore, report_task_progress
from cayu.tasks.worker import run_task_worker
from cayu.memberships import (
    InMemoryMembershipDirectory,
    Membership,
    MembershipAccessPolicy,
    conversation_labels,
)
from integrations.http.generated import (
    FixedSetting,
    Metric,
    OverviewContext,
    Person,
    build_generated_router,
)
from integrations.http.generated.task_runs import TaskRun, list_task_runs

ALICE = Membership("acme")
PEOPLE = {
    "alice": Person(subject="alice", role="admin", may_decide=False, may_change=True),
    "bob": Person(subject="bob", role="member", may_decide=False, may_change=False),
}


async def _person(request: Request) -> Person:
    found = PEOPLE.get(request.headers.get("x-person", ""))
    if found is None:
        raise HTTPException(401, "Sign in first.")
    return found


async def _metrics(context: OverviewContext) -> list[Metric]:
    return [Metric(label="Seen by", value=context.person.subject, description=None)]


def _fixed() -> list[FixedSetting]:
    return [
        FixedSetting(
            name="region",
            env_var="TEST_REGION",
            label="Region",
            help="Where it runs.",
            why="Read at start.",
            current=lambda: "eu",
        )
    ]


def _routes(app: CayuApp):
    return build_generated_router(
        app,
        person=_person,
        application="example-agent",
        overview_metrics=_metrics,
        fixed_settings=_fixed,
        inbox_page="/inbox",
    )


def _client(app: CayuApp, *, server: FastAPI | None = None) -> TestClient:
    server = server or FastAPI()
    server.include_router(_routes(app), prefix="/app")
    return TestClient(server)


def _app(**stores: Any) -> CayuApp:
    directory = InMemoryMembershipDirectory(
        {"alice": [ALICE], "bob": [Membership("globex")]}
    )
    return CayuApp(
        session_store=InMemorySessionStore(),
        resource_access_policy=MembershipAccessPolicy(directory),
        **stores,
    )


def test_every_route_needs_a_signed_in_person() -> None:
    with _client(_app(task_store=InMemoryTaskStore())) as client:
        for path in (
            "whoami",
            "settings",
            "overview",
            "task-runs",
            "inbox",
            "inbox/counts",
        ):
            assert client.get(f"/app/{path}").status_code == 401, path
        assert client.post("/app/inbox/item/settle", json={}).status_code == 401


def test_whoami_says_who_is_signed_in_and_what_they_may_do() -> None:
    with _client(_app()) as client:
        answer = client.get("/app/whoami", headers={"x-person": "alice"}).json()
    assert answer == {
        "person": {"subject": "alice", "name": None, "email": None},
        "role": "admin",
        "may_decide": False,
        "may_change": True,
    }


def test_settings_list_cayus_settings_with_their_release_values() -> None:
    with _client(_app()) as client:
        view = client.get("/app/settings", headers={"x-person": "bob"}).json()
    rows = {row["key"]: row for row in view["settings"]}
    steps = rows["config.run.max_steps"]
    assert (
        steps["value"] == 1000
        and steps["source"] == "default"
        and steps["kind"] == "int"
    )
    assert steps["group"] == "Runs"
    assert steps["change"] == (
        "cayu cloud settings set --application example-agent config.run.max_steps=1000"
    )
    assert steps["reset"] == (
        "cayu cloud settings unset --application example-agent config.run.max_steps"
    )
    unset = rows["config.run.limits.max_tool_calls"]
    assert (
        unset["value"] is None
        and unset["error"] is None
        and unset["group"] == "Run limits"
    )
    assert rows["config.run.thinking.effort"]["kind"] == "choice"
    assert "high" in rows["config.run.thinking.effort"]["choices"]
    assert view["managed"] is False
    assert view["cloud"] == {"state": None, "status": None}
    assert view["read_only"] == [
        {
            "name": "region",
            "env_var": "TEST_REGION",
            "label": "Region",
            "help": "Where it runs.",
            "value": "eu",
            "source": "default",
            "needs": "redeploy",
            "why": "Read at start.",
            "warning": None,
        }
    ]


class _Cloud(ManagedSettingsChannel):
    """Cayu Cloud's answer, as a test stands it in."""

    def __init__(self, values: Mapping[str, Any], conflicts=()) -> None:
        self._snapshot = ManagedSettingsSnapshot(
            contract="cayu.managed-settings-values/v1",
            application_id="app",
            release_id="release",
            schema_digest="digest",
            revision=1,
            valid_until=datetime.now(UTC) + timedelta(minutes=5),
            values=dict(values),
            conflicts=tuple(conflicts),
        )

    @property
    def release_id(self) -> str:
        return "release"

    async def read(self) -> ManagedSettingsSnapshot:
        return self._snapshot

    async def report(self, report: Mapping[str, Any]) -> None:
        return None

    def read_at_build(self) -> ManagedSettingsSnapshot:
        return self._snapshot


def test_settings_say_which_values_come_from_cayu_cloud_and_which_it_refused() -> None:
    cloud = _Cloud(
        {"config.run.max_steps": 40, "config.run.retry_policy.max_attempts": 99},
        conflicts=[
            ManagedSettingsConflict(
                key="config.run.retry_policy.max_attempts", reason="too many"
            ),
            # Refused outright: Cloud leaves it out of the values it applies.
            ManagedSettingsConflict(
                key="config.run.limits.max_tool_calls", reason="out of range"
            ),
        ],
    )
    app = _app(managed_settings=ManagedSettings(cloud))
    with _client(app) as client:
        view = client.get("/app/settings", headers={"x-person": "bob"}).json()
    rows = {row["key"]: row for row in view["settings"]}
    assert view["managed"] is True
    assert view["cloud"]["state"] == "applied"
    assert rows["config.run.max_steps"]["value"] == 40
    assert rows["config.run.max_steps"]["source"] == "managed"
    attempts = rows["config.run.retry_policy.max_attempts"]
    assert attempts["value"] == 5 and attempts["source"] == "default"
    assert attempts["error"].startswith("Refused: Cayu Cloud's value: ")
    tool_calls = rows["config.run.limits.max_tool_calls"]
    assert tool_calls["source"] == "default"
    assert (
        tool_calls["error"] == "The value set in Cayu Cloud is refused: out of range."
    )


def test_settings_show_lists_and_maps_as_text_and_name_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_REPOSITORIES", "example/a, example/b")
    monkeypatch.setenv("TEST_MODES", "example/a")
    app = _app(
        managed_settings=ManagedSettings(_Cloud({"app.owners": "example/a=ann"}))
    )
    app.declare_settings(
        [
            list_setting("repositories", label="Repositories", env="TEST_REPOSITORIES"),
            list_setting("unset", label="Unset"),
            map_setting(
                "holds", label="Holds", default={"example/a": "x", "example/b": "y"}
            ),
            map_setting(
                "modes", label="Modes", default={"example/a": "auto"}, env="TEST_MODES"
            ),
            map_setting("owners", label="Owners"),
        ]
    )
    with _client(app) as client:
        response = client.get("/app/settings", headers={"x-person": "bob"})
    assert response.status_code == 200
    rows = {row["key"]: row for row in response.json()["settings"]}
    holds = rows["app.holds"]
    assert holds["value"] == holds["default"] == "example/a=x,example/b=y"
    assert (
        holds["source"] == "default"
        and holds["env_var"] is None
        and holds["error"] is None
    )
    assert (
        holds["kind"] == "text"
        and 'app.holds="example/a=x,example/b=y"' in holds["change"]
    )
    assert rows["app.unset"]["value"] is None
    owners = rows["app.owners"]
    assert owners["value"] == "example/a=ann" and owners["source"] == "managed"
    assert owners["error"] is None
    repositories = rows["app.repositories"]
    assert repositories["value"] == "example/a,example/b"
    assert repositories["source"] == "environment"
    assert (
        repositories["env_var"] == "TEST_REPOSITORIES" and repositories["error"] is None
    )
    assert repositories["note"].startswith(
        "From TEST_REPOSITORIES in the Agent's environment"
    )
    # The variable's text isn't KEY=VALUE: the default applies, and the row says why.
    modes = rows["app.modes"]
    assert modes["value"] == "example/a=auto" and modes["source"] == "default"
    assert modes["error"] == "Refused: TEST_MODES: 'example/a' isn't KEY=VALUE."


class _SilentCloud(_Cloud):
    """Cayu Cloud when it has never answered."""

    def read_at_build(self) -> ManagedSettingsSnapshot:
        raise ManagedSettingsUnavailable("no answer")


@pytest.mark.parametrize("state", ["stale", "unreported"])
def test_a_value_from_the_environment_says_so_when_cayu_cloud_is_silent(
    state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_REPOSITORIES", "example/a")
    cloud = _Cloud({}) if state == "stale" else _SilentCloud({})
    later = datetime.now(UTC) + timedelta(days=1)
    app = _app(managed_settings=ManagedSettings(cloud, clock=lambda: later))
    app.declare_settings(
        [list_setting("repositories", label="Repositories", env="TEST_REPOSITORIES")]
    )
    with _client(app) as client:
        view = client.get("/app/settings", headers={"x-person": "bob"}).json()
    assert view["cloud"]["state"] == state
    row = next(row for row in view["settings"] if row["key"] == "app.repositories")
    assert row["value"] == "example/a" and row["source"] == "environment"
    assert row["note"] == (
        "From TEST_REPOSITORIES in the Agent's environment; "
        "a value set in Cayu Cloud as app.repositories takes its place."
    )


def test_the_overview_has_the_agents_metrics_and_cayus_inbox_counts() -> None:
    app = _app()
    server = create_server(app, config=ServerConfig(access=OpenAccess()))
    with _client(app, server=server) as client:
        answer = client.get("/app/overview", headers={"x-person": "bob"}).json()
    assert answer["metrics"] == [
        {"label": "Seen by", "value": "bob", "description": None}
    ]
    assert answer["inbox"]["total"] == 0 and answer["inbox"]["unavailable"] is None
    datetime.fromisoformat(answer["as_of"])


def test_the_overview_says_when_cayus_inbox_is_closed_to_the_person() -> None:
    async def operators_only(request: Request) -> AuthContext:
        raise HTTPException(401, "Operators only.")

    app = _app()
    server = create_server(app, config=ServerConfig.protected(operators_only))
    with _client(app, server=server) as client:
        response = client.get("/app/overview", headers={"x-person": "bob"})
    assert response.status_code == 200
    inbox = response.json()["inbox"]
    assert inbox["by_kind"] == [] and "operators" in inbox["unavailable"]


def test_the_overview_keeps_its_metrics_when_cayus_inbox_fails() -> None:
    server = FastAPI()

    @server.get("/api/inbox/counts")
    async def broken() -> dict[str, Any]:
        raise ConnectionError("database down")

    with _client(_app(), server=server) as client:
        response = client.get("/app/overview", headers={"x-person": "bob"})
    assert response.status_code == 200
    answer = response.json()
    assert answer["metrics"] == [
        {"label": "Seen by", "value": "bob", "description": None}
    ]
    assert answer["inbox"]["unavailable"] == "Cayu's inbox answered 500."


def test_an_unchanged_answer_costs_a_304_with_no_body() -> None:
    app = _app(task_store=InMemoryTaskStore())
    server = create_server(app, config=ServerConfig(access=OpenAccess()))
    alice = {"x-person": "alice"}
    with _client(app, server=server) as client:
        tags = {}
        # The overview's `as_of` differs on each read; it isn't part of the tag.
        for path in ("settings", "overview", "task-runs"):
            first = client.get(f"/app/{path}", headers=alice)
            assert first.headers["cache-control"] == "private, no-cache", path
            tags[path] = first.headers["etag"]
            again = client.get(
                f"/app/{path}", headers={**alice, "if-none-match": tags[path]}
            )
            assert again.status_code == 304 and again.content == b"", path
            assert again.headers["etag"] == tags[path], path

        _queue(app, client, "alice", ALICE, type="report", title="May")
        changed = client.get(
            "/app/task-runs", headers={**alice, "if-none-match": tags["task-runs"]}
        )
    assert changed.status_code == 200 and changed.headers["etag"] != tags["task-runs"]
    assert [run["title"] for run in changed.json()] == ["May"]


def _queue(
    app: CayuApp, client: TestClient, subject: str, membership: Membership, **task: Any
) -> str:
    async def create() -> str:
        access = await app.access(subject)
        labels = conversation_labels(
            subject=subject, membership=membership, sharing="personal"
        )
        created = await access.tasks.create(TaskCreate(**task), labels=labels)
        return created.id

    return client.portal.call(create)


def test_task_runs_group_the_persons_tasks_by_run() -> None:
    store = InMemoryTaskStore()
    app = _app(task_store=store)
    with _client(app) as client:
        first = _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
        )
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
        )
        alone = _queue(app, client, "alice", ALICE, type="report", title="April")
        _queue(
            app,
            client,
            "bob",
            Membership("globex"),
            type="report",
            title="Globex's own",
        )

        async def work() -> None:
            async def handler(app, task, worker_id) -> None:
                if task.id == first:
                    raise RuntimeError("lost the printer")
                await store.complete_task(
                    task.id,
                    {},
                    worker_id=worker_id,
                    claim_generation=task.claim_generation,
                )

            await run_task_worker(app, store, handler, worker_id="worker", max_tasks=3)

        client.portal.call(work)
        runs = client.get("/app/task-runs", headers={"x-person": "alice"}).json()

    by_id = {run["id"]: run for run in runs}
    assert set(by_id) == {"march", alone}
    assert by_id["march"]["tasks"] == 2 and by_id["march"]["status"] == "partly_failed"
    assert by_id["march"]["title"] == "March" and by_id["march"]["ended_at"] is not None
    assert by_id[alone]["status"] == "completed" and by_id[alone]["tasks"] == 1


def test_a_running_run_says_how_far_it_got() -> None:
    reads: list[str] = []

    class Progress(InMemoryTaskProgressStore):
        async def load_progress(self, task_id: str):
            reads.append(task_id)
            return await super().load_progress(task_id)

    store = InMemoryTaskStore()
    app = _app(task_store=store, task_progress_store=Progress())
    with _client(app) as client:
        task_id = _queue(app, client, "alice", ALICE, type="report", title="March")
        seen: list[TaskRun] = []

        async def work() -> list[TaskRun]:
            async def handler(app, task, worker_id) -> None:
                await report_task_progress(
                    app, total=40, done=12, note="grading trial 3"
                )
                seen.extend(await list_task_runs(app, "alice"))
                await store.complete_task(
                    task.id,
                    {},
                    worker_id=worker_id,
                    claim_generation=task.claim_generation,
                )

            await run_task_worker(app, store, handler, worker_id="worker", max_tasks=1)
            return await list_task_runs(app, "alice")

        [ended] = client.portal.call(work)
    assert seen[0].status == "running" and seen[0].progress is not None
    assert seen[0].progress.model_dump() == {
        "done": 12,
        "total": 40,
        "note": "grading trial 3",
    }
    # A run that ended has none, and its progress isn't read.
    assert ended.status == "completed" and ended.progress is None and reads == [task_id]


def test_a_run_with_open_work_beyond_the_window_is_never_reported_ended() -> None:
    store = InMemoryTaskStore()
    app = _app(task_store=store)
    later = datetime.now(UTC) + timedelta(days=1)
    with _client(app) as client:
        # March's first task waits for tomorrow; its second, and April's, finish now.
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
            available_at=later,
        )
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
        )
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="April",
            metadata={"run": "april"},
        )

        async def work() -> list[TaskRun]:
            async def handler(app, task, worker_id) -> None:
                await store.complete_task(
                    task.id,
                    {},
                    worker_id=worker_id,
                    claim_generation=task.claim_generation,
                )

            await run_task_worker(app, store, handler, worker_id="worker", max_tasks=2)
            # Only the newest two tasks fit the window; March's open task is older.
            return await list_task_runs(app, "alice", window=2)

        runs = {run.id: run for run in client.portal.call(work)}
    assert runs["march"].status == "scheduled" and runs["march"].ended_at is None
    assert runs["march"].tasks == 2 and runs["march"].partial is True
    # Not every task was read, so no run is reported as ended.
    assert runs["april"].status == "partial" and runs["april"].ended_at is None


def test_a_run_whose_open_task_is_missed_is_not_reported_ended() -> None:
    store = InMemoryTaskStore()
    app = _app(task_store=store)
    later = datetime.now(UTC) + timedelta(days=1)
    with _client(app) as client:
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
            available_at=later,
        )
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="March",
            metadata={"run": "march"},
        )
        _queue(
            app,
            client,
            "alice",
            ALICE,
            type="report",
            title="April",
            metadata={"run": "april"},
        )

        async def work() -> list[TaskRun]:
            async def handler(app, task, worker_id) -> None:
                await store.complete_task(
                    task.id,
                    {},
                    worker_id=worker_id,
                    claim_generation=task.claim_generation,
                )

            await run_task_worker(app, store, handler, worker_id="worker", max_tasks=2)
            # From here on, every read of one status misses the open tasks, as a task that
            # moves from pending to running between two reads would.
            listed = store.list_tasks

            async def moving(query=None, **kwargs):
                if query is not None and query.status is not None:
                    return []
                return await listed(query, **kwargs)

            store.list_tasks = moving
            return await list_task_runs(app, "alice", window=2)

        runs = {run.id: run for run in client.portal.call(work)}
    # March's open task was never read; its finished sibling alone doesn't end the run.
    assert runs["march"].status == "partial" and runs["march"].ended_at is None
    assert runs["march"].tasks == 1 and runs["march"].partial is True


@pytest.mark.parametrize("limit", [0, 501])
def test_task_runs_refuse_a_limit_out_of_range(limit: int) -> None:
    with _client(_app(task_store=InMemoryTaskStore())) as client:
        response = client.get(
            f"/app/task-runs?limit={limit}", headers={"x-person": "alice"}
        )
    assert response.status_code == 422


def _cayu_inbox_stand_in(seen: list[tuple[str, str, dict[str, Any]]]) -> FastAPI:
    """A server whose `/api/inbox` routes record what they were asked, standing in for Cayu's."""

    server = FastAPI()
    items = {"ours", "specialists", "for-carol"}

    @server.get("/api/inbox")
    async def listed(request: Request) -> dict[str, Any]:
        seen.append(("GET", "/inbox", dict(request.query_params)))
        return {"items": [], "next_cursor": None, "has_more": False, "issues": []}

    @server.get("/api/inbox/counts")
    async def counted(request: Request) -> dict[str, Any]:
        seen.append(("GET", "/inbox/counts", dict(request.query_params)))
        return {
            "complete": True,
            "total_count": 3,
            "counts": {"approval": 2, "notice": 1},
        }

    @server.post("/api/inbox/{item_id}/settle")
    async def settle(item_id: str, request: Request) -> dict[str, Any]:
        if item_id == "forbidden":
            raise HTTPException(
                403, {"code": "role_forbidden", "message": "Your role can't use this."}
            )
        if item_id not in items:
            raise HTTPException(404, "Pending action not found.")
        if item_id == "for-carol":
            raise HTTPException(
                403, "Human-review recipient does not match authentication."
            )
        seen.append(("POST", f"/inbox/{item_id}/settle", await request.json()))
        return {"replayed": False, "item": {"id": item_id, "status": "settled"}}

    return server


def test_the_inbox_is_cayus_for_the_whole_application() -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []
    app = _app()
    with _client(app, server=_cayu_inbox_stand_in(seen)) as client:
        bob = {"x-person": "bob"}
        assert client.get("/app/inbox?kind=approval", headers=bob).status_code == 200
        assert client.get("/app/inbox?agent_name=other", headers=bob).status_code == 200
        assert client.get("/app/inbox/counts?q=invoice", headers=bob).status_code == 200
        decision = {"decision": "approve", "reason": None}
        settled = client.post("/app/inbox/ours/settle", json=decision, headers=bob)
        specialists = client.post(
            "/app/inbox/specialists/settle", json=decision, headers=bob
        )
        missing = client.post("/app/inbox/missing/settle", json=decision, headers=bob)
    assert seen == [
        ("GET", "/inbox", {"limit": "50", "kind": "approval"}),
        ("GET", "/inbox", {"limit": "50", "agent_name": "other"}),
        ("GET", "/inbox/counts", {"q": "invoice"}),
        ("POST", "/inbox/ours/settle", decision),
        ("POST", "/inbox/specialists/settle", decision),
    ]
    assert settled.json()["item"]["status"] == "settled"
    assert (specialists.status_code, missing.status_code) == (200, 404)


def test_the_inbox_keeps_cayus_reason_unless_it_refuses_the_person_outright() -> None:
    with _client(_app(), server=_cayu_inbox_stand_in([])) as client:
        bob = {"x-person": "bob"}
        decision = {"decision": "approve"}
        not_theirs = client.post(
            "/app/inbox/for-carol/settle", json=decision, headers=bob
        )
        role = client.post("/app/inbox/forbidden/settle", json=decision, headers=bob)
    assert not_theirs.status_code == 403
    assert (
        not_theirs.json()["detail"]
        == "Human-review recipient does not match authentication."
    )
    assert role.status_code == 403 and "operators" in role.json()["detail"]


def test_the_overview_counts_the_whole_application_and_names_each_kind() -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []
    with _client(_app(), server=_cayu_inbox_stand_in(seen)) as client:
        answer = client.get("/app/overview", headers={"x-person": "bob"})
    assert answer.status_code == 200
    assert seen == [("GET", "/inbox/counts", {})]
    inbox = answer.json()["inbox"]
    assert inbox["total"] == 3
    assert [(row["label"], row["count"]) for row in inbox["by_kind"]] == [
        ("Approvals", 2),
        ("Notices", 1),
    ]


def test_the_inbox_says_when_cayu_refuses_the_person() -> None:
    async def operators_only(request: Request) -> AuthContext:
        raise HTTPException(401, "Operators only.")

    app = _app()
    server = create_server(app, config=ServerConfig.protected(operators_only))
    with _client(app, server=server) as client:
        bob = {"x-person": "bob"}
        answers = [
            client.get("/app/inbox", headers=bob),
            client.get("/app/inbox/counts", headers=bob),
            client.post(
                "/app/inbox/any/settle", json={"decision": "approve"}, headers=bob
            ),
        ]
    # 403, not Cayu's 401, which the app would take for an expired sign-in.
    assert [answer.status_code for answer in answers] == [403, 403, 403]
    assert all("operators" in answer.json()["detail"] for answer in answers)


def test_the_inbox_answers_from_cayus_own_routes() -> None:
    app = _app()
    server = create_server(app, config=ServerConfig(access=OpenAccess()))
    with _client(app, server=server) as client:
        answer = client.get("/app/inbox/counts", headers={"x-person": "bob"})
    assert answer.status_code == 200 and answer.json()["complete"] is True
'''


_TEST_HTTP_API_PY = '''"""The application's HTTP API: sign-in, scoped conversations and member management.

The sign-in and conversation tests run without a database; member management reads and
writes the application's tables (`CAYU_TEST_POSTGRES_DSN`).
"""

from __future__ import annotations

import re

from pathlib import Path

from alembic import command
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_app_database import ALEMBIC, requires_postgres

from cayu import CayuApp
from cayu.memberships import (
    InMemoryMembershipDirectory,
    Membership,
    MembershipAccessPolicy,
    conversation_labels,
)
from cayu.server import serve_web_app
from cayu.sessions import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest
from database.memberships import memberships
from integrations.http import AGENT_NAME, build_router
from operations.demo_seed import seed

ALICE = Membership("acme")
IDENTITY = SessionIdentity(provider_name="fake", model="fake")
# The built web app, `[tool.cayu.serve] ui` in pyproject.toml.
WEB = Path(__file__).resolve().parents[1] / "web" / "static"


def _client(app: CayuApp, *, development: bool = True) -> TestClient:
    server = FastAPI()
    server.include_router(build_router(app, development=development))
    # As `cayu serve` serves it: last, for every path no route answers.
    serve_web_app(server, WEB)
    return TestClient(server)


def _app(directory) -> CayuApp:
    return CayuApp(
        session_store=InMemorySessionStore(),
        resource_access_policy=MembershipAccessPolicy(directory),
    )


def _sign_in(client: TestClient, subject: str) -> None:
    client.cookies.clear()
    assert client.post("/app/dev/sign-in", json={"subject": subject}).status_code == 204


def _start(client: TestClient, app: CayuApp, sharing: str) -> str:
    async def create() -> str:
        access = await app.access("alice")
        labels = conversation_labels(subject="alice", membership=ALICE, sharing=sharing)
        created = await access.sessions.create(
            RunRequest(agent_name="assistant", messages=[], labels=labels),
            identity=IDENTITY,
        )
        return created.id

    return client.portal.call(create)


def _listed(client: TestClient) -> set[str]:
    response = client.post("/app/resources/sessions/query", json={})
    assert response.status_code == 200, response.text
    return {item["id"] for item in response.json()["sessions"]}


def test_the_demonstration_login_signs_in_only_its_people() -> None:
    app = _app(InMemoryMembershipDirectory({"alice": [ALICE]}))
    with _client(app) as client:
        assert client.post("/app/resources/sessions/query", json={}).status_code == 401
        assert (
            client.post("/app/dev/sign-in", json={"subject": "mallory"}).status_code
            == 404
        )
        client.cookies.set("demo_session", "alice.forged")
        assert client.post("/app/resources/sessions/query", json={}).status_code == 401
        _sign_in(client, "alice")
        assert client.post("/app/resources/sessions/query", json={}).status_code == 200


def test_without_development_there_is_no_demonstration_login(monkeypatch) -> None:
    for name in (
        "APP_SIGN_IN",
        "CAYU_PROXY_IDENTITY_ISSUER",
        "CAYU_PROXY_IDENTITY_AUDIENCE",
        "CAYU_PROXY_IDENTITY_JWKS_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    app = _app(InMemoryMembershipDirectory({"alice": [ALICE]}))
    with _client(app, development=False) as client:
        assert (
            client.post("/app/dev/sign-in", json={"subject": "alice"}).status_code
            == 404
        )
        # Until a production sign-in is configured, nobody gets in.
        assert client.post("/app/resources/sessions/query", json={}).status_code == 503


def test_the_web_app_is_served_at_the_root_with_only_its_built_files() -> None:
    app = _app(InMemoryMembershipDirectory({"alice": [ALICE]}))
    with _client(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["cache-control"] == "no-cache"
        assert page.headers["content-security-policy"] == "frame-ancestors 'none'"
        # No images from elsewhere, which a reply could use to send what it read to
        # another site.
        assert "img-src 'self' data:" in page.text
        (script,) = re.findall(r'src="/(assets/[^"]+\\.js)"', page.text)
        asset = client.get(f"/{script}")
        assert asset.status_code == 200
        assert "immutable" in asset.headers["cache-control"]
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/assets/nested/missing.js").status_code == 404
        # The app routes in the browser: its pages answer with the page itself.
        deep = client.get("/conversations/some-id")
        assert deep.status_code == 200 and deep.text == page.text
        # The API's own paths are never the page.
        assert client.get("/app/no-such-route").status_code == 404
        # Its demonstration picker lists the seeded people only under `cayu serve --dev`.
        assert "alice" in client.get("/app/dev/people").json()
        _sign_in(client, "alice")
        assert client.delete("/app/dev/sign-in").status_code == 204
        assert client.post("/app/resources/sessions/query", json={}).status_code == 401
    with _client(app, development=False) as client:
        assert client.get("/").status_code == 200
        assert client.get("/app/dev/people").status_code == 404


def test_conversations_over_http_show_each_person_only_their_own() -> None:
    directory = InMemoryMembershipDirectory(
        {
            "alice": [ALICE],
            "carol": [Membership("acme")],
            "dave": [Membership("globex")],
        }
    )
    app = _app(directory)
    with _client(app) as client:
        personal = _start(client, app, "personal")
        shared = _start(client, app, "organization")
        _sign_in(client, "carol")
        assert _listed(client) == {shared}
        _sign_in(client, "dave")
        assert _listed(client) == set()
        assert client.get(f"/app/resources/sessions/{shared}").status_code == 404
        _sign_in(client, "alice")
        assert _listed(client) == {personal, shared}


@requires_postgres
def test_admins_manage_members_and_a_removed_member_loses_access_at_once(
    database,
) -> None:
    command.upgrade(ALEMBIC, "head")
    seed()
    app = _app(memberships())
    with _client(app) as client:
        shared = _start(client, app, "organization")

        _sign_in(client, "carol")
        me = client.get("/app/me").json()
        assert me["agent_name"] == AGENT_NAME
        assert me["memberships"] == [
            {"subject": "carol", "organization": "acme", "role": "member"}
        ]
        labels = client.post(
            "/app/conversation-labels",
            json={"organization": "acme", "sharing": "organization"},
        ).json()
        assert labels == {
            "organization": "acme",
            "owner": "carol",
            "sharing": "organization",
        }
        assert (
            client.post(
                "/app/conversation-labels",
                json={"organization": "globex", "sharing": "organization"},
            ).status_code
            == 403
        )
        assert client.get(f"/app/resources/sessions/{shared}").status_code == 200
        # A member reads the member list but doesn't change it.
        assert len(client.get("/app/organizations/acme/members").json()) == 2
        assert client.delete("/app/organizations/acme/members/alice").status_code == 403

        _sign_in(client, "dave")
        assert client.get("/app/organizations/acme/members").status_code == 404
        assert client.delete("/app/organizations/acme/members/carol").status_code == 404

        _sign_in(client, "alice")
        assert (
            client.put(
                "/app/organizations/acme/members/bob", json={"role": "owner"}
            ).status_code
            == 422
        )
        too_long = "x" * 201
        assert (
            client.delete(f"/app/organizations/acme/members/{too_long}").status_code
            == 422
        )
        # A '..' segment, which a browser would resolve to another member, is refused.
        dotted = "/app/organizations/acme/members/staff/%2E%2E/bob"
        assert client.delete(dotted).status_code == 422
        # Acme's only admin can't leave it without one.
        assert (
            client.put(
                "/app/organizations/acme/members/alice", json={"role": "member"}
            ).status_code
            == 409
        )
        assert client.delete("/app/organizations/acme/members/alice").status_code == 409
        # An identity provider's subject may contain '/'.
        assert (
            client.put(
                "/app/organizations/acme/members/staff/erin", json={}
            ).status_code
            == 200
        )
        assert (
            client.delete("/app/organizations/acme/members/staff/erin").status_code
            == 204
        )
        assert client.delete("/app/organizations/acme/members/carol").status_code == 204

        _sign_in(client, "carol")
        assert client.get(f"/app/resources/sessions/{shared}").status_code == 404


@requires_postgres
def test_whoami_and_the_overview_answer_for_the_signed_in_person(database) -> None:
    command.upgrade(ALEMBIC, "head")
    seed()
    app = _app(memberships())
    with _client(app) as client:
        assert client.get("/app/whoami").status_code == 401
        _start(client, app, "personal")
        _start(client, app, "organization")

        # An admin of any of their organizations is `admin`; others are members. Under
        # `cayu serve --dev`, Cayu's inbox is open, so they may decide in the app's Inbox.
        _sign_in(client, "alice")
        alice = client.get("/app/whoami").json()
        assert (alice["role"], alice["may_change"], alice["may_decide"]) == (
            "admin",
            True,
            True,
        )
        metrics = {
            item["label"]: item["value"]
            for item in client.get("/app/overview").json()["metrics"]
        }
        assert metrics == {
            "Organizations": "1",
            "Members": "2",
            "Conversations": "2",
            "Tasks": "0",
        }

        _sign_in(client, "carol")
        carol = client.get("/app/whoami").json()
        assert (carol["role"], carol["may_change"]) == ("member", False)
        conversations = next(
            item
            for item in client.get("/app/overview").json()["metrics"]
            if item["label"] == "Conversations"
        )
        # Carol sees what Alice shared with acme, not Alice's personal one.
        assert conversations["value"] == "1"
        assert conversations["description"].startswith("0 started by you")

        _sign_in(client, "dave")
        metrics = {
            item["label"]: item["value"]
            for item in client.get("/app/overview").json()["metrics"]
        }
        assert (metrics["Members"], metrics["Conversations"]) == ("2", "0")
'''

_TEST_BACKGROUND_REVOCATION_PY = '''"""Removing a member stops their background work at its next step, also after a restart."""

from __future__ import annotations

import asyncio

import pytest

from cayu import CayuApp, Message
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.resource_access import ResourceAccessDenied
from cayu.sessions import InMemorySessionStore
from cayu.sessions.access import SessionAccessDenied
from cayu.sessions.requests import RunRequest
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.worker import run_task_worker
from cayu.memberships import (
    InMemoryMembershipDirectory,
    Membership,
    MembershipAccessPolicy,
    conversation_labels,
)
from app import build_app

ALICE = Membership("acme")


async def _queue_report(app: CayuApp) -> str:
    access = await app.access("alice")
    labels = conversation_labels(
        subject="alice", membership=ALICE, sharing="organization"
    )
    task = await access.tasks.create(
        TaskCreate(type="report", title="Quarterly report"), labels=labels
    )
    return task.id


async def _work(app: CayuApp, store) -> list[str]:
    handled: list[str] = []

    async def handler(app, task, worker_id) -> None:
        handled.append(task.id)

    await run_task_worker(app, store, handler, worker_id="worker", max_tasks=1)
    return handled


def test_a_removed_members_queued_task_never_runs() -> None:
    async def run() -> None:
        directory = InMemoryMembershipDirectory({"alice": [ALICE]})
        store = InMemoryTaskStore()
        app = CayuApp(
            task_store=store, resource_access_policy=MembershipAccessPolicy(directory)
        )
        task_id = await _queue_report(app)

        directory.set_memberships("alice", [])

        assert await _work(app, store) == []
        assert (await store.load_task(task_id)).status == "failed"

    asyncio.run(run())


def test_the_task_stays_refused_after_a_restart(tmp_path) -> None:
    directory = InMemoryMembershipDirectory({"alice": [ALICE]})
    path = tmp_path / "tasks.db"

    async def before_restart() -> str:
        store = SQLiteTaskStore(path)
        try:
            app = CayuApp(
                task_store=store,
                resource_access_policy=MembershipAccessPolicy(directory),
            )
            return await _queue_report(app)
        finally:
            await store.close()

    async def after_restart(task_id: str) -> None:
        store = SQLiteTaskStore(path)
        try:
            app = CayuApp(
                task_store=store,
                resource_access_policy=MembershipAccessPolicy(directory),
            )
            assert await _work(app, store) == []
            assert (await store.load_task(task_id)).status == "failed"
        finally:
            await store.close()

    task_id = asyncio.run(before_restart())
    directory.set_memberships("alice", [])
    asyncio.run(after_restart(task_id))


def test_a_running_conversation_stops_at_its_next_step() -> None:
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.text_delta("Working on it."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        ]
    )

    async def run() -> None:
        directory = InMemoryMembershipDirectory({"alice": [ALICE]})
        async with build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            access_policy=MembershipAccessPolicy(directory),
        ) as app:
            access = await app.access("alice")
            labels = conversation_labels(
                subject="alice", membership=ALICE, sharing="organization"
            )
            events = access.run(
                RunRequest(
                    agent_name="__AGENT_NAME__",
                    messages=[Message.text("user", "Draft the report")],
                    labels=labels,
                )
            )
            await anext(events)

            directory.set_memberships("alice", [])

            with pytest.raises((ResourceAccessDenied, SessionAccessDenied)):
                async for _ in events:
                    pass
        # The model was never asked: the next step was refused first.
        assert provider.requests == []

    asyncio.run(run())
'''


_GUIDANCE = """
## Organizations and sharing

Several businesses share this one deployment, database and agent. The application decides
who belongs where; Cayu enforces it.

| Where | What it owns |
| --- | --- |
| `database/models.py`, `migrations/` | Organizations and memberships, in the `app` schema |
| `database/memberships.py` | `memberships()`: `cayu.memberships`' store over those tables, which Cayu reads memberships from; `add`, `remove` and `change_as_admin` are the only way to change them |
| `policies/access.py` | `cayu.memberships`' `MembershipAccessPolicy`, which turns a person's current memberships into Cayu resource-access grants |
| `domain/organizations.py` | `app_role`: what this application's roles mean in the web app |
| `integrations/sign_in.py` | The one place a request becomes a verified person |
| `integrations/http/` | The API `cayu serve` serves under `/app` (`[tool.cayu.serve] routers`) |
| `integrations/http/generated/` | The routes every Agent's web app reads: `/app/whoami`, `/app/settings`, `/app/overview`, `/app/task-runs`, `/app/inbox` |
| `web/` | The web app at `/`: its source, and the committed build in `web/static` that `cayu serve` serves (`[tool.cayu.serve] ui`; see "The web app" below) |

- Start a conversation through `await app.access(subject)` with the labels
  `conversation_labels(...)` (from `cayu.memberships`) returns for the signed-in person. Never take a subject, an
  organization or labels from the request itself.
- Everyone sees their own conversations and those shared with their organization, and
  nothing of another organization. Only the owner continues, changes or deletes one.
- Grouping people inside an organization (teams, projects, client matters) is this
  application's choice: add its tables, and its rules in `policies/access.py` over the same
  `memberships()` (`uv run --no-sync cayu guide b2b`).
- Cayu asks the policy again at every protected step, so removing a member takes effect at
  their next step, in background work too.
- The Developer dashboard reads every conversation, so it is for operators only:
  `[tool.cayu.serve].auth` is `OPERATOR_ONLY_AUTH`, which refuses the people Cayu Cloud signs
  in as members. They reach their data only through `/app`.
- Organization admins (`role = "admin"` on a membership) add, change and remove members
  through `/app/organizations/{organization}/members`. That role is the application's own
  decision and never widens what Cayu lets anyone see. Operators use `uv run --no-sync
  cayu memberships list|add|remove`, for example to add an organization's first admin.
- The web interface signs people in with a cookie: Cayu Cloud's sign-in, or the
  demonstration login. With `APP_SIGN_IN=oidc`, the API is for clients that send their own
  bearer token, and the interface can't sign anyone in.
- Sign-in: `cayu serve --dev` offers a demonstration login at `POST /app/dev/sign-in` for
  the people `operations/demo_seed.py` adds, and nobody else. Outside development,
  `APP_SIGN_IN` selects Cayu Cloud's sign-in (`cloud`, the default) or an OIDC bearer token
  (`oidc`, with CAYU_OIDC_ISSUER and CAYU_OIDC_AUDIENCE); memberships are keyed on the ID
  that sign-in gives each person. Until one is configured, the API answers 503.
- An organization a client shows as active is only a filter and a default for new
  conversations (`POST /app/conversation-labels`); it never grants anything.
- The web app calls only `/app`. After changing `web/src`, run `npm --prefix web ci`
  and `npm --prefix web run build`, and commit `web/static`; running and deploying need no
  Node. `npm --prefix web run check:build` fails when `web/static` isn't the build of
  `web/src`. `npm --prefix web run dev` reloads it live against `cayu serve --dev`.
- With `CAYU_DATABASE_URL` set, `uv run --no-sync cayu storage migrate`, `uv run --no-sync
  alembic upgrade head` and `uv run --no-sync python -m operations.demo_seed` give a
  development database two demonstration organizations; `uv run --no-sync cayu serve --dev`
  then serves the app at http://127.0.0.1:8000/. `uv run --no-sync cayu guide
  b2b` walks through it.
  `tests/test_organizations.py`, `tests/test_http_api.py` and
  `tests/test_background_revocation.py` show each rule.
- The tests that read and write the application's tables, among them the checks that one
  organization can't see another's data, need a PostgreSQL server where they may create
  databases. Without one they are skipped, and pytest ends by naming them. For a local
  one, run `eval "$(uv run --no-sync cayu dev postgres up --export)"` before `uv run
  --no-sync pytest`: it starts a throwaway server for this project, the one the generated
  CI uses, and sets `CAYU_TEST_POSTGRES_DSN`. `uv run --no-sync cayu dev postgres down`
  removes it and its data. With `CAYU_REQUIRE_POSTGRES_TESTS=1` they fail instead of
  skipping; the CI workflow `cayu new` writes sets it and gives them a server.

## The web app

`web/` is one React app, served at `/` and calling only `/app`. Each file says in its
first doc comment whether it is `GENERATED.` (the generator owns it and may rewrite it) or
`THE AGENT'S OWN.` (yours). `uv run --no-sync cayu guide app-ui` covers the app's parts and
how to add an area.

| Path | What it is | Whose |
| --- | --- | --- |
| `web/src/main.tsx`, `web/src/app/` | The shell: browser routes at `/`, the area pattern, the layout with its navigation and profile menu, the status pages, the API requester | Generated |
| `web/src/api/` | Typed clients for the generated routes: `whoami`, `settings`, `overview` | Generated |
| `web/src/generated/` | The Overview and Settings areas | Generated |
| `web/src/blocks/task-runs.tsx` | TaskRuns: an Agent's Cayu tasks, one row per run (`GET /app/task-runs`). This Agent queues no tasks yet, so no area uses it | A Cayu building block |
| `web/src/agent/` | This Agent's own areas (Conversations, Members), its Overview sections, its sign-in page for `cayu serve --dev`, and `index.tsx`, which lists its areas | The Agent's |
| `web/src/kit/shadcn/` | The component kit: stock shadcn (Base UI, base-nova) and the parts built from it | Generated |
| `web/e2e/` | The smoke test: `cayu serve --dev` serves the app, a demonstration person signs in, and every area opens in a browser | The Agent's |
| `integrations/http/generated/` | The routes the generated pages read | Generated |
| `integrations/http/overview_metrics.py`, `fixed_settings.py` | This Agent's Overview metrics and the settings it reads at start-up | The Agent's |

The smoke test needs the development database above (`CAYU_DATABASE_URL`, migrated and with
the demonstration people): `npm --prefix web/e2e ci`, `npx --prefix web/e2e playwright install
chromium` once, then `npm --prefix web/e2e test`.

The app imports every component from `@kit/...`; `tsconfig.json` and `vite.config.ts` point
`@kit` at `src/kit/shadcn`. Another kit is a folder next to it with the same entries; point
both at it, and no page changes.

The navigation's Runtime group links to Cayu's Inbox (`/cayu/inbox`), where approvals and
questions are decided, and to the Developer dashboard (`/cayu/`); the Overview's "Waiting for
a person" links there too. Both are for the Agent's operators: deployed, `OPERATOR_ONLY_AUTH`
refuses the people Cayu Cloud signs in as members. `/app/inbox` serves Cayu's inbox for
the application as the signed-in person, for an Inbox page of the app's own.
"""


# The agent preset's routing rows this preset answers differently.
_AGENTS_ROWS = {
    "| A web UI that shows progress or live results | `mount_cayu(...)` and `connect()` from "
    "the served `client.js`. Do not poll on a fixed timer. | `cayu guide app-ui` |": (
        "| A web UI for the organizations' people | `web/`, served at `/`, calling only "
        "`/app`: add an area in `web/src/agent/` and list it in `web/src/agent/index.tsx`; leave "
        '`GENERATED.` files to the generator (README "The web app"). Not `client.js`: it calls '
        "the operator API, which people signed in as members can't use. | `cayu guide app-ui`, "
        "`cayu guide b2b` |"
    ),
    "| Separate organizations (client firms, households) sharing one deployment, each with "
    "several people who sign in and see only their own organization's data; not your own "
    "customers or users, who are each one person | `cayu new NAME --preset b2b`: the web "
    "app with organizations and member sign-in | `cayu guide b2b` |\n"
    "| A product whose own frontend or other systems call the agent over an authenticated API "
    "for their end users | `cayu new NAME --preset service` | `cayu guide references#server` |": (
        "| Another organization or member | `cayu memberships add`, "
        "`memberships().add` in `database/memberships.py`, or an admin on the Members page | "
        "`cayu guide b2b` |"
    ),
}


# This preset is already the organizations' application that paragraph sends people to.
_MULTI_USER_ADVICE = (
    "If people outside your own team will use the application, do not improvise\n"
    "product authorization around raw Cayu routes. When people from separate\n"
    "organizations share one deployment, regenerate with `cayu new NAME --preset b2b`;\n"
    "when your own product or other systems call the agent over an API, use\n"
    "`cayu new NAME --preset service` or adopt Cayu's maintained service contract."
)
_B2B_MULTI_USER = (
    "This application is multi-user: its people reach their data only through `/app`, which\n"
    "authorizes each request with `app.access(subject)`; do not add product routes over raw\n"
    "Cayu routes."
)


def _agents_md(agents: str) -> str:
    for row, replacement in _AGENTS_ROWS.items():
        agents = _replace_once(agents, row, replacement, "AGENTS.md")
    return _replace_once(agents, _MULTI_USER_ADVICE, _B2B_MULTI_USER, "AGENTS.md")


def _tests_conftest(existing: str | None) -> str:
    """The organizations' `tests/conftest.py`, or the one the project already has with their
    fixtures imported after its own imports (the agent preset's Docker sandbox keeps its
    tests hermetic there)."""

    if existing is None:
        return _CONFTEST_PY
    head, separator, rest = existing.partition("\n\n\n")
    if not separator:
        raise RuntimeError("tests/conftest.py isn't the one the agent preset generates.")
    return f"{head}\n\n{_CONFTEST_IMPORTS}\n\n{rest.rstrip()}\n\n\n{_CONFTEST_HOOKS}"


def _replace_once(text: str, old: str, new: str, path: str) -> str:
    """``text`` with ``old`` replaced by ``new``, which must be in it exactly once."""

    if text.count(old) != 1:
        raise RuntimeError(f"{path} isn't the agent preset's, which organizations build on.")
    return text.replace(old, new)


_TEST_ORGANIZATION_KNOWLEDGE_PY = '''"""Each organization's knowledge is its own.

What the agent remembers in one organization's conversation carries that organization, and
another organization's members never get it back: not from automatic recall, not from the
knowledge tools, not among the pending notes the tools return. Cayu's knowledge store
enforces it with `policies/access.py` and `knowledge/retrieval.py`; these check this
application's wiring.
"""

from __future__ import annotations

import asyncio

from cayu import Message
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.memberships import (
    InMemoryMembershipDirectory,
    Membership,
    conversation_labels,
)
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.storage import InMemoryKnowledgeStore, KnowledgeEntry, KnowledgeStatus
from cayu.tasks import InMemoryTaskStore
from cayu.tools import RememberKnowledgeTool, ToolContext

import policies.access
from app import build_app
from knowledge.retrieval import KNOWLEDGE_NAMESPACE, build_knowledge_scope
from tools.registration import build_agent_tools

# A note the agent remembered in alice's conversation, still pending review.
NOTE = "Invoices over ten thousand need a second approver."
# A note an operator kept for acme.
KEPT = "Invoices over ten thousand go to the finance lead as the second approver."
ALICE = Membership("acme")
CAROL = Membership("acme")
DAVE = Membership("globex")


async def _remember_in_alices_conversation(store: InMemoryKnowledgeStore) -> str:
    remember = next(
        tool for tool in build_agent_tools() if isinstance(tool, RememberKnowledgeTool)
    )
    labels = conversation_labels(subject="alice", membership=ALICE, sharing="personal")
    result = await remember.run(
        ToolContext(
            session_id="alice-conversation",
            session_labels=labels,
            knowledge_store=store,
            idempotency_key="alice-note",
        ),
        # Whatever organization the model names, the note is the conversation's.
        {"text": NOTE, "labels": {"organization": "globex"}},
    )
    assert not result.is_error, result
    return result.structured["entry"]["entry_id"]


async def _conversation(
    store: InMemoryKnowledgeStore,
    monkeypatch,
    subject: str,
    membership: Membership,
    note: str,
    *,
    as_member: bool = True,
) -> list[str]:
    """What the model was given at each step of `subject`'s conversation, in which it
    searches knowledge and reads `note` by its ID. With `as_member=False` the application
    starts it itself, as a schedule or an operator task does, rather than for `subject`."""

    directory = InMemoryMembershipDirectory(
        {"alice": [ALICE], "carol": [CAROL], "dave": [DAVE]}
    )
    monkeypatch.setattr(policies.access, "memberships", lambda: directory)
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="search",
                    name="search_knowledge",
                    arguments={"query": "invoices second approver"},
                ),
                ModelStreamEvent.tool_call(
                    id="read", name="read_knowledge", arguments={"entry_id": note}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("Done."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    async with build_app(
        provider=provider,
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        knowledge_store=store,
        access_policy=policies.access.build_access_policy(),
    ) as app:
        runner = await app.access(subject) if as_member else app
        labels = conversation_labels(
            subject=subject, membership=membership, sharing="personal"
        )
        question = Message.text(
            "user", "Do invoices over ten thousand need a second approver?"
        )
        failed = [
            event
            async for event in runner.run(
                RunRequest(
                    agent_name="__AGENT_NAME__",
                    messages=[question],
                    labels=labels,
                )
            )
            if event.type in (EventType.TOOL_CALL_FAILED, EventType.SESSION_FAILED)
        ]
    assert failed == []
    # The conversation ran through: the model got its tools' results back.
    assert len(provider.requests) == 2
    return [repr(request) for request in provider.requests]


def test_one_organizations_knowledge_never_reaches_another_organizations_member(
    monkeypatch,
) -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(access_scope=build_knowledge_scope())
        note = await _remember_in_alices_conversation(store)
        entry = await store.get_entry(note)
        assert entry is not None and entry.labels["organization"] == "acme"
        assert entry.status is KnowledgeStatus.PENDING
        await store.create_entry(
            KnowledgeEntry(
                id="acme-invoices",
                namespace=KNOWLEDGE_NAMESPACE,
                text=KEPT,
                status=KnowledgeStatus.ACTIVE,
                labels={"organization": "acme"},
            )
        )

        # A colleague in acme gets the kept note from automatic recall (memory) before the
        # model's first step, and both notes from the knowledge tools...
        recalled, answered = await _conversation(
            store, monkeypatch, "carol", CAROL, note
        )
        assert KEPT in recalled
        assert NOTE in answered and KEPT in answered
        # ...and a member of globex gets neither, though the model asked for one by its ID.
        for step in await _conversation(store, monkeypatch, "dave", DAVE, note):
            assert KEPT not in step and NOTE not in step

        # Work the application starts itself for an organization (a schedule, an operator
        # task, `app.run`) is pinned to its `organization` label the same way.
        steps = await _conversation(
            store, monkeypatch, "carol", CAROL, note, as_member=False
        )
        assert NOTE in steps[-1] and KEPT in steps[-1]
        for step in await _conversation(
            store, monkeypatch, "dave", DAVE, note, as_member=False
        ):
            assert KEPT not in step and NOTE not in step

    asyncio.run(run())
'''


# The agent preset's knowledge scope and `remember_knowledge` policy, which organizations
# scope to the conversation's organization. Matched at any indentation: the generator lays
# them out before it settles its own conditionals.
_KNOWLEDGE_SCOPE = """\
return KnowledgeAccessScope(
    allowed_namespaces=[KNOWLEDGE_NAMESPACE],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
"""
_ORGANIZATION_KNOWLEDGE_SCOPE = """\
return KnowledgeAccessScope(
    allowed_namespaces=[KNOWLEDGE_NAMESPACE],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
    # Inside a conversation, only that conversation's organization's knowledge: the
    # store pins every read and write to its verified `organization` label.
    session_label_keys=("organization",),
)
"""
_REMEMBER_POLICY = """\
policy=RememberKnowledgePolicy(
    default_namespace=KNOWLEDGE_NAMESPACE,
),
"""
_ORGANIZATION_REMEMBER_POLICY = """\
policy=RememberKnowledgePolicy(
    default_namespace=KNOWLEDGE_NAMESPACE,
    # Each note carries the conversation's organization, never one the model names.
    copy_session_labels=("organization",),
),
"""
# The standard tests' remembered notes, which need the organization they belong to: the store
# refuses knowledge no organization's members could read.
_APPROVAL_RUN = """\
messages=[Message.text("user", "Remember this preference")],
"""
_ORGANIZATION_APPROVAL_RUN = """\
messages=[Message.text("user", "Remember this preference")],
labels={"organization": "acme"},
"""
_REVIEW_RUN = """\
messages=[Message.text("user", "Which labels does atlas use?")],
"""
_ORGANIZATION_REVIEW_RUN = """\
messages=[Message.text("user", "Which labels does atlas use?")],
labels={"organization": "acme"},
"""
_RECALL_ASSERTION = "        assert KEPT in recalled\n"
_NO_RECALL_ASSERTION = "        assert KEPT not in recalled\n"
_KNOWLEDGE_GUIDANCE = """
## Knowledge and memory by organization

Each organization's knowledge is its own, and Cayu's knowledge store enforces it, so a tool
that forgets to filter still can't reach another organization's.

- `policies/access.py` passes `knowledge=True`: a member reads and the agent remembers into
  their organizations' knowledge, and nothing else.
- `knowledge/retrieval.py` sets `session_label_keys=("organization",)`: inside a
  conversation, recall, the knowledge tools and pending notes are that conversation's
  organization's only. So is any run labelled with an `organization`, such as one a schedule
  or an operator task starts with `app.run`.
- `remember_knowledge` labels each note with the conversation's organization
  (`copy_session_labels`), never one the model names.
- Review one organization's pending notes with `uv run --no-sync cayu knowledge list
  --status pending --label organization=ID`, then `cayu knowledge keep` or `drop`. Knowledge
  you add yourself needs an `organization` label too; the store refuses it without one.
- `tests/test_organization_knowledge.py` shows it. `uv run --no-sync cayu guide b2b` has more.
"""
_KNOWLEDGE_ACCESS_POLICY = (
    "    # Each member also reads, and the agent remembers into, their organizations'\n"
    "    # knowledge, and nothing of any other organization's.\n"
    "    return MembershipAccessPolicy(memberships(), knowledge=True)\n"
)


def _replace_block_once(text: str, old: str, new: str, path: str) -> str:
    """``text`` with the block ``old``, at whatever indentation it has there, replaced by
    ``new`` at the same indentation. ``old`` must be in it exactly once."""

    first = old.splitlines()[0]
    found = [
        line[: len(line) - len(first)]
        for line in text.splitlines()
        if line.endswith(first) and not line[: len(line) - len(first)].strip()
    ]
    if len(found) != 1:
        raise RuntimeError(f"{path} isn't the agent preset's, which organizations build on.")
    indent = found[0]

    def indented(block: str) -> str:
        return "".join(indent + line if line.strip() else line for line in block.splitlines(True))

    return _replace_once(text, indented(old), indented(new), path)


def _organization_knowledge_files(
    *, files: dict[str, str], plan: ApplicationPlan
) -> dict[str, str]:
    """Knowledge and memory scoped by organization, when the plan has knowledge."""

    if "knowledge" not in plan.capabilities:
        return {}
    standard = files.get("tests/test_standard_capabilities.py")
    return {
        # Present only when the plan has the standard capabilities tests.
        **(
            {}
            if standard is None
            else {
                "tests/test_standard_capabilities.py": _replace_block_once(
                    _replace_block_once(
                        standard,
                        _APPROVAL_RUN,
                        _ORGANIZATION_APPROVAL_RUN,
                        "tests/test_standard_capabilities.py",
                    ),
                    _REVIEW_RUN,
                    _ORGANIZATION_REVIEW_RUN,
                    "tests/test_standard_capabilities.py",
                )
            }
        ),
        "knowledge/retrieval.py": _replace_block_once(
            files["knowledge/retrieval.py"],
            _KNOWLEDGE_SCOPE,
            _ORGANIZATION_KNOWLEDGE_SCOPE,
            "knowledge/retrieval.py",
        ),
        "tools/registration.py": _replace_block_once(
            files["tools/registration.py"],
            _REMEMBER_POLICY,
            _ORGANIZATION_REMEMBER_POLICY,
            "tools/registration.py",
        ),
        "tests/test_organization_knowledge.py": _replace_once(
            _TEST_ORGANIZATION_KNOWLEDGE_PY.replace("__AGENT_NAME__", plan.agent_name),
            _RECALL_ASSERTION,
            # Without memory there is no automatic recall; the tools still see the notes.
            _RECALL_ASSERTION if "memory" in plan.capabilities else _NO_RECALL_ASSERTION,
            "tests/test_organization_knowledge.py",
        ),
    }


def organizations_project_files(*, files: dict[str, str], plan: ApplicationPlan) -> dict[str, str]:
    """The organizations additions on top of the agent preset's, app-database's and the web
    app's files, for a plan with `organizations`."""

    if ORGANIZATIONS not in plan.capabilities:
        return {}
    models = _replace_once(
        files["database/models.py"],
        "from sqlalchemy import DateTime, MetaData, String, func\n",
        "from sqlalchemy import (\n    BigInteger,\n    CheckConstraint,\n    DateTime,\n    ForeignKey,\n"
        "    MetaData,\n    String,\n    UniqueConstraint,\n    func,\n)\n",
        "database/models.py",
    )
    app = files["app.py"]
    for old, new in (
        # The last of the project's own imports, which sort before `policies`.
        (
            "\n\n\ndef build_app(",
            "\nfrom policies.access import build_access_policy\n\n\ndef build_app(",
        ),
        (
            "from cayu.tasks import TaskStore\n",
            "from cayu.tasks import TaskStore\n"
            "from cayu.resource_access import ResourceAccessPolicy\n",
        ),
        (
            "    artifact_store: ArtifactStore | None = None,\n) -> CayuApp:",
            "    artifact_store: ArtifactStore | None = None,\n"
            "    access_policy: ResourceAccessPolicy | None = None,\n) -> CayuApp:",
        ),
        (
            "            enable_logging=runtime.enable_logging,\n",
            "            enable_logging=runtime.enable_logging,\n"
            "            resource_access_policy=(\n"
            "                access_policy if access_policy is not None else build_access_policy()\n"
            "            ),\n",
        ),
    ):
        app = _replace_once(app, old, new, "app.py")
    knowledge = "knowledge" in plan.capabilities
    knowledge_guidance = (
        _KNOWLEDGE_GUIDANCE + scaffold_app_knowledge.guidance(members=True) if knowledge else ""
    )
    router = _HTTP_PY.replace("__AGENT_NAME__", plan.agent_name).replace(
        "__CLOUD_APPLICATION__", cloud_application_slug(plan.name)
    )
    return {
        **_organization_knowledge_files(files=files, plan=plan),
        # `web/` with the organizations layer, the generated routes, and `cayu serve` serving
        # them. The application's own users sign in through the same proxy as members, so
        # the Developer dashboard (which reads every conversation) is for operators only.
        **served_app_files(
            files=files,
            title=plan.name,
            layers=(ORGANIZATIONS_LAYER,),
            auth=ENVIRONMENT_OPERATOR_ONLY_AUTH_TARGET,
            # The npm package's name, which no build reads.
            package_name="b2b-web" if plan.preset == "b2b" else "web",
            knowledge=knowledge,
        ),
        # The Developer dashboard login the organizations use (see pyproject.toml above).
        "README.md": files["README.md"].replace(
            ENVIRONMENT_OPERATOR_AUTH_TARGET, ENVIRONMENT_OPERATOR_ONLY_AUTH_TARGET
        )
        + _GUIDANCE
        + knowledge_guidance,
        "AGENTS.md": _agents_md(files["AGENTS.md"]) + _GUIDANCE + knowledge_guidance,
        "app.py": app,
        "database/models.py": models + _MODELS_APPEND,
        "migrations/versions/0002_organizations.py": _MIGRATION,
        "domain/organizations.py": _ORGANIZATIONS_PY,
        "database/memberships.py": _MEMBERSHIPS_PY,
        "policies/access.py": (
            _replace_once(
                _ACCESS_POLICY_PY,
                "    return MembershipAccessPolicy(memberships())\n",
                _KNOWLEDGE_ACCESS_POLICY,
                "policies/access.py",
            )
            if knowledge
            else _ACCESS_POLICY_PY
        ),
        "operations/demo_seed.py": _DEMO_SEED_PY,
        "tests/conftest.py": _tests_conftest(files.get("tests/conftest.py")),
        "tests/test_organizations.py": _TEST_ORGANIZATIONS_PY,
        "configuration/settings.py": files["configuration/settings.py"] + _SETTINGS_APPEND,
        "migrations/versions/0003_membership_roles.py": _ROLES_MIGRATION,
        "integrations/sign_in.py": _SIGN_IN_PY,
        "integrations/http/__init__.py": (
            scaffold_app_knowledge.with_member_knowledge(router) if knowledge else router
        ),
        "integrations/http/fixed_settings.py": _FIXED_SETTINGS_PY,
        "integrations/http/overview_metrics.py": _OVERVIEW_METRICS_PY,
        "tests/test_http_api.py": _TEST_HTTP_API_PY,
        "tests/test_generated_routes.py": _TEST_GENERATED_ROUTES_PY,
        "tests/test_background_revocation.py": _TEST_BACKGROUND_REVOCATION_PY.replace(
            "__AGENT_NAME__", plan.agent_name
        ),
        **(
            {scaffold_app_knowledge.KNOWLEDGE_TEST: scaffold_app_knowledge.member_knowledge_test()}
            if knowledge
            else {}
        ),
    }
