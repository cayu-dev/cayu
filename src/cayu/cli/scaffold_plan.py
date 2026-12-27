"""Declarative catalog and normalized plans for ``cayu new``.

The catalog is the single source of truth for human CLI discovery, structured
JSON discovery, validation, and generated scaffold metadata.  It deliberately
describes source generation only; a scaffold plan is never runtime authority.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from cayu._operator_credentials import OPERATOR_PASSWORD_VARIABLE, OPERATOR_USERNAME_VARIABLE

SCAFFOLD_CONVENTION_VERSION = 1

PresetName = Literal["agent", "service", "coding", "b2b"]
ProviderName = Literal[
    "neutral",
    "openai",
    "anthropic",
    "openrouter",
    "cayu-gateway",
    "openai-subscription",
]
ExecutionName = Literal["none", "docker"]
CodingToolchainName = Literal["python"]
CodingCommandAuthorityName = Literal["structured"]
CiName = Literal["github", "none"]
CI_CHOICES: tuple[CiName, ...] = ("github", "none")
CapabilityStatus = Literal["selectable", "extension-only", "preset-owned"]
# The web app for the Agent's own team (`scaffold_web_app.py`).
WEB_APP = "web-app"
# Organizations on top of the web app, whose people become their members
# (`scaffold_organizations.py`).
ORGANIZATIONS = "organizations"
# Tool authorization grants for the approvals (`scaffold_remembered_approvals.py`).
REMEMBERED_APPROVALS = "remembered-approvals"


class ScaffoldPlanError(ValueError):
    """Stable, non-secret plan validation failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# The plan names something this version doesn't have, as a plan a newer Cayu wrote
# can.
UNKNOWN_NAME_CODES = frozenset(
    {
        "unknown_capability",
        "unknown_coding_command_authority",
        "unknown_coding_toolchain",
        "unknown_execution",
        "unknown_preset",
        "unknown_provider",
    }
)
# The step for a project whose recorded preset this version doesn't have because it was
# removed. A preset only decides what `cayu new` writes, so the project keeps working.
REMOVED_PRESET_STEP = (
    "If an older Cayu generated this project with a preset that was since removed, its files "
    "are yours and keep working: set preset in [tool.cayu.scaffold] to the one whose layout "
    'it has ("agent" unless it is a service or coding project), leave the other fields as '
    "they are, and run `cayu check` again."
)
# A plan of the wrong shape, which no version reads. Every other code depends on this
# version's catalog of names, defaults and supported pairings, which a newer Cayu can
# extend.
_SHAPE_CODES = frozenset(
    {
        "extension_overlap",
        "extensions_not_normalized",
        "runtime_only_not_normalized",
        "runtime_only_not_selected",
    }
)


def newer_cayu_may_own(convention: object) -> bool:
    """Whether a newer Cayu than this one could own *convention*: only a later number."""

    return type(convention) is int and convention > 1


def newer_cayu_may_read(code: str) -> bool:
    """Whether a newer Cayu than this one could read a plan this one refused with *code*."""

    return not code.startswith("invalid_") and code not in _SHAPE_CODES


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """One maintained coherent application shape."""

    name: PresetName
    summary: str
    default_capabilities: tuple[str, ...] = ()
    supported_executions: tuple[ExecutionName, ...] = ("none",)
    environment: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary,
            "default_capabilities": list(self.default_capabilities),
            "supported_executions": list(self.supported_executions),
            "environment": list(self.environment),
        }


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """One maintained implementation choice for an orthogonal adapter axis."""

    name: str
    kind: Literal["provider", "execution"]
    summary: str
    supported_presets: tuple[PresetName, ...]
    dependencies: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "summary": self.summary,
            "supported_presets": list(self.supported_presets),
            "dependencies": list(self.dependencies),
            "environment": list(self.environment),
        }


@dataclass(frozen=True, slots=True)
class CapabilitySpec:
    """One Cayu concern exposed by the application convention."""

    name: str
    summary: str
    status: CapabilityStatus
    supported_presets: tuple[PresetName, ...]
    extension_presets: tuple[PresetName, ...] = ()
    implied: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()
    supported_executions: tuple[ExecutionName, ...] = ("none", "docker")
    files: tuple[str, ...] = ()
    verification: tuple[str, ...] = ()
    # Generated files that exist only for this capability. `--without` removes
    # them when the preset turns the capability on by default. Shared seams that
    # every project imports, such as configuration/storage.py, stay in `files`.
    owned_files: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary,
            "status": self.status,
            "supported_presets": list(self.supported_presets),
            "extension_presets": list(self.extension_presets),
            "extension_declaration": "tool.cayu.scaffold.extensions",
            "extension_docs": "cayu guide applications#explicit-service-extensions",
            "implied": list(self.implied),
            "requires": list(self.implied),
            "conflicts": list(self.conflicts),
            "dependencies": list(self.dependencies),
            "environment": list(self.environment),
            "supported_executions": list(self.supported_executions),
            "files": list(self.files),
            "owned_files": list(self.owned_files),
            "verification": list(self.verification),
        }


PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec(
        name="agent",
        summary=(
            "The default. An agent one person or one team runs, with a web app for that team "
            "beside the Developer dashboard at /cayu/."
        ),
        default_capabilities=(
            "approvals",
            "artifacts",
            "evals",
            "human-input",
            "knowledge",
            "memory",
            "observability",
            "recovery",
            "tasks",
            WEB_APP,
        ),
        supported_executions=("none", "docker"),
        environment=(OPERATOR_PASSWORD_VARIABLE, OPERATOR_USERNAME_VARIABLE),
    ),
    PresetSpec(
        name="service",
        summary=(
            "Choose when your own product or other systems call the agent over an "
            "authenticated API for their end users. API only: it has no web app."
        ),
        default_capabilities=("tasks", "approvals", "observability", "evals"),
        environment=("PRODUCT_AUTH_TOKENS_JSON", "CAYU_OPERATOR_BEARER_TOKEN"),
    ),
    PresetSpec(
        name="coding",
        summary=(
            "Choose when the agent edits a code repository and runs its tests. Comes with "
            "the web app for your team."
        ),
        default_capabilities=(
            "artifacts",
            "knowledge",
            "tasks",
            "delegation",
            "human-input",
            "evals",
            WEB_APP,
        ),
        supported_executions=("none", "docker"),
        environment=(OPERATOR_PASSWORD_VARIABLE, OPERATOR_USERNAME_VARIABLE),
    ),
    PresetSpec(
        name="b2b",
        summary=(
            "The web app plus organizations. Choose it only when separate organizations "
            "(client firms, an agency's clients, households) share one deployment, each with "
            "several people who sign in and see only their own organization's data: "
            "organizations and members in its own tables, turned into Cayu "
            "resource-access grants. Not for your own customers or users, who are each one "
            "person: use service or agent. Every "
            "preset but service already has a web app for your own team. The agent preset "
            "takes the same organizations with --with organizations, keeping its knowledge "
            "and memory, scoped to each organization."
        ),
        default_capabilities=(
            "app-database",
            "approvals",
            "artifacts",
            "evals",
            "human-input",
            "observability",
            ORGANIZATIONS,
            "recovery",
            "tasks",
            WEB_APP,
        ),
        environment=(OPERATOR_PASSWORD_VARIABLE, OPERATOR_USERNAME_VARIABLE),
    ),
)

ADAPTERS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        name="neutral",
        kind="provider",
        summary="Credential-free provider-neutral construction.",
        supported_presets=("agent", "service", "coding", "b2b"),
    ),
    AdapterSpec(
        name="openai",
        kind="provider",
        summary="OpenAI Platform API provider.",
        supported_presets=("agent", "service", "coding", "b2b"),
        environment=("OPENAI_API_KEY",),
    ),
    AdapterSpec(
        name="anthropic",
        kind="provider",
        summary="Anthropic API provider.",
        supported_presets=("agent", "service", "coding", "b2b"),
        environment=("ANTHROPIC_API_KEY",),
    ),
    AdapterSpec(
        name="cayu-gateway",
        kind="provider",
        summary="Cayu Gateway Chat Completions provider.",
        supported_presets=("agent", "service", "coding", "b2b"),
        environment=("CAYU_GATEWAY_API_KEY", "CAYU_GATEWAY_BASE_URL"),
    ),
    AdapterSpec(
        name="openrouter",
        kind="provider",
        summary="OpenRouter compatible chat-completions provider.",
        supported_presets=("agent", "service", "coding", "b2b"),
        environment=("OPENROUTER_API_KEY", "CAYU_MODEL"),
    ),
    AdapterSpec(
        name="openai-subscription",
        kind="provider",
        summary="Local OpenAI subscription development provider.",
        supported_presets=("agent", "service", "coding", "b2b"),
    ),
    AdapterSpec(
        name="none",
        kind="execution",
        summary="No generated command-execution backend.",
        supported_presets=("agent", "service", "coding", "b2b"),
    ),
    AdapterSpec(
        name="docker",
        kind="execution",
        summary=(
            "No-network Docker execution: admitted repository commands for the coding "
            "preset, a hardened sandbox for the agent preset's own tools."
        ),
        supported_presets=("agent", "coding"),
        dependencies=("docker",),
    ),
)

CAPABILITIES: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        name="knowledge",
        summary="Reviewed durable knowledge, retrieval, curation, and maintenance.",
        status="preset-owned",
        supported_presets=("agent", "coding"),
        extension_presets=("service",),
        files=("knowledge/", "configuration/storage.py"),
        verification=("uv run --no-sync cayu check --json",),
        owned_files=(
            "knowledge/__init__.py",
            "knowledge/retrieval.py",
            "knowledge/curation.py",
            "knowledge/maintenance.py",
            "knowledge/seeds/.gitkeep",
            "knowledge/CAPABILITY.md",
        ),
    ),
    CapabilitySpec(
        name="memory",
        summary="Context selection, recall, compaction, and memory attribution.",
        status="preset-owned",
        supported_presets=("agent", "service", "coding"),
        implied=("knowledge",),
        files=("memory/", "policies/context.py"),
        verification=("uv run --no-sync pytest -q tests/test_memory.py",),
        owned_files=(
            "memory/__init__.py",
            "memory/context.py",
            "memory/recall.py",
            "memory/CAPABILITY.md",
            "tests/test_memory.py",
        ),
    ),
    CapabilitySpec(
        name="mcp",
        summary="External MCP clients, protocols, and hosted-tool adapters.",
        status="extension-only",
        supported_presets=("agent", "service", "coding", "b2b"),
        files=("integrations/mcp.py",),
    ),
    CapabilitySpec(
        name="tasks",
        summary="Durable tasks and application-owned operation lifecycle wiring.",
        status="preset-owned",
        supported_presets=("agent", "service", "coding", "b2b"),
        files=("operations/tasks.py", "operations/completion.py"),
        owned_files=("operations/tasks.py", "operations/TASKS.md", "tests/test_verified_task.py"),
    ),
    CapabilitySpec(
        name="workers",
        summary="Explicit background worker construction and startup commands.",
        status="extension-only",
        supported_presets=("service", "coding"),
        implied=("tasks",),
        files=("operations/workers.py",),
    ),
    CapabilitySpec(
        name="delegation",
        summary="Child-agent registration, delegation, and result recovery.",
        status="preset-owned",
        supported_presets=("coding",),
        extension_presets=("service",),
        files=("operations/completion.py", "agents/registration.py"),
        owned_files=("operations/DELEGATION.md",),
    ),
    CapabilitySpec(
        name="human-input",
        summary="Durable pause and application-owned human input resolution.",
        status="preset-owned",
        supported_presets=("agent", "coding", "b2b"),
        files=("operations/approvals.py",),
        owned_files=("operations/approvals.py", "operations/HUMAN_INPUT.md"),
    ),
    CapabilitySpec(
        name="approvals",
        summary="Explicit approval policy and settlement boundaries.",
        status="preset-owned",
        supported_presets=("agent", "service", "coding", "b2b"),
        files=("operations/approvals.py", "policies/tools.py"),
        owned_files=("operations/approvals.py", "operations/APPROVALS.md"),
    ),
    CapabilitySpec(
        name="artifacts",
        summary="Durable local artifacts with bounded model-facing discovery.",
        status="preset-owned",
        supported_presets=("agent", "coding", "b2b"),
        extension_presets=("service",),
        files=("environments/local.py", "data/artifacts/"),
        verification=("uv run --no-sync pytest -q tests/test_application.py",),
        owned_files=("environments/ARTIFACTS.md",),
    ),
    CapabilitySpec(
        name="recovery",
        summary="Durable interruption inspection and explicit recovery entry points.",
        status="preset-owned",
        supported_presets=("agent", "service", "coding", "b2b"),
        files=("operations/recovery.py", "operations/workers.py"),
        verification=("uv run --no-sync cayu inspect --json",),
        owned_files=("operations/recovery.py", "operations/RECOVERY.md"),
    ),
    CapabilitySpec(
        name="evals",
        summary="Credential-free behavioral acceptance and durable eval evidence.",
        status="preset-owned",
        supported_presets=("agent", "service", "coding", "b2b"),
        files=("evals/",),
        verification=("uv run --no-sync cayu eval run",),
        owned_files=(
            "evals/__init__.py",
            "evals/agent.py",
            "evals/agent_scorer.py",
            "evals/private/expected-output.json",
            "evals/private/held-out.toml",
            "cayu-objectives.toml",
            "evals/CAPABILITY.md",
        ),
    ),
    CapabilitySpec(
        name="observability",
        summary="Event sinks, logging, tracing, and metrics adapters.",
        status="selectable",
        supported_presets=("agent", "service", "b2b"),
        files=("configuration/runtime.py", "observability/"),
        verification=("uv run --no-sync cayu inspect --json", "uv run --no-sync pytest"),
        owned_files=(
            "observability/__init__.py",
            "observability/events.py",
            "observability/tracing.py",
            "observability/CAPABILITY.md",
        ),
    ),
    CapabilitySpec(
        name="app-database",
        summary=(
            "Application-owned tables in the `app` PostgreSQL schema beside Cayu's, "
            "with SQLAlchemy models and Alembic migrations."
        ),
        status="selectable",
        supported_presets=("agent", "service", "coding", "b2b"),
        dependencies=("alembic>=1.13,<2", "sqlalchemy>=2,<3"),
        environment=("CAYU_DATABASE_URL", "CAYU_DATABASE_DIRECT_URL"),
        files=("database/", "migrations/", "alembic.ini"),
        verification=("uv run --no-sync pytest -q tests/test_app_database.py",),
        owned_files=(
            "alembic.ini",
            "database/CAPABILITY.md",
            "database/__init__.py",
            "database/models.py",
            "database/session.py",
            "migrations/env.py",
            "migrations/script.py.mako",
            "migrations/versions/0001_app_tables.py",
            "tests/test_app_database.py",
        ),
    ),
    CapabilitySpec(
        name=WEB_APP,
        summary=(
            "A web app, which `cayu serve` serves at / beside the Developer dashboard at "
            "/cayu/: Overview, Settings and the Agent's own areas, such as Task runs, with "
            "links to Cayu's Inbox. Its people are the Agent's operators: Cayu Cloud's, with "
            "their Cloud roles, when deployed, and you under `cayu serve --dev`; with "
            "organizations, the organizations' members instead, without those links. Leave "
            "it out with --without web-app."
        ),
        status="selectable",
        supported_presets=("agent", "coding", "b2b"),
        files=(
            "web/",
            "integrations/http/",
            "tests/test_web_app.py",
            "pyproject.toml",
        ),
        verification=(
            "uv run --no-sync pytest -q tests/test_web_app.py",
            "npm --prefix web ci",
            "npm --prefix web run check:build",
            "npm --prefix web/e2e ci",
            "npm --prefix web/e2e test",
        ),
    ),
    CapabilitySpec(
        name=ORGANIZATIONS,
        summary=(
            "Several businesses on one deployment: organizations and memberships in the "
            "application's own tables, turned into Cayu resource-access grants, so each "
            "person sees only their own conversations and their organization's. The web app's people become the organizations' members, with "
            "Members and an organization switcher; operators keep the Developer dashboard. "
            "With knowledge and memory (the agent preset), each organization's knowledge is "
            "its own: notes carry the conversation's organization, and recall and lookup "
            "return only that organization's entries. Needs web-app and app-database."
        ),
        status="selectable",
        supported_presets=("agent", "b2b"),
        implied=(WEB_APP, "app-database"),
        files=(
            "domain/organizations.py",
            "database/memberships.py",
            "policies/access.py",
            "integrations/sign_in.py",
            "integrations/http/",
            "operations/demo_seed.py",
            "migrations/versions/0002_organizations.py",
            "migrations/versions/0003_membership_roles.py",
            "web/",
        ),
        verification=(
            "uv run --no-sync pytest -q tests/test_organizations.py tests/test_http_api.py "
            "tests/test_background_revocation.py",
        ),
    ),
    CapabilitySpec(
        name=REMEMBERED_APPROVALS,
        summary=(
            "Remembered approvals: a person approving a paused call can have the same kind "
            "of call in that session run without asking again. Tool authorization grants in "
            "the application's database, served by `cayu serve`; only full-access roles and "
            "the subjects in CAYU_GRANT_OWNERS may grant."
        ),
        status="selectable",
        # Not service: `cayu serve` doesn't serve grants beside a maintained service_factory.
        supported_presets=("agent", "b2b"),
        implied=("approvals",),
        environment=("CAYU_GRANT_OWNERS",),
        files=("policies/grants.py", "policies/tools.py", "configuration/storage.py", "app.py"),
        verification=("uv run --no-sync pytest -q tests/test_remembered_approvals.py",),
        owned_files=(
            "policies/grants.py",
            "policies/REMEMBERED_APPROVALS.md",
            "tests/test_remembered_approvals.py",
        ),
    ),
    CapabilitySpec(
        name="remote-git-delivery",
        summary="Approved host-side commit and push of an exact patch-ready result.",
        status="selectable",
        supported_presets=("coding",),
        supported_executions=("docker",),
        files=("integrations/remote_git.py",),
        verification=("uv run --no-sync pytest -q tests/test_coding_composition.py",),
    ),
    CapabilitySpec(
        name="github-delivery",
        summary="Approved exact-commit pull request, checks, reviews, and follow-up evidence.",
        status="selectable",
        supported_presets=("coding",),
        supported_executions=("docker",),
        implied=("remote-git-delivery",),
        files=("integrations/github.py", "integrations/remote_git.py", "README.md", "AGENTS.md"),
        verification=("uv run --no-sync pytest -q tests/test_coding_composition.py",),
    ),
)

_PRESET_BY_NAME = {spec.name: spec for spec in PRESETS}
_CAPABILITY_BY_NAME = {spec.name: spec for spec in CAPABILITIES}
_ADAPTER_BY_KEY = {(spec.kind, spec.name): spec for spec in ADAPTERS}


@dataclass(frozen=True, slots=True)
class ApplicationPlan:
    """Fully normalized, deterministic source-generation intent."""

    name: str
    agent_name: str
    preset: PresetName
    provider: ProviderName
    execution: ExecutionName
    capabilities: tuple[str, ...]
    coding_toolchain: CodingToolchainName | None = None
    coding_command_authority: CodingCommandAuthorityName | None = None
    convention: int = SCAFFOLD_CONVENTION_VERSION
    # Which CI workflow `cayu new` writes. Only generation reads it; it isn't
    # recorded in [tool.cayu.scaffold].
    ci: CiName = "github"

    @property
    def provider_alias(self) -> str | None:
        return None if self.provider == "neutral" else self.provider

    def installs_ruff(self) -> bool:
        """Whether the project's dev dependencies include Ruff, which its CI then runs."""

        return self.preset == "service" or (self.preset == "coding" and self.execution == "docker")

    def ci_style_commands(self) -> tuple[str, ...]:
        """The format and lint commands the generated CI runs, for a project with Ruff."""

        if not self.installs_ruff():
            return ()
        return ("uv run --no-sync ruff format --check .", "uv run --no-sync ruff check .")

    def check_command(self) -> str:
        """The `cayu check` a fresh checkout of this plan passes as it is, without `--json`.

        Every preset documents the same command, and it needs no environment: a
        service's missing authentication settings are information here, not a
        deploy error. `ci_check_command` is the stricter one CI runs.
        """

        return "uv run --no-sync cayu check --fail-on warning"

    def ci_check_command(self) -> str:
        """The `cayu check` the generated CI runs, with `ci_check_environment` set.

        A service's CI runs the deploy check with throwaway settings, so it proves the
        service's authentication is wired; the other presets run `check_command`.
        """

        if self.preset != "service":
            return self.check_command()
        return "uv run --no-sync cayu check --deploy --fail-on warning"

    def ci_check_environment(self) -> tuple[tuple[str, str], ...]:
        """Throwaway values `ci_check_command` needs; a deployment sets its own."""

        if self.preset != "service":
            return ()
        return (
            (
                "PRODUCT_AUTH_TOKENS_JSON",
                '{"local-customer-token":{"tenant_id":"local-tenant","subject_id":"local-user"}}',
            ),
            ("CAYU_OPERATOR_BEARER_TOKEN", "local-operator-token"),
        )

    def ci_deploy_commands(self) -> tuple[tuple[str, str], ...]:
        """The deploy checks a coding project's CI runs after `cayu check`, by step name.

        `--deploy` keeps only the findings that gate a deployment, so it doesn't replace the
        plain check. `cayu new` writes no Cayu Cloud manifest, so that check starts once the
        project has one.
        """

        if self.preset != "coding":
            return ()
        return (
            ("cayu check --deploy", "uv run --no-sync cayu check --deploy --fail-on warning"),
            (
                "Cayu Cloud manifest",
                "if [ -f cayu-cloud.toml ]; then uv run --no-sync cayu cloud init --check; fi",
            ),
        )

    def verification_commands(self) -> tuple[str, ...]:
        check = self.check_command() + " --json"
        focused_test = {
            "agent": "uv run --no-sync pytest",
            "service": "uv run --no-sync pytest -q tests/test_public_service_security.py",
            "coding": "uv run --no-sync pytest -q tests/test_coding_composition.py",
            "b2b": "uv run --no-sync pytest",
        }[self.preset]
        if self.execution == "docker" and self.preset == "agent":
            setup: tuple[str, ...] = (
                "uv sync",
                "uv run --no-sync python sandbox_image.py --resolve",
            )
        elif self.execution == "docker":
            setup = (
                "uv lock",
                "uv sync",
                "uv run --no-sync python build_coding_image.py",
            )
        else:
            setup = ("uv sync",)
        commands = (
            *setup,
            "uv run --no-sync cayu inspect --json",
            check,
            focused_test,
        )
        if "evals" in self.capabilities:
            commands = (*commands, "uv run --no-sync cayu eval run")
        return commands

    def as_dict(
        self,
        *,
        files: tuple[str, ...] = (),
        directories: tuple[str, ...] = (),
        private_files: tuple[str, ...] = (),
    ) -> dict[str, object]:
        return {
            "schema_version": 1,
            "convention": self.convention,
            "name": self.name,
            "agent_name": self.agent_name,
            "preset": self.preset,
            "adapters": {
                "provider": self.provider,
                "execution": self.execution,
            },
            "coding": {
                "toolchain": self.coding_toolchain,
                "command_authority": self.coding_command_authority,
            },
            "capabilities": list(self.capabilities),
            "extensions": [],
            "files": list(files),
            "directories": list(directories),
            "private_files": list(private_files),
            "environment": list(_plan_environment(self)),
            "dependencies": list(_plan_dependencies(self)),
            "verification_commands": list(self.verification_commands()),
        }


def catalog_dict() -> dict[str, object]:
    """Return the stable package-shipped discovery projection."""

    return {
        "schema_version": 1,
        "convention": SCAFFOLD_CONVENTION_VERSION,
        "presets": [spec.as_dict() for spec in PRESETS],
        "adapters": [spec.as_dict() for spec in ADAPTERS],
        "capabilities": [spec.as_dict() for spec in CAPABILITIES],
    }


def preset_spec(name: str) -> PresetSpec:
    try:
        return _PRESET_BY_NAME[cast("PresetName", name)]
    except KeyError:
        choices = ", ".join(_PRESET_BY_NAME)
        raise ScaffoldPlanError(
            "unknown_preset", f"unknown preset {name!r}; choose one of: {choices}"
        ) from None


def capability_spec(name: str) -> CapabilitySpec:
    try:
        return _CAPABILITY_BY_NAME[name]
    except KeyError:
        choices = ", ".join(_CAPABILITY_BY_NAME)
        raise ScaffoldPlanError(
            "unknown_capability",
            f"unknown capability {name!r}; choose one of: {choices}",
        ) from None


def normalize_application_plan(
    *,
    name: str,
    agent_name: str,
    preset: str = "agent",
    provider: str = "neutral",
    execution: str = "none",
    coding_toolchain: str | None = None,
    coding_command_authority: str | None = None,
    with_capabilities: tuple[str, ...] = (),
    without_capabilities: tuple[str, ...] = (),
    ci: str = "github",
) -> ApplicationPlan:
    """Resolve and validate every generator choice before rendering or writing."""

    if ci not in CI_CHOICES:
        raise ScaffoldPlanError("unknown_ci", "ci must be one of: " + ", ".join(CI_CHOICES))

    selected_preset = preset_spec(preset)
    provider_spec = _adapter("provider", provider)
    execution_spec = _adapter("execution", execution)
    for adapter in (provider_spec, execution_spec):
        if selected_preset.name not in adapter.supported_presets:
            raise ScaffoldPlanError(
                "unsupported_adapter",
                f"{adapter.kind} {adapter.name!r} is not supported by preset {preset!r}",
            )
    if preset != "coding" and (
        coding_toolchain is not None or coding_command_authority is not None
    ):
        raise ScaffoldPlanError(
            "coding_options_require_coding",
            "coding toolchain and command authority require the coding preset",
        )
    if execution != "docker" and (
        coding_toolchain is not None or coding_command_authority is not None
    ):
        raise ScaffoldPlanError(
            "coding_options_require_docker",
            "coding toolchain and command authority require Docker execution",
        )
    if coding_toolchain not in {None, "python"}:
        raise ScaffoldPlanError(
            "unknown_coding_toolchain",
            "coding toolchain must be 'python'",
        )
    if coding_command_authority not in {None, "structured"}:
        raise ScaffoldPlanError(
            "unknown_coding_command_authority",
            "coding command authority must be 'structured'",
        )
    resolved_coding_toolchain = "python" if preset == "coding" and execution == "docker" else None
    resolved_coding_command_authority = (
        "structured" if preset == "coding" and execution == "docker" else None
    )

    requested = _expand_capability_arguments(with_capabilities)
    excluded = _expand_capability_arguments(without_capabilities)
    overlap = sorted(set(requested) & set(excluded))
    if overlap:
        raise ScaffoldPlanError(
            "capability_conflict",
            "capabilities cannot be both included and excluded: " + ", ".join(overlap),
        )

    if preset == "service" and WEB_APP in requested:
        # A service's operators sign in with a bearer token a browser page can't send, and
        # `create_agent_service` assembles its server rather than `[tool.cayu.serve]`.
        raise ScaffoldPlanError(
            "unsupported_capability",
            "preset 'service' has no web app: its operators sign in with a bearer token, "
            "which a browser page can't send, and its server isn't assembled from "
            "[tool.cayu.serve]. Choose preset agent or coding for an Agent with "
            "a web app for its team",
        )

    if preset == "service" and REMEMBERED_APPROVALS in requested:
        raise ScaffoldPlanError(
            "unsupported_capability",
            "preset 'service' can't remember approvals: its API is a maintained "
            "service_factory, and `cayu serve` refuses to start one whose application hosts "
            "tool authorization grants. Choose preset agent or b2b",
        )

    capabilities = set(selected_preset.default_capabilities)
    for name_value in requested:
        spec = capability_spec(name_value)
        if name_value not in selected_preset.default_capabilities and spec.status != "selectable":
            if selected_preset.name in spec.extension_presets:
                raise ScaffoldPlanError(
                    "capability_not_selectable",
                    f"capability {name_value!r} requires explicit owning-module wiring for "
                    f"preset {preset!r}; declare it in [tool.cayu.scaffold].extensions "
                    "after implementation, keeping capabilities unchanged. "
                    "See `cayu guide applications#explicit-service-extensions`",
                )
            raise ScaffoldPlanError(
                "capability_not_selectable",
                f"capability {name_value!r} is {spec.status}; use its documented "
                "extension seam or a preset that maintains it",
            )
        if selected_preset.name not in spec.supported_presets:
            raise ScaffoldPlanError(
                "unsupported_capability",
                f"capability {name_value!r} is not supported by preset {preset!r}",
            )
        if execution_spec.name not in spec.supported_executions:
            raise ScaffoldPlanError(
                "unsupported_capability_execution",
                f"capability {name_value!r} does not support execution {execution!r}",
            )
        capabilities.add(name_value)
        capabilities.update(spec.implied)

    for name_value in excluded:
        capability_spec(name_value)
        capabilities.discard(name_value)

    for name_value in excluded:
        for selected in sorted(capabilities):
            if name_value in capability_spec(selected).implied:
                reason = _DEPENDENCY_REASONS.get((selected, name_value), "")
                raise ScaffoldPlanError(
                    "capability_dependency_conflict",
                    f"capability {selected!r} requires excluded capability {name_value!r}" + reason,
                )

    required = {"tasks"} if preset == "service" else set()
    if preset == "b2b":
        # The preset is the web app with organizations.
        required.add(ORGANIZATIONS)
    if ORGANIZATIONS in capabilities:
        # Memberships live in the application's own tables; sharing covers tasks and artifacts.
        required.update(("app-database", "artifacts", "tasks"))
    if preset == "coding" and execution == "docker":
        required.add("artifacts")
    missing = sorted(required - capabilities)
    if missing:
        raise ScaffoldPlanError(
            "capability_required",
            f"preset {preset!r} with execution {execution!r} requires: "
            + ", ".join(missing)
            + (
                ". It is the web app plus organizations; for an Agent without them, choose "
                "preset agent"
                if preset == "b2b" and ORGANIZATIONS in missing
                else ""
            ),
        )

    for name_value in sorted(capabilities):
        spec = capability_spec(name_value)
        conflicts = sorted(set(spec.conflicts) & capabilities)
        if conflicts:
            raise ScaffoldPlanError(
                "capability_conflict",
                f"capability {name_value!r} conflicts with: " + ", ".join(conflicts),
            )

    return ApplicationPlan(
        name=name,
        agent_name=agent_name,
        preset=selected_preset.name,
        provider=cast("ProviderName", provider_spec.name),
        execution=cast("ExecutionName", execution_spec.name),
        capabilities=tuple(sorted(capabilities)),
        coding_toolchain=resolved_coding_toolchain,
        coding_command_authority=resolved_coding_command_authority,
        ci=cast("CiName", ci),
    )


# Why a capability needs another, added to the refusal of a plan that leaves it out.
_DEPENDENCY_REASONS = {
    (ORGANIZATIONS, WEB_APP): (
        ": the organizations' members sign in to the web app. An Agent without a web app "
        "has no organizations: choose a preset other than b2b, without organizations"
    ),
}


def _adapter(kind: Literal["provider", "execution"], name: str) -> AdapterSpec:
    try:
        return _ADAPTER_BY_KEY[(kind, name)]
    except KeyError:
        choices = ", ".join(spec.name for spec in ADAPTERS if spec.kind == kind)
        raise ScaffoldPlanError(
            f"unknown_{kind}",
            f"{kind} must be one of: {choices}",
        ) from None


def _expand_capability_arguments(values: tuple[str, ...]) -> tuple[str, ...]:
    expanded: list[str] = []
    for value in values:
        for candidate in value.split(","):
            name = candidate.strip()
            if not name:
                raise ScaffoldPlanError(
                    "invalid_capability",
                    "capability names must be non-empty",
                )
            if name not in expanded:
                expanded.append(name)
    return tuple(expanded)


def _plan_environment(plan: ApplicationPlan) -> tuple[str, ...]:
    # CAYU_DATABASE_URL selects the durable store for every project.
    environment = {"CAYU_DATABASE_URL", *_PRESET_BY_NAME[plan.preset].environment}
    for kind, name in (
        ("provider", plan.provider),
        ("execution", plan.execution),
    ):
        environment.update(_ADAPTER_BY_KEY[(kind, name)].environment)
    for name in plan.capabilities:
        environment.update(capability_spec(name).environment)
    return tuple(sorted(environment))


def _plan_dependencies(plan: ApplicationPlan) -> tuple[str, ...]:
    # Every project can switch to PostgreSQL through CAYU_DATABASE_URL.
    # Every preset is served with `cayu serve`, which needs the server extra.
    # The otel extra lets configuration/runtime.py export over OTLP when the
    # environment names a collector.
    dependencies = {"cayu[otel,postgres,server]"}
    for kind, name in (
        ("provider", plan.provider),
        ("execution", plan.execution),
    ):
        dependencies.update(_ADAPTER_BY_KEY[(kind, name)].dependencies)
    dependencies.update(capability_dependencies(plan))
    return tuple(sorted(dependencies))


def removed_capability_files(plan: ApplicationPlan) -> frozenset[str]:
    """Return the owned files a plan leaves out.

    A file is removed when a capability that owns it is a preset default the
    plan turned off, or conflicts with a selected capability, and no capability
    that owns it is still selected. Presets keep the homes of other capabilities
    they don't turn on by default, so those can be wired in later. The b2b preset
    doesn't support knowledge or memory, so it gets neither home.
    """

    selected = set(plan.capabilities)
    excluded = set(_PRESET_BY_NAME[plan.preset].default_capabilities)
    excluded.update(
        conflict for name in selected for conflict in _CAPABILITY_BY_NAME[name].conflicts
    )
    if plan.preset == "b2b":
        excluded.update(("knowledge", "memory"))
    excluded -= selected
    removed: set[str] = set()
    for name in excluded:
        for path in _CAPABILITY_BY_NAME[name].owned_files:
            owners = {spec.name for spec in CAPABILITIES if path in spec.owned_files}
            if not owners & selected:
                removed.add(path)
    return frozenset(removed)


def capability_dependents(plan: ApplicationPlan, name: str) -> tuple[str, ...]:
    """Return ``name`` and every selected capability that requires it, in catalog order."""

    selected = set(plan.capabilities)
    dependents = {name}
    changed = True
    while changed:
        changed = False
        for candidate in selected - dependents:
            if dependents & set(_CAPABILITY_BY_NAME[candidate].implied):
                dependents.add(candidate)
                changed = True
    return tuple(spec.name for spec in CAPABILITIES if spec.name in dependents)


def capability_dependencies(plan: ApplicationPlan) -> tuple[str, ...]:
    """The requirements the plan's capabilities add to the generated project."""

    return tuple(
        sorted(
            {
                dependency
                for name in plan.capabilities
                for dependency in capability_spec(name).dependencies
            }
        )
    )


def normalize_extension_declarations(
    plan: ApplicationPlan, extensions: tuple[str, ...]
) -> tuple[str, ...]:
    """Validate application-owned declarations without making them generator selections."""

    for name in extensions:
        spec = capability_spec(name)
        if plan.preset not in spec.extension_presets:
            raise ScaffoldPlanError(
                "unsupported_extension",
                f"capability {name!r} has no declared extension contract for {plan.preset!r}",
            )
        if name in plan.capabilities:
            raise ScaffoldPlanError("extension_overlap", "extensions must not repeat capabilities")
        if plan.execution not in spec.supported_executions:
            raise ScaffoldPlanError(
                "unsupported_extension_adapter", "extension adapters are unsupported"
            )
    normalized = tuple(sorted(set(extensions)))
    if extensions != normalized:
        raise ScaffoldPlanError("extensions_not_normalized", "extensions must be sorted and unique")
    return normalized


def declared_plan(
    contract: Mapping[str, object], *, name: str, agent_name: str, ci: str = "github"
) -> ApplicationPlan:
    """The plan a project's `[tool.cayu.scaffold]` records, as this version normalizes it.

    Both readers of the contract, `cayu check` and `cayu generate preset`, go through
    here, so a recorded field can't be read by one and missed by the other.
    """

    for field in ("preset", "provider", "execution"):
        if type(contract.get(field)) is not str:
            raise ScaffoldPlanError("invalid_" + field, f"{field} must be a string")
    capabilities = contract.get("capabilities")
    if not isinstance(capabilities, list) or any(type(item) is not str for item in capabilities):
        raise ScaffoldPlanError("invalid_capabilities", "capabilities must be a list of strings")
    preset = cast("str", contract["preset"])
    execution = cast("str", contract["execution"])
    recorded = declared_capabilities(preset, cast("list[str]", capabilities))
    defaults = set(preset_spec(preset).default_capabilities)
    selected = set(recorded)
    coding_toolchain, coding_command_authority = _declared_coding_options(
        contract, preset=preset, execution=execution
    )
    plan = normalize_application_plan(
        name=name,
        agent_name=agent_name,
        preset=preset,
        provider=cast("str", contract["provider"]),
        execution=execution,
        with_capabilities=tuple(sorted(selected - defaults)),
        without_capabilities=tuple(sorted(defaults - selected)),
        ci=ci,
        coding_toolchain=coding_toolchain,
        coding_command_authority=coding_command_authority,
    )
    if recorded != plan.capabilities:
        raise ScaffoldPlanError(
            "capabilities_not_normalized",
            "capabilities must match the normalized selected plan",
        )
    return plan


def _declared_coding_options(
    contract: Mapping[str, object], *, preset: str, execution: str
) -> tuple[str | None, str | None]:
    # `cayu new` records them only for a coding project on Docker, the only plans
    # `normalize_application_plan` gives them to; elsewhere, such as on a project moved
    # off either by hand, they mean nothing and are ignored.
    if preset != "coding" or execution != "docker":
        return None, None

    def option(field: str) -> str | None:
        value = contract.get(field)
        if value is not None and type(value) is not str:
            raise ScaffoldPlanError("invalid_" + field, f"{field} must be a string")
        return value

    return option("coding_toolchain"), option("coding_command_authority")


def declared_capabilities(preset: str, recorded: Sequence[str]) -> tuple[str, ...]:
    """The capabilities a project's `[tool.cayu.scaffold]` records, as this version names them.

    b2b projects generated before `web-app` and `organizations` were capabilities record
    neither, though they have both: the web app and organizations were the preset's own.
    """

    if preset == "b2b" and WEB_APP not in recorded and ORGANIZATIONS not in recorded:
        return tuple(sorted({*recorded, WEB_APP, ORGANIZATIONS}))
    return tuple(recorded)
