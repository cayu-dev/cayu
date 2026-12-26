"""Host enrollment and the authenticated entrance for outside fork controllers.

A fork controller is an application outside the host, such as a supervisor,
that forks host sessions with its own overlay. The host enrolls the controller
once: which authenticated subjects act for it, which host agents it may fork,
and which tools it serves over a remote MCP connection. The host ships no
controller code. Only ``ForkControllerAccess`` can attach an overlay; message
text and ordinary fork requests never introduce controller tools or authority.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import aclosing, suppress
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from cayu._fork_controller_errors import ForkControllerDenied
from cayu._fork_controller_reads import (
    FORK_CONTROLLER_EVENT_QUERY_FIELDS,
    FORK_CONTROLLER_READ_DEFAULT_BYTES,
    FORK_CONTROLLER_READ_MAX_BYTES,
    ForkControllerReads,
)
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    require_durable_clean_nonblank,
)
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.budgets.base import (
    BudgetLimit,
    _copy_budget_limit,
    _copy_budget_limit_fields,
    _effective_budget_limits,
    _EffectiveBudgetLimit,
    budget_pricing_preflight_error,
    fork_controller_total_namespace,
    reserved_session_cap,
)
from cayu.budgets.pricing import PriceBook, default_price_book
from cayu.mcp.tools import McpToolset
from cayu.sessions._fork_controller_bounds import fork_lineage_admits
from cayu.sessions._fork_simulation import fork_simulated_tools, fork_stand_in_tools
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.fork_overlays import (
    ForkOverlay,
    fork_controller_agent_name,
    fork_overlay_record_from_metadata,
    resolve_fork_lineage_async,
    validate_fork_controller_name,
)
from cayu.sessions.forks import ForkRefusalReason, ForkRefused, _fork_refused
from cayu.sessions.queries import SessionListResult, SessionQuery
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.requests import KEYED_RESUME_EVENT_ID_PREFIX
from cayu.sessions.supervision_events import (
    SupervisionEvent,
    SupervisionEventPage,
    SupervisionEventQuery,
)
from cayu.tools.base import tool_pauses_session
from cayu.tools.exposure import (
    TOOL_EXPOSURE_MAX_REGISTERED_TOOLS,
    ToolCapabilityCeiling,
    tool_capability_ceiling_from_session_metadata,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.events import Event
    from cayu.execution_profiles import ExecutionProfileAdoptionIntent
    from cayu.providers.gateway import GatewayPrices
    from cayu.runtime._runtime_records import RegisteredAgentState
    from cayu.sessions.forks import ForkSourceSnapshot
    from cayu.sessions.records import EventRecord, Session
    from cayu.sessions.requests import ForkSessionRequest, ResumeRequest

#: Prices a controller's caps: returns the price book for its per-fork cap and total.
#: The runtime awaits it before each model step of the controller's forks.
ForkCapPricing = Callable[[], Awaitable[PriceBook]]

_FORK_CONTROLLER_MAX_SUBJECTS = 64
_FORK_CONTROLLER_MAX_AGENTS = 256
_VERIFIED_FORK_CONTROLLER_TOKEN = object()


def _revoked_host_tools_message(
    ceiling: ToolCapabilityCeiling,
    registered_agent: RegisteredAgentState,
    allowed: frozenset[str],
) -> str:
    names = [
        name
        for name in ceiling.tool_names
        if name in registered_agent.tools and name not in allowed
    ]
    listed = ", ".join(names)
    return (
        f"The fork holds {listed}, which this controller may no longer use, so it cannot run. "
        "Fork again from the source to continue under the current allowance, or ask the host "
        f"to allow {listed} again."
    )


#: Why a controller's fork may not run: the host enrolled the controller without model runs.
FORK_CONTROLLER_MODEL_RUNS_OFF = (
    "The host has not allowed this controller to run its forks: it is enrolled without "
    "allow_model_runs. Ask the host to enroll it with allow_model_runs."
)
#: Why a controller's fork may not run: the controller that owns it is no longer enrolled.
FORK_CONTROLLER_NOT_ENROLLED = (
    "The controller that owns this fork is no longer enrolled on this host, so the fork "
    "cannot run. Ask the host to enroll the controller again."
)


class ForkHostToolRule(StrEnum):
    """A rule that allows a controller's forks host tools by what each tool declares.

    ``effect_free_without_approval`` admits each tool of the forked agent that,
    in the registration the process runs when the fork is made, replayed or
    resumed, declares the effect ``none``, has a tool policy that lets it run
    without a person's approval (policy coverage ``allowed``, which the Cloud
    registry reports as approval ``never``), and is not an MCP tool, whose
    effect comes from the MCP server's ``readOnlyHint`` rather than from the
    application's author.
    """

    EFFECT_FREE_WITHOUT_APPROVAL = "effect_free_without_approval"


class ForkControllerMode(StrEnum):
    """What a controller may do beyond its own forks.

    ``observe`` is the only mode: the controller forks, continues and reads its
    own forks and never writes to the session it forked from.
    """

    OBSERVE = "observe"


def _unique_names(
    value: Iterable[str],
    field_name: str,
    max_items: int,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, str | bytes):
        raise TypeError(f"{field_name} must be an iterable of strings.")
    names = tuple(value)
    if not names and not allow_empty:
        raise ValueError(f"{field_name} must name at least one entry.")
    if len(names) > max_items:
        raise ValueError(f"{field_name} cannot contain more than {max_items} entries.")
    if any(type(name) is not str for name in names):
        raise TypeError(f"{field_name} must contain strings.")
    names = tuple(
        require_durable_clean_nonblank(name, f"{field_name}[{index}]")
        for index, name in enumerate(names)
    )
    if len(names) != len(set(names)):
        raise ValueError(f"{field_name} must not repeat entries.")
    return names


@dataclass(frozen=True, slots=True)
class ForkController:
    """Host-side enrollment of one outside fork controller.

    ``subjects`` are authenticated identities allowed to act as the
    controller. ``agents`` are the host agents it may fork. ``host_tools`` are
    the only host tools any of its forks may hold; the default is none, and a
    fork's inherited host tools are narrowed to it. It may also name hosted tool
    types such as ``openai_web_search``: an agent registered with a hosted tool
    the allowance doesn't name cannot be forked by this controller. ``mcp_toolsets`` are
    optional controller-served tools; they must use a remote URL transport and
    may not resolve host secrets, so a call carries only model arguments to the
    controller and never host credentials. ``mode`` is the declared operating
    mode; only ``observe`` exists. ``allow_model_runs`` is False by default:
    the controller may create forks but not run them, so a fork with an
    ``initial_invocation`` and every resume are refused before any work starts.
    Turning it on sets no cap of its own.
    ``fork_budget_limit`` is optional: the host's spend cap for each
    session in the controller's fork lineage; see ``fork_lineage_budget_limits``.
    ``total_budget_limit`` is optional: a host that sets it also caps what the
    whole lineage spends together, across every fork, resume and subagent.
    Either needs no other. With neither, the forks' model steps run uncapped by
    the controller: nothing is reserved and no request is held to a reservation.
    ``total_budget_epoch`` is optional and needs ``total_budget_limit``: each
    epoch keeps the total in its own ledger, so a host that grants a new total
    for a new period sets a new epoch and the new total starts from nothing.
    Alternatively, total_budget_period="month" selects the UTC calendar month
    at step admission. The per-fork cap always lasts for the fork's lifetime.
    ``host_tool_rule`` is optional: with it a fork may also hold the tools the
    rule admits from its agent's current registration (``ForkHostToolRule``),
    so the allowance follows every release without a list of names.
    ``excluded_host_tools`` narrows the rule and needs it; a name no agent
    registers is ignored, and a name ``host_tools`` also lists is refused.
    ``simulate_host_tools`` is False by default. With it a fork may also hold
    any other tool its agent registers, except tools that pause the session
    (such as ``ask_user``): those tools are simulated. A call to one is answered
    by the runtime without running the tool, its policy or its hooks, never
    waits for a person, and is marked on its events. Which tools a fork
    simulates is fixed when the fork is created.
    ``stand_in_tools`` names the simulated tools whose author-written
    ``Tool.stand_in`` the host trusts to answer their simulated calls; it needs
    ``simulate_host_tools``. A stand-in is the tool author's code, run for a
    call nobody approved, so the host names each tool whose author it trusts.
    Enrolling it in an app needs the app's tool timeout, and refuses a name no
    enrolled agent registers with a ``stand_in``.
    ``max_tool_calls_per_fork`` is optional and unset by default, which is no
    limit: a whole number of at least 1 that bounds the tool calls each
    session of the lineage runs for real over its whole life, across resumes
    and recovery. A simulated call is not counted (one a stand-in answers
    included) and is never refused by it, nor is a call blocked before it runs
    (invalid arguments, denied by policy). A call past it is not run and is
    answered with a marked result telling the model to finish with what it
    has. It bounds paid or rate-limited reads, which the dollar caps don't.
    """

    name: str
    subjects: tuple[str, ...]
    agents: tuple[str, ...]
    # Options are keyword-only, so adding one never shifts another's position.
    _: KW_ONLY
    host_tools: tuple[str, ...] = ()
    mcp_toolsets: tuple[McpToolset, ...] = ()
    mode: ForkControllerMode = ForkControllerMode.OBSERVE
    allow_model_runs: bool = False
    fork_budget_limit: BudgetLimit | None = None
    total_budget_limit: BudgetLimit | None = None
    total_budget_epoch: str | None = None
    total_budget_period: Literal["month"] | None = None
    host_tool_rule: ForkHostToolRule | None = None
    excluded_host_tools: tuple[str, ...] = ()
    simulate_host_tools: bool = False
    stand_in_tools: tuple[str, ...] = ()
    max_tool_calls_per_fork: int | None = None
    max_forks: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", validate_fork_controller_name(self.name, "name"))
        if self.total_budget_period is not None:
            if self.total_budget_period != "month":
                raise ValueError("total_budget_period must be 'month' when set.")
            if self.total_budget_limit is None:
                raise ValueError("total_budget_period needs total_budget_limit.")
            if self.total_budget_epoch is not None:
                raise ValueError("Use either total_budget_period or total_budget_epoch.")
        if self.total_budget_epoch is not None:
            object.__setattr__(
                self,
                "total_budget_epoch",
                validate_fork_controller_name(self.total_budget_epoch, "total_budget_epoch"),
            )
            if self.total_budget_limit is None:
                raise ValueError(
                    "total_budget_epoch needs total_budget_limit, whose ledger it names."
                )
        if type(self.allow_model_runs) is not bool:
            raise TypeError("allow_model_runs must be a bool.")
        if type(self.simulate_host_tools) is not bool:
            raise TypeError("simulate_host_tools must be a bool.")
        object.__setattr__(
            self,
            "stand_in_tools",
            _unique_names(
                self.stand_in_tools,
                "stand_in_tools",
                TOOL_EXPOSURE_MAX_REGISTERED_TOOLS,
                allow_empty=True,
            ),
        )
        if self.stand_in_tools and not self.simulate_host_tools:
            raise ValueError(
                "stand_in_tools answers simulated calls, so it needs simulate_host_tools=True."
            )
        for field in ("max_tool_calls_per_fork", "max_forks"):
            value = getattr(self, field)
            if value is None:
                continue
            if type(value) is not int:
                raise TypeError(f"{field} must be a whole number or None.")
            if not 1 <= value <= MAX_DURABLE_JSON_INTEGER:
                raise ValueError(
                    f"{field} must be a whole number of at least 1 (and at most "
                    f"{MAX_DURABLE_JSON_INTEGER}); leave it unset for no limit."
                )
        if self.fork_budget_limit is not None:
            object.__setattr__(
                self, "fork_budget_limit", _validated_fork_budget_limit(self.fork_budget_limit)
            )
        if self.total_budget_limit is not None:
            object.__setattr__(
                self,
                "total_budget_limit",
                _validated_fork_budget_limit(self.total_budget_limit, "total_budget_limit"),
            )
        object.__setattr__(
            self,
            "subjects",
            _unique_names(self.subjects, "subjects", _FORK_CONTROLLER_MAX_SUBJECTS),
        )
        object.__setattr__(
            self,
            "agents",
            _unique_names(self.agents, "agents", _FORK_CONTROLLER_MAX_AGENTS),
        )
        object.__setattr__(
            self,
            "host_tools",
            _unique_names(
                self.host_tools,
                "host_tools",
                TOOL_EXPOSURE_MAX_REGISTERED_TOOLS,
                allow_empty=True,
            ),
        )
        object.__setattr__(
            self,
            "excluded_host_tools",
            _unique_names(
                self.excluded_host_tools,
                "excluded_host_tools",
                TOOL_EXPOSURE_MAX_REGISTERED_TOOLS,
                allow_empty=True,
            ),
        )
        if self.host_tool_rule is not None and type(self.host_tool_rule) is not ForkHostToolRule:
            if type(self.host_tool_rule) is not str:
                raise TypeError("host_tool_rule must be a ForkHostToolRule.")
            try:
                rule = ForkHostToolRule(self.host_tool_rule)
            except ValueError:
                raise ValueError(
                    "host_tool_rule must be 'effect_free_without_approval'; no other rule exists."
                ) from None
            object.__setattr__(self, "host_tool_rule", rule)
        if self.excluded_host_tools and self.host_tool_rule is None:
            raise ValueError(
                "excluded_host_tools narrows host_tool_rule, so it needs one; set the rule or "
                "leave the exclusions out."
            )
        both = [name for name in self.host_tools if name in self.excluded_host_tools]
        if both:
            raise ValueError(
                "host_tools and excluded_host_tools both name "
                + ", ".join(both)
                + "; a tool is either allowed by name or kept out of the rule."
            )
        if type(self.mode) is not ForkControllerMode:
            if type(self.mode) is not str:
                raise TypeError("mode must be a ForkControllerMode.")
            try:
                mode = ForkControllerMode(self.mode)
            except ValueError:
                raise ValueError("mode must be 'observe'; no other mode exists yet.") from None
            object.__setattr__(self, "mode", mode)
        if isinstance(self.mcp_toolsets, str | bytes):
            raise TypeError("mcp_toolsets must be an iterable of McpToolset instances.")
        toolsets = tuple(self.mcp_toolsets)
        for index, toolset in enumerate(toolsets):
            if not isinstance(toolset, McpToolset):
                raise TypeError(f"mcp_toolsets[{index}] must be a McpToolset.")
            server = toolset.server
            if server.url is None:
                raise ValueError(
                    f"mcp_toolsets[{index}] must reach the controller over a URL; a local "
                    "stdio server would run on the host."
                )
            if server.secret_env or server.secret_headers:
                raise ValueError(
                    f"mcp_toolsets[{index}] may not resolve host secrets; controller-served "
                    "tools never receive host credentials."
                )
        object.__setattr__(self, "mcp_toolsets", toolsets)

    @property
    def served_tool_names(self) -> tuple[str, ...]:
        """Names of the tools this controller serves, sorted."""

        return tuple(sorted(tool.name for toolset in self.mcp_toolsets for tool in toolset.tools))


def _validated_fork_budget_limit(value: object, field: str = "fork_budget_limit") -> BudgetLimit:
    """Copy a per-fork cap or controller total, refusing anything that would not bound spend.

    Both are hard limits of the same shape. The total keeps the default
    ``scope='session'`` too: the runtime, not the scope, makes it count the
    controller's whole lineage.
    Each needs a reservation because the reservation is how a cap is enforced:
    each step's worst case is held against the cap before it runs, and the
    request is held to it, so the step cannot cost more than the cap admitted.
    """

    if type(value) is not BudgetLimit:
        raise TypeError(f"{field} must be a BudgetLimit.")
    limit = _copy_budget_limit(value)
    if limit.scope != "session":
        raise ValueError(
            f"{field} must have scope='session', as BudgetLimit.usd(amount) does by default; "
            + (
                "it caps each fork session."
                if field == "fork_budget_limit"
                else "the runtime counts it across the controller's whole fork lineage."
            )
        )
    if limit.action != "interrupt":
        raise ValueError(f"{field} must use action='interrupt' to stop a fork.")
    if limit.allow_unpriced:
        raise ValueError(f"{field} cannot allow unpriced models; their spend would not count.")
    if limit.window.kind != "all_time":
        counted = "a fork's" if field == "fork_budget_limit" else "the lineage's"
        raise ValueError(f"{field} must count {counted} whole life (an all_time window).")
    if limit.reservation is None:
        # Without a reservation, a dispatch that ends without usage evidence (a
        # stream the caller abandons, a lost response) would cost nothing, so a
        # controller could spend past the cap by abandoning its own requests.
        raise ValueError(
            f"{field} needs a reservation: the most tokens one model step may "
            "use, charged until the step's real usage is known."
        )
    return limit


class ForkBudgetLimitView(BaseModel):
    """A per-fork cap or total as a controller sees it: the amount, never the price book."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_estimated_cost: Decimal
    currency: str


class ForkTotalBudgetLimitView(ForkBudgetLimitView):
    """A controller total as a controller sees it, with the epoch whose ledger it charges."""

    epoch: str | None = None


def _budget_limit_view(limit: BudgetLimit | None) -> ForkBudgetLimitView | None:
    if limit is None:
        return None
    return ForkBudgetLimitView(max_estimated_cost=limit.max_estimated_cost, currency=limit.currency)


def _total_epoch(controller: ForkController, clock: Callable[[], datetime] | None) -> str | None:
    # Resolve at admission, never at registration or receipt time.
    # The reservation and its settlement retain the resolved limit identity.
    if controller.total_budget_period == "month":
        now = datetime.now(UTC) if clock is None else clock().astimezone(UTC)
        return now.strftime("%Y-%m")
    return controller.total_budget_epoch


def _total_budget_limit_view(
    controller: ForkController, clock: Callable[[], datetime]
) -> ForkTotalBudgetLimitView | None:
    limit = controller.total_budget_limit
    if limit is None:
        return None
    return ForkTotalBudgetLimitView(
        max_estimated_cost=limit.max_estimated_cost,
        currency=limit.currency,
        epoch=_total_epoch(controller, clock),
    )


class ForkAgentAvailability(BaseModel):
    """Whether this process can fork one enrolled agent's sessions, known before any fork.

    ``forkable`` is False when something known up front prevents it, named by
    ``reason``: ``hosted_tools_not_allowed`` when the agent carries a
    provider-hosted tool the controller's ``host_tools`` don't name, or
    ``environment_not_registered`` when the agent's default environment is not
    registered in this process and nothing here can rebuild environments, or
    ``model_unpriced`` when the controller may run forks but its per-fork cap or
    total cannot price the agent's model, so every fork model step would be
    refused. A session that ran in an environment this process does not register, such
    as one an application registers per job in a worker, is forkable only when
    its durable rebuild record names a kind in the enrollment's
    ``rebuildable_environment_kinds``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: str
    forkable: bool
    reason: (
        Literal["hosted_tools_not_allowed", "environment_not_registered", "model_unpriced"] | None
    ) = None


class ForkAgentHostTools(BaseModel):
    """The host tools a fork of one enrolled agent may hold, as this process registers it now.

    ``host_tools`` are the agent's registered tools a fork may hold: the
    controller's ``host_tools`` names the agent registers and what its
    ``host_tool_rule`` admits, sorted. A fork that omits its tool ceiling gets
    these, within the source session's own ceiling; a ceiling naming any other
    host tool is refused. ``by_rule`` are those the rule admits, empty without
    a rule. Provider-hosted tool types are not listed; they ride on the agent.
    ``simulated_tools`` are the agent's other registered tools a fork may hold
    as simulated when the controller is enrolled with ``simulate_host_tools``,
    sorted; left out of a serialized answer without simulation. Tools that
    pause the session are never simulated. ``stand_in_tools`` are those whose
    trusted stand-in answers their simulated calls; left out when there are none.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: str
    host_tools: tuple[str, ...]
    by_rule: tuple[str, ...] = ()
    # Absent without simulation, so the answer of a host that doesn't simulate is unchanged.
    simulated_tools: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    stand_in_tools: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ForkControllerEnrollment(BaseModel):
    """What one authenticated controller subject is allowed to do.

    It describes only the caller's own enrollment: never other controllers,
    other subjects of the same controller, or agents it is not enrolled for.
    ``max_tool_calls_per_fork`` is the host's limit on the tool calls each of
    its forks runs for real, left out of a serialized answer without one.
    ``max_forks`` is the host's limit on how many of its forks may exist at
    once, left out the same way.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    controller: str
    subject: str
    mode: ForkControllerMode
    agents: tuple[str, ...]
    host_tools: tuple[str, ...]
    served_tools: tuple[str, ...]
    allow_model_runs: bool
    fork_budget_limit: ForkBudgetLimitView | None = None
    total_budget_limit: ForkTotalBudgetLimitView | None = None
    agent_availability: tuple[ForkAgentAvailability, ...] = ()
    rebuildable_environment_kinds: tuple[str, ...] = ()
    host_tool_rule: ForkHostToolRule | None = None
    excluded_host_tools: tuple[str, ...] = ()
    agent_host_tools: tuple[ForkAgentHostTools, ...] = ()
    simulate_host_tools: bool = Field(default=False, exclude_if=lambda value: not value)
    stand_in_tools: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    # Absent without a limit, so the answer of a host that sets none is unchanged.
    max_tool_calls_per_fork: int | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    max_forks: int | None = Field(default=None, exclude_if=lambda value: value is None)


@dataclass(frozen=True, slots=True, repr=False)
class VerifiedForkController:
    """In-process proof that an enrolled subject is acting as one controller."""

    controller: ForkController
    subject: str
    _token: object

    def __post_init__(self) -> None:
        if self._token is not _VERIFIED_FORK_CONTROLLER_TOKEN:
            raise TypeError("VerifiedForkController is created only by fork-controller access.")
        if type(self.controller) is not ForkController:
            raise TypeError("controller must be a ForkController.")
        object.__setattr__(
            self,
            "subject",
            require_durable_clean_nonblank(self.subject, "subject"),
        )
        if self.subject not in self.controller.subjects:
            raise ForkControllerDenied("The subject is not enrolled for this controller.")

    def __repr__(self) -> str:
        return f"VerifiedForkController(controller={self.controller.name!r})"


def require_verified_fork_controller(value: object) -> VerifiedForkController:
    if type(value) is not VerifiedForkController:
        raise ForkControllerDenied("Fork overlays require an authenticated, enrolled controller.")
    value.__post_init__()
    return value


class ForkControllerAccess:
    """Authenticated entrance for one enrolled controller.

    Construct through ``CayuApp.fork_controller_access(subject)`` after the host
    has authenticated ``subject``. Request bodies never select the controller.
    """

    def __init__(self, app: CayuApp, verified: VerifiedForkController) -> None:
        self.__app = app
        self.__verified = require_verified_fork_controller(verified)
        self.__reads = ForkControllerReads(app, self.__verified.controller)

    @property
    def controller_name(self) -> str:
        return self.__verified.controller.name

    @property
    def subject(self) -> str:
        return self.__verified.subject

    def enrollment(self) -> ForkControllerEnrollment:
        """Describe this controller's own enrollment for the authenticated subject."""

        controller = self.__verified.controller
        return ForkControllerEnrollment(
            controller=controller.name,
            subject=self.subject,
            mode=controller.mode,
            agents=controller.agents,
            host_tools=controller.host_tools,
            served_tools=controller.served_tool_names,
            allow_model_runs=controller.allow_model_runs,
            fork_budget_limit=_budget_limit_view(controller.fork_budget_limit),
            total_budget_limit=_total_budget_limit_view(controller, self.__app._clock),
            agent_availability=tuple(
                self._agent_availability(agent) for agent in controller.agents
            ),
            rebuildable_environment_kinds=tuple(
                sorted(self.__app._environment_registry.rebuilders)
            ),
            host_tool_rule=controller.host_tool_rule,
            excluded_host_tools=controller.excluded_host_tools,
            agent_host_tools=tuple(self._agent_host_tools(agent) for agent in controller.agents),
            simulate_host_tools=controller.simulate_host_tools,
            stand_in_tools=controller.stand_in_tools,
            max_tool_calls_per_fork=controller.max_tool_calls_per_fork,
            max_forks=controller.max_forks,
        )

    def _agent_host_tools(self, agent_name: str) -> ForkAgentHostTools:
        controller = self.__verified.controller
        registered_agent = self.__app._get_registered_agent(agent_name)
        by_rule = fork_controller_rule_host_tools(controller, registered_agent)
        allowed = {*controller.host_tools, *by_rule}
        return ForkAgentHostTools(
            agent=agent_name,
            host_tools=tuple(
                sorted(
                    name
                    for name in registered_agent.tools
                    if name in allowed and name not in controller.served_tool_names
                )
            ),
            by_rule=by_rule,
            simulated_tools=fork_controller_simulatable_tools(controller, registered_agent),
            stand_in_tools=fork_controller_stand_in_tools(
                controller,
                registered_agent,
                fork_controller_simulatable_tools(controller, registered_agent),
            ),
        )

    def _agent_availability(self, agent_name: str) -> ForkAgentAvailability:
        registered_agent = self.__app._get_registered_agent(agent_name)
        try:
            require_fork_controller_hosted_tools(self.__verified.controller, registered_agent)
        except ForkControllerDenied:
            return ForkAgentAvailability(
                agent=agent_name, forkable=False, reason="hosted_tools_not_allowed"
            )
        environments = self.__app._environment_registry
        # NO_ENVIRONMENT is not a name: the agent's sessions need no environment.
        default = registered_agent.default_environment_name
        if default is None:
            default = environments.default_name
        if (
            isinstance(default, str)
            and default not in environments.registrations
            and not environments.rebuilders
        ):
            return ForkAgentAvailability(
                agent=agent_name, forkable=False, reason="environment_not_registered"
            )
        if self._caps_refuse_model(agent_name):
            return ForkAgentAvailability(agent=agent_name, forkable=False, reason="model_unpriced")
        return ForkAgentAvailability(agent=agent_name, forkable=True)

    def _caps_refuse_model(self, agent_name: str) -> bool:
        """Whether the controller's caps cannot price the agent's model, checked as a step is.

        The model is the agent's own provider and model, priced under the
        provider's billing name as model steps are, with the caps as last
        priced for a controller enrolled with ``cap_pricing``. An agent whose
        model cannot be resolved here is left to the checks that run with the fork.
        """

        from cayu.sessions.requests import RunRequest

        controller = self.__app._agent_registry.priced_fork_controller(
            self.__verified.controller.name
        )
        limits = tuple(
            limit
            for limit in (controller.fork_budget_limit, controller.total_budget_limit)
            if limit is not None
        )
        if not controller.allow_model_runs:
            return False
        try:
            target = self.__app.resolve_run_model_target(
                RunRequest(agent_name=agent_name, messages=[])
            )
            provider = self.__app.get_provider(target.provider_name)
        except (LookupError, RuntimeError, ValueError):
            # Such as an agent registered before any provider; a run says why.
            return False
        provider_name = provider.billing_provider_name or target.provider_name
        return any(
            budget_pricing_preflight_error(
                limit.pricing,
                provider_name=provider_name,
                model=target.model,
                currency=limit.currency,
            )
            is not None
            for limit in limits
        )

    async def fork(self, request: ForkSessionRequest) -> AsyncIterator[Event]:
        """Fork one host session with this controller's overlay."""

        from cayu.sessions.requests import ForkSessionRequest

        if type(request) is not ForkSessionRequest:
            raise TypeError("Controller forks require ForkSessionRequest.")
        if request.overlay is None:
            raise ValueError("Controller forks require an overlay.")
        if request.overlay.controller != self.controller_name:
            raise ForkControllerDenied("The overlay names a different controller.")
        if request.initial_invocation is not None:
            require_fork_controller_model_runs(self.__verified.controller)
        if request.session_id is not None:
            # A named destination that exists must be this controller's own fork;
            # otherwise a conflict would reveal that a host session id exists.
            existing = await self.__app.session_store.load(request.session_id)
            existing_record = (
                None if existing is None else fork_overlay_record_from_metadata(existing.metadata)
            )
            if existing is not None and (
                existing_record is None
                or existing_record.overlay.controller != self.controller_name
            ):
                raise ForkControllerDenied("The fork destination is not available.")
        # Scope the source first: refusals about its state carry a reason, which
        # must never describe a session this controller may not fork. A missing
        # source is left to the fork, which may still replay an existing child.
        source = None
        with suppress(KeyError, ValueError):
            source = await self.__app.session_store.load(
                await self.__app._resolve_public_session_id(request.source_session_id)
            )
        if source is not None:
            await self._require_source_in_scope(source)
        request = request.model_copy(
            update={"profile_adoption": self._verified_adoption(request.profile_adoption)}
        )
        async with aclosing(
            self.__app.fork_session(request, _fork_controller=self.__verified)
        ) as stream:
            async for event in stream:
                yield event

    def _verified_adoption(
        self, intent: ExecutionProfileAdoptionIntent | None
    ) -> ExecutionProfileAdoptionIntent | None:
        """Rebuild adoption provenance from the authenticated subject, never the body."""

        if intent is None:
            return None
        actor = intent.requested_by
        if actor.subject != self.subject:
            raise ForkControllerDenied("profile_adoption.requested_by must be this controller.")
        if actor.source is ResolutionActorSource.SYSTEM:
            raise ForkControllerDenied("A controller cannot claim system provenance.")
        return intent.model_copy(
            update={
                "requested_by": ResolutionActor(
                    subject=self.subject,
                    source=actor.source or ResolutionActorSource.REQUEST,
                )
            }
        )

    async def snapshot_source(self, source_session_id: str) -> ForkSourceSnapshot:
        """Capture an exact source snapshot for an ``initial_invocation`` fork.

        For a fork of this controller, the snapshot's ``run_epoch`` is also the
        value to send back as ``ResumeRequest.expected_run_epoch``: the resume
        is then refused if any run was admitted in between.
        """

        private_id = await self.__app._resolve_public_session_id(source_session_id)
        source = await self.__app.session_store.load(private_id)
        if source is None:
            raise ForkControllerDenied("The source is not an agent this controller may fork.")
        await self._require_source_in_scope(source)
        return await self.__app.snapshot_fork_source(source_session_id)

    async def _require_source_in_scope(self, source: Session) -> None:
        """Deny a source this controller may not fork, before any of its state is judged."""

        enrolled = self.__verified.controller.agents
        if source.agent_name not in enrolled and source.agent_name not in {
            fork_controller_agent_name(agent, self.controller_name) for agent in enrolled
        }:
            raise ForkControllerDenied("The source is not an agent this controller may fork.")
        lineage = await resolve_fork_lineage_async(source, self.__app.session_store.load)
        if not fork_lineage_admits(lineage, self.controller_name):
            # Another controller's fork, and every session created under it, is
            # private to that controller even without its own body.
            raise ForkControllerDenied("The source is not an agent this controller may fork.")

    def event_correlation_ids(self, record: EventRecord) -> dict[str, str]:
        """Keyed correlation values for one event this controller read.

        SDK reads return the store's private records; these are the values the
        HTTP routes add to the same record's public payload. They join events of
        one session, stay the same across reads and restarts while the keyring
        keeps its active key, and carry no authority: no resolver accepts them.
        Without a configured alias keyring the result is empty.
        """

        return self.__reads.event_correlation_ids(record)

    def supervision_correlation_ids(
        self, event: SupervisionEvent
    ) -> dict[str, str | list[str] | None]:
        """Keyed correlation values for one supervision touch this controller read.

        ``tool_call_correlation_ids`` equal the ``tool_call_correlation_id`` of
        the touched calls' tool events, in ``tool_call_ids`` order; the model
        and round values equal those on the session's model and tool events.
        Without a configured alias keyring the result is empty.
        """

        return self.__reads.supervision_correlation_ids(event)

    async def sessions(self, query: SessionQuery | None = None) -> SessionListResult:
        """List the sessions this controller may read; others are absent, never errors."""

        return await self.__reads.sessions(query)

    async def session(self, session_id: str) -> Session:
        """Load one readable session; absent, foreign and other-controller ids are denied alike."""

        return await self.__reads.session(session_id)

    async def events(
        self,
        session_id: str,
        *,
        after_sequence: int | None = None,
        before_sequence: int | None = None,
        order_by: EventOrder = EventOrder.SEQUENCE_ASC,
        limit: int = 100,
        max_bytes: int = FORK_CONTROLLER_READ_DEFAULT_BYTES,
    ) -> list[EventRecord]:
        """Page one readable session's durable events in sequence order."""

        session = await self.session(session_id)
        return await self.query_events(
            EventQuery(
                session_id=session.id,
                after_sequence=after_sequence,
                before_sequence=before_sequence,
                order_by=order_by,
                limit=limit,
            ),
            max_bytes=max_bytes,
        )

    async def query_events(
        self,
        query: EventQuery,
        *,
        exclude_forked_sessions: bool = False,
        max_bytes: int = FORK_CONTROLLER_READ_DEFAULT_BYTES,
    ) -> list[EventRecord]:
        """Query events across readable sessions; ``since`` may be omitted.

        Sessions this controller may not read are filtered out by the store, so
        foreign ``session_ids`` simply match nothing. A query that is not for
        exactly one session reads in ascending sequence order only and starts
        after ``after_sequence``, 0 when omitted, so continuing from the last
        returned sequence never skips an event committed late with a lower one.
        ``exclude_forked_sessions`` drops every session in a forked lineage: a
        fork, including this controller's own, and every session created under
        one. Raises ``EventQueryResultTooLarge`` when the matching records
        exceed ``max_bytes``.
        """

        return await self.__reads.query_events(
            query, exclude_forked_sessions=exclude_forked_sessions, max_bytes=max_bytes
        )

    async def _query_event_page(
        self, query: EventQuery, *, exclude_forked_sessions: bool, max_bytes: int
    ) -> tuple[list[EventRecord], bool]:
        return await self.__reads.query_event_page(
            query, exclude_forked_sessions=exclude_forked_sessions, max_bytes=max_bytes
        )

    async def supervision_events(self, query: SupervisionEventQuery) -> SupervisionEventPage:
        """Page settled supervision touches on readable sessions; never includes content."""

        page, _anchors = await self._supervision_page_with_anchors(query)
        return page

    async def _supervision_page_with_anchors(
        self, query: SupervisionEventQuery
    ) -> tuple[SupervisionEventPage, dict[int, EventRecord]]:
        return await self.__reads.supervision_page_with_anchors(query)

    async def resume(
        self, request: ResumeRequest, *, idempotency_key: str | None = None
    ) -> AsyncIterator[Event]:
        """Continue a fork this controller created; its overlay stays exactly as admitted.

        With ``idempotency_key`` the fork admits at most one resume under that
        key for as long as it exists: a later one raises ``ForkRefused`` with
        ``ForkRefusalReason.RESUME_ALREADY_ADMITTED``. A caller that lost an
        answer sends the same request and key again. The key becomes the id of
        the ``interaction.started`` event the admission itself writes.
        """

        from cayu.sessions.requests import ResumeRequest

        if type(request) is not ResumeRequest:
            raise TypeError("Controller resumes require ResumeRequest.")
        # Every resume runs the model, so the gate refuses it before any lookup.
        require_fork_controller_model_runs(self.__verified.controller)
        private_id = await self.__app._resolve_public_session_id(request.session_id)
        session = await self.__app.session_store.load(private_id)
        record = None if session is None else fork_overlay_record_from_metadata(session.metadata)
        if session is None or record is None or record.overlay.controller != self.controller_name:
            raise ForkControllerDenied("The session is not a fork of this controller.")
        # Enrollment is re-checked on every continuation, so removing an agent
        # from the controller revokes its existing forks too.
        try:
            registered_agent = self.__app._get_registered_agent(session.agent_name)
        except KeyError:
            # Same reason the host's own continuations give for this fork.
            raise ForkControllerDenied(
                self.__app._agent_registry.unregistered_fork_refusal(session)
                or "The session is not an agent this controller may fork."
            ) from None
        if registered_agent.policy_agent_name not in self.__verified.controller.agents:
            raise ForkControllerDenied("The session is not an agent this controller may fork.")
        # What was checked here, and the key, belong to this fork. One deleted and made
        # again under the same name meanwhile is another session, so it isn't resumed.
        if request.expected_session_instance_id not in (None, session.instance_id):
            raise SessionStatusConflict("The session was replaced before this turn could resume.")
        start_event_id = None
        if idempotency_key is not None:
            key = require_durable_clean_nonblank(idempotency_key, "idempotency_key")
            identity = canonical_durable_json_bytes([session.instance_id, key], "resume identity")
            start_event_id = KEYED_RESUME_EVENT_ID_PREFIX + sha256(identity).hexdigest()
            await self._refuse_admitted_resume(private_id, start_event_id)
        started = False
        try:
            require_requested_fork_controller_host_tools(
                self.__verified.controller,
                request.tool_capability_ceiling,
                registered_agents=(registered_agent,),
            )
            # The host-tool allowance is re-checked too: narrowing it revokes host
            # tools that an existing fork's durable ceiling still names.
            require_fork_controller_host_tools(
                self.__verified.controller,
                tool_capability_ceiling_from_session_metadata(session.metadata),
                registered_agent,
                simulated=fork_simulated_tools(session.metadata),
                stand_ins=fork_stand_in_tools(session.metadata),
            )
            request = request.model_copy(
                update={
                    "profile_adoption": self._verified_adoption(request.profile_adoption),
                    "expected_session_instance_id": session.instance_id,
                }
            )
            request._start_event_id = start_event_id
            async with aclosing(self.__app.resume(request)) as stream:
                async for event in stream:
                    started = True
                    yield event
        except Exception as error:
            # The check above is older than this refusal: another send of the key may have
            # been admitted since. So no refusal, whatever its type, leaves before the key
            # was looked up again. A cancellation isn't an answer and goes on as it is.
            if start_event_id is not None and not started:
                try:
                    await self._refuse_admitted_resume(private_id, start_event_id)
                except ForkRefused as admitted:
                    raise admitted from error
                except Exception as unread:
                    raise ExceptionGroup(
                        "The resume was refused, and whether its key was used is unknown.",
                        [error, unread],
                    ) from None
            raise

    async def _refuse_admitted_resume(self, session_id: str, start_event_id: str) -> None:
        store = self.__app.session_store
        used: object = await store.query_events(
            EventQuery(session_id=session_id, event_id=start_event_id, limit=1)
        )
        if not used:
            # Pruning moves the key from the event to an operation, so this is read second.
            with suppress(KeyError):  # The fork is gone, and its keys with it.
                used = await store.load_session_operation(session_id, start_event_id)
        if used:
            raise _fork_refused(
                ForkRefusalReason.RESUME_ALREADY_ADMITTED,
                "A resume with this idempotency key was already admitted.",
            )


def fork_controller_access(
    app: CayuApp,
    subject: str,
    controllers: Iterable[ForkController],
) -> ForkControllerAccess:
    """Resolve the enrolled controller for an authenticated subject."""

    subject = require_durable_clean_nonblank(subject, "subject")
    matches = [controller for controller in controllers if subject in controller.subjects]
    if len(matches) != 1:
        raise ForkControllerDenied("The subject is not an enrolled fork controller.")
    return ForkControllerAccess(
        app,
        VerifiedForkController(
            controller=matches[0],
            subject=subject,
            _token=_VERIFIED_FORK_CONTROLLER_TOKEN,
        ),
    )


def fork_overlay_agent_name(
    controller: ForkController,
    overlay: ForkOverlay,
    *,
    host_agent_name: str,
) -> str:
    """Select the child body: the host agent, or its controller body when tools are granted."""

    if host_agent_name not in controller.agents:
        raise ForkControllerDenied("The controller is not enrolled for this agent.")
    if not overlay.tools:
        return host_agent_name
    if not controller.mcp_toolsets:
        raise ValueError("Fork overlay tools require a controller enrolled with mcp_toolsets.")
    return fork_controller_agent_name(host_agent_name, controller.name)


def effect_free_tools_without_approval(
    registered_agent: RegisteredAgentState,
    *,
    excluded: Iterable[str] = (),
) -> tuple[str, ...]:
    """The agent's own tools that change nothing and run without a person, sorted.

    Read from the agent's registration as this process holds it now, so the
    answer follows each release, and an MCP refresh, with nothing stored. A
    tool qualifies when it declares the effect ``none``, its tool policy lets it
    run without a person's approval (static coverage ``allowed``, the registry's
    approval ``never``; conditional, gated, denied and unreadable policies
    don't qualify), it is not an MCP tool (its effect is the server's hint) and
    not a tool a fork controller serves, it does not pause the session
    (``tool_pauses_session``: a fork must not park itself and be continued by a
    wake or an answer), and ``excluded`` doesn't name it.
    """

    from cayu.mcp.tools import McpToolAdapter
    from cayu.runtime.manifest import _tool_policy_coverage
    from cayu.tools.base import ToolEffect

    left_out = {*excluded, *registered_agent.fork_controller_tool_names}
    return tuple(
        sorted(
            name
            for name, registered in registered_agent.tools.items()
            if name not in left_out
            and registered.effect is ToolEffect.NONE
            and not isinstance(registered.tool, McpToolAdapter)
            and not tool_pauses_session(registered.tool)
            and _tool_policy_coverage(registered_agent.tool_policy, name, registered.schema)
            == "allowed"
        )
    )


def fork_controller_rule_host_tools(
    controller: ForkController,
    registered_agent: RegisteredAgentState,
) -> tuple[str, ...]:
    """The host tools the controller's rule admits for this agent, sorted.

    Those of ``effect_free_tools_without_approval`` that ``excluded_host_tools``
    doesn't name.
    """

    if controller.host_tool_rule is None:
        return ()
    return effect_free_tools_without_approval(
        registered_agent, excluded=controller.excluded_host_tools
    )


def fork_controller_host_tool_allowance(
    controller: ForkController,
    registered_agent: RegisteredAgentState,
) -> frozenset[str]:
    """Every tool name a fork of this agent may hold: named, admitted by the rule, or served."""

    return frozenset(
        (
            *controller.host_tools,
            *fork_controller_rule_host_tools(controller, registered_agent),
            *controller.served_tool_names,
        )
    )


def require_fork_controller_session_tools(
    controller: ForkController,
    session: Session,
    registered_agent: RegisteredAgentState,
) -> None:
    """Fail closed when one of the controller's forks holds a tool it may not hold now.

    The runtime calls this before each model step and operation of each fork
    the controller made, whatever continues it (the controller, a wake, a
    recovery, a host's own resume or dispatch), so a fork whose allowance no
    longer holds is revoked as the controller's own resume would be.
    """

    require_fork_controller_host_tools(
        controller,
        tool_capability_ceiling_from_session_metadata(session.metadata),
        registered_agent,
        simulated=fork_simulated_tools(session.metadata),
        stand_ins=fork_stand_in_tools(session.metadata),
    )


def require_fork_controller_host_tools(
    controller: ForkController,
    ceiling: ToolCapabilityCeiling,
    registered_agent: RegisteredAgentState,
    *,
    simulated: frozenset[str] = frozenset(),
    stand_ins: frozenset[str] = frozenset(),
) -> None:
    """Fail closed when a fork's durable ceiling names a host tool outside the allowance.

    A host tool is one the child's agent registers and the controller does not
    serve. A name the agent no longer registers cannot run, so it is not one.
    The allowance is evaluated now, so a tool the rule stops admitting in a
    later release is revoked exactly like a name removed from ``host_tools``.
    A tool the fork simulates (``simulated``, from its record) is admitted only
    while the controller is still enrolled with ``simulate_host_tools``; a fork
    with a simulated tool is refused once it isn't.
    """

    if simulated and not controller.simulate_host_tools:
        # Even a simulated tool that has since joined the allowance stays simulated
        # in this fork, so turning simulation off revokes the fork itself.
        raise ForkControllerDenied("The host no longer lets this controller simulate tools.")
    if not stand_ins <= set(controller.stand_in_tools):
        # A fork's stand-ins are fixed with it; one the host stops trusting revokes it.
        raise ForkControllerDenied("The host no longer trusts a stand-in this fork uses.")
    allowed = fork_controller_host_tool_allowance(controller, registered_agent) | simulated
    if any(name in registered_agent.tools and name not in allowed for name in ceiling.tool_names):
        raise ForkControllerDenied(_revoked_host_tools_message(ceiling, registered_agent, allowed))
    require_fork_controller_hosted_tools(controller, registered_agent)


def fork_controller_simulatable_tools(
    controller: ForkController,
    registered_agent: RegisteredAgentState,
) -> tuple[str, ...]:
    """The agent's tools a fork may hold as simulated, sorted; empty without simulation.

    Every registered tool outside the allowance, except the controller's own
    served tools and tools that pause the session for a person or a timer,
    which a fork can't simulate an answer to.
    """

    if not controller.simulate_host_tools:
        return ()
    allowed = fork_controller_host_tool_allowance(controller, registered_agent)
    served = registered_agent.fork_controller_tool_names
    return tuple(
        sorted(
            name
            for name, registered in registered_agent.tools.items()
            if name not in allowed
            and name not in served
            and not tool_pauses_session(registered.tool)
        )
    )


def fork_controller_stand_in_tools(
    controller: ForkController,
    registered_agent: RegisteredAgentState,
    simulated: Iterable[str],
) -> tuple[str, ...]:
    """The simulated tools whose stand-in answers their calls, sorted.

    Those of ``simulated`` the host names in ``stand_in_tools`` and whose tool
    defines its own ``stand_in``.
    """

    from cayu.tools.base import Tool

    trusted = set(controller.stand_in_tools)
    return tuple(
        sorted(
            name
            for name in simulated
            if name in trusted
            and name in registered_agent.tools
            and type(registered_agent.tools[name].tool).stand_in is not Tool.stand_in
        )
    )


def fork_controller_simulated_tools(
    controller: ForkController,
    ceiling: ToolCapabilityCeiling,
    registered_agent: RegisteredAgentState,
    *,
    source_simulated: frozenset[str],
) -> tuple[str, ...]:
    """The tools a new fork with ``ceiling`` simulates, sorted.

    Its ceiling's tools outside the allowance, and every tool its source
    simulated that the ceiling still holds: a lineage never turns a simulated
    tool real, even after the tool becomes allowed or simulation is turned off.
    """

    if not controller.simulate_host_tools and source_simulated:
        # Read from the source's own record, not the new ceiling (which the
        # allowance may already have stripped of every simulated name): a
        # simulating source is revoked once simulation is off, so no new fork
        # of it is made, whatever it asks for, as its resume is refused.
        raise ForkControllerDenied("The host no longer lets this controller simulate tools.")
    simulatable = set(fork_controller_simulatable_tools(controller, registered_agent))
    return tuple(
        sorted(
            name
            for name in ceiling.tool_names
            if name in registered_agent.tools and (name in simulatable or name in source_simulated)
        )
    )


def require_fork_controller_model_runs(controller: ForkController) -> None:
    """Fail closed unless the host enrolled the controller with ``allow_model_runs``.

    Runs before any child is created or dispatched, so a refused request never
    reaches a model, a hosted tool or a controller-served MCP tool.
    """

    if not controller.allow_model_runs:
        raise ForkControllerDenied(FORK_CONTROLLER_MODEL_RUNS_OFF)


FORK_CONTROLLER_BUDGET_NAMESPACE_PREFIX = "fork_controller:"


def fork_controller_budget_limits(
    controller: ForkController, session_id: str, instance_id: str
) -> tuple[_EffectiveBudgetLimit, ...]:
    """Return the controller's cap for one session, with that session's own ledger identity.

    The budget ledger counts reservations by limit identity, so the identity
    names the controller, the currency and the session incarnation (its id and
    instance id): each fork's
    reservations count only against its own cap, and a host's own limit with
    the same definition never shares a ledger entry or budget events with it.
    The identity does not depend on the amount, price book or reservation, so
    a host that changes the cap keeps charging the fork's earlier reservations,
    and a new session that reuses a deleted session's id starts a fresh entry.
    """

    limit = controller.fork_budget_limit
    if limit is None:
        return ()
    return (
        reserved_session_cap(
            limit,
            owner=f"{FORK_CONTROLLER_BUDGET_NAMESPACE_PREFIX}{controller.name}",
            session_id=session_id,
            instance_id=instance_id,
        ),
    )


def fork_controller_total_budget_limits(
    controller: ForkController,
    *,
    clock: Callable[[], datetime] | None = None,
) -> tuple[_EffectiveBudgetLimit, ...]:
    """Return the controller's total, with one ledger identity for its whole lineage.

    Every session the controller's lineage owns gets this same identity, so each
    model step, compaction and auxiliary call in any of them reserves against
    one ledger entry: concurrent forks cannot jointly spend past the total.
    Like the per-fork cap, the identity names the controller and currency but
    not the amount, so a host that changes the total keeps charging earlier
    reservations. A ``total_budget_epoch`` joins the identity, so each epoch
    has its own ledger entry; without one the identity is the same as before
    epochs existed. The runtime's check before each step counts the spend of
    every session in the lineage, not only the session about to run.
    """

    limit = controller.total_budget_limit
    if limit is None:
        return ()
    return _effective_budget_limits(
        (limit,),
        identity_namespace=fork_controller_total_namespace(
            controller.name,
            limit.currency,
            _total_epoch(controller, clock),
            monthly=controller.total_budget_period == "month",
        ),
    )


def fork_lineage_budget_limits(
    owner: str | None,
    session_id: str,
    instance_id: str,
    controllers: Mapping[str, ForkController],
    *,
    clock: Callable[[], datetime],
) -> tuple[_EffectiveBudgetLimit, ...]:
    """Budget limits the host adds to every model step of a session with this lineage owner.

    ``owner`` is the controller that owns the session's fork lineage (its fork,
    or anything created under the fork), or ``None`` outside any controller's
    lineage, which gets no limits. A controller's lineage runs only while that
    controller is enrolled with ``allow_model_runs``, and then under its
    per-fork cap and its total, each only when the host set it; with neither
    this returns no limits and the lineage runs uncapped by the controller. The runtime
    applies this before each model step, whatever started the run, so a host
    resume, a dispatch, a recovery or a subagent under the fork is gated and
    capped exactly like the controller's own resume.
    """

    if owner is None:
        return ()
    controller = controllers.get(owner)
    if controller is None:
        raise ForkControllerDenied(FORK_CONTROLLER_NOT_ENROLLED)
    require_fork_controller_model_runs(controller)
    return (
        *fork_controller_budget_limits(controller, session_id, instance_id),
        *fork_controller_total_budget_limits(controller, clock=clock),
    )


def fork_controller_tool_call_limits(controllers: Iterable[ForkController]) -> dict[str, int]:
    """Each controller's ``max_tool_calls_per_fork`` by name, for those that set one.

    Read from the current enrollment before each round of a fork is planned,
    like the caps, so the limit is never part of an execution profile and a
    host may change it without making existing forks fail profile checks.
    """

    return {
        controller.name: controller.max_tool_calls_per_fork
        for controller in controllers
        if controller.max_tool_calls_per_fork is not None
    }


def priced_fork_controller(controller: ForkController, pricing: PriceBook) -> ForkController:
    """``controller`` with its per-fork cap and total priced by ``pricing``.

    The amounts, reservation and total's epoch are kept, and so are the caps'
    ledger identities, which never depend on the price book.
    """

    if type(controller) is not ForkController:
        raise TypeError("controller must be a ForkController.")
    if type(pricing) is not PriceBook:
        raise TypeError("pricing must be a PriceBook.")

    def repriced(limit: BudgetLimit | None) -> BudgetLimit | None:
        if limit is None:
            return None
        fields = _copy_budget_limit_fields(limit)
        fields["pricing"] = pricing
        return BudgetLimit(**fields)

    return replace(
        controller,
        fork_budget_limit=repriced(controller.fork_budget_limit),
        total_budget_limit=repriced(controller.total_budget_limit),
    )


def gateway_fork_cap_pricing(
    prices: Iterable[GatewayPrices], *, base: PriceBook | None = None
) -> ForkCapPricing:
    """Price a controller's caps from Cayu Gateway catalogs as they refresh.

    Each call reads every ``GatewayPrices`` (each reads its catalog at most once
    per ``refresh_after_s``) and adds their prices to ``base``, which defaults to
    Cayu's bundled book and wins wherever both price a model. It returns the same
    book until a catalog is read again, and raises ``GatewayPricesUnavailable``
    when one can't be read. Pass it to ``CayuApp.enroll_fork_controller`` as
    ``cap_pricing``.
    """

    sources = tuple(prices)
    if not sources:
        raise ValueError("gateway_fork_cap_pricing needs at least one GatewayPrices.")
    base_book = default_price_book() if base is None else base
    if type(base_book) is not PriceBook:
        raise TypeError("base must be a PriceBook.")
    last: list[tuple[tuple[PriceBook, ...], PriceBook]] = []

    async def pricing() -> PriceBook:
        catalogs = tuple([await source.price_book() for source in sources])
        if last and all(a is b for a, b in zip(last[0][0], catalogs, strict=True)):
            return last[0][1]
        book = base_book
        for catalog in catalogs:
            book = book.with_fallback(catalog)
        last[:] = [(catalogs, book)]
        return book

    return pricing


def require_fork_controller_hosted_tools(
    controller: ForkController,
    registered_agent: RegisteredAgentState,
) -> None:
    """Fail closed when the fork's agent carries a provider-hosted tool outside the allowance.

    Hosted tools such as OpenAI web search come from the agent's registration,
    not from the tool ceiling, so a fork cannot be narrowed to drop them. A
    controller may fork such an agent only when the host names each hosted
    tool's type in ``host_tools``.
    """

    if any(tool.type not in controller.host_tools for tool in registered_agent.hosted_tools):
        raise ForkControllerDenied(
            "The fork's agent has a hosted tool this controller may not use."
        )


def require_requested_fork_controller_host_tools(
    controller: ForkController,
    *requested: ToolCapabilityCeiling | None,
    registered_agents: Iterable[RegisteredAgentState],
) -> None:
    """Deny explicit ceilings that name anything but allowed host tools or served tools.

    The allowance is the union over ``registered_agents``: before the fork's
    agent is known, every enrolled agent's; once it is known, that agent's alone.
    """

    allowed: set[str] = {*controller.host_tools, *controller.served_tool_names}
    for registered_agent in registered_agents:
        allowed.update(fork_controller_rule_host_tools(controller, registered_agent))
        allowed.update(fork_controller_simulatable_tools(controller, registered_agent))
    if any(
        name not in allowed
        for ceiling in requested
        if ceiling is not None
        for name in ceiling.tool_names
    ):
        raise ForkControllerDenied("The request names a host tool this controller may not use.")


def fork_controller_host_tool_ceiling(
    controller: ForkController,
    ceiling: ToolCapabilityCeiling,
    registered_agent: RegisteredAgentState,
) -> ToolCapabilityCeiling:
    """Narrow a resolved child ceiling to the agent's allowance plus the controller's tools.

    With ``simulate_host_tools`` the tools a fork may hold as simulated stay too.
    """

    allowed = fork_controller_host_tool_allowance(controller, registered_agent) | frozenset(
        fork_controller_simulatable_tools(controller, registered_agent)
    )
    return ToolCapabilityCeiling(
        tool_names=tuple(name for name in ceiling.tool_names if name in allowed)
    )


def fork_overlay_tool_capability_ceiling(
    ceiling: ToolCapabilityCeiling,
    registered_agent: RegisteredAgentState,
    overlay: ForkOverlay | None,
) -> ToolCapabilityCeiling:
    """Keep the narrowed host ceiling and add only this overlay's granted controller tools."""

    controller_tools = registered_agent.fork_controller_tool_names
    granted = () if overlay is None else overlay.tool_names
    if not controller_tools and not granted:
        return ceiling
    if any(name not in controller_tools for name in granted):
        raise ValueError("A fork overlay tool is not served by the enrolled controller.")
    selected = {name for name in ceiling.tool_names if name not in controller_tools}
    selected.update(granted)
    return ToolCapabilityCeiling(
        tool_names=tuple(
            capability.name
            for capability in registered_agent.tool_capabilities
            if capability.name in selected
        )
    )


__all__ = [
    "FORK_CONTROLLER_EVENT_QUERY_FIELDS",
    "FORK_CONTROLLER_READ_DEFAULT_BYTES",
    "FORK_CONTROLLER_READ_MAX_BYTES",
    "ForkAgentHostTools",
    "ForkBudgetLimitView",
    "ForkCapPricing",
    "ForkController",
    "ForkControllerAccess",
    "ForkControllerDenied",
    "ForkControllerEnrollment",
    "ForkControllerMode",
    "ForkHostToolRule",
    "ForkTotalBudgetLimitView",
    "VerifiedForkController",
    "fork_controller_access",
    "gateway_fork_cap_pricing",
    "priced_fork_controller",
]
