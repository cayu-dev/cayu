"""Let a tool run a tool it declares in another workspace, from its ToolContext.

A tool opts in by listing tool instances in ``Tool.runs_tools``. During its call the
runtime binds ``ToolContext.tools`` to a :class:`ToolRuns` for exactly those tools. Each
run works on a :class:`ToolPlace` the calling tool built (a copy of the project, a second
sandbox), and passes the checks a direct call of that tool would pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from cayu._validation import copy_durable_json_object, require_durable_clean_nonblank
from cayu.runners.base import Runner
from cayu.workspaces.base import Workspace

if TYPE_CHECKING:
    from cayu.tools.base import Tool, ToolResult


@dataclass(frozen=True)
class ToolPlace:
    """Where a declared tool works: a workspace, and a runner for its commands.

    ``name`` reaches the tool policy and the call's record. The application creates and
    discards the workspace and the runner; Cayu never closes them. A part left out is
    missing for the tool, never the session's own.
    """

    name: str
    workspace: Workspace | None = field(default=None, repr=False)
    runner: Runner | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        require_durable_clean_nonblank(self.name, "name")
        if self.workspace is not None and not isinstance(self.workspace, Workspace):
            raise TypeError("ToolPlace.workspace must be a Workspace.")
        if self.runner is not None and not isinstance(self.runner, Runner):
            raise TypeError("ToolPlace.runner must be a Runner.")
        if self.workspace is None and self.runner is None:
            raise ValueError("A ToolPlace needs a workspace or a runner.")


@dataclass(frozen=True)
class PlannedToolRun:
    """One run a tool will ask for through ``ctx.tools``, named before its call starts.

    ``place`` is the name the ``ToolPlace`` will have. The run a tool makes later is this one
    when its tool, arguments, place name and ``key`` are the same.
    """

    tool_name: str
    arguments: Mapping[str, Any] = field(repr=False)
    place: str
    key: str = "run"

    def __post_init__(self) -> None:
        for name in ("tool_name", "place", "key"):
            require_durable_clean_nonblank(getattr(self, name), name)
        object.__setattr__(
            self, "arguments", copy_durable_json_object(dict(self.arguments), "arguments")
        )


class ToolPlaceUnsettledError(RuntimeError):
    """A write or a process in a place could not be shown to have stopped.

    Discard the place: it may still change. Cayu keeps no record that stops a later run
    in it.
    """

    def __init__(self, place_name: str) -> None:
        super().__init__(
            f"Work in {place_name!r} could not be shown to have stopped. "
            "Discard that workspace and runner; they may still change."
        )
        self.place_name = place_name


class _ToolRunsOwner(Protocol):
    async def run(
        self, tool_name: str, arguments: Mapping[str, Any], place: ToolPlace, key: str
    ) -> ToolResult: ...

    def lifetime(self) -> AbstractAsyncContextManager[None]: ...


class ToolRuns:
    """Runs the tools a tool declared in ``Tool.runs_tools``, during one call."""

    def __init__(self, owner: _ToolRunsOwner, tool_names: frozenset[str]) -> None:
        self._owner = owner
        self._tool_names = tool_names

    @property
    def tool_names(self) -> frozenset[str]:
        return self._tool_names

    async def run(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        at: ToolPlace,
        key: str = "run",
    ) -> ToolResult:
        """Run ``tool_name`` with ``arguments`` in the place ``at`` and return its result.

        The agent's tool policy and ``before_tool_call`` hooks are asked again, about this
        tool, these arguments and this place. A refusal comes back as an error result that
        names the tool; a decision that needs a person's approval is a refusal too, unless the
        person approved this run with the call (``Tool.planned_runs``). An
        exception the tool raises is raised here unchanged. ``key`` tells apart several
        runs in one call, and each may be used once.
        """

        return await self._owner.run(tool_name, arguments, at, key)


def tool_runs_lifetime(tools: ToolRuns | None) -> AbstractAsyncContextManager[None]:
    """End the runs a tool body starts through ``ctx.tools`` with that body."""

    return nullcontext() if tools is None else tools._owner.lifetime()


def declared_tool_runs(tool: object) -> tuple[Tool, ...]:
    """The tools a tool declared in ``runs_tools``, checked for type and repeated names."""

    from cayu.tools.base import Tool

    declared = getattr(tool, "runs_tools", ())
    if not isinstance(declared, tuple) or not all(isinstance(item, Tool) for item in declared):
        raise TypeError("Tool.runs_tools must be a tuple of Tool instances.")
    if len({item.name for item in declared}) != len(declared):
        raise ValueError("Tool.runs_tools must not repeat a tool name.")
    return declared
