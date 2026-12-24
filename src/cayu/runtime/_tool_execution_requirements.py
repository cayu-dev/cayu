"""Compose frozen tool declarations into the common environment admission policy."""

from cayu.environments.admission import (
    EXECUTION_TOOL_REQUIREMENTS_MAX_CLAUSES,
    ExecutionRequirements,
    ExecutionToolRequirement,
)
from cayu.runtime import _runtime_records as runtime_records
from cayu.sessions.records import Session
from cayu.tools.exposure import tool_capability_ceiling_from_session_metadata


class ToolRequirementsUnavailable(ValueError):
    """The registered tools cannot reproduce the admitted ceiling's requirements."""


def effective_execution_requirements(
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
) -> ExecutionRequirements:
    """Require every tool the durable ceiling permits this invocation to dispatch."""

    base = registered_agent.execution_requirements
    if not any(tool.execution_requirements for tool in registered_agent.tools.values()):
        return ExecutionRequirements.model_validate(base.model_dump(mode="python", warnings=False))
    ceiling = tool_capability_ceiling_from_session_metadata(session.metadata)
    clauses = {(item.tool_name, item.requirement.name): item for item in base.tool_requirements}
    for name in ceiling.tool_names:
        tool = registered_agent.tools.get(name)
        if tool is None:
            raise ToolRequirementsUnavailable(
                "The admitted tool ceiling references an unavailable registration."
            )
        for requirement in tool.execution_requirements:
            clause = ExecutionToolRequirement(tool_name=name, requirement=requirement)
            key = (name, requirement.name)
            previous = clauses.setdefault(key, clause)
            if previous != clause:
                raise ToolRequirementsUnavailable(
                    "A tool declaration conflicts with a caller-owned requirement."
                )
            if len(clauses) > EXECUTION_TOOL_REQUIREMENTS_MAX_CLAUSES:
                raise ToolRequirementsUnavailable(
                    "The admitted tool set exceeds the execution requirement bound."
                )
    values = base.model_dump(mode="python", warnings=False)
    values["tool_requirements"] = tuple(clauses[key] for key in sorted(clauses))
    return ExecutionRequirements.model_validate(values)


def cleanup_execution_requirements(
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
) -> ExecutionRequirements:
    """Describe an environment that is only removed.

    Removal dispatches no tool, so a tool that was dropped or changed since the
    session ran cannot keep its resource alive. The Agent's own requirements remain.
    """

    try:
        return effective_execution_requirements(session, registered_agent)
    except ToolRequirementsUnavailable:
        base = registered_agent.execution_requirements
        return ExecutionRequirements.model_validate(base.model_dump(mode="python", warnings=False))
