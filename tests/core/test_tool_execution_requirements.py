from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.environments.admission import ExecutionRequirements, ExecutionToolRequirement
from cayu.environments.factory import EnvironmentFactoryRequest
from cayu.runtime import _tool_execution_requirements as requirements_module
from cayu.runtime._tool_execution_requirements import (
    ToolRequirementsUnavailable,
    cleanup_execution_requirements,
    effective_execution_requirements,
)
from cayu.tools.base import (
    Tool,
    ToolEffect,
    ToolExecutableRequirement,
    ToolExecutionRequirement,
    ToolRunnerCapabilityRequirement,
    ToolSpec,
)
from cayu.tools.catalogue import ToolDescriptor
from cayu.tools.exposure import (
    ToolCapabilityCeiling,
    session_metadata_with_tool_capability_ceiling,
)


def _search_requirement() -> ToolExecutionRequirement:
    return ToolExecutionRequirement(
        name="workspace_search",
        alternatives=(
            ToolRunnerCapabilityRequirement(capability="workspace_text_search_v1"),
            ToolExecutableRequirement(executable="rg"),
        ),
    )


class _RequirementTool(Tool):
    async def run(self, ctx, args):
        raise AssertionError("Registration must not dispatch the tool.")


def test_registration_owns_requirements_and_binds_catalogue_and_exposure_identity() -> None:
    requirement = _search_requirement()
    tool = _RequirementTool(
        ToolSpec(name="search", effect=ToolEffect.NONE, execution_requirements=(requirement,))
    )
    app = CayuApp()
    app.register_agent(AgentSpec(name="agent", model="fake"), tools=[tool])
    registered = app._agents["agent"]
    descriptor = registered.tool_catalogue.descriptors[0]
    capability = registered.tool_capabilities[0]
    assert descriptor.execution_requirements == (requirement,)
    assert capability.execution_requirements == (requirement,)
    assert registered.tools["search"].execution_requirements == (requirement,)
    assert ToolDescriptor.model_validate_json(descriptor.model_dump_json()) == descriptor

    # Replacing the public spec after registration cannot change frozen authority.
    tool.spec = ToolSpec(name="search", effect=ToolEffect.NONE)
    assert registered.tools["search"].execution_requirements == (requirement,)
    other = CayuApp()
    other.register_agent(AgentSpec(name="agent", model="fake"), tools=[tool])
    assert other._agents["agent"].tool_catalogue.revision != registered.tool_catalogue.revision
    assert (
        other._agents["agent"].tool_capabilities[0].definition_fingerprint
        != capability.definition_fingerprint
    )


def test_requirement_spec_copy_revalidates_and_detaches_nested_models() -> None:
    requirement = _search_requirement()
    spec = ToolSpec(name="search", execution_requirements=(requirement,))
    object.__setattr__(requirement.alternatives[1], "executable", "changed")
    assert spec.execution_requirements[0].alternatives[1].executable == "rg"
    assert ToolSpec.model_validate_json(spec.model_dump_json()) == spec
    assert spec.model_copy() == spec
    with pytest.raises(ValidationError):
        spec.model_copy(update={"execution_requirements": [{"name": "bad", "alternatives": []}]})


@pytest.mark.parametrize(
    "executable",
    ["", "../rg", "bin/rg", "/bin/../rg", "/bin//rg", "//bin/rg", "/", "rg;echo", "rg\n", True],
)
def test_executable_declaration_rejects_ambiguous_paths_and_shell_authority(executable) -> None:
    with pytest.raises(ValidationError):
        ToolExecutableRequirement(executable=executable)


@pytest.mark.parametrize(
    "codes", [(True,), (), (0, 0), (1, 0), (-1,), (126,), (127,), (130,), (256,)]
)
def test_probe_exit_codes_are_bounded_unique_strict_integers(codes) -> None:
    with pytest.raises((TypeError, ValueError)):
        ToolExecutableRequirement(
            executable="rg", probe_arguments=("--version",), accepted_exit_codes=codes
        )


def test_availability_and_explicit_process_probes_have_distinct_exact_identity() -> None:
    available = ToolExecutableRequirement(executable="/opt/tools/rg")
    version = ToolExecutableRequirement(executable="/opt/tools/rg", probe_arguments=("--version",))
    assert available.probe_arguments is None
    assert available.fingerprint != version.fingerprint
    assert available.fingerprint != ToolExecutableRequirement(executable="rg").fingerprint
    assert ToolExecutableRequirement.model_validate_json(available.model_dump_json()) == available
    with pytest.raises(ValidationError, match="successful executable lookup"):
        ToolExecutableRequirement(executable="rg", accepted_exit_codes=(1,))


def test_requirement_iterables_stop_at_the_bound() -> None:
    consumed = 0

    def requirements():
        nonlocal consumed
        while True:
            consumed += 1
            yield _search_requirement()

    with pytest.raises(ValueError, match="more than 32"):
        ToolSpec(name="search", execution_requirements=requirements())
    assert consumed == 33


def test_effective_requirements_admit_every_requirement_of_a_large_tool_set() -> None:
    tools = [
        _RequirementTool(
            ToolSpec(
                name=f"search_{index:03d}",
                effect=ToolEffect.NONE,
                execution_requirements=(_search_requirement(),),
            )
        )
        for index in range(100)
    ]
    app = CayuApp(enable_logging=False)
    app.register_agent(AgentSpec(name="agent", model="fake"), tools=tools)
    registered = app._agents["agent"]
    metadata = session_metadata_with_tool_capability_ceiling(
        {}, ToolCapabilityCeiling(tool_names=tuple(sorted(registered.tools)))
    )

    requirements = effective_execution_requirements(SimpleNamespace(metadata=metadata), registered)

    assert len(requirements.tool_requirements) == 100
    assert requirements.executable_names() == ("rg",)


@pytest.mark.parametrize("reason", [None, "unregistered", "conflict", "bound"])
def test_cleanup_keeps_the_agents_own_requirements_when_tool_clauses_are_unavailable(
    monkeypatch, reason
) -> None:
    owned = ExecutionToolRequirement(
        tool_name="search_0",
        requirement=ToolExecutionRequirement(
            name="workspace_search",
            alternatives=(ToolExecutableRequirement(executable="grep"),),
        ),
    )
    base = ExecutionRequirements.trusted(
        required_executables=("git",),
        tool_requirements=(owned,) if reason == "conflict" else (),
    )
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="agent", model="fake"),
        tools=[
            _RequirementTool(
                ToolSpec(
                    name=f"search_{index}",
                    effect=ToolEffect.NONE,
                    execution_requirements=(_search_requirement(),),
                )
            )
            for index in range(2)
        ],
        execution_requirements=base,
    )
    registered = app._agents["agent"]
    names = [*registered.tools, *(["dropped"] if reason == "unregistered" else [])]
    session = SimpleNamespace(
        metadata=session_metadata_with_tool_capability_ceiling(
            {}, ToolCapabilityCeiling(tool_names=tuple(sorted(names)))
        )
    )
    if reason == "bound":
        monkeypatch.setattr(requirements_module, "EXECUTION_TOOL_REQUIREMENTS_MAX_CLAUSES", 1)

    if reason is None:
        cleanup = cleanup_execution_requirements(session, registered)
        assert cleanup == effective_execution_requirements(session, registered)
        assert len(cleanup.tool_requirements) == 2
        return
    message = {
        "unregistered": "unavailable registration",
        "conflict": "conflicts with a caller-owned requirement",
        "bound": "exceeds the execution requirement bound",
    }[reason]
    with pytest.raises(ToolRequirementsUnavailable, match=message):
        effective_execution_requirements(session, registered)
    assert cleanup_execution_requirements(session, registered) == base


def test_duplicate_alternatives_and_requirement_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match="alternatives must be unique"):
        ToolExecutionRequirement(
            name="search",
            alternatives=(ToolExecutableRequirement(executable="rg"),) * 2,
        )
    with pytest.raises(ValueError, match="unique names"):
        ToolSpec(name="search", execution_requirements=(_search_requirement(),) * 2)


@pytest.mark.parametrize(
    "entrance",
    ["agent", "factory_request", "manifest", "docker_declaration", "lambda_declaration"],
)
@pytest.mark.parametrize(
    "field",
    ["accepted_exit_codes", "probe_arguments", "executable", "requirement_name", "invalid_name"],
)
def test_agent_requirement_revalidation_does_not_publish_rejected_values(
    capsys, caplog, entrance, field
):
    canary = "private-rejected-probe-value-860"
    sibling_canary = "private-valid-probe-argument-860"

    class RejectedValue:
        def __repr__(self):
            return canary

        __str__ = __repr__

    requirements = ExecutionRequirements(
        tool_requirements=(
            ExecutionToolRequirement(
                tool_name="search",
                requirement=ToolExecutionRequirement(
                    name="search",
                    alternatives=(
                        ToolExecutableRequirement(
                            executable="rg", probe_arguments=("--version", sibling_canary)
                        ),
                    ),
                ),
            ),
        )
    )
    app = CayuApp(enable_logging=False)
    if entrance == "manifest":
        app.register_agent(
            AgentSpec(name="agent", model="fake"), execution_requirements=requirements
        )
        requirements = app._agents["agent"].execution_requirements
    if field in {"requirement_name", "invalid_name"}:
        object.__setattr__(
            requirements.tool_requirements[0].requirement,
            "name",
            canary if field == "invalid_name" else RejectedValue(),
        )
    else:
        object.__setattr__(
            requirements.tool_requirements[0].requirement.alternatives[0],
            field,
            RejectedValue() if field == "executable" else (RejectedValue(),),
        )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with pytest.raises((TypeError, ValueError)) as failure:
            if entrance == "agent":
                app.register_agent(
                    AgentSpec(name="agent", model="fake"), execution_requirements=requirements
                )
            elif entrance == "factory_request":
                EnvironmentFactoryRequest(
                    session_id="session",
                    agent_name="agent",
                    environment_name="environment",
                    execution_requirements=requirements,
                )
            elif entrance == "docker_declaration":
                from cayu.egress.docker_adapter import DockerEgressAdapter

                DockerEgressAdapter().execution_admission_evidence_for(requirements)
            elif entrance == "lambda_declaration":
                from cayu.egress.aws_lambda_microvm_adapter import LambdaMicroVMEgressAdapter
                from cayu.egress.proxy_exposure import VpcTaskProxyExposure

                LambdaMicroVMEgressAdapter(
                    region_name="us-east-1",
                    egress_network_connector_arn="arn:aws:lambda:us-east-1:1:network-connector:n",
                    exposure=VpcTaskProxyExposure("10.0.0.5"),
                    client=object(),
                ).execution_admission_evidence_for(requirements)
            else:
                app.describe()
    output = capsys.readouterr()
    diagnostics = "\n".join(
        [str(item.message) for item in captured]
        + [str(failure.value), repr(failure.value), output.out, output.err, caplog.text]
    )
    assert canary not in diagnostics
    assert sibling_canary not in diagnostics
    if entrance != "manifest":
        assert app._agents == {}
