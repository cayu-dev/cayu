from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import shlex
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests._session_provenance import session_fixture

from cayu import AgentSpec, ToolContext
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.cli import main
from cayu.cli._identity import CAYU_CAPABILITIES, CAYU_IDENTITY, CAYU_IS_NOT
from cayu.cli.guide import _GUIDES, _guide_section, plugin_marketplace_dir
from cayu.tools import ToolPolicyDecision, ToolPolicyRequest


@pytest.mark.parametrize("topic", _GUIDES)
def test_every_registered_guide_is_listed_and_readable(topic: str, capsys) -> None:
    filename, description = _GUIDES[topic]
    assert main(["guide", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    entries = [entry for entry in listing["topics"] if entry["topic"] == topic]
    assert len(entries) == 1
    assert entries[0]["summary"] == description
    assert entries[0]["package_source"] == f"cayu.guides/{filename}"

    assert main(["guide", topic]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# ")
    assert "<!-- cayu-guide-include:" not in text

    assert main(["guide", topic, "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["topic"] == topic
    assert document["package_source"] == entries[0]["package_source"]
    assert document["content"].strip() == text.strip()


def test_durable_service_guide_discovery_and_executable_injection(capsys) -> None:
    from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope, KnowledgeEntry

    assert main(["guide", "durable-service-tools", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package_source"] == "cayu.guides/durable-service-tools.md"
    guide = result["content"]
    store = InMemoryKnowledgeStore(
        [KnowledgeEntry(id="rule", namespace="handbook", text="shipping authorized-evidence")],
        access_scope=KnowledgeAccessScope.for_namespace("handbook"),
    )
    namespace: dict[str, Any] = {"store": store}
    for snippet in re.findall(r"```python\n(.*?)```", guide, re.DOTALL):
        exec(compile(snippet, "durable-service-tools", "exec"), namespace)
    reader = namespace["HandbookReader"](store)
    output = asyncio.run(reader.run(ToolContext(session_id="guide-test"), {}))
    assert "authorized-evidence" in output.content
    environment = namespace["environment"]
    assert environment.knowledge_store is store
    assert environment.knowledge_access_scope == store.bound_access_scope()
    with pytest.raises(ValueError, match="bound knowledge store"):
        namespace["HandbookReader"](None)

    assert main(["guide", "durable-service-tools#bind-through-an-environment"]) == 0
    assert "ctx.knowledge_store.search" in capsys.readouterr().out
    for topic in ["authoring", "references#domain-tool", "durable-operations"]:
        assert main(["guide", topic]) == 0
        assert "cayu guide durable-service-tools" in capsys.readouterr().out
    root = Path(__file__).resolve().parents[2]
    for index in ["README.md", "docs/README.md", "examples/README.md"]:
        assert (
            "durable_service_tools" in (root / index).read_text()
            or "durable-service-tools" in (root / index).read_text()
        )


def test_bare_guide_lists_topics_and_help_describes_them(capsys) -> None:
    assert main(["guide"]) == 0
    listing = capsys.readouterr().out
    assert "Package-shipped Cayu guides:" in listing
    assert "structured-output" in listing
    assert "Credential-free structured-output runtime proof." in listing
    assert "durable-operations" in listing
    assert "durable-service-tools" in listing
    assert "evals-ai-quality" in listing
    assert "evals-first" in listing
    assert "evals-production" in listing
    assert "providers" in listing
    assert "thinking" in listing

    with pytest.raises(SystemExit) as excinfo:
        main(["guide", "--help"])

    assert excinfo.value.code == 0
    help_output = capsys.readouterr().out
    assert "TOPIC[#SECTION]" in help_output
    assert "Primary integrations and compatible Chat Completions endpoints." in help_output


def test_bare_guide_starts_with_the_cayu_identity_and_capability_parts(capsys) -> None:
    assert main(["guide"]) == 0
    listing = capsys.readouterr().out

    assert listing.startswith(CAYU_IDENTITY + "\n")
    for capability, parts in CAYU_CAPABILITIES:
        assert f"| {capability} | {parts} |" in listing
    assert CAYU_IS_NOT in listing
    assert listing.index(CAYU_IS_NOT) < listing.index("Package-shipped Cayu guides:")

    assert main(["guide", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["identity"] == CAYU_IDENTITY


def test_package_shipped_eval_guides_cover_the_three_user_journeys(capsys) -> None:
    assert main(["guide", "evals-first"]) == 0
    first = capsys.readouterr().out
    assert "# Run your first evaluation" in first
    assert "New suite" in first
    assert "Import / export" in first
    assert "Run saved revision" in first
    assert "Edit suite" in first
    assert "Check launch" in first
    assert "Approve as baseline" in first
    assert "cayu eval compare" in first
    assert "cayu eval suites show SUITE" in first
    assert "cayu eval baseline approve RUN_ID" in first
    assert "cayu eval targets list" in first
    assert "cayu eval suites draft --new refund-regressions --file suite.json" in first
    assert "cayu eval suites check --file suite.json --save" in first
    assert "cayu eval suites run SUITE --preview" in first
    assert "cayu eval suites draft SUITE --file suite.json" in first
    assert "cayu eval runs report RUN_ID --json-output result.eval-result.json" in first

    assert main(["guide", "evals-ai-quality", "--json"]) == 0
    quality = json.loads(capsys.readouterr().out)
    assert quality["package_source"] == "cayu.guides/evals-ai-quality.md"
    assert quality["related_topics"] == ["evals-first", "evals-production", "authoring"]
    assert "[tool.cayu.evals.default_judge]" in quality["content"]
    assert "allow_same_model = true" in quality["content"]
    assert "Calibrate before gating" in quality["content"]
    assert "Judges and calibration" in quality["content"]
    assert "saved suite revision" in quality["content"]
    assert "AI judge with weighted criteria" in quality["content"]
    assert "Configured evaluator with a rubric" in quality["content"]
    assert (
        "cayu eval calibrate --suite SUITE --case CASE_ID --assertion ASSERTION_ID"
        in quality["content"]
    )
    assert '"kind": "structured_model_judge"' in quality["content"]
    assert "cayu eval targets list" in quality["content"]

    assert main(["guide", "evals-production"]) == 0
    production = capsys.readouterr().out
    assert "# Evaluate production sessions, scenarios, and memory" in production
    assert "Add to evals" in production
    assert "cayu eval add-session SESSION_ID --suite SUITE --mode case --preview" in production
    assert "Score this session" in production
    assert "Open captured evaluation details" in production
    assert "Evaluate a retained session" in production
    assert "Build a controlled multi-stage scenario" in production
    assert "Structural exposure" in production
    assert "Semantic use" in production
    assert "Causal contribution" in production
    assert "Settings → Production scenarios" in production
    assert "cayu eval scenario check --session SESSION_ID" in production
    assert "cayu eval scenario run --scenario REVISION" in production
    assert "cayu eval capture preview SESSION_ID" in production
    assert "cayu eval capture run SESSION_ID --expected-candidate-revision REV" in production
    assert "cayu eval baseline approve --result RESULT_REVISION" in production
    assert "cayu eval scenario prepare-fixture REQUIREMENT_ID --session SESSION_ID" in production
    assert "cayu eval scenario approve RUN_ID --event CHECKPOINT_ID" in production
    assert "cayu eval runs cancel RUN_ID" in production
    assert "stay in the Developer dashboard" not in production
    assert "Settings → Memory reports" in production
    assert "cayu eval corpora import evals.json" in production
    assert "cayu eval corpora download REVISION --json-output evals.json" in production


def test_improvable_agents_guide_examples_match_what_cayu_new_writes(capsys) -> None:
    import tomllib

    from cayu.cli.scaffold import project_files
    from cayu.evals import ProjectImprovementConfigV1

    assert main(["guide", "improvable-agents"]) == 0
    guide = capsys.readouterr().out
    assert "cayu objectives validate" in guide
    assert "cayu cloud compound readiness --application my-agent" in guide
    for code in ("no_host_scorer", "no_held_out_split", "held_out_split_missing"):
        assert f"`{code}`" in guide
    plan, scorer = re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
    compile(scorer, "improvable-agents", "exec")
    # The eval's plan runs its agent in a workflow, as the generated one does.
    generated_eval = project_files("my-agent")["evals/agent.py"]
    for call in ("agent_run_eval_target", "EvalPlan"):
        [shown], [written] = (
            [
                ast.unparse(node)
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.Call) and ast.unparse(node.func) == call
            ]
            for source in (plan, generated_eval)
        )
        assert shown == written
    split, declaration = re.findall(r"```toml\n(.*?)```", guide, re.DOTALL)
    config = ProjectImprovementConfigV1.model_validate(
        tomllib.loads(declaration)["tool"]["cayu"]["improvement"]
    )
    files = project_files("guide-agent")
    generated = tomllib.loads(files["pyproject.toml"])["tool"]["cayu"]["improvement"]
    assert config == ProjectImprovementConfigV1.model_validate(generated)
    assert tomllib.loads(split) == tomllib.loads(files["evals/private/held-out.toml"])


def test_objectives_guide_examples_parse_as_cloud_compass_reads_them(capsys) -> None:
    import tomllib

    from cayu.evals import ProjectImprovementConfigV1, project_objectives_from_toml

    assert main(["guide", "evals-production#objectives-for-compass"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Objectives for Compass")
    declaration, scored, objectives = re.findall(r"```toml\n(.*?)```", section, re.DOTALL)

    improvement = tomllib.loads(declaration)["tool"]["cayu"]["improvement"]
    config = ProjectImprovementConfigV1.model_validate(improvement)
    assert config.objectives == "cayu-objectives.toml"
    scored_config = ProjectImprovementConfigV1.model_validate(
        tomllib.loads(scored)["tool"]["cayu"]["improvement"]
    )
    assert (
        list(scored_config.host_scorers)
        == list(scored_config.held_out)
        == ["evals.agent:build_eval"]
    )
    # Compass parses the objectives text with the runtime's own parser.
    parsed = project_objectives_from_toml(objectives)
    assert [entry.suite_id for entry in parsed.correctness_floor] == ["agent-output"]
    assert parsed.sampled_review_rate_bps == 500
    assert parsed.mutable_surfaces.body_paths == ("prompts",)
    # Every commented-out optional part parses too once uncommented.
    uncommented = re.sub(r"^# (?=\[|[a-z_]+ = )", "", objectives, flags=re.MULTILINE)
    full = project_objectives_from_toml(uncommented)
    assert full.mandatory_controls[0].tool_name == "issue_refund"
    assert full.targets.seconds_per_verified_completion == 90
    assert full.mutable_surfaces.model_per_step is True


def test_guide_accepts_emitted_section_anchors(capsys) -> None:
    assert main(["guide", "diagnostics#app-no-agents"]) == 0
    section = capsys.readouterr().out

    assert section.startswith("## app-no-agents")
    assert "APP_NO_AGENTS" in section
    assert "model_agents" in section
    assert "agent-provider-not-found" not in section

    assert main(["guide", "diagnostics#agent-provider-not-found"]) == 0
    provider_section = capsys.readouterr().out

    assert provider_section.startswith("## agent-provider-not-found")
    assert "AGENT_PROVIDER_NOT_FOUND" in provider_section
    assert "model_agents" in provider_section


def test_package_shipped_authoring_and_diagnostic_guides_are_discoverable(capsys) -> None:
    assert main(["guide", "authoring"]) == 0
    authoring = capsys.readouterr().out
    assert "# Building applications with Cayu" in authoring
    assert "Start with one model-only agent" in authoring
    assert "## Cayu Map" in authoring
    assert "A tool-backed slice is optional" in authoring
    assert "Clarify users, jobs, triggers" not in authoring
    assert "Model-controlled command selectors are untrusted argv input" in authoring
    assert "An executable allowlist does not authorize its argument protocol" in authoring
    assert "do not replace container or microVM isolation" in authoring
    assert "workflow_tool_names" in authoring
    assert "registered for that same agent" in authoring
    assert "cannot prove prompt comprehension" in authoring
    assert "cayu guide tool-effects" in authoring
    assert "uv run cayu serve --dev" in authoring
    assert "http://127.0.0.1:8000/cayu/" in authoring
    assert "A deployed Developer dashboard still requires configured authentication" in authoring
    assert "Never use `OpenAccess()` on a public listener" in authoring
    assert "Client-IP and forwarded-header checks are not authentication" in authoring

    assert main(["guide", "references#server"]) == 0
    server = capsys.readouterr().out
    assert "uv run cayu serve --dev" in server
    assert "http://127.0.0.1:8000/cayu/" in server
    assert 'mount_cayu(..., path="/cayu")' in server
    assert "requires `AuthenticatedAccess(...)` on any public listener" in server.replace("\n", " ")
    assert "Do not substitute client-IP or forwarded-header checks" in server.replace("\n", " ")

    assert main(["guide", "diagnostics"]) == 0
    diagnostics = capsys.readouterr().out
    assert "# Cayu project diagnostics" in diagnostics
    assert "## agent-generated-tracer-bullet-unfinished" in diagnostics
    assert "## agent-provider-not-found" in diagnostics
    assert "## agent-workflow-tool-not-registered" in diagnostics


def test_package_shipped_application_anatomy_guide_is_discoverable(capsys) -> None:
    assert main(["guide", "anatomy"]) == 0
    anatomy = capsys.readouterr().out

    assert "# Cayu application anatomy" in anatomy
    assert "## Application lifecycle boundaries" in anatomy
    assert "SQLite store constructors open their files" in anatomy
    assert "## Process roles" in anatomy
    for role in (
        "One-off script",
        "Interactive console",
        "Server integration",
        "Worker integration",
        "Test",
    ):
        assert role in anatomy


def test_application_anatomy_guide_names_task_series_and_links_recurring_section(capsys) -> None:
    assert main(["guide", "anatomy#what-the-application-database-should-not-copy"]) == 0
    section = capsys.readouterr().out

    table_rows = [line for line in section.splitlines() if line.startswith("| ")]
    series_rows = [row for row in table_rows if "TaskSeries" in row]
    assert len(series_rows) == 1
    assert "app.task_store.load_task_series(series_id)" in series_rows[0]
    assert "`series`" in series_rows[0]
    assert "`paused`" in series_rows[0]
    assert "`next_task_id`" in series_rows[0]
    assert "cayu task list --metadata cayu_series_id=SERIES_ID" in series_rows[0]

    normalized = " ".join(section.split())
    assert "transaction that ends an occurrence queues the next one" in normalized
    target_match = re.search(r"cayu guide (long-running#[a-z0-9-]+)", section)
    assert target_match is not None
    target = target_match.group(1)
    assert target == "long-running#recurring-work-on-a-schedule"

    assert main(["guide", target]) == 0
    linked = capsys.readouterr().out
    assert linked.startswith("## Recurring work on a schedule\n")
    assert "TaskSeries" in linked
    assert "save_task_series" in linked


def test_application_guide_json_is_versioned_and_offline_safe(capsys) -> None:
    assert main(["guide", "applications#convention", "--json"]) == 0
    guide = json.loads(capsys.readouterr().out)

    assert guide["schema_version"] == 1
    assert guide["topic"] == "applications"
    assert guide["section"] == "convention"
    assert guide["package_source"] == "cayu.guides/applications.md"
    assert guide["verification_commands"] == [
        "uv run --no-sync cayu inspect --json",
        "uv run --no-sync cayu check --fail-on warning --json",
    ]


def test_package_shipped_durable_operations_guide_is_runnable(capsys) -> None:
    assert main(["guide", "durable-operations"]) == 0
    guide = capsys.readouterr().out
    normalized = guide.casefold()

    assert "# Durable operations lifecycle" in guide
    assert "## Artifact-write cancellation settlement" in guide
    assert "ArtifactWriteSettlementEvidence" in guide
    assert "register_artifact_write_operation" in guide
    assert "reconciliation-required" in guide
    for phase in ("observe", "diagnose", "propose", "authorize", "act once", "verify", "recover"):
        assert phase in normalized
    assert "never automatically replay" in normalized
    assert "cayu guide tool-effects#act-once-recovery" in guide
    assert "effect=ToolEffect.IDEMPOTENT" in guide
    assert "class RecordProposal(Tool)" in guide
    assert "proposal_store.records[proposal.session.id]" in guide
    assert "ResolutionActorSource.REQUEST" in guide
    assert "resolved_by=authorized_operator" in guide
    assert "self.system.observe_target(action_id)" in guide
    assert 'self.system.apply_once(action_id, args["target"])' in guide
    assert "verified = observed_target == ALLOWED_TARGET" in guide
    assert "self.action.receipts.get" not in guide
    guide.encode("cp437")
    example = re.search(r"```python\n(.*?)```", guide, re.DOTALL)
    assert example is not None
    namespace: dict[str, Any] = {}
    exec(example.group(1), namespace)

    proposal_store = namespace["ProposalStore"]()
    record_proposal = namespace["RecordProposal"](proposal_store)
    assert record_proposal.spec.parallel_safe is False
    policy = namespace["ReviewedActionPolicy"](proposal_store)
    session = session_fixture(
        id="same-round",
        agent_name="operator",
        provider_name="scripted",
        model="scripted-model",
    )
    request = ToolPolicyRequest(
        session=session,
        agent=AgentSpec(name="operator", model="scripted-model"),
        tool_name="apply_change",
        tool_call_id="action-call",
        arguments={
            "action_id": "change-0001",
            "target": "demo",
            "reason": "observed_drift",
        },
    )
    missing_record = asyncio.run(policy.authorize(request))
    assert missing_record.decision is ToolPolicyDecision.DENY

    proposal_store.records[session.id] = {
        "action_id": "change-0002",
        "target": "demo",
        "reason": "observed_drift",
    }
    mismatch = asyncio.run(policy.authorize(request))
    assert mismatch.decision is ToolPolicyDecision.DENY

    unknown = request.model_copy(
        update={
            "tool_name": "future_effect",
            "tool_call_id": "future-effect-call",
            "arguments": {},
        }
    )
    unknown_result = asyncio.run(policy.authorize(unknown))
    assert unknown_result.decision is ToolPolicyDecision.DENY

    system = namespace["FakeSystem"]()
    action = namespace["ApplyChange"](namespace["ProposalStore"](), system)
    assert action.spec.parallel_safe is False
    invalid_action = asyncio.run(
        action.run(
            ToolContext(session_id="invalid-action"),
            {
                "action_id": "change-0001",
                "target": "demo",
                "reason": "secret",
            },
        )
    )
    assert invalid_action.is_error
    assert system.operations == {}

    with pytest.raises(ValueError, match="action_id"):
        namespace["validate_proposal"](
            {
                "action_id": "change-١٢٣٤",
                "target": "demo",
                "reason": "observed_drift",
            }
        )

    invalid_verification = asyncio.run(
        namespace["VerifyChange"](system).run(
            ToolContext(session_id="invalid-verification"),
            {"action_id": "unbounded secret value"},
        )
    )
    assert invalid_verification.is_error
    assert invalid_verification.structured == {"verified": False}

    malformed_actor = ResolutionActor(
        subject="operator@example.test",
        tenant="demo-tenant",
        source=ResolutionActorSource.REQUEST,
        claims={"roles": "operations-approver"},
    )
    with pytest.raises(PermissionError, match="role"):
        namespace["require_authorized_operator"](
            malformed_actor,
            {
                "action_id": "change-0001",
                "target": "demo",
                "reason": "observed_drift",
            },
        )

    assert main(["guide", "durable-operations#recovery-decision-table"]) == 0
    recovery = capsys.readouterr().out
    assert recovery.startswith("## Recovery decision table")
    assert "External action started but no trustworthy terminal receipt" in recovery
    assert "## Unsafe shortcuts" not in recovery


def test_authoring_and_reference_guides_route_operations_to_the_quickstart(capsys) -> None:
    assert main(["guide", "authoring"]) == 0
    authoring = " ".join(capsys.readouterr().out.split())
    assert "Durable operational changes" in authoring
    assert "cayu guide durable-operations" in authoring
    assert "`cayu guide durable-operations`; model stable action identity" in authoring

    assert main(["guide", "references#approvals"]) == 0
    approvals = " ".join(capsys.readouterr().out.split())
    assert "runnable proposal-to-verification recipe" in approvals
    assert "cayu guide durable-operations" in approvals


def test_package_shipped_tool_effect_guide_renders_canonical_decisions(capsys) -> None:
    assert main(["guide", "tool-effects"]) == 0
    guidance = capsys.readouterr().out
    normalized = guidance.casefold()

    assert "# Choosing a ToolEffect" in guidance
    assert "public http read" in normalized
    assert "`NONE`" in guidance
    assert "paid or logged read" in normalized
    assert "stable downstream idempotency key" in normalized
    assert "stable operation identity or equivalent idempotency contract" in normalized
    assert "durable snapshot or artifact" in normalized
    assert "outcome is unknown after a timeout" in normalized
    assert "does not authorize execution" in guidance
    assert "verify_tool_effect" in guidance
    assert "bounded temporary Cayu workspace" in guidance
    assert "`cayu check` remains structural" in guidance


def _load_act_once_example(
    capsys: pytest.CaptureFixture[str],
) -> tuple[str, dict[str, Any]]:
    assert main(["guide", "tool-effects#act-once-recovery"]) == 0
    guidance = capsys.readouterr().out
    example = re.search(r"```python\n(.*?)```", guidance, re.DOTALL)
    assert example is not None
    namespace: dict[str, Any] = {}
    exec(example.group(1), namespace)
    return guidance, namespace


def test_act_once_recovery_example_reconciles_lost_acknowledgement_without_redispatch(
    capsys,
) -> None:
    guidance, namespace = _load_act_once_example(capsys)
    normalized = " ".join(guidance.split())

    assert guidance.startswith("## Act-once recovery")
    for state in (
        "proposed",
        "authorized",
        "intent_recorded",
        "completed",
        "outcome_unknown",
        "safe_to_retry",
        "manual_review",
    ):
        assert state in guidance
    assert "commit-then-raise" in normalized
    assert "lost success acknowledgement" in normalized
    assert "missing local receipt is not proof" in normalized
    assert "reconcile before any retry" in normalized
    assert "does not create generic exactly-once execution" in normalized
    assert "`ToolEffect` classifies replay risk; it does not authorize execution" in normalized

    operation_id = "change-0001"
    record, external_system, timeline = namespace["run_commit_then_raise_contract"]()
    assert record["state"] == "completed"
    assert record["receipt"] == {
        "operation_id": operation_id,
        "target": "demo",
        "status": "committed",
    }
    assert record["verification"] == {
        "operation_id": operation_id,
        "target": "demo",
        "verified": True,
    }
    assert external_system.dispatch_count == 1
    assert external_system.operation_ids_seen == [operation_id] * len(
        external_system.operation_ids_seen
    )
    assert [state for state, _operation_id in timeline] == [
        "proposed",
        "authorized",
        "intent_recorded",
        "outcome_unknown",
        "completed",
    ]
    assert {_operation_id for _state, _operation_id in timeline} == {operation_id}


@pytest.mark.parametrize(
    "verification",
    [
        {
            "operation_id": "change-0001",
            "target": "demo",
            "verified": False,
        },
        {
            "operation_id": "change-0001",
            "target": "demo",
        },
        {
            "operation_id": "different-operation",
            "target": "demo",
            "verified": True,
        },
        {
            "operation_id": "change-0001",
            "target": "different-target",
            "verified": True,
        },
    ],
)
def test_act_once_recovery_example_requires_bound_positive_verification(
    capsys,
    verification: dict[str, object],
) -> None:
    _guidance, namespace = _load_act_once_example(capsys)
    base_system = namespace["CommitThenRaiseSystem"]

    class ContradictoryVerificationSystem(base_system):
        def verify(self, operation_id: str) -> dict[str, object]:
            self.operation_ids_seen.append(operation_id)
            return verification

    namespace["CommitThenRaiseSystem"] = ContradictoryVerificationSystem
    record, external_system, timeline = namespace["run_commit_then_raise_contract"]()

    assert record["state"] == "manual_review"
    assert record["verification"] == verification
    assert external_system.dispatch_count == 1
    assert [state for state, _operation_id in timeline] == [
        "proposed",
        "authorized",
        "intent_recorded",
        "outcome_unknown",
        "manual_review",
    ]


@pytest.mark.parametrize(
    "receipt",
    [
        {
            "operation_id": "different-operation",
            "target": "demo",
            "status": "committed",
        },
        {
            "target": "demo",
            "status": "committed",
        },
        {
            "operation_id": "change-0001",
            "target": "different-target",
            "status": "committed",
        },
        {
            "operation_id": "change-0001",
            "status": "committed",
        },
        {
            "operation_id": "change-0001",
            "target": "demo",
            "status": "failed",
        },
        {
            "operation_id": "change-0001",
            "target": "demo",
        },
    ],
)
def test_act_once_recovery_example_requires_bound_committed_receipt(
    capsys,
    receipt: dict[str, object],
) -> None:
    _guidance, namespace = _load_act_once_example(capsys)
    base_system = namespace["CommitThenRaiseSystem"]

    class ContradictoryReceiptSystem(base_system):
        def reconcile(self, operation_id: str) -> dict[str, object]:
            self.operation_ids_seen.append(operation_id)
            return receipt

    namespace["CommitThenRaiseSystem"] = ContradictoryReceiptSystem
    record, external_system, timeline = namespace["run_commit_then_raise_contract"]()

    assert record["state"] == "manual_review"
    assert record["receipt"] == receipt
    assert record["verification"] is None
    assert external_system.dispatch_count == 1
    assert [state for state, _operation_id in timeline] == [
        "proposed",
        "authorized",
        "intent_recorded",
        "outcome_unknown",
        "manual_review",
    ]


def test_domain_tool_reference_documents_the_public_authoring_interface(capsys) -> None:
    assert main(["guide", "references#domain-tool"]) == 0
    guidance = capsys.readouterr().out

    assert guidance.startswith("## domain-tool")
    normalized = " ".join(guidance.split())
    for field in (
        "`name`",
        "`description`",
        "`input_schema`",
        "`parallel_safe`",
        "`effect`",
        "`session_id`",
        "`content`",
        "`structured`",
        "`artifacts`",
        "`is_error`",
    ):
        assert field in guidance
    assert '`ToolContext(session_id="test-session")`' in guidance
    assert "the only required `ToolContext` constructor field" in normalized
    assert "Cayu constructs `ToolContext` for normal runtime execution" in normalized
    assert "runtime-owned secret-capture hooks" in normalized
    assert "`mcp_servers` is always a tuple" in normalized
    assert "absence is represented by `()`" in normalized
    assert "rather than comparing it with `None`" in normalized
    assert "`name` and `description`" in normalized
    assert "pass a `ToolSpec` to the inherited constructor" in normalized
    assert "asyncio.run(tool.run(context" in guidance
    assert "does not prove schema validation, policy authorization" in guidance
    example = re.search(r"```python\n(.*?)```", guidance, re.DOTALL)
    assert example is not None
    exec(example.group(1), {})


def test_public_pages_reference_example_refuses_loopback_without_network(capsys) -> None:
    from cayu.egress import EgressDestinationDeniedError

    assert main(["guide", "references#domain-tool"]) == 0
    assert "cayu guide references#public-pages" in capsys.readouterr().out

    assert main(["guide", "tool-effects#fetch-public-pages-with-webfetchtool"]) == 0
    tool_effects = " ".join(capsys.readouterr().out.split())
    assert "When your own code fetches" in tool_effects
    assert "`fetch_hops`" in tool_effects
    assert "cayu guide references#public-pages" in tool_effects

    assert main(["guide", "references#public-pages"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## public-pages")
    normalized = " ".join(section.split())
    assert "`WebFetchTool()`" in section
    assert "`PublicHttpTransport`" in section
    assert "`fetch_hops`" in section
    assert "timeouts, response size, and the number of redirects" in normalized

    example = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert example is not None
    namespace: dict[str, Any] = {}
    exec(compile(example.group(1), "references#public-pages", "exec"), namespace)
    with pytest.raises(EgressDestinationDeniedError):
        asyncio.run(namespace["read_page"]("https://127.0.0.1/"))


def test_tool_effects_web_page_text_example_runs_on_stored_page(capsys) -> None:
    import httpx

    from cayu.egress import EgressDestinationDeniedError
    from cayu.tools import WebPageText

    assert main(["guide", "references#public-pages"]) == 0
    references_section = " ".join(capsys.readouterr().out.split())
    assert "`web_page_text`" in references_section
    assert "`WebPageText`" in references_section
    assert "`untrusted_content_source = True`" in references_section
    assert "`cayu guide outside-text`" in references_section

    assert main(["guide", "tool-effects#fetch-public-pages-with-webfetchtool"]) == 0
    section = capsys.readouterr().out
    normalized = " ".join(section.split())
    assert "`web_page_text`" in section
    assert "untrusted" in normalized.lower()
    assert "`untrusted_content_source = True`" in section
    assert "`cayu guide outside-text`" in section

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 2
    namespace: dict[str, Any] = {}
    exec(
        compile(snippets[1], "tool-effects#fetch-public-pages-with-webfetchtool", "exec"),
        namespace,
    )
    with pytest.raises(EgressDestinationDeniedError):
        asyncio.run(namespace["fetch_page_text"]("https://127.0.0.1/"))

    stored_html = (
        b"<!doctype html><html><head><title>Status Page</title></head>"
        b"<body><h1>All Systems Operational</h1><p>No incidents.</p></body></html>"
    )

    def serve_stored_page(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.com/status"
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=stored_html,
            request=request,
        )

    namespace["PublicHttpTransport"] = lambda: httpx.MockTransport(serve_stored_page)
    page = asyncio.run(namespace["fetch_page_text"]("https://example.com/status"))
    assert page == WebPageText(
        title="Status Page",
        text="All Systems Operational\nNo incidents.",
        links=(),
        truncation_reasons=(),
    )


def test_every_cayu_map_row_routes_to_a_package_shipped_local_guide(capsys) -> None:
    assert main(["guide", "authoring#cayu-map"]) == 0
    authoring = capsys.readouterr().out
    rows = [line for line in authoring.splitlines() if line.startswith("|")][2:]

    assert rows
    for row in rows:
        commands = re.findall(r"`(cayu guide [^`]+)`", row)
        assert commands, row
        for command in commands:
            assert main(command.split()[1:]) == 0, command
            assert capsys.readouterr().out

    routes = {row.split("|")[1].strip(): row.split("|")[3].strip() for row in rows}
    assert routes["Run untrusted code / choose a sandbox"] == "`cayu guide untrusted-code`"


def test_durable_work_section_routes_to_parts_that_exist(capsys) -> None:
    assert main(["guide", "authoring#durable-work"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("### Durable work")

    references = re.findall(r"`cayu guide ([A-Za-z0-9/#-]+)`", section)
    assert "lost-worker" in references
    assert "lost-worker#queue-a-task-with-your-own-rows" in references
    assert "tool-effects#act-once-recovery" in references
    assert "anatomy#hide-a-tool-with-a-setting" in references
    for reference in references:
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()

    guides = Path(__file__).parents[2] / "src/cayu/guides"
    for target, anchor in re.findall(r"\]\((\.\./[^)#]+)(?:#([a-z0-9-]+))?\)", section):
        document = (guides / target).resolve()
        assert document.is_file(), target
        if anchor:
            assert _guide_section(document.read_text(), anchor) is not None, (target, anchor)

    from decimal import Decimal

    from cayu import CayuApp, RunRequest
    from cayu.approvals import PreauthorizedToolCallPolicy
    from cayu.budgets import BudgetLimit, ModelPrice, RunLimits, default_price_book
    from cayu.sessions import run_once
    from cayu.tasks import create_task_once, current_task_cancellation, task_steps
    from cayu.tasks.outbox import (
        PostgresTaskOutbox,
        SQLiteTaskOutbox,
        run_task_outbox,
        task_outbox_ddl,
        task_outbox_row,
    )
    from cayu.tools import ToolCapabilityCeiling

    assert {"execution_deadline", "parent_session_id", "tool_capability_ceiling"} <= set(
        RunRequest.model_fields
    )
    assert "max_elapsed_seconds" in RunLimits.model_fields
    assert BudgetLimit(
        scope="causal", key="job-1", max_estimated_cost=Decimal("1"), pricing=default_price_book()
    )
    assert all(
        callable(part)
        for part in (
            CayuApp.declare_settings,
            PreauthorizedToolCallPolicy,
            ModelPrice.fixed,
            run_once,
            create_task_once,
            current_task_cancellation,
            task_steps,
            PostgresTaskOutbox,
            SQLiteTaskOutbox,
            run_task_outbox,
            task_outbox_ddl,
            task_outbox_row,
            ToolCapabilityCeiling,
        )
    )


def test_entry_point_docstrings_name_a_guide_that_exists(capsys) -> None:
    import inspect

    from cayu.applications import CayuApp
    from cayu.egress import VirtualEgressEnvironmentFactory
    from cayu.egress.docker_adapter import DockerEgressAdapter
    from cayu.environments import LocalWorkspaceEnvironmentFactory
    from cayu.external_agents import (
        ClaudeAgentAdapter,
        CodexAgentAdapter,
        local_agent_launch,
        run_external_agent,
    )
    from cayu.runners import DockerRunner

    expected = {
        DockerRunner: "untrusted-code",
        DockerEgressAdapter: "untrusted-code",
        VirtualEgressEnvironmentFactory: "untrusted-code",
        ClaudeAgentAdapter: "external-agents",
        CodexAgentAdapter: "external-agents",
        run_external_agent: "external-agents",
        local_agent_launch: "external-agents",
        CayuApp.delete_session: "anatomy#process-scoped-application-graph",
        LocalWorkspaceEnvironmentFactory: "anatomy#process-scoped-application-graph",
    }
    for entry_point, topic in expected.items():
        assert f"See ``cayu guide {topic}``" in (inspect.getdoc(entry_point) or ""), entry_point

    rendered = {}
    for topic in sorted(set(expected.values())):
        assert main(["guide", topic]) == 0, topic
        rendered[topic] = capsys.readouterr().out
        assert rendered[topic]

    section = rendered["anatomy#process-scoped-application-graph"]
    assert "LocalWorkspaceEnvironmentFactory" in section
    assert "delete_session" in section


def test_sandbox_and_external_agent_guides_are_visible_before_source_details() -> None:
    import inspect

    import cayu.egress.docker_adapter as docker_egress
    import cayu.egress.runtime as egress_runtime
    import cayu.external_agents as external_agents
    import cayu.external_agents.claude as claude
    import cayu.external_agents.codex as codex
    import cayu.runners.docker as docker

    for module, topic in [
        (docker, "untrusted-code"),
        (docker_egress, "untrusted-code"),
        (egress_runtime, "untrusted-code"),
        (external_agents, "external-agents"),
        (claude, "external-agents"),
        (codex, "external-agents"),
    ]:
        # A source reader sees this before imports and implementation details.
        introduction = inspect.getdoc(module) or ""
        assert f"cayu guide {topic}" in introduction

    root = Path(__file__).resolve().parents[2]
    introduction = (root / "README.md").read_text().split("## ", 1)[0]
    assert "cayu guide untrusted-code" in introduction
    assert "cayu guide external-agents" in introduction


def test_structured_output_and_provider_guides_are_credential_free_and_public(capsys) -> None:
    assert main(["guide", "structured-output"]) == 0
    structured = capsys.readouterr().out
    assert "scripted_structured_output" in structured
    assert "invalid first" in structured
    assert "outcome.structured_output.output" in structured
    assert "cayu.runtime" not in structured

    assert main(["guide", "providers#primary-integrations"]) == 0
    providers = capsys.readouterr().out
    assert "AnthropicProvider" in providers
    assert "ANTHROPIC_API_KEY" in providers


def test_package_shipped_provider_guide_is_agent_discoverable(capsys) -> None:
    assert main(["guide", "providers"]) == 0
    guide = capsys.readouterr().out

    assert "# Cayu providers" in guide
    for primary_service in (
        "OpenAI Platform",
        "Anthropic API",
        "Google AI Studio",
        "Amazon Bedrock",
        "Anthropic on Vertex AI",
    ):
        assert primary_service in guide

    compatible_services = (
        "OpenRouter",
        "Fireworks",
        "Baseten Model APIs",
        "OpenCode Go",
        "Together AI",
        "Mistral AI",
        "Google AI Studio",
        "Ollama",
        "vLLM",
    )
    for service in compatible_services:
        assert service in guide

    for configuration_value in (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "https://api.fireworks.ai/inference/v1",
        "FIREWORKS_API_KEY",
        "https://inference.baseten.co/v1",
        "BASETEN_API_KEY",
        "https://opencode.ai/zen/go/v1",
        "OPENCODE_API_KEY",
    ):
        assert configuration_value in guide

    assert "`CAYU_PROVIDER` is only a scaffold convenience" in guide
    assert "`cayu new APP --provider openrouter`" in guide
    assert "explicit `CAYU_MODEL=vendor/model`" in guide
    assert "reasoning_details" in guide
    assert "ChatCompletionsProvider" in guide
    assert "AgentSpec.provider_name" in guide
    assert "`opencode-go/...`" in guide
    assert "authenticated live inference" not in guide
    assert "Route/auth only" not in guide

    assert main(["guide", "providers#compatible-chat-completions"]) == 0
    compatible = capsys.readouterr().out
    assert compatible.startswith("## Compatible Chat Completions")
    assert "OpenCode Go" in compatible

    assert main(["guide", "providers#openai-subscription"]) == 0
    subscription = capsys.readouterr().out
    assert subscription.startswith("## OpenAI subscription")
    assert "evaluation only" in subscription
    assert "`gpt-6-luna`" in subscription


def test_hosted_web_search_guide_reuses_transcript_evidence_across_restart(
    capsys, tmp_path: Path
) -> None:
    from cayu.evals import ScriptedModelProvider
    from cayu.providers import ModelStreamEvent
    from cayu.storage import SQLiteSessionStore

    ref = "cayu guide providers#search-the-web-with-the-providers-own-tool"
    for run_once_section in (
        "lost-worker#reuse-finished-sessions-with-run_once",
        "long-running#reuse-finished-sessions-on-a-rerun",
    ):
        assert main(["guide", run_once_section]) == 0
        assert ref in capsys.readouterr().out

    assert main(["guide", "providers#search-the-web-with-the-providers-own-tool"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Search the web with the provider's own tool")
    assert "cayu guide references#cost-control" in section
    assert "docs/web-fetch.md" not in section

    assert main(["guide", "references#cost-control"]) == 0
    assert capsys.readouterr().out.startswith("## cost-control")

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(
        compile(snippets[0], "providers#search-the-web-with-the-providers-own-tool", "exec"),
        namespace,
    )

    class HostedSearchScriptedProvider(ScriptedModelProvider):
        def preflight_hosted_tools(self, **_options: Any) -> None:
            """Accept the agent's registered hosted web search."""

    answer = "Python 3.13 is available on python.org."
    expected_citations = [
        {"title": "Download Python", "url": "https://www.python.org/downloads/"},
    ]
    expected_sources = [
        {"title": "Download Python", "url": "https://www.python.org/downloads/"},
        {"api": "python-release-feed"},
    ]
    search_script = [
        [
            ModelStreamEvent.hosted_tool_call(
                {
                    "tool_type": "web_search",
                    "hosted_tool": "web_search",
                    "call_id": "ws-1",
                    "status": "completed",
                    "billed_searches": 1,
                    "action": {
                        "type": "search",
                        "query": "latest python release",
                        "sources": [
                            {
                                "type": "url",
                                "url": "https://www.python.org/downloads/",
                                "title": "Download Python",
                            },
                            {"type": "api", "name": "python-release-feed"},
                        ],
                    },
                }
            ),
            ModelStreamEvent.text_delta(answer),
            ModelStreamEvent.citation(
                {
                    "citation_type": "url_citation",
                    "url": "https://www.python.org/downloads/",
                    "title": "Download Python",
                    "start_index": 0,
                    "end_index": len(answer),
                }
            ),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    ]

    db = tmp_path / "hosted-search.db"

    async def scenario() -> None:
        provider1 = HostedSearchScriptedProvider(search_script)
        app1 = namespace["build_research_app"](SQLiteSessionStore(db), provider=provider1)
        try:
            first = await namespace["ask_with_search"](
                app1, "release", 1, "What is the latest Python release?"
            )
            assert len(provider1.requests) == 1
            assert first == {
                "session_id": "q-release-r1",
                "answer": answer,
                "citations": expected_citations,
                "sources": expected_sources,
            }
            usage = await app1.get_session_usage(first["session_id"])
            assert usage.usage.hosted_tools.web_search_calls == 1
        finally:
            await app1.aclose()

        provider2 = HostedSearchScriptedProvider([])
        app2 = namespace["build_research_app"](SQLiteSessionStore(db), provider=provider2)
        try:
            second = await namespace["ask_with_search"](
                app2, "release", 1, "What is the latest Python release?"
            )
            assert len(provider2.requests) == 0
            assert second == first
        finally:
            await app2.aclose()

    asyncio.run(scenario())


def test_scaffold_guide_references_resolve(capsys) -> None:
    scaffold_sources = sorted((Path(__file__).parents[2] / "src/cayu/cli").glob("scaffold*.py"))
    references = {
        match.group(1)
        for source in scaffold_sources
        for match in re.finditer(r"cayu guide ([a-z0-9-]+#[a-z0-9-]+)", source.read_text())
    }

    assert "providers#openai-subscription" in references
    assert "applications#use-a-capability-without-its-model-facing-part" in references
    for reference in sorted(references):
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()

    assert main(["guide", "applications#use-a-capability-without-its-model-facing-part"]) == 0
    runtime_only = capsys.readouterr().out
    assert runtime_only.startswith("## Use a capability without its model-facing part")
    assert "runtime_only" in runtime_only
    assert "cayu cloud deploy" not in runtime_only


def test_human_attention_guide_discovery_and_public_contracts(capsys) -> None:
    assert main(["guide", "human-attention", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package_source"] == "cayu.guides/human-attention.md"
    assert "get_human_attention_state" in result["content"]
    assert "HumanAttentionRequest.from_pending_action" in result["content"]
    assert "session_instance" not in result["content"] or "incarnation" in result["content"]
    assert "unavailable" in result["content"] and "next_cursor" in result["content"]
    assert main(["guide", "human-attention#one-underlying-action"]) == 0
    assert "attention_id" in capsys.readouterr().out


def test_installed_order_support_discovery(capsys) -> None:
    assert main(["guide", "order-support", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package_source"] == "cayu.guides/order-support.md"
    assert "python -m cayu.examples.order_support" in result["content"]
    assert "receipt_to_native_request" in result["content"]
    for topic in (
        "authoring",
        "references#sessions",
        "references#approvals",
        "durable-operations",
        "durable-service-tools",
    ):
        assert main(["guide", topic]) == 0
        assert "cayu guide order-support" in capsys.readouterr().out


def test_verified_work_guide_discovery_and_reference_example(capsys) -> None:
    assert main(["guide", "verified-work", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package_source"] == "cayu.guides/verified-work.md"
    guide = result["content"]
    assert "examples/durable_file_workflow/verified.py" in guide
    assert "cayu.verified-task-continuation.v1" in guide
    for status_reason in (
        "work_contract_attempt_limit",
        "work_contract_repeated_gap_limit",
        "work_contract_rejected",
    ):
        assert status_reason in guide
    assert set(result["related_topics"]) >= {"durable-operations", "tool-effects"}
    assert main(["guide", "verified-work#five-layers-five-owners"]) == 0
    assert "Completion proposal" in capsys.readouterr().out
    root = Path(__file__).resolve().parents[2]
    assert (root / "examples/durable_file_workflow/verified.py").is_file()
    readme = (root / "README.md").read_text()
    assert "`cayu guide verified-work`" in readme
    assert "examples/durable_file_workflow/verified.py" in readme
    assert "guides/verified-work.md" in (root / "docs/README.md").read_text()
    examples_index = (root / "examples/README.md").read_text()
    assert "durable_file_workflow/verified.py" in examples_index
    assert "`cayu guide verified-work`" in examples_index


def test_package_shipped_app_ui_guide_states_the_request_rules(capsys) -> None:
    assert main(["guide", "app-ui", "--json"]) == 0
    guide = json.loads(capsys.readouterr().out)
    assert guide["package_source"] == "cayu.guides/app-ui.md"
    assert guide["related_topics"] == ["anatomy", "human-attention", "references", "b2b"]
    content = " ".join(guide["content"].split())
    for rule in (
        'import { connect } from "/cayu/client.js"',
        "Do not hand-write polling loops",
        "only while the tab is visible",
        "Poll only while something is active",
        "no more often than every 15 seconds",
        "Back off while responses do not change",
        "## Split overview from detail",
        "## Keep GET handlers read-only",
        "cayu guide human-attention",
        "GET /api/sessions/{id}/usage",
        "POST /api/sessions/{id}/cost",
        "under 1% of a 0.5 vCPU web process",
        "cayu diagnostics requests --budget-idle-cpu 0.01 --vcpu 0.5",
        "## Example: a progress panel",
        # The web app every preset but service generates.
        "## The generated web app",
        "`cayu new NAME --without web-app` leaves it out",
        "`web/src/agent/index.tsx`",
        "### Add an area",
        "### The `@kit` alias",
        "`cayu.server.operator_sign_in`",
        "`OPERATOR_ONLY_AUTH`",
    ):
        assert rule in content, rule
    root = Path(__file__).resolve().parents[2]
    # The area example uses the generated app's own names.
    templates = root / "src/cayu/cli/templates/app_web/src"
    example = guide["content"].split("```tsx\n", 1)[1].split("```", 1)[0]
    for name, source in (
        ("useAreaApi", "app/services.tsx"),
        ("AppArea", "app/area.ts"),
        ("watchInterval", "kit/shadcn/data.ts"),
        ("Requester", "kit/shadcn/data.ts"),
    ):
        assert name in example, name
        assert re.search(
            rf"export (type|function|const) {name}\b", (templates / source).read_text()
        )

    assert "cayu guide app-ui" in (root / "src/cayu/guides/application-anatomy.md").read_text()
    control_plane = (root / "docs/control-plane.md").read_text()
    bring_your_own_ui = control_plane.split("## Bring your own UI", 1)[1].split("\n## ", 1)[0]
    assert "../src/cayu/guides/app-ui.md" in bring_your_own_ui

    assert main(["guide", "app-ui#follow-live-sessions-with-clientjs"]) == 0
    follow_section = capsys.readouterr().out
    assert "watchJson" in follow_section
    assert 'importlib.resources.files("cayu.server")' in follow_section
    assert '.joinpath("browser_client/client.js")' in follow_section
    assert "#answer-an-unchanged-read-with-a-304" in follow_section

    assert main(["guide", "app-ui#if-you-must-poll"]) == 0
    poll_section = capsys.readouterr().out
    assert "watchJson" in poll_section
    assert "#answer-an-unchanged-read-with-a-304" in poll_section

    assert main(["guide", "app-ui#answer-an-unchanged-read-with-a-304"]) == 0
    assert capsys.readouterr().out.startswith("## Answer an unchanged read with a 304")

    assert main(["guide", "app-ui#use-the-dashboards-inbox-parts"]) == 0
    inbox_parts = capsys.readouterr().out
    tsx_blocks = re.findall(r"```tsx\n(.*?)```", inbox_parts, re.DOTALL)
    consumer_main = (root / "tests/dashboard_parts_consumer/app/src/main.tsx").read_text(
        encoding="utf-8"
    )
    for component in ("function RecordApproval", "function RecordList"):
        matches = [block.strip() for block in tsx_blocks if component in block]
        assert len(matches) == 1, component
        assert matches[0] in consumer_main, f"{component} drifted from consumer app"

    inbox_normalized = " ".join(inbox_parts.split())
    for phrase in (
        "app.read_tool_call_proposal(session_id)",
        "app.project_session_id_for_exposure(session_id)",
        "cayu guide b2b",
        "human_review_required",
        "host.inbox.ProtectedReview",
        "ProtectedReviewPart",
        "review_reference",
        "cayu.watchInbox",
        "cayu.settleInboxItem",
        "50 items by default",
    ):
        assert phrase in inbox_normalized, phrase


def test_b2b_guide_runs_the_generated_application(capsys) -> None:
    assert main(["guide", "b2b", "--json"]) == 0
    guide = json.loads(capsys.readouterr().out)
    assert guide["package_source"] == "cayu.guides/b2b.md"
    content = " ".join(guide["content"].split())
    for statement in (
        "cayu new acme-desk --preset b2b",
        "uv run --no-sync python -m operations.demo_seed",
        "http://127.0.0.1:8000/`",
        "npm --prefix web run build",
        "`APP_SIGN_IN`",
        "`OPERATOR_ONLY_AUTH`",
        "Every preset but service already comes with a web app for your own team",
        "`cayu new NAME --with organizations`, and keeps its knowledge and memory",
    ):
        assert statement in content, statement
    # Every person the guide demonstrates is one the seed adds.
    from cayu.cli.scaffold import project_files

    seed = project_files("acme-desk", preset="b2b")["operations/demo_seed.py"]
    for person in ("alice", "bob", "carol", "dave"):
        assert f'"{person}"' in seed


def test_cost_control_reference_states_spend_cap_behavior(capsys) -> None:
    assert main(["guide", "references#cost-control"]) == 0
    content = " ".join(capsys.readouterr().out.split())
    for rule in (
        "budget_limits=(BudgetLimit.usd(5),)",
        "priced by `default_price_book()`",
        "default_price_book().with_prices(ModelPrice.fixed(...))",
        "refused before dispatch unless `allow_unpriced=True`",
        'ends `interrupted` with `interruption_type="limit_reached"`',
        "A session cap does not reserve",
        "`budget.reservation_failed`",
        "profile_adoption=...",
        "is a deployment-wide cap",
        "is not a hard cap across processes",
        'budget_application="orders"',
        "set_budget_amount",
        "read_budget_amount",
        "clear_budget_amount",
        "cayu budget set app-month",
    ):
        assert rule in content, rule


def test_cost_control_self_hosted_budget_amount_example_runs(capsys) -> None:
    from fastapi.testclient import TestClient

    assert main(["guide", "references#cost-control"]) == 0
    text = capsys.readouterr().out
    marker = 'budget_application="orders"'
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    matching = [block for block in blocks if marker in block]
    assert len(matching) == 1
    assert "Depends(require_admin)" in matching[0]
    assert "operator authentication" in text

    def require_admin() -> str:
        return "ada"

    namespace: dict[str, Any] = {"require_admin": require_admin}
    exec(compile(matching[0], "<references#cost-control>", "exec"), namespace)
    app = namespace["app"]
    web = namespace["web"]

    with TestClient(web) as client:
        # Caller-supplied operator query param is ignored; set_by comes from require_admin.
        ok = client.put(
            "/admin/budget/app-month",
            params={"amount": "25", "expected_revision": 0, "operator": "spoofed"},
        )
        assert ok.status_code == 200
        assert ok.json() == {
            "amount": "25",
            "code_amount": "50",
            "revision": 1,
            "set_by": "ada",
        }

        conflict = client.put(
            "/admin/budget/app-month",
            params={"amount": "30", "expected_revision": 0},
        )
        assert conflict.status_code == 409
        detail = conflict.json()["detail"]
        assert detail["current_revision"] == 1
        assert detail["current_amount"] == "25"

    async def cleanup() -> None:
        try:
            cleared = await app.clear_budget_amount("app-month", expected_revision=1, set_by="ada")
            assert cleared.amount == Decimal("50")
            assert cleared.revision == 2
        finally:
            await app.aclose()

    asyncio.run(cleanup())


def test_guide_accepts_the_file_name_a_topic_is_published_under(capsys) -> None:
    assert main(["guide", "application-anatomy"]) == 0
    by_file = capsys.readouterr().out
    assert main(["guide", "anatomy"]) == 0

    assert by_file == capsys.readouterr().out


def test_guide_prints_shipped_doc_pages_and_suggests_pages_on_unknown(capsys) -> None:
    assert main(["guide"]) == 0
    listing = capsys.readouterr().out
    assert "cayu guide docs/NAME" in listing
    assert "docs/project-server" not in listing

    assert main(["guide", "docs/project-server"]) == 0
    plain = capsys.readouterr().out
    assert plain.startswith("# Project server process\n")

    assert main(["guide", "docs/project-server", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["schema_version"] == 1
    assert document["topic"] == "docs/project-server"
    assert document["section"] is None
    assert document["package_source"] == "cayu.docs/project-server.md"
    assert document["summary"] == "Project server process"
    assert document["related_topics"] == []
    assert document["content"] == plain
    assert document["verification_commands"] == [
        "uv run --no-sync cayu inspect --json",
        "uv run --no-sync cayu check --fail-on warning --json",
    ]

    assert main(["guide", "docs/project-server#serve-the-developer-dashboard", "--json"]) == 0
    section_doc = json.loads(capsys.readouterr().out)
    assert section_doc["topic"] == "docs/project-server"
    assert section_doc["section"] == "serve-the-developer-dashboard"
    assert section_doc["package_source"] == "cayu.docs/project-server.md"
    assert section_doc["content"].startswith("## Serve the Developer dashboard\n")

    # Markdown/GitHub anchors with underscores, duplicate heading suffixes, and HTML anchors work
    # alongside the legacy underscore-stripped guide anchors.
    assert main(["guide", "docs/private-argument-continuity#run_command", "--json"]) == 0
    underscore_doc = json.loads(capsys.readouterr().out)
    assert underscore_doc["content"].startswith("## `run_command`\n")

    assert main(["guide", "docs/private-argument-continuity#runcommand", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["content"] == underscore_doc["content"]

    assert main(["guide", "docs/runtime-contracts#versioning", "--json"]) == 0
    first_versioning = json.loads(capsys.readouterr().out)["content"]
    assert main(["guide", "docs/runtime-contracts#versioning-1", "--json"]) == 0
    second_versioning = json.loads(capsys.readouterr().out)["content"]
    assert first_versioning.startswith("### Versioning\n")
    assert second_versioning.startswith("### Versioning\n")
    assert first_versioning != second_versioning

    assert main(["guide", "docs/cayu-cloud#agent-operator-credentials", "--json"]) == 0
    html_anchor_doc = json.loads(capsys.readouterr().out)["content"]
    assert html_anchor_doc.startswith("## Agent Developer dashboard credentials\n")

    assert main(["guide", "docs/recipes/ci-eval-reporting", "--json"]) == 0
    recipe = json.loads(capsys.readouterr().out)
    assert recipe["topic"] == "docs/recipes/ci-eval-reporting"
    assert recipe["package_source"] == "cayu.docs/recipes/ci-eval-reporting.md"

    # Release notes are excluded from shipped package docs.
    assert main(["guide", "docs/release-notes", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "UNKNOWN_GUIDE_TOPIC"

    # Unknown topic suggests both matching topics and matching doc pages.
    assert main(["guide", "evals"]) == 2
    error = capsys.readouterr().err
    assert "Did you mean:" in error
    assert "docs/evals" in error
    assert "evals-first" in error

    # Missing `docs/` prefix suggests the shipped doc page.
    assert main(["guide", "project-server", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)["error"]
    assert report["code"] == "UNKNOWN_GUIDE_TOPIC"
    assert "docs/project-server" in report["suggestions"]

    # Unknown page suggests a close page when one exists, and exits 2 when none does.
    assert main(["guide", "docs/project-servr", "--json"]) == 2
    typo = json.loads(capsys.readouterr().out)["error"]
    assert typo["code"] == "UNKNOWN_GUIDE_TOPIC"
    assert "docs/project-server" in typo["suggestions"]

    assert main(["guide", "docs/no-such-page-xyz", "--json"]) == 2
    missing = json.loads(capsys.readouterr().out)["error"]
    assert missing["code"] == "UNKNOWN_GUIDE_TOPIC"
    assert missing["suggestions"] == []


def test_shipped_guides_and_skills_address_docs_via_cayu_guide_and_commands_run(capsys) -> None:
    guides_root = Path(__file__).resolve().parents[2] / "src/cayu/guides"
    shipped_files = sorted(
        {
            *guides_root.glob("*.md"),
            *plugin_marketplace_dir().rglob("*.md"),
            *(guides_root / filename for filename, _ in _GUIDES.values()),
        }
    )
    assert shipped_files

    doc_path_pattern = re.compile(r"(?<![A-Za-z0-9_./:-])(?:\.\./)*docs/[A-Za-z0-9_./-]+\.md")
    markdown_link_pattern = re.compile(r"\]\(([^)\s]+)\)")
    repo_docs_url_prefix = "https://github.com/cayu-dev/cayu/"

    bad_references: list[str] = []
    commands_run: set[tuple[str, ...]] = set()

    for path in shipped_files:
        text = path.read_text(encoding="utf-8")
        label = str(path.relative_to(guides_root))
        for match in doc_path_pattern.finditer(text):
            bad_references.append(f"{label}: {match.group(0)}")
        for match in markdown_link_pattern.finditer(text):
            target = match.group(1)
            if target.startswith(repo_docs_url_prefix):
                if "/docs/" in target or target.endswith("/docs"):
                    bad_references.append(f"{label}: {target}")
            elif "://" not in target and not target.startswith(("mailto:", "#")):
                link_path = target.split("#", 1)[0].split("?", 1)[0]
                if link_path.startswith("docs/") or "/docs/" in link_path:
                    bad_references.append(f"{label}: {target}")

        # Collect every `cayu guide ...` command in inline code (even when wrapped) and shell blocks.
        candidates: list[str] = []
        for span in re.findall(r"(?<!`)`([^`]+)`(?!`)", text):
            normalized = " ".join(span.split())
            if normalized == "cayu guide" or normalized.startswith("cayu guide "):
                candidates.append(normalized)
        for block in re.findall(r"```(?:bash|sh|console)\n(.*?)```", text, re.DOTALL):
            for line in block.splitlines():
                line = line.split("  #", 1)[0].strip()
                if line == "cayu guide" or line.startswith("cayu guide "):
                    candidates.append(line)
                for embedded in re.findall(r"\$\((?:uv run )?(cayu guide[^)]*)\)", line):
                    candidates.append(" ".join(embedded.split()))

        for command in candidates:
            tokens = tuple(shlex.split(command)[1:])
            if tokens in commands_run:
                continue
            assert main(list(tokens)) == 0, f"{label}: `{command}` failed"
            assert capsys.readouterr().out, f"{label}: `{command}` printed nothing"
            commands_run.add(tokens)

    assert bad_references == [], (
        "Shipped guides and skills must reference docs via `cayu guide docs/NAME[#section]`:\n"
        + "\n".join(bad_references)
    )
    assert any(
        len(tokens) == 2 and tokens[1].startswith("docs/") and "#" in tokens[1]
        for tokens in commands_run
    )
    assert ("guide", "app-ui#use-the-dashboards-inbox-parts") in commands_run
    assert ("guide", "app-ui#show-the-agents-inbox") in commands_run


def test_approval_guides_point_to_inbox_parts_before_sdk_resolver(capsys) -> None:
    targets = (
        "app-ui#use-the-dashboards-inbox-parts",
        "app-ui#show-the-agents-inbox",
    )
    for target in targets:
        assert main(["guide", target]) == 0, target
        assert capsys.readouterr().out

    sections = (
        "human-attention#answer-through-runtime",
        "long-running#approval-before-a-side-effect",
        "long-running#show-a-person-what-they-approve",
        "long-running#approval-without-a-model-turn",
    )
    for section_ref in sections:
        assert main(["guide", section_ref]) == 0, section_ref
        section = capsys.readouterr().out
        resolver_pos = section.index("app.resolve_tool_approval")
        for target in targets:
            link = f"`cayu guide {target}`"
            assert link in section, f"{section_ref} missing {link}"
            assert section.index(link) < resolver_pos, (
                f"{section_ref} must name {link} before app.resolve_tool_approval"
            )
        if section_ref == "long-running#show-a-person-what-they-approve":
            queue_pos = section.index("# approval_queue.py")
            for target in targets:
                assert section.index(f"`cayu guide {target}`") < queue_pos


def test_restart_tests_guide_example_runs_across_a_restart(capsys, tmp_path: Path) -> None:
    assert main(["guide", "restart-tests"]) == 0
    guide = capsys.readouterr().out
    example = re.search(r"```python\n(.*?)```", guide, re.DOTALL)
    assert example is not None
    namespace: dict[str, Any] = {}
    exec(compile(example.group(1), "restart-tests", "exec"), namespace)

    namespace["test_refund_survives_restart_before_approval"](tmp_path)
    assert namespace["REFUNDS"] == ["A-1"]

    for reference in re.findall(r"`cayu guide ([A-Za-z0-9/#-]+)`", guide):
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()
    assert main(["guide", "authoring"]) == 0
    assert "cayu guide restart-tests" in capsys.readouterr().out


def test_restart_tests_guide_response_factory_example_runs_across_apps(
    capsys, tmp_path: Path
) -> None:
    assert main(["guide", "restart-tests"]) == 0
    guide = capsys.readouterr().out
    blocks = re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
    factory_blocks = [
        block
        for block in blocks
        if "response_factory=" in block and "execution_profile_identity=" in block
    ]
    assert len(factory_blocks) == 1
    namespace: dict[str, Any] = {}
    exec(compile(factory_blocks[0], "restart-tests:response_factory", "exec"), namespace)
    namespace["test_response_factory_session_resumes_across_apps"](tmp_path)


def test_restart_tests_guide_clock_example_runs(capsys, tmp_path: Path) -> None:
    assert main(["guide", "restart-tests#controlling-time"]) == 0
    section = capsys.readouterr().out
    example = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert example is not None
    namespace: dict[str, Any] = {}
    exec(compile(example.group(1), "restart-tests#controlling-time", "exec"), namespace)
    namespace["test_scheduled_occurrence_is_claimed_after_clock_advances"](tmp_path)

    assert main(["guide", "restart-tests#stores"]) == 0
    stores_section = capsys.readouterr().out
    assert "PostgresTaskStore" in stores_section
    assert "ownership_clock" in stores_section

    assert main(["guide", "restart-tests"]) == 0
    full_guide = capsys.readouterr().out
    assert "## Not covered yet" not in full_guide


def test_restart_tests_guide_kill_examples_run_from_importable_files(
    capsys, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib
    import sys

    assert main(["guide", "restart-tests"]) == 0
    guide = capsys.readouterr().out
    assert "## Not covered yet" not in guide
    blocks = re.findall(r"```python\n(.*?)```", guide, re.DOTALL)

    model_blocks = [block for block in blocks if "kill_during_model_call" in block]
    event_blocks = [block for block in blocks if "kill_at_event" in block]
    assert len(model_blocks) == 1
    assert len(event_blocks) == 1

    for block in (model_blocks[0], event_blocks[0]):
        assert "tests." not in block
        assert "ScriptedModelProvider" not in block
        assert "ModelProvider" not in block
        assert "subprocess" not in block
        assert "multiprocessing" not in block

    modules_dir = tmp_path / "guide_modules"
    modules_dir.mkdir()
    monkeypatch.syspath_prepend(str(modules_dir))

    cases = [
        (
            "restart_guide_kill_model_example",
            model_blocks[0],
            "test_kill_during_model_call_recovers_and_resumes",
            tmp_path / "model_store",
        ),
        (
            "restart_guide_kill_event_example",
            event_blocks[0],
            "test_kill_at_tool_call_started_persists_event_and_recovers",
            tmp_path / "event_store",
        ),
    ]
    for module_name, source, fn_name, store_path in cases:
        store_path.mkdir()
        (modules_dir / f"{module_name}.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()
        try:
            module = importlib.import_module(module_name)
            getattr(module, fn_name)(store_path)
        finally:
            sys.modules.pop(module_name, None)


def test_untrusted_code_guide_sandbox_test_runs(capsys, tmp_path: Path) -> None:
    assert main(["guide", "untrusted-code"]) == 0
    guide = capsys.readouterr().out.split("## Test code that uses a sandbox", 1)[1]
    example = re.search(r"```python\n(.*?)```", guide, re.DOTALL)
    assert example is not None
    # Everything it needs is in the installed package.
    assert "tests." not in example.group(1)
    namespace: dict[str, Any] = {}
    exec(compile(example.group(1), "untrusted-code", "exec"), namespace)
    namespace["test_the_report_is_counted_in_a_sandbox"](tmp_path)


def test_untrusted_code_guide_multi_script_steps_resume_after_restart(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from datetime import UTC, datetime, timedelta

    from cayu import CayuApp
    from cayu.artifacts import ArtifactScope, LocalArtifactStore
    from cayu.runners import LocalRunner
    from cayu.storage import SQLiteTaskStepStore, SQLiteTaskStore
    from cayu.tasks import TaskCreate, TaskQuery, TaskStatus, run_task_worker
    from cayu.workspaces import SandboxScript

    assert main(["guide", "untrusted-code#run-a-reviewed-script-and-get-its-files-back"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Run a reviewed script and get its files back\n")

    guide_refs = re.findall(r"`(cayu guide [^`]+)`", section)
    assert "cayu guide lost-worker#save-other-steps-with-tasksteps" in guide_refs
    assert "cayu guide lost-worker#restart-the-task-after-the-worker-is-lost" in guide_refs
    for command in guide_refs:
        tokens = shlex.split(command)[1:]
        assert main(tokens) == 0, command
        assert capsys.readouterr().out, command

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 3
    example = snippets[-1]
    assert "tests." not in example
    namespace: dict[str, Any] = {}
    exec(compile(example, "untrusted-code-multi-script-example", "exec"), namespace)
    make_handler = namespace["make_script_job_handler"]

    def script_for(name: str, *, fail_code: int = 0) -> SandboxScript:
        source = (
            "import json, pathlib, sys\n"
            "params = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
            "out_dir = pathlib.Path(sys.argv[2])\n"
            "log_path = pathlib.Path(params['log'])\n"
            "existing = log_path.read_text().splitlines() if log_path.exists() else []\n"
            f"run_number = existing.count({name!r}) + 1\n"
            f"with log_path.open('a', encoding='utf-8') as handle:\n"
            f"    handle.write({name!r} + '\\n')\n"
            f"(out_dir / '{name}.json').write_text(\n"
            f"    json.dumps({{'script': {name!r}, 'account': params['account'], 'run': run_number}})\n"
            ")\n"
        )
        if fail_code != 0:
            source += f"print('script failed', file=sys.stderr)\nsys.exit({fail_code})\n"
        return SandboxScript(source=source, name=f"{name}.py")

    async def wait_for_status(
        store: SQLiteTaskStore, task_id: str, target: TaskStatus, stop: asyncio.Event
    ) -> Any:
        try:
            async with asyncio.timeout(15):
                while True:
                    loaded = await store.load_task(task_id)
                    if loaded is not None and loaded.status is target:
                        return loaded
                    await asyncio.sleep(0.02)
        finally:
            stop.set()

    # 1. Stop after the first script's step is saved; rebuild on the same SQLite stores and
    # artifact store; restarted task skips the first script and finishes with all files.
    async def case_resume_after_first_step() -> None:
        db_path = tmp_path / "resume.db"
        artifacts_dir = tmp_path / "resume-artifacts"
        sandbox_dir = tmp_path / "resume-sandbox"
        sandbox_dir.mkdir()
        runs_log = tmp_path / "resume-runs.log"

        scripts = {
            "accounts": script_for("accounts"),
            "invoices": script_for("invoices"),
            "payments": script_for("payments"),
        }
        now = [datetime(2026, 1, 1, tzinfo=UTC)]

        def clock() -> datetime:
            return now[0]

        class StopAfterFirstSavedStep(BaseException):
            pass

        class StopAfterFirstSaveStepStore(SQLiteTaskStepStore):
            def __init__(self, path: Path) -> None:
                super().__init__(path)
                self.stopped = False

            async def save_step(self, task_id: str, step: str, result: Any) -> Any:
                saved = await super().save_step(task_id, step, result)
                if not self.stopped:
                    self.stopped = True
                    raise StopAfterFirstSavedStep("worker stopped after first step saved")
                return saved

        step_store1 = StopAfterFirstSaveStepStore(db_path)
        app1 = CayuApp(
            task_store=SQLiteTaskStore(db_path, clock=clock, ownership_clock=clock),
            task_step_store=step_store1,
            enable_logging=False,
        )
        artifacts1 = LocalArtifactStore(artifacts_dir)
        runner1 = LocalRunner(sandbox_dir, inherit_env=False)
        try:
            created = await app1.create_task(
                TaskCreate(
                    type="script-job",
                    restartable=True,
                    max_restarts=2,
                    input={"account": "example", "log": str(runs_log)},
                )
            )
            claimed = await app1.task_store.claim_task(
                "worker-1", TaskQuery(type="script-job"), lease_seconds=5
            )
            assert claimed is not None and claimed.id == created.id
            assert claimed.lease_expires_at is not None
            await app1.task_store.mark_claimed_task_execution_started(
                claimed.id, "worker-1", claimed.lease_expires_at
            )
            handler1 = make_handler(runner1, artifacts1, scripts)
            with pytest.raises(StopAfterFirstSavedStep):
                await handler1(app1, claimed, "worker-1")

            assert runs_log.read_text(encoding="utf-8").splitlines() == ["accounts"]
            saved_before_restart = await step_store1.list_steps(created.id)
            assert [step.step for step in saved_before_restart] == ["script:accounts"]
            first_step = await step_store1.load_step(created.id, "script:accounts")
            assert first_step is not None
            first_artifact_id = first_step.result["files"]["accounts.json"]
        finally:
            await app1.aclose()

        # Worker-1 is gone and its lease expired past single-worker reconciliation delay.
        now[0] += timedelta(seconds=30)
        app2 = CayuApp(
            task_store=SQLiteTaskStore(db_path, clock=clock, ownership_clock=clock),
            task_step_store=SQLiteTaskStepStore(db_path),
            enable_logging=False,
        )
        artifacts2 = LocalArtifactStore(artifacts_dir)
        runner2 = LocalRunner(sandbox_dir, inherit_env=False)
        stop = asyncio.Event()
        try:
            worker = asyncio.create_task(
                run_task_worker(
                    app2,
                    app2.task_store,
                    make_handler(runner2, artifacts2, scripts),
                    worker_id="worker-2",
                    query=TaskQuery(type="script-job"),
                    reconcile_abandoned_after_s=1,
                    restart_abandoned=True,
                    stop=stop,
                    poll_interval_s=0.02,
                    reclaim_every_s=0.02,
                )
            )
            completed = await wait_for_status(
                app2.task_store, created.id, TaskStatus.COMPLETED, stop
            )
            await asyncio.wait_for(worker, 15)

            assert completed.restart_count == 1
            assert runs_log.read_text(encoding="utf-8").splitlines() == [
                "accounts",
                "invoices",
                "payments",
            ]
            script_results = completed.result["scripts"]
            assert script_results["accounts"]["files"]["accounts.json"] == first_artifact_id
            for name in ("accounts", "invoices", "payments"):
                entry = script_results[name]
                assert entry["exit_code"] == 0
                artifact_id = entry["files"][f"{name}.json"]
                loaded = await artifacts2.read_bytes(artifact_id)
                assert json.loads(loaded.content) == {
                    "script": name,
                    "account": "example",
                    "run": 1,
                }
        finally:
            await app2.aclose()

    asyncio.run(case_resume_after_first_step())

    # 2. A script that exits with an error leaves no saved step and stores no artifact.
    async def case_failing_script_saves_no_step() -> None:
        db_path = tmp_path / "failing.db"
        artifacts_dir = tmp_path / "failing-artifacts"
        sandbox_dir = tmp_path / "failing-sandbox"
        sandbox_dir.mkdir()
        runs_log = tmp_path / "failing-runs.log"

        scripts = {
            "accounts": script_for("accounts"),
            "broken": script_for("broken", fail_code=2),
        }
        app = CayuApp(
            task_store=SQLiteTaskStore(db_path),
            task_step_store=SQLiteTaskStepStore(db_path),
            enable_logging=False,
        )
        artifacts = LocalArtifactStore(artifacts_dir)
        runner = LocalRunner(sandbox_dir, inherit_env=False)
        try:
            created = await app.create_task(
                TaskCreate(
                    type="script-job",
                    restartable=True,
                    input={"account": "example", "log": str(runs_log)},
                )
            )
            await run_task_worker(
                app,
                app.task_store,
                make_handler(runner, artifacts, scripts),
                worker_id="worker-1",
                query=TaskQuery(type="script-job"),
                max_tasks=1,
                poll_interval_s=0.02,
            )
            failed = await app.task_store.load_task(created.id)
            assert failed is not None and failed.status is TaskStatus.FAILED
            saved_steps = await app.task_step_store.list_steps(created.id)
            assert [step.step for step in saved_steps] == ["script:accounts"]
            listed = await artifacts.list(
                scope=ArtifactScope.ENVIRONMENT, environment_name="sandbox"
            )
            assert [item.filename for item in listed.artifacts] == ["accounts.json"]
        finally:
            await app.aclose()

    asyncio.run(case_failing_script_saves_no_step())

    # 3. Interrupted before step save: a rerun with different bytes gets a new artifact id
    # without ArtifactIdentityConflictError, leaving the lost run's artifact unreferenced.
    async def case_interrupted_before_save_gets_new_artifact_id() -> None:
        db_path = tmp_path / "rerun.db"
        artifacts_dir = tmp_path / "rerun-artifacts"
        sandbox_dir = tmp_path / "rerun-sandbox"
        sandbox_dir.mkdir()
        runs_log = tmp_path / "rerun-runs.log"

        scripts = {"accounts": script_for("accounts")}
        now = [datetime(2026, 1, 1, tzinfo=UTC)]

        def clock() -> datetime:
            return now[0]

        class CrashBeforeSave(BaseException):
            pass

        class CrashBeforeFirstSaveStepStore(SQLiteTaskStepStore):
            def __init__(self, path: Path) -> None:
                super().__init__(path)
                self.crashed = False

            async def save_step(self, task_id: str, step: str, result: Any) -> Any:
                if not self.crashed:
                    self.crashed = True
                    raise CrashBeforeSave("worker died after put_bytes, before save_step")
                return await super().save_step(task_id, step, result)

        app1 = CayuApp(
            task_store=SQLiteTaskStore(db_path, clock=clock, ownership_clock=clock),
            task_step_store=CrashBeforeFirstSaveStepStore(db_path),
            enable_logging=False,
        )
        artifacts1 = LocalArtifactStore(artifacts_dir)
        runner1 = LocalRunner(sandbox_dir, inherit_env=False)
        try:
            created = await app1.create_task(
                TaskCreate(
                    type="script-job",
                    restartable=True,
                    max_restarts=2,
                    input={"account": "example", "log": str(runs_log)},
                )
            )
            claimed = await app1.task_store.claim_task(
                "worker-1", TaskQuery(type="script-job"), lease_seconds=5
            )
            assert claimed is not None and claimed.lease_expires_at is not None
            await app1.task_store.mark_claimed_task_execution_started(
                claimed.id, "worker-1", claimed.lease_expires_at
            )
            with pytest.raises(CrashBeforeSave):
                await make_handler(runner1, artifacts1, scripts)(app1, claimed, "worker-1")
            assert await app1.task_step_store.list_steps(created.id) == []
        finally:
            await app1.aclose()

        now[0] += timedelta(seconds=30)
        app2 = CayuApp(
            task_store=SQLiteTaskStore(db_path, clock=clock, ownership_clock=clock),
            task_step_store=SQLiteTaskStepStore(db_path),
            enable_logging=False,
        )
        artifacts2 = LocalArtifactStore(artifacts_dir)
        runner2 = LocalRunner(sandbox_dir, inherit_env=False)
        stop = asyncio.Event()
        try:
            worker = asyncio.create_task(
                run_task_worker(
                    app2,
                    app2.task_store,
                    make_handler(runner2, artifacts2, scripts),
                    worker_id="worker-2",
                    query=TaskQuery(type="script-job"),
                    reconcile_abandoned_after_s=1,
                    restart_abandoned=True,
                    stop=stop,
                    poll_interval_s=0.02,
                    reclaim_every_s=0.02,
                )
            )
            completed = await wait_for_status(
                app2.task_store, created.id, TaskStatus.COMPLETED, stop
            )
            await asyncio.wait_for(worker, 15)

            assert runs_log.read_text(encoding="utf-8").splitlines() == ["accounts", "accounts"]
            kept_id = completed.result["scripts"]["accounts"]["files"]["accounts.json"]
            kept = await artifacts2.read_bytes(kept_id)
            assert json.loads(kept.content) == {
                "script": "accounts",
                "account": "example",
                "run": 2,
            }
            listed = await artifacts2.list(
                scope=ArtifactScope.ENVIRONMENT, environment_name="sandbox"
            )
            assert len(listed.artifacts) == 2
            assert kept_id in {item.id for item in listed.artifacts}
        finally:
            await app2.aclose()

    asyncio.run(case_interrupted_before_save_gets_new_artifact_id())


def test_long_running_guide_snippets_run_together(capsys, tmp_path: Path) -> None:
    from datetime import timedelta

    from cayu.messages import Message
    from cayu.providers import ModelStreamEvent
    from cayu.sessions import PendingActionKind
    from cayu.sessions.requests import RunRequest
    from cayu.testing import RestartHarness

    assert main(["guide", "long-running"]) == 0
    guide = capsys.readouterr().out
    # The blocks named after a file go into a generated project, where
    # test_long_running_guide_project.py runs them.
    snippets = [
        snippet
        for snippet in re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
        if not re.match(r"# [a-z_/]+\.py\n", snippet)
    ]
    assert len(snippets) == 24
    namespace: dict[str, Any] = {}
    for snippet in snippets:
        exec(compile(snippet, "long-running", "exec"), namespace)

    # A limit per task type: the short one ends its handler and is on the task's failure.
    async def limit_by_type() -> dict[str, Any]:
        from cayu import CayuApp
        from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskRetryPolicy, run_task_worker

        async def hang(app: object, task: object) -> None:
            await asyncio.Event().wait()

        namespace["do_work"] = hang
        namespace["LIMITS_S"]["site-check"] = 0.1
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        task = await store.create_task(TaskCreate(type="site-check"))
        await run_task_worker(app, store, namespace["handle_by_type"], worker_id="w", max_tasks=1)
        failed = await store.load_task(task.id)

        async def work(app: object, task: object) -> dict[str, Any]:
            return {"ok": True}

        # Finished work completes a task with a retry policy too.
        namespace["do_work"] = work
        namespace["LIMITS_S"]["site-check"] = 60
        retried = await store.create_task(
            TaskCreate(type="site-check", retry_policy=TaskRetryPolicy(max_attempts=2))
        )
        await run_task_worker(app, store, namespace["handle_by_type"], worker_id="w", max_tasks=1)
        done = await store.load_task(retried.id)
        assert done is not None and done.result == {"ok": True}
        await app.aclose()
        assert failed is not None and failed.error is not None
        return failed.error

    error = asyncio.run(limit_by_type())
    assert (error["scope"], error["timeout_seconds"]) == ("task_handler", 0.1)

    # Recurring series: saving the guide's series twice queues one first occurrence,
    # and report_job_id names the latest missed time for a late FIRE_ONCE run.
    async def save_series_and_job_id() -> tuple[str | None, str | None, str, str]:
        from datetime import UTC, datetime

        from cayu.tasks import (
            InMemoryTaskStore,
            TaskCreate,
            TaskMisfirePolicy,
            TaskQuery,
            TaskRecurrence,
            TaskSeries,
        )

        start = datetime(2026, 1, 5, 9, tzinfo=UTC)
        clock = {"now": start - timedelta(minutes=30)}
        store = InMemoryTaskStore(clock=lambda: clock["now"], ownership_clock=lambda: clock["now"])
        first = await store.save_task_series(namespace["weekly_report"])
        again = await store.save_task_series(namespace["weekly_report"])

        hourly = TaskSeries(
            series_id="hourly-report",
            recurrence=TaskRecurrence(every_seconds=3600, start_at=start),
            task=TaskCreate(type="hourly-report"),
            misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
        )
        await store.save_task_series(hourly)
        clock["now"] = start + timedelta(hours=2, minutes=20)
        claimed = await store.claim_task("worker", TaskQuery(type="hourly-report"))
        assert claimed is not None
        late_job_id = await namespace["report_job_id"](store, claimed)
        manual = await store.create_task(TaskCreate(task_id="ad-hoc", type="hourly-report"))
        manual_job_id = await namespace["report_job_id"](store, manual)
        return first.next_task_id, again.next_task_id, late_job_id, manual_job_id

    first_task, again_task, late_job_id, manual_job_id = asyncio.run(save_series_and_job_id())
    assert first_task is not None and first_task.startswith("weekly-report@")
    assert again_task == first_task
    assert late_job_id == "hourly-report-20260105T110000Z"
    assert manual_job_id == "manual-ad-hoc"

    assert main(["guide", "long-running#recurring-work-on-a-schedule"]) == 0
    recurring_section = " ".join(capsys.readouterr().out.split())
    assert "withdraw_due=True" in recurring_section
    assert "cayu task series skip ID" in recurring_section
    assert "skipped_times" in recurring_section
    assert "occurrence_stands_for" in recurring_section
    assert "also moves the occurrence already queued" not in recurring_section

    # Approval and restart: the guide's own restart test.
    namespace["test_payment_survives_restart"](tmp_path / "approval")
    assert list(namespace["PAID"].values()) == ["INV-7"]

    # Spend cap: the request carries the session limit priced by the default book.
    [limit] = namespace["request"].budget_limits
    assert limit.scope == "session"
    assert limit.max_estimated_cost == 5

    # Outside reply and timer: pause on ask_user, build the reminder, restart, reply.
    ask = ModelStreamEvent.tool_call(name="ask_user", arguments={"question": "Amount?"})
    script = [
        [ask, ModelStreamEvent.completed()],
        [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()],
    ]

    async def scenario() -> None:
        async with RestartHarness(
            namespace["build_app"], store_dir=tmp_path / "reply", model_script=script
        ) as harness:
            paused = await harness.run(
                RunRequest(
                    agent_name="invoices",
                    session_id="inv-8",
                    messages=[Message.text("user", "Pay INV-8.")],
                )
            )
            [question] = paused.pending_user_inputs
            assert question.kind is PendingActionKind.USER_INPUT
            created = await harness.app.create_task(namespace["reminder_task"](question))
            assert created.available_at == question.event.event.timestamp + timedelta(hours=24)
            again = await harness.app.create_task(namespace["reminder_task"](question))
            assert again.id == created.id

            await harness.restart()
            assert await harness.app.task_store.load_task(created.id) is not None
            await namespace["record_reply"](harness.app, "inv-8", "$125.00")
            session = await harness.app.session_store.load("inv-8")
            assert session is not None and session.status.value == "completed"

    asyncio.run(scenario())

    # A worker pause retains one session and hands continuation to its owner.
    async def paused_worker(tool_name, arguments):
        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus, run_task_worker

        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(name=tool_name, arguments=arguments),
                    ModelStreamEvent.completed(),
                ],
            ]
        )
        app = namespace["build_app"](
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        task = await app.task_store.create_task(
            TaskCreate(type="invoice-job", input={"request": "Pay INV-10."})
        )
        await asyncio.wait_for(
            run_task_worker(
                app,
                app.task_store,
                namespace["handle_job"],
                worker_id="pause-worker",
                max_tasks=1,
                execution_timeout_s=60,
                execution_grace_s=1,
            ),
            15,
        )
        settled = await app.task_store.load_task(task.id)
        assert settled.status is TaskStatus.COMPLETED
        session_id = settled.result["paused_session"]
        session = await app.session_store.load(session_id)
        assert session.status.value == "interrupted"
        assert task.id not in namespace["DELIVERED"]
        pending = await app.session_store.query_pending_actions(
            PendingActionQuery(session_id=session_id)
        )
        assert len(pending.actions) == 1

    from cayu.sessions import PendingActionQuery

    asyncio.run(paused_worker("pay_invoice", {"invoice_id": "INV-10"}))
    asyncio.run(paused_worker("ask_user", {"question": "Amount?"}))

    # Approval without a model turn, and the watcher that reacts to its denial.
    async def proposal_and_watcher() -> str:
        from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions.memory import InMemorySessionStore

        app = namespace["build_app"](
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=None,
        )
        app.register_event_watcher(namespace["approval_outcomes"])
        stop = asyncio.Event()
        watching = asyncio.create_task(namespace["run_watchers"](app, stop))
        outcome = await namespace["propose_payment"](app, "INV-9")
        assert outcome.status == "pending_approval"
        async for _event in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=outcome.session_id,
                approval_id=outcome.approval_id,
                tool_round_id=outcome.tool_round_id,
                tool_call_id=outcome.tool_call_id,
                decision=ToolApprovalDecision.DENY,
            )
        ):
            pass
        async with asyncio.timeout(10):
            while outcome.session_id not in namespace["OUTCOMES"]:
                await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(watching, 5)
        await app.aclose()
        return outcome.session_id

    session_id = asyncio.run(proposal_and_watcher())
    assert namespace["OUTCOMES"] == {session_id: "tool.call.approval_denied"}
    assert "INV-9" not in namespace["PAID"].values()

    # A denial is remembered: the same invoice isn't proposed again until it changes.
    async def denied_once() -> tuple[Any, Any, Any]:
        from types import SimpleNamespace

        from cayu.approvals import ResolutionActor, ToolApprovalDecision, ToolApprovalRequest
        from cayu.evals.testing import ScriptedModelProvider
        from cayu.knowledge.scopes import KnowledgeAccessScope
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.storage import InMemoryKnowledgeStore

        app = namespace["build_app"](
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=None,
        )
        scope = KnowledgeAccessScope(allowed_namespaces=["denials"])
        stores = SimpleNamespace(
            knowledge_store=InMemoryKnowledgeStore(), knowledge_access_scope=scope
        )
        denials = namespace["denial_memory"](stores)
        invoice = {"id": "INV-11", "sha256": "1"}
        asked = await namespace["propose_once"](app, denials, "acme", invoice)
        async for _event in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=asked.session_id,
                approval_id=asked.approval_id,
                tool_round_id=asked.tool_round_id,
                tool_call_id=asked.tool_call_id,
                decision=ToolApprovalDecision.DENY,
                reason="duplicate: 7",
                resolved_by=ResolutionActor(subject="ada"),
            )
        ):
            pass
        denial = await namespace["remember_denial"](app, denials, asked.session_id, "acme", invoice)
        same = await namespace["propose_once"](app, denials, "acme", invoice)
        changed = await namespace["propose_once"](
            app, denials, "acme", {"id": "INV-11", "sha256": "2"}
        )
        await app.aclose()
        return denial, same, changed

    denial, same, changed = asyncio.run(denied_once())
    assert (denial.kind, denial.detail) == ("duplicate", "7")
    assert same.startswith("Denied by ada on ") and same.endswith(": duplicate: 7")
    assert changed.status == "pending_approval"

    # Worker time limit: the guide's retrying worker ends a hung job and fails it.
    async def hung_worker() -> None:
        from cayu.deadlines import ExecutionDeadline, current_handler_time_limit
        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus

        class StalledProvider(ScriptedModelProvider):
            async def stream(self, request):
                # Trigger the deadline after the run starts, independent of setup load.
                limit = current_handler_time_limit()
                assert limit is not None and limit._timer is not None
                limit._deadline = ExecutionDeadline.after(0, scope="task_handler")
                limit._cancelled.set()
                limit._timer.reschedule(asyncio.get_running_loop().time())
                await asyncio.Event().wait()
                yield ModelStreamEvent.completed()

        app = namespace["build_app"](
            provider=StalledProvider([]),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        task = await app.task_store.create_task(
            TaskCreate(type="invoice-job", input={"request": "Pay INV-9."})
        )
        namespace["JOB_TIMEOUT_S"] = 60
        namespace["JOB_GRACE_S"] = 0.2
        stop = asyncio.Event()
        worker = asyncio.create_task(namespace["run_jobs"](app, stop))
        async with asyncio.timeout(15):
            while (await app.task_store.load_task(task.id)).status is not TaskStatus.FAILED:
                await asyncio.sleep(0.05)
        stop.set()
        await worker
        failed = await app.task_store.load_task(task.id)
        assert failed.error["error"] == "ExecutionDeadlineExceeded"
        assert failed.error["scope"] == "task_handler"
        assert failed.error["handler_cancelled"] is True
        assert namespace["DELIVERED"] == {}
        [session_id] = failed.error["session_ids"]
        events = await app.session_store.load_events(session_id)
        assert events[-1].type.value == "session.interrupted"

    asyncio.run(hung_worker())

    # Retry budget: the guide's sweeper stops creating tasks for one event.
    async def sweeper_gives_up() -> None:
        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.tasks import InMemoryTaskStore, TaskRetryKeyStatus

        app = namespace["build_app"](
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        for attempt in (1, 2, 3):
            assert await namespace["retry_job"](app, "INV-11", attempt, "Pay INV-11.") is None
            await app.task_store.fail_task(f"invoice-INV-11-{attempt}", {"code": "failed"})
        given_up = await namespace["retry_job"](app, "INV-11", 4, "Pay INV-11.")
        assert given_up.status is TaskRetryKeyStatus.GIVEN_UP
        assert await app.task_store.load_task("invoice-INV-11-4") is None

    asyncio.run(sweeper_gives_up())

    # One limit across retries, and cancelling a job: both find their work by a label.
    async def items_of_one_job() -> None:
        from contextlib import suppress
        from unittest.mock import patch

        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions import SessionIdentity, SessionQuery, SessionRunFenced, SessionStatus
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.tasks import (
            InMemoryTaskStore,
            TaskCreate,
            TaskQuery,
            TaskStatus,
            current_task_cancellation,
            run_task_worker,
        )

        # Active time limit across retries.
        limit_app = namespace["build_app"](
            provider=ScriptedModelProvider(
                [[ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]]
            ),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        try:
            first = await namespace["attempt_item"](limit_app, "INV-12", "Check INV-12.")
            session = await limit_app.session_store.load(first.session_id)
            assert first.ok and session.execution_deadline.source == "active_time_limit"
            namespace["ITEM_LIMIT_S"] = 1e-9
            assert await namespace["attempt_item"](limit_app, "INV-12", "Check INV-12.") is None
        finally:
            await limit_app.aclose()

        # Whole-job cancellation with a post under way, an in-flight reply, a reply
        # arriving during cancellation, a pending session, an unclosable session and
        # an application rebuilt on the same stores.
        namespace["JOBS"].clear()
        session_store = InMemorySessionStore()
        task_store = InMemoryTaskStore()
        reply_running = asyncio.Event()
        ask_event = ModelStreamEvent.tool_call(name="ask_user", arguments={"question": "Approve?"})

        class BlockingReplyProvider(ScriptedModelProvider):
            def __init__(self, turns: list[list[ModelStreamEvent]], block_turn: int | None) -> None:
                super().__init__(turns)
                self._block_turn = block_turn

            async def stream(self, request: Any):
                turn_index = len(self.requests)
                if self._block_turn is not None and turn_index == self._block_turn:
                    self.requests.append(request)
                    reply_running.set()
                    await asyncio.Event().wait()
                async for event in super().stream(request):
                    yield event

        def make_job_app(
            turns: list[list[ModelStreamEvent]], *, block_turn: int | None = None
        ) -> tuple[Any, BlockingReplyProvider]:
            provider = BlockingReplyProvider(turns, block_turn=block_turn)
            built = namespace["build_app"](
                provider=provider,
                session_store=session_store,
                task_store=task_store,
            )
            return built, provider

        app, provider = make_job_app(
            [
                [ask_event, ModelStreamEvent.completed()],
                [ask_event, ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("Done 1."), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("Unused."), ModelStreamEvent.completed()],
            ],
            block_turn=3,
        )
        post_entered = asyncio.Event()
        allow_post = asyncio.Event()
        posted: list[tuple[str, str]] = []
        post_signals: list[Any] = []

        async def blocking_post(task_id: str, text: str) -> None:
            post_signals.append(current_task_cancellation())
            post_entered.set()
            await allow_post.wait()
            posted.append((task_id, text))

        async def handle_item(worker_app: Any, task: Any, worker_id: str) -> None:
            await namespace["handle_job_item"](worker_app, task, worker_id, blocking_post)

        rebuilt = None
        worker_stop = asyncio.Event()
        worker: asyncio.Task[Any] | None = None
        in_flight_reply: asyncio.Task[Any] | None = None
        try:
            paused = await namespace["run_to_completion"](
                app,
                RunRequest(
                    agent_name="invoices",
                    messages=[Message.text("user", "Ask about INV-12.")],
                    labels={"job": "close"},
                ),
            )
            assert paused.status is SessionStatus.INTERRUPTED
            paused_for_live_reply = await namespace["run_to_completion"](
                app,
                RunRequest(
                    agent_name="invoices",
                    messages=[Message.text("user", "Ask about INV-13.")],
                    labels={"job": "close"},
                ),
            )
            assert paused_for_live_reply.status is SessionStatus.INTERRUPTED

            # A pending session and an unclosable interrupted session on the same job.
            await app.session_store.create(
                RunRequest(
                    agent_name="invoices",
                    session_id="pending-item",
                    messages=[Message.text("user", "Queued.")],
                    labels={"job": "close"},
                ),
                identity=SessionIdentity(provider_name="fake", model="m"),
            )
            await app.session_store.create(
                RunRequest(
                    agent_name="invoices",
                    session_id="asleep",
                    messages=[Message.text("user", "Wait.")],
                    labels={"job": "close"},
                ),
                identity=SessionIdentity(provider_name="fake", model="m"),
            )
            await app.session_store.update_status("asleep", SessionStatus.INTERRUPTED)

            assert await namespace["submit_item"](app, "close", "1", "Pay it.") is not None

            # Start the worker so close-1 runs its model turn and blocks inside its post.
            # Use a lease with headroom for busy CI event loops and interrupt_on_cancel=False
            # so the in-flight post stays active until the test releases it.
            worker = asyncio.create_task(
                run_task_worker(
                    app,
                    app.task_store,
                    handle_item,
                    worker_id="cancel-worker",
                    query=TaskQuery(type="invoice-job"),
                    lease_seconds=9,
                    poll_interval_s=0.02,
                    interrupt_on_cancel=False,
                    max_tasks=1,
                    stop=worker_stop,
                )
            )
            await asyncio.wait_for(post_entered.wait(), 10)

            for job, item in (("close", "2"), ("open", "1")):
                assert await namespace["submit_item"](app, job, item, "Pay it.") is not None

            # Start an in-flight reply (session RUNNING outside any task) before cancelling.
            in_flight_reply = asyncio.create_task(
                namespace["accept_reply"](app, "close", paused_for_live_reply.session_id, "Yes.")
            )
            await asyncio.wait_for(reply_running.wait(), 10)

            # Keep "asleep" unclosable on app so cancel_job returns it instead of looping.
            real_close = app.close_session

            async def close_or_refuse(session_id: str, **fields: Any) -> Any:
                if session_id == "asleep":
                    raise namespace["SessionStatusConflict"]("Session is asleep until its wake.")
                return await real_close(session_id, **fields)

            app.close_session = close_or_refuse

            # Cancel while close-1's post is under way: close-2 settles, paused & pending
            # sessions close, running reply waits until tasks finish, job stays "cancelling".
            result, still_open = await namespace["cancel_job"](
                app, "close", "No longer needed.", wait_seconds=0
            )
            assert namespace["JOBS"]["close"] == "cancelling"
            assert not result.done
            assert result.settled == ("close-2",)
            assert result.stopping == ("close-1",)
            assert still_open == {
                "asleep": "Session is asleep until its wake.",
                paused_for_live_reply.session_id: "running",
            }
            assert (await app.session_store.load(paused.session_id)).status is SessionStatus.FAILED
            assert (await app.session_store.load("pending-item")).status is SessionStatus.FAILED
            assert (await app.task_store.load_task("open-1")).status is TaskStatus.PENDING

            # A reply and a new submission arriving during cancellation do not start work.
            assert (
                await namespace["accept_reply"](app, "close", paused.session_id, "$125.00") is False
            )
            assert await namespace["submit_item"](app, "close", "3", "Pay it.") is None
            assert await app.task_store.load_task("close-3") is None

            # A task created in the race window before commit finds the job cancelling and skips.
            race_task = await app.create_task(
                TaskCreate(
                    task_id="close-race",
                    type="race-item",
                    input={"job_id": "close", "request": "Late item."},
                    labels={"job": "close"},
                )
            )
            requests_before_race = len(provider.requests)
            await asyncio.wait_for(
                run_task_worker(
                    app,
                    app.task_store,
                    handle_item,
                    worker_id="race-worker",
                    query=TaskQuery(type="race-item"),
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                10,
            )
            assert len(provider.requests) == requests_before_race
            race_done = await app.task_store.load_task(race_task.id)
            assert race_done is not None and race_done.result == {"skipped": "cancelled"}

            # Rebuilding the app on the same stores while the post is still under way keeps
            # the job "cancelling" on startup resume.
            rebuilt, _ = make_job_app([])
            rebuilt_real_close = rebuilt.close_session

            async def rebuilt_close_or_refuse(session_id: str, **fields: Any) -> Any:
                if session_id == "asleep":
                    raise namespace["SessionStatusConflict"]("Session is asleep until its wake.")
                return await rebuilt_real_close(session_id, **fields)

            rebuilt.close_session = rebuilt_close_or_refuse
            rebuilt_pending = await namespace["resume_cancelling_jobs"](
                rebuilt, reason="No longer needed.", wait_seconds=0
            )
            assert namespace["JOBS"]["close"] == "cancelling"
            assert rebuilt_pending["close"][0].stopping == ("close-1",)

            # Let the worker deliver the cancellation signal, then let the post finish.
            assert len(post_signals) == 1 and post_signals[0] is not None
            await asyncio.wait_for(post_signals[0].wait(), 20)
            allow_post.set()
            async with asyncio.timeout(10):
                while (
                    await app.task_store.load_task("close-1")
                ).status is not TaskStatus.CANCELLED:
                    await asyncio.sleep(0.02)
            worker_stop.set()
            await asyncio.wait_for(worker, 10)
            worker = None
            assert posted == [("close-1", "Done 1.")]

            # Once no task is left running, cancel_job interrupts the running reply session
            # and closes it on the next pass, returning the still-unclosable session.
            result2, still_open2 = await namespace["cancel_job"](
                app, "close", "No longer needed.", wait_seconds=0
            )
            with suppress(SessionRunFenced):
                await asyncio.wait_for(in_flight_reply, 10)
            in_flight_reply = None
            assert result2.done
            assert still_open2 == {"asleep": "Session is asleep until its wake."}
            assert namespace["JOBS"]["close"] == "cancelling"
            assert (
                await app.session_store.load(paused_for_live_reply.session_id)
            ).status is SessionStatus.FAILED

            # Rebuild on the same stores once nothing blocks closure: startup resume
            # closes what remains and marks the job "cancelled".
            await app.aclose()
            app = None
            await rebuilt.aclose()
            rebuilt, _ = make_job_app([])
            final_pending = await namespace["resume_cancelling_jobs"](
                rebuilt, reason="No longer needed.", wait_seconds=0
            )
            final_result, final_open = final_pending["close"]
            assert final_result.done and final_open == {}
            assert namespace["JOBS"]["close"] == "cancelled"
            assert (await rebuilt.task_store.load_task("open-1")).status is TaskStatus.PENDING
            for status in (
                SessionStatus.INTERRUPTED,
                SessionStatus.PENDING,
                SessionStatus.RUNNING,
                SessionStatus.INTERRUPTING,
            ):
                left = await rebuilt.session_store.list_sessions(
                    SessionQuery(labels={"job": "close"}, status=status)
                )
                assert left.sessions == []

            # A session transitioning RUNNING -> INTERRUPTED during the scan cannot slip
            # between per-status queries because _open_job_sessions uses one unfiltered pass.
            await rebuilt.aclose()
            flip_running = asyncio.Event()
            allow_flip_pause = asyncio.Event()

            class PausingReplyProvider(ScriptedModelProvider):
                async def stream(self, request: Any):
                    if len(self.requests) == 1:
                        flip_running.set()
                        await allow_flip_pause.wait()
                    async for event in super().stream(request):
                        yield event

            rebuilt = namespace["build_app"](
                provider=PausingReplyProvider(
                    [
                        [ask_event, ModelStreamEvent.completed()],
                        [ask_event, ModelStreamEvent.completed()],
                    ]
                ),
                session_store=session_store,
                task_store=task_store,
            )
            flipping = await namespace["run_to_completion"](
                rebuilt,
                RunRequest(
                    agent_name="invoices",
                    messages=[Message.text("user", "Ask on flip.")],
                    labels={"job": "flip"},
                ),
            )
            assert flipping.status is SessionStatus.INTERRUPTED
            flip_reply = asyncio.create_task(
                namespace["accept_reply"](rebuilt, "flip", flipping.session_id, "First answer.")
            )
            try:
                await asyncio.wait_for(flip_running.wait(), 10)

                seen_queries: list[SessionQuery] = []
                flipped = False
                real_list_sessions = session_store.list_sessions

                async def list_sessions_and_flip(query: SessionQuery | None = None) -> Any:
                    nonlocal flipped
                    assert query is not None
                    seen_queries.append(query)
                    page = await real_list_sessions(query)
                    if not flipped and query.labels == {"job": "flip"}:
                        flipped = True
                        allow_flip_pause.set()
                        await asyncio.wait_for(flip_reply, 10)
                    return page

                with patch.object(
                    session_store, "list_sessions", side_effect=list_sessions_and_flip
                ):
                    flip_result, flip_open = await asyncio.wait_for(
                        namespace["cancel_job"](
                            rebuilt, "flip", "No longer needed.", wait_seconds=0
                        ),
                        10,
                    )
            finally:
                allow_flip_pause.set()
                if not flip_reply.done():
                    flip_reply.cancel()
                    await asyncio.gather(flip_reply, return_exceptions=True)
            assert flipped is True
            assert seen_queries and all(q.status is None for q in seen_queries)
            assert flip_result.done and flip_open == {}
            assert namespace["JOBS"]["flip"] == "cancelled"
            assert (await session_store.load(flipping.session_id)).status is SessionStatus.FAILED

            # An invalid reason (such as trailing whitespace rejected by InterruptSessionRequest)
            # records the running session as a blocker instead of looping forever.
            await session_store.create(
                RunRequest(
                    agent_name="invoices",
                    session_id="bad-reason-session",
                    messages=[Message.text("user", "Running.")],
                    labels={"job": "bad-reason"},
                ),
                identity=SessionIdentity(provider_name="fake", model="m"),
            )
            await session_store.update_status("bad-reason-session", SessionStatus.RUNNING)
            bad_result, bad_open = await asyncio.wait_for(
                namespace["cancel_job"](rebuilt, "bad-reason", "Cancelled ", wait_seconds=0),
                5,
            )
            assert bad_result.done
            assert "bad-reason-session" in bad_open
            assert namespace["JOBS"]["bad-reason"] == "cancelling"
            assert (await session_store.load("bad-reason-session")).status is SessionStatus.RUNNING
        finally:
            allow_post.set()
            worker_stop.set()
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            if in_flight_reply is not None:
                in_flight_reply.cancel()
                await asyncio.gather(in_flight_reply, return_exceptions=True)
            if app is not None:
                await app.aclose()
            if rebuilt is not None:
                await rebuilt.aclose()

    asyncio.run(items_of_one_job())

    assert main(["guide", "long-running#cancel-a-whole-job"]) == 0
    cancel_section = " ".join(capsys.readouterr().out.split())
    for phrase in (
        "current_task_cancellation().requested",
        "execution_grace_s",
        "interrupt_on_cancel=False",
        "no further model call starts",
        "next heartbeat",
        "cayu guide lost-worker#from-a-webhook-to-a-posted-result",
    ):
        assert phrase in cancel_section, phrase

    # Reuse: rerunning the batch makes no model call for sessions that finished.
    async def rerun_reuses_finished_sessions() -> None:
        from types import SimpleNamespace

        from cayu.evals.testing import ScriptedModelProvider
        from cayu.sessions.memory import InMemorySessionStore
        from cayu.tasks import InMemoryTaskStore

        provider = ScriptedModelProvider(
            [
                [ModelStreamEvent.error("lost"), ModelStreamEvent.completed()],  # INV-1 fails once.
                [ModelStreamEvent.text_delta("INV-1 ok"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("INV-2 ok"), ModelStreamEvent.completed()],
            ]
        )
        app = namespace["build_app"](
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        task = SimpleNamespace(id="review-1", input={"invoice_ids": ["INV-1", "INV-2"]})
        first = await namespace["review_invoices"](app, task)
        again = await namespace["review_invoices"](app, task)
        assert first == again == {"INV-1": "INV-1 ok", "INV-2": "INV-2 ok"}
        assert len(provider.requests) == 3
        lost = await app.session_store.load("review-1-INV-1")
        assert lost is not None and lost.status.value == "failed"

    asyncio.run(rerun_reuses_finished_sessions())

    for reference in re.findall(r"`cayu guide ([A-Za-z0-9/#-]+)`", guide):
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()
    assert main(["guide", "authoring#cayu-map"]) == 0
    cayu_map = capsys.readouterr().out
    for phrase in (
        "Remind after N hours",
        "Cap spending",
        "Wait for an email reply",
        "Stop a hung background job",
    ):
        assert phrase in cayu_map


def test_external_agents_guide_example_records_a_scrubbed_priced_session(
    capsys, tmp_path, monkeypatch
) -> None:
    import importlib

    from cayu.budgets import default_price_book
    from cayu.external_agents import ExternalAgentEvent
    from cayu.tasks import TaskStatus

    assert main(["guide", "external-agents"]) == 0
    guide = capsys.readouterr().out
    opening, rest = guide.split("## Launchers", 1)
    local, production = opening.split("## Production setup", 1)
    launchers = rest.split("## Reference", 1)[0]
    for extra in ("cayu[server,claude-agent-sdk]", "cayu[server,codex]"):
        assert extra in production
    for name in ("local_agent_launch", "docker_agent_launch", "ExternalAgentLaunch", "Docker"):
        assert name in launchers
    example, codex = re.findall(r"```python\n(.*?)```", production, re.DOTALL)
    quick_start = local.split("## Quick start without Docker or a gateway", 1)[1]
    _, local_codex = re.findall(r"```python\n(.*?)```", quick_start, re.DOTALL)

    # The Codex snippets are not executed, so check their imports.
    for snippet in (codex, local_codex):
        compile(snippet, "external-agents", "exec")
        for module, names in re.findall(r"^from (cayu[\w.]*) import (.+)$", snippet, re.M):
            for name in names.split(","):
                assert hasattr(importlib.import_module(module), name.strip()), name

    namespace: dict[str, Any] = {"__name__": "external_agents_guide"}
    exec(compile(example, "external-agents", "exec"), namespace)
    secret = "sk-guide-example-secret"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CAYU_ALIAS_KEY", "a" * 42 + "A")

    class ScriptedClaude:
        name = "scripted-claude"
        provider_name = "anthropic"
        model = namespace["MODEL"]

        async def stream(self, context):
            assert context.execution_deadline.expires_at is not None
            assert await context.allow_tool("Read", {"file_path": "app.py"}, "read-1")
            assert not await context.allow_tool("Bash", {"command": "rm -rf ."}, "bash-1")
            yield ExternalAgentEvent(
                "usage", {"input_tokens": 1000, "output_tokens": 200}, "step-1", self.model
            )
            yield ExternalAgentEvent("text", {"text": f"Reading with {secret}."}, "text-1")
            yield ExternalAgentEvent("result", {"output": f"Three problems. {secret}"}, "done")

    async def scenario() -> None:
        app = namespace["build_app"](secret)
        try:
            result = await namespace["review"](app, ScriptedClaude())
            assert result.output.startswith("Three problems.")
            assert secret not in result.output
            events = await app.session_store.load_events(result.session_id)
            stored = json.dumps([event.model_dump(mode="json") for event in events])
            assert secret not in stored
            task = await app.task_store.load_task(result.task_id)
            assert task is not None and task.status is TaskStatus.COMPLETED
            cost = await app.get_session_cost(result.session_id, default_price_book())
            assert cost.priced_model_steps == 1
            assert cost.total_cost > 0
        finally:
            await app.aclose()

    asyncio.run(scenario())
    printed = capsys.readouterr().out
    assert "1000 input and 200 output tokens" in printed
    assert secret not in printed

    for reference in re.findall(r"`cayu guide ([A-Za-z0-9/#-]+)`", guide):
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()


def test_external_agents_guide_local_example_runs_without_docker_or_a_gateway(
    capsys, tmp_path, monkeypatch
) -> None:
    """The quick start runs with the installed SDK, a stand-in `claude` and no gateway."""
    if os.name != "posix":
        pytest.skip("local_agent_launch is POSIX only")
    pytest.importorskip("claude_agent_sdk")
    from tests.core.test_external_local_launch import _FAKE_CLAUDE

    assert main(["guide", "external-agents"]) == 0
    guide = capsys.readouterr().out
    needs, local = guide.split("## Production setup", 1)[0].split("## Quick start", 1)
    assert "Optional:" in needs and "Without the gateway:" in needs
    assert "not a sandbox" in local
    example = re.findall(r"```python\n(.*?)```", local, re.DOTALL)[0]
    assert "Gateway" not in example and "docker" not in example.lower()

    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    claude = bin_directory / "claude"
    claude.write_text(f"#!{sys.executable}\n{_FAKE_CLAUDE}", encoding="utf-8")
    claude.chmod(0o700)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setenv("PATH", f"{bin_directory}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.chdir(checkout)
    namespace: dict[str, Any] = {"__name__": "external_agents_local_guide"}
    exec(compile(example, "external-agents", "exec"), namespace)
    asyncio.run(namespace["main"]())
    printed = capsys.readouterr().out
    assert "No problems found." in printed
    assert "120 input and 30 output tokens" in printed
    assert (checkout / "sessions.db").exists()


def test_external_agents_guide_is_indexed_and_its_extras_are_listed(capsys) -> None:
    import tomllib

    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    readme = (root / "README.md").read_text(encoding="utf-8")
    for extra in ("claude-agent-sdk", "codex"):
        assert extra in extras
        assert f"| `cayu[{extra}]` |" in readme
    assert "`cayu guide external-agents`" in readme
    index = (root / "docs" / "README.md").read_text(encoding="utf-8")
    assert "(../src/cayu/guides/external-agents.md) (`cayu guide external-agents`)" in index
    pointer = (root / "docs" / "external-agents.md").read_text(encoding="utf-8")
    assert "cayu guide external-agents" in pointer
    assert len(pointer.splitlines()) < 10

    for topic in ("authoring#cayu-map", "references#external-agents"):
        assert main(["guide", topic]) == 0
        assert "cayu guide external-agents" in capsys.readouterr().out


def test_external_agents_guide_brokered_sandbox_and_named_command_collection(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from cayu.runners import ExecCommand
    from cayu.testing import FakeSandboxBroker

    assert main(["guide", "external-agents"]) == 0
    guide = capsys.readouterr().out
    assert main(["guide", "external-agents#what-you-need"]) == 0
    what_you_need = capsys.readouterr().out
    [runner_row] = [
        line for line in what_you_need.splitlines() if line.startswith("| `runner_agent_launch` |")
    ]
    assert "`BrokeredSandboxRunner`" in runner_row
    assert "`LambdaMicroVMRunner`" in runner_row
    assert "[Run the CLI in a Cayu runner](#run-the-cli-in-a-cayu-runner)" in runner_row
    assert "an agent on a cayu cloud whose sandboxes support interactive commands" in (
        runner_row.casefold()
    )

    assert main(["guide", "external-agents#sessions-tasks-and-deadlines"]) == 0
    sessions_section = capsys.readouterr().out
    assert "[Collect a command after a restart](#collect-a-command-after-a-restart)" in (
        sessions_section
    )

    assert main(["guide", "external-agents#run-the-cli-in-a-cayu-runner"]) == 0
    runner_section = capsys.readouterr().out
    assert runner_section.startswith("### Run the CLI in a Cayu runner")
    assert "open_brokered_sandbox" in runner_section
    assert "SandboxBrokerClient.from_env()" in runner_section
    for anchor in ("run-the-cli-in-a-cayu-runner", "collect-a-command-after-a-restart"):
        assert _guide_section(guide, anchor) is not None, anchor

    broker_snippets = [
        snippet
        for snippet in re.findall(r"```python\n(.*?)```", runner_section, re.DOTALL)
        if "SandboxBrokerClient.from_env()" in snippet
    ]
    assert len(broker_snippets) == 1
    compile(broker_snippets[0], "external-agents#run-the-cli-in-a-cayu-runner", "exec")

    assert main(["guide", "external-agents#collect-a-command-after-a-restart"]) == 0
    collect_section = capsys.readouterr().out
    assert collect_section.startswith("#### Collect a command after a restart")
    for expected in (
        "command_id_conflict",
        "output_limit_bytes",
        'image="coding-agents"',
        "runner.detach()",
        "lease_seconds",
        "SandboxLeaseKeeper",
        "broker handover",
    ):
        assert expected in collect_section, expected

    snippets = re.findall(r"```python\n(.*?)```", collect_section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(
        compile(snippets[0], "external-agents#collect-a-command-after-a-restart", "exec"),
        namespace,
    )

    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        broker.catalog.add("coding-agents")
        command = ExecCommand.process("sh", "-c", "echo once >> ran.txt; sleep 1; echo finished")
        saved: list[tuple[str, str]] = []

        async def save_ref(sandbox_id: str, command_id: str) -> None:
            saved.append((sandbox_id, command_id))

        async with broker.client() as first_client, broker.client() as second_client:
            first = asyncio.create_task(
                namespace["start_command"](
                    first_client,
                    command,
                    "run-1",
                    save_ref=save_ref,
                    timeout_s=30,
                )
            )
            async with asyncio.timeout(10):
                while not broker.running():
                    await asyncio.sleep(0.01)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            assert len(saved) == 1
            sandbox_id, command_id = saved[0]
            assert command_id == "run-1"
            assert len(broker.live()) == 1
            assert len(broker.running()) == 1

            async with asyncio.timeout(10):
                result = await namespace["collect_command"](
                    second_client,
                    sandbox_id,
                    command,
                    command_id,
                    timeout_s=30,
                )

            assert (result.exit_code, result.stdout) == (0, "finished\n")
            assert result.runner_command is not None and result.runner_command.id == "run-1"
            [sandbox] = broker.sandboxes.values()
            assert sandbox.body["image"] == "coding-agents"
            assert (sandbox.root / "ran.txt").read_text(encoding="utf-8") == "once\n"
            assert len(broker.started) == 1
            assert broker.live() == []

    asyncio.run(scenario())


def test_external_agents_guide_run_many_serializes_logins_retries_quota_and_dedupes_artifacts(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime, timedelta

    from cayu import CayuApp
    from cayu.artifacts import ArtifactIdentityConflictError, LocalArtifactStore
    from cayu.external_agents import ExternalAgentError, ExternalAgentEvent
    from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
    from cayu.tasks import TaskCreate, TaskQuery, TaskStatus

    assert main(["guide", "external-agents"]) == 0
    full_guide = capsys.readouterr().out
    intro = full_guide.split("## What you need", 1)[0]
    assert "[Run many of them](#run-many-of-them)" in intro
    run_many_pos = full_guide.index("## Run many of them")
    reference_pos = full_guide.index("## Reference")
    assert run_many_pos < reference_pos
    assert "\n## " not in full_guide[run_many_pos + len("## Run many of them") : reference_pos]

    keep_section = full_guide.split("### Keep what the CLI built", 1)[1].split("\n### ", 1)[0]
    assert "artifact_store.put_bytes(" in keep_section
    assert "LocalArtifactStore" in keep_section

    quota_section = full_guide.split("## Record a CLI's own behaviour", 1)[1].split("\n## ", 1)[0]
    assert "concurrency_key=" in quota_section
    assert "datetime.now(UTC)" in quota_section

    assert main(["guide", "external-agents#run-many-of-them"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Run many of them")
    for phrase in (
        "concurrency_key",
        "TaskGraphCreate",
        "retry_policy",
        "#sessions-tasks-and-deadlines",
        "#the-process-died-after-the-answer",
        "ArtifactStore.put_bytes",
        "ArtifactIdentityConflictError",
        "into memory",
    ):
        assert phrase in section, phrase

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(compile(snippets[0], "external-agents#run-many-of-them", "exec"), namespace)

    async def scenario() -> None:
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
            task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
            enable_logging=False,
        )
        artifact_store = LocalArtifactStore(tmp_path / "artifacts")
        records: dict[str, dict[str, str]] = {}
        active_by_login: dict[str, int] = {}
        max_by_login: dict[str, int] = {}
        starts_by_login: dict[str, int] = {}
        a_first_started = asyncio.Event()
        b_started = asyncio.Event()
        cross_login_overlap = False
        archives_by_session: dict[str, bytes] = {}
        fail_save_once: set[str] = set()
        quota_reset_unix = int((datetime.now(UTC) + timedelta(hours=1)).timestamp())
        quota_reset_at = datetime.fromtimestamp(quota_reset_unix, UTC)
        stale_reset_unix = int((datetime.now(UTC) - timedelta(minutes=1)).timestamp())

        class ScriptedLoginAdapter:
            name = "scripted-cli"
            provider_name = "scripted"
            model = "scripted-model"

            def __init__(self, login: str) -> None:
                self.login = login

            async def stream(self, context: Any):
                nonlocal cross_login_overlap
                starts_by_login[self.login] = starts_by_login.get(self.login, 0) + 1
                active_by_login[self.login] = active_by_login.get(self.login, 0) + 1
                max_by_login[self.login] = max(
                    max_by_login.get(self.login, 0), active_by_login[self.login]
                )
                try:
                    if context.prompt == "quota-hit":
                        raise ExternalAgentError(
                            "Quota exhausted.",
                            codes={
                                "quota_window": "five_hour",
                                "quota_resets_at": quota_reset_unix,
                            },
                        )
                    if context.prompt == "stale-quota-hit":
                        raise ExternalAgentError(
                            "Quota exhausted with stale reset.",
                            codes={
                                "quota_window": "five_hour",
                                "quota_resets_at": stale_reset_unix,
                            },
                        )
                    if self.login == "claude-a" and not a_first_started.is_set():
                        if active_by_login.get("claude-b", 0) > 0:
                            cross_login_overlap = True
                        a_first_started.set()
                        await asyncio.wait_for(b_started.wait(), timeout=10)
                        if active_by_login.get("claude-b", 0) > 0:
                            cross_login_overlap = True
                    elif self.login == "claude-b":
                        if active_by_login.get("claude-a", 0) > 0:
                            cross_login_overlap = True
                        b_started.set()
                        await asyncio.wait_for(a_first_started.wait(), timeout=10)
                        if active_by_login.get("claude-a", 0) > 0:
                            cross_login_overlap = True
                    archives_by_session[context.session_id] = (
                        f"clean-archive:{self.login}:{context.prompt}".encode()
                    )
                    yield ExternalAgentEvent(
                        "usage", {"input_tokens": 10, "output_tokens": 5}, "u-1", self.model
                    )
                    yield ExternalAgentEvent("result", {"output": f"done:{context.prompt}"}, "r-1")
                finally:
                    active_by_login[self.login] -= 1

        async def read_archive(session_id: str) -> bytes:
            return archives_by_session[session_id]

        async def save_record(run_id: str, record: dict[str, str]) -> None:
            if run_id in fail_save_once:
                fail_save_once.remove(run_id)
                raise RuntimeError("transient database outage while saving record")
            records[run_id] = record

        try:
            # 1. Two runs on one login and one on another, with concurrency=3.
            await namespace["enqueue_run"](app, run_id="run-a1", login="claude-a", prompt="a1")
            await namespace["enqueue_run"](app, run_id="run-a2", login="claude-a", prompt="a2")
            await namespace["enqueue_run"](app, run_id="run-b1", login="claude-b", prompt="b1")

            handled = await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-1",
                    concurrency=3,
                    poll_interval_s=0.02,
                    max_tasks=6,
                ),
                timeout=15,
            )
            assert handled == 6
            assert max_by_login == {"claude-a": 1, "claude-b": 1}
            assert cross_login_overlap is True
            assert set(records) == {"run-a1", "run-a2", "run-b1"}
            for record in records.values():
                assert set(record) == {
                    "session_id",
                    "archive_artifact_id",
                    "transcript_artifact_id",
                }
                assert re.fullmatch(r"art_[0-9a-f]{32}", record["archive_artifact_id"])
                assert re.fullmatch(r"art_[0-9a-f]{32}", record["transcript_artifact_id"])

            # 2. Storing a run's output twice leaves one artifact per role.
            first_record = records["run-a1"]
            first_session = first_record["session_id"]
            second_record = await namespace["store_run_output"](
                app, artifact_store, first_session, archives_by_session[first_session]
            )
            assert second_record == first_record
            listed = await artifact_store.list(session_id=first_session)
            assert listed.total_count == 2
            assert {item.id for item in listed.artifacts} == {
                first_record["archive_artifact_id"],
                first_record["transcript_artifact_id"],
            }
            with pytest.raises(ArtifactIdentityConflictError):
                await namespace["store_run_output"](
                    app, artifact_store, first_session, b"different-archive"
                )

            # 3. Collection survives a crash after run_external_agent and recovers idempotently.
            await namespace["enqueue_run"](
                app, run_id="run-crash", login="claude-a", prompt="crash"
            )
            # Process 1 finishes cli-run and exits before cli-collect starts.
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-1",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                timeout=15,
            )
            completed_run = await app.task_store.load_task("run-crash-run-1")
            pending_collect = await app.task_store.load_task("run-crash-collect-1")
            assert completed_run is not None and completed_run.status is TaskStatus.COMPLETED
            assert pending_collect is not None and pending_collect.status is TaskStatus.PENDING

            # First collect attempt writes artifacts then fails while saving the app record.
            fail_save_once.add("run-crash")
            starts_before_collect = dict(starts_by_login)
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-2",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                timeout=15,
            )
            failed_collect = await app.task_store.load_task("run-crash-collect-1")
            assert failed_collect is not None and failed_collect.status is TaskStatus.FAILED
            assert "run-crash" not in records
            assert starts_by_login == starts_before_collect

            # Retrying collection succeeds without duplicating artifacts or restarting the CLI.
            retry_collect = await app.create_task(
                TaskCreate(type="cli-collect", input={"run_id": "run-crash"})
            )
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-2",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                timeout=15,
            )
            done_collect = await app.task_store.load_task(retry_collect.id)
            assert done_collect is not None and done_collect.status is TaskStatus.COMPLETED
            assert starts_by_login == starts_before_collect
            crash_session = records["run-crash"]["session_id"]
            assert (await artifact_store.list(session_id=crash_session)).total_count == 2

            # Re-queueing an already-finished run_id collects without starting another CLI.
            starts_before = dict(starts_by_login)
            await namespace["enqueue_run"](
                app, run_id="run-a1", login="claude-a", prompt="a1", attempt=2
            )
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-1",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=2,
                ),
                timeout=15,
            )
            assert starts_by_login == starts_before
            done_duplicate = await app.task_store.load_task("run-a1-collect-2")
            assert done_duplicate is not None and done_duplicate.status is TaskStatus.COMPLETED
            assert (await artifact_store.list(session_id=first_session)).total_count == 2

            # 4. A run ending with a future retry_at leaves one pending task for that time and key.
            await namespace["enqueue_run"](
                app, run_id="run-quota", login="claude-a", prompt="quota-hit"
            )
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-1",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                timeout=15,
            )
            failed_quota = await app.task_store.load_task("run-quota-run-1")
            skipped_collect = await app.task_store.load_task("run-quota-collect-1")
            assert failed_quota is not None and failed_quota.status is TaskStatus.FAILED
            assert (
                skipped_collect is not None
                and skipped_collect.status is TaskStatus.DEPENDENCY_SKIPPED
            )
            pending = await app.task_store.list_tasks(TaskQuery(status=TaskStatus.PENDING))
            assert len(pending) == 1
            assert pending[0].id == "run-quota-run-2"
            assert pending[0].available_at == quota_reset_at
            assert pending[0].concurrency_key == "login:claude-a"
            assert pending[0].input["run_id"] == "run-quota"
            waiting_collect = await app.task_store.load_task("run-quota-collect-2")
            assert (
                waiting_collect is not None
                and waiting_collect.status is TaskStatus.WAITING_DEPENDENCIES
            )

            # 5. A stale/past retry_at does not schedule an immediate retry loop.
            await namespace["enqueue_run"](
                app, run_id="run-stale-quota", login="claude-b", prompt="stale-quota-hit"
            )
            await asyncio.wait_for(
                namespace["run_worker"](
                    app,
                    ScriptedLoginAdapter,
                    artifact_store,
                    read_archive,
                    save_record,
                    worker_id="cli-worker-1",
                    concurrency=1,
                    poll_interval_s=0.02,
                    max_tasks=1,
                ),
                timeout=15,
            )
            failed_stale = await app.task_store.load_task("run-stale-quota-run-1")
            assert failed_stale is not None and failed_stale.status is TaskStatus.FAILED
            assert await app.task_store.load_task("run-stale-quota-run-2") is None
            pending_after_stale = await app.task_store.list_tasks(
                TaskQuery(status=TaskStatus.PENDING)
            )
            assert [task.id for task in pending_after_stale] == ["run-quota-run-2"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "body", ["x" * 40000, "\x01" * 40000, "🌍" * 40000], ids=["ascii", "escaped", "unicode"]
)
def test_handbook_guide_bounds_and_redacts_full_search_records(capsys, body):
    from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope, KnowledgeEntry
    from cayu.tools._terminal_bounds import tool_result_payload_bytes
    from cayu.vaults import SecretRedactor

    # This secret crosses the preview boundary and needs redaction before JSON
    # serialization, which would otherwise escape its quotes and backslash.
    secret = 'CANARY"\\' + "s" * 10000
    store = InMemoryKnowledgeStore(
        [KnowledgeEntry(id="large", namespace="handbook", text="shipping " + secret + body)],
        access_scope=KnowledgeAccessScope.for_namespace("handbook"),
    )
    assert main(["guide", "durable-service-tools"]) == 0
    guide = capsys.readouterr().out
    namespace = {"store": store}
    for snippet in re.findall(r"```python\n(.*?)```", guide, re.DOTALL):
        exec(compile(snippet, "durable-service-tools", "exec"), namespace)
    reader = namespace["HandbookReader"](store)
    context = ToolContext(
        session_id="guide-test", invocation_secret_redactor=lambda: SecretRedactor([secret])
    )
    result = asyncio.run(reader.run(context, {}))
    assert not result.is_error
    assert result.structured == {"truncated": True}
    assert "CANARY" not in result.content
    assert "[REDACTED_SECRET]" in result.content
    assert "...[truncated]" in result.content
    assert tool_result_payload_bytes(result) <= reader.spec.max_terminal_payload_bytes


@pytest.mark.parametrize(
    ("topic", "class_name", "field", "limit", "effects"),
    [
        ("long-running", "PayInvoice", "invoice_id", 256, "PAID"),
        ("restart-tests", "IssueRefund", "order_id", 256, "REFUNDS"),
        ("references", "LookupTool", "query", 8192, None),
    ],
)
def test_guide_echo_tools_enforce_bounds_before_effects(
    capsys, topic, class_name, field, limit, effects
):
    from jsonschema import Draft202012Validator

    from cayu.tools._terminal_bounds import tool_result_payload_bytes

    assert main(["guide", topic]) == 0
    guide = capsys.readouterr().out
    snippet = next(
        block
        for block in re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
        if f"class {class_name}" in block
    )
    namespace = {}
    exec(compile(snippet, topic, "exec"), namespace)
    tool = namespace[class_name]()
    context = ToolContext(session_id="guide-test", idempotency_key="bounded")
    oversized = {field: "x" * 70000}
    assert list(Draft202012Validator(tool.spec.input_schema).iter_errors(oversized))
    result = asyncio.run(tool.run(context, oversized))
    assert result.is_error
    if effects:
        assert not namespace[effects]
    for text in ("x" * limit, "\x01" * limit, "🌍" * limit):
        result = asyncio.run(tool.run(context, {field: text}))
        assert not result.is_error
        assert tool_result_payload_bytes(result) <= tool.spec.max_terminal_payload_bytes


def test_long_running_event_retry_example_settles_successfully(capsys):
    from cayu import CayuApp
    from cayu.tasks import TaskStatus
    from cayu.tasks.memory import InMemoryTaskStore

    assert main(["guide", "long-running"]) == 0
    guide = capsys.readouterr().out
    section = guide.split("## Event retry policy", 1)[1].split("## Time limit", 1)[0]
    snippet = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert snippet is not None
    namespace: dict[str, Any] = {}
    exec(compile(snippet.group(1), "event-retry-example", "exec"), namespace)

    async def scenario():
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        await namespace["submit_event"](
            app,
            "one",
            {"message": "hello"},
            max_attempts=2,
            deadline_seconds=30,
        )
        deliveries = []

        async def deliver(request, *, event_id):
            deliveries.append((event_id, request))
            return {"delivered": True}

        await namespace["run_event_jobs"](app, deliver, max_tasks=1)
        task = await store.load_task("delivery-event-one")
        assert task.status is TaskStatus.COMPLETED
        assert task.result == {"delivered": True}
        assert deliveries == [("one", {"message": "hello"})]

    asyncio.run(scenario())


def test_long_running_webhook_section_documents_on_timeout_leave(capsys) -> None:
    from cayu.sessions.external_waits import (
        EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE,
        ExternalWaitRegistration,
        ExternalWaitTimedOut,
    )

    assert main(["guide", "long-running#waiting-for-a-webhook"]) == 0
    section = capsys.readouterr().out
    normalized = " ".join(section.split())
    assert section.startswith("## Waiting for a webhook")
    assert 'on_timeout="leave"' in section
    assert EXTERNAL_WAIT_TIMED_OUT_EVENT_TYPE in section
    assert ExternalWaitTimedOut.__name__ in section
    assert 'outcome.kind == "timeout"' in section
    assert "hosting.waits.inspect(" in section
    assert "keeps its receipt, not its payload" in normalized
    assert "wait for the timeout event before resuming the session" in normalized
    assert "cayu guide docs/external-event-waits#leave-the-session-at-the-deadline" in section
    assert ExternalWaitRegistration.model_fields["on_timeout"].default == "continue"


def test_host_started_helpers_reference_enforces_shared_cap_and_deletes_by_label(capsys) -> None:
    from decimal import Decimal

    from cayu import CayuApp, Message, RunRequest, SessionStatus
    from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
    from cayu.evals import ScriptedModelProvider
    from cayu.providers import ModelStreamEvent
    from cayu.sessions import InMemorySessionStore, SessionQuery, run_once

    assert main(["guide", "references#host-started-helpers"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## host-started-helpers")
    normalized = " ".join(section.split())
    for phrase in (
        "does not inherit its parent's causal budget automatically",
        "causal_budget_id or task_id or session_id",
        "parent_session_id",
        "ctx.agents.run",
        "SessionClosureChildPolicy.RECURSIVE",
        "delete_sessions",
        "batch.refused",
        "batch.has_more",
    ):
        assert phrase in normalized, phrase

    for target in (
        "anatomy#what-the-application-database-should-not-copy",
        "authoring#durable-work",
        "references#subagents",
    ):
        assert main(["guide", target]) == 0, target
        assert "cayu guide references#host-started-helpers" in capsys.readouterr().out

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 3
    namespace: dict[str, Any] = {}
    for snippet in snippets:
        exec(compile(snippet, "references#host-started-helpers", "exec"), namespace)

    pricing = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="scripted",
                model="scripted-model",
                input_per_million=Decimal("1000"),
                output_per_million=Decimal("1000"),
            ),
        )
    )

    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("Parent review complete."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 1000, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Should never run."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
            ]
        )
        store = InMemorySessionStore()
        async with CayuApp(session_store=store, enable_logging=False) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="reviewer", model="scripted-model"))
            app.register_agent(AgentSpec(name="policy-check", model="scripted-model"))

            parent, helper = await namespace["review_item_with_helper"](
                app,
                job_id="job-1",
                item_id="item-1",
                item_text="Review item 1.",
                policy_excerpt="Clause 4: keep receipts.",
                cap_usd=Decimal("1.00"),
                pricing=pricing,
            )

            assert len(provider.requests) == 1
            assert parent.status is SessionStatus.INTERRUPTED
            assert parent.limit_reached == "estimated_cost"
            assert helper.status is SessionStatus.INTERRUPTED
            assert helper.limit_reached == "estimated_cost"

            parent_record = await store.load(parent.session_id)
            helper_record = await store.load(helper.session_id)
            assert parent_record is not None
            assert helper_record is not None
            assert helper_record.parent_session_id == parent.session_id
            assert helper_record.causal_budget_id == parent_record.causal_budget_id
            assert helper_record.causal_budget_id.startswith("item-")
            assert helper_record.labels == {"job": "job-1"}

            with pytest.raises(ValueError):
                await app.delete_session(parent.session_id)

            batches = await namespace["delete_job_sessions"](app, "job-1")
            assert len(batches) == 1
            assert batches[0].done is True
            assert batches[0].refused == ()
            assert batches[0].has_more is False
            assert set(batches[0].deleted) == {parent.session_id, helper.session_id}
            assert await store.load(parent.session_id) is None
            assert await store.load(helper.session_id) is None
            remaining = await store.list_sessions(SessionQuery(labels={"job": "job-1"}))
            assert remaining.sessions == []

        # When the parent completes under the cap, the helper's spend still counts against it.
        combined_provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("Parent review complete."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 900, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Policy check."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 200, "output_tokens": 0}}
                    ),
                ],
            ]
        )
        combined_store = InMemorySessionStore()
        async with CayuApp(session_store=combined_store, enable_logging=False) as app:
            app.register_provider(combined_provider, default=True)
            app.register_agent(AgentSpec(name="reviewer", model="scripted-model"))
            app.register_agent(AgentSpec(name="policy-check", model="scripted-model"))

            parent, helper = await namespace["review_item_with_helper"](
                app,
                job_id="job-2",
                item_id="item-1",
                item_text="Review item 1.",
                policy_excerpt="Clause 4: keep receipts.",
                cap_usd=Decimal("1.00"),
                pricing=pricing,
            )
            assert len(combined_provider.requests) == 2
            assert parent.status is SessionStatus.COMPLETED
            assert helper.status is SessionStatus.INTERRUPTED
            assert helper.limit_reached == "estimated_cost"

            batches = await namespace["delete_job_sessions"](app, "job-2")
            assert len(batches) == 1
            assert batches[0].done is True
            assert batches[0].closed == (helper.session_id,)
            assert set(batches[0].deleted) == {parent.session_id, helper.session_id}
            assert (
                await combined_store.list_sessions(SessionQuery(labels={"job": "job-2"}))
            ).sessions == []

        # From inside a tool, ctx.agents.run shares the parent's causal budget automatically.
        tool_provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        name="check_policy", arguments={"excerpt": "Clause 4."}
                    ),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 600, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Policy ok."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 400, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Should not dispatch past shared cap."),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
            ]
        )
        tool_store = InMemorySessionStore()
        async with CayuApp(session_store=tool_store, enable_logging=False) as app:
            app.register_provider(tool_provider, default=True)
            app.register_agent(
                AgentSpec(name="reviewer", model="scripted-model"),
                tools=[namespace["CheckPolicy"]()],
            )
            app.register_agent(AgentSpec(name="policy-check", model="scripted-model"))

            cap = BudgetLimit.usd("1.00", scope="causal", key="job-3-item-1", pricing=pricing)
            outcome = await run_once(
                app,
                RunRequest(
                    agent_name="reviewer",
                    session_id="job-3-item-1-review",
                    causal_budget_id="job-3-item-1",
                    budget_limits=(cap,),
                    labels={"job": "job-3"},
                    messages=[Message.text("user", "Review item 1.")],
                ),
            )
            assert len(tool_provider.requests) == 2
            assert outcome.status is SessionStatus.INTERRUPTED
            assert outcome.limit_reached == "estimated_cost"
            causal_sessions = await tool_store.list_sessions(
                SessionQuery(causal_budget_id="job-3-item-1")
            )
            assert {s.agent_name for s in causal_sessions.sessions} == {
                "reviewer",
                "policy-check",
            }

        # Hyphenated job/item pairs must not collide under run_once or label deletion.
        collision_provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("EU review"),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("EU policy"),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Plain review"),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
                [
                    ModelStreamEvent.text_delta("Plain policy"),
                    ModelStreamEvent.completed(
                        {"usage": {"input_tokens": 100, "output_tokens": 0}}
                    ),
                ],
            ]
        )
        collision_store = InMemorySessionStore()
        async with CayuApp(session_store=collision_store, enable_logging=False) as app:
            app.register_provider(collision_provider, default=True)
            app.register_agent(AgentSpec(name="reviewer", model="scripted-model"))
            app.register_agent(AgentSpec(name="policy-check", model="scripted-model"))

            eu_parent, eu_helper = await namespace["review_item_with_helper"](
                app,
                job_id="audit-eu",
                item_id="42",
                item_text="EU item.",
                policy_excerpt="EU clause.",
                cap_usd=Decimal("1.00"),
                pricing=pricing,
            )
            plain_parent, plain_helper = await namespace["review_item_with_helper"](
                app,
                job_id="audit",
                item_id="eu-42",
                item_text="Plain item.",
                policy_excerpt="Plain clause.",
                cap_usd=Decimal("1.00"),
                pricing=pricing,
            )

            assert len(collision_provider.requests) == 4
            assert eu_parent.final_text == "EU review"
            assert eu_helper.final_text == "EU policy"
            assert plain_parent.final_text == "Plain review"
            assert plain_helper.final_text == "Plain policy"
            assert (
                len(
                    {
                        eu_parent.session_id,
                        eu_helper.session_id,
                        plain_parent.session_id,
                        plain_helper.session_id,
                    }
                )
                == 4
            )
            eu_sessions = await collision_store.list_sessions(
                SessionQuery(labels={"job": "audit-eu"})
            )
            plain_sessions = await collision_store.list_sessions(
                SessionQuery(labels={"job": "audit"})
            )
            assert {s.id for s in eu_sessions.sessions} == {
                eu_parent.session_id,
                eu_helper.session_id,
            }
            assert {s.id for s in plain_sessions.sessions} == {
                plain_parent.session_id,
                plain_helper.session_id,
            }
            assert eu_sessions.sessions[0].causal_budget_id != (
                plain_sessions.sessions[0].causal_budget_id
            )

            deleted = await namespace["delete_job_sessions"](app, "audit-eu")
            assert len(deleted) == 1 and deleted[0].done is True
            assert (
                await collision_store.list_sessions(SessionQuery(labels={"job": "audit-eu"}))
            ).sessions == []
            still_there = await collision_store.list_sessions(SessionQuery(labels={"job": "audit"}))
            assert {s.id for s in still_there.sessions} == {
                plain_parent.session_id,
                plain_helper.session_id,
            }

    asyncio.run(scenario())


def test_lost_worker_outbox_guide_example_queues_committed_rows_only(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import contextlib
    import sqlite3

    from cayu import CayuApp
    from cayu.storage.sqlite import SQLiteTaskStore
    from cayu.tasks import TaskQuery, TaskStatus, complete_managed_task

    assert main(["guide", "lost-worker#queue-a-task-with-your-own-rows"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Queue a task with your own rows\n")
    for name in (
        'task_outbox_ddl("task_outbox", dialect="sqlite")',
        "task_outbox_row",
        "SQLiteTaskOutbox",
        "PostgresTaskOutbox",
        "run_task_outbox",
    ):
        assert name in section, name

    snippet = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert snippet is not None
    namespace: dict[str, Any] = {}
    exec(compile(snippet.group(1), "lost-worker-outbox-example", "exec"), namespace)

    path = tmp_path / "app.db"
    namespace["init_db"](path)

    committed_id = namespace["admit_invoice"](path, "inv-1")

    rolled_back_id: str | None = None
    with (
        contextlib.closing(sqlite3.connect(path)) as conn,
        pytest.raises(RuntimeError, match="abort before commit"),
        conn,
    ):
        rolled_back_id = namespace["record_invoice"](conn, "inv-2")
        raise RuntimeError("abort before commit")
    assert rolled_back_id is not None

    async def scenario() -> None:
        store = SQLiteTaskStore(path)
        app = CayuApp(task_store=store, enable_logging=False)
        stop = asyncio.Event()
        handled: list[str] = []

        async def handle_task(app: CayuApp, task: Any, worker_id: str) -> None:
            try:
                handled.append(task.id)
                await complete_managed_task(
                    app.task_store,
                    task,
                    worker_id,
                    {"invoice": task.input["invoice"]},
                )
            finally:
                stop.set()

        try:
            await asyncio.wait_for(
                namespace["run_worker_with_outbox"](
                    app, path, handle_task, worker_id="jobs-1", stop=stop
                ),
                timeout=15,
            )
            tasks = await store.list_tasks(TaskQuery())
            assert len(tasks) == 1
            [task] = tasks
            assert task.id == committed_id
            assert task.type == "review"
            assert task.restartable is True
            assert task.input == {"invoice": "inv-1"}
            assert task.status is TaskStatus.COMPLETED
            assert task.result == {"invoice": "inv-1"}
            assert await store.load_task(rolled_back_id) is None
            assert handled == [committed_id]
        finally:
            await app.aclose()

    asyncio.run(scenario())

    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM invoices ORDER BY id").fetchall() == [("inv-1",)]
        assert conn.execute("SELECT id FROM task_outbox").fetchall() == []


def test_lost_worker_webhook_job_guide_example_handles_duplicates_loss_and_cancel(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import contextlib
    import sqlite3
    from datetime import UTC, datetime, timedelta

    from cayu import AgentSpec, CayuApp
    from cayu.evals.testing import ScriptedModelProvider
    from cayu.providers.base import ModelStreamEvent
    from cayu.storage import SQLiteSessionStore, SQLiteTaskStepStore, SQLiteTaskStore
    from cayu.tasks import TaskQuery, TaskStatus, current_task_cancellation
    from cayu.tasks.outbox import SQLiteTaskOutbox, drain_task_outbox
    from cayu.webhooks import webhook_task_id

    assert main(["guide", "lost-worker#from-a-webhook-to-a-posted-result"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## From a webhook to a posted result\n")
    for expected in (
        "cayu.webhooks.webhook_task_id(provider, event_id)",
        "create_task_once",
        "restartable=True",
        "run_once",
        "steps.run(",
        "current_task_cancellation().requested",
        "execution_grace_s",
        "cayu guide long-running#waiting-for-an-outside-reply",
        "cayu guide long-running#cancel-a-whole-job",
    ):
        assert expected in section, expected
    assert "run_tool_call_once" not in section
    assert main(["guide", "long-running#waiting-for-an-outside-reply"]) == 0
    assert capsys.readouterr().out.startswith("## Waiting for an outside reply\n")
    assert main(["guide", "long-running#cancel-a-whole-job"]) == 0
    assert capsys.readouterr().out.startswith("## Cancel a whole job\n")

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(compile(snippets[0], "lost-worker-webhook-job-example", "exec"), namespace)

    # Key encoding must not collide across hyphens, colons or run_once attempt suffixes.
    item_key = namespace["_item_key"]
    assert item_key("a-b", "c") != item_key("a", "b-c")
    assert item_key("a:b", "c") != item_key("a", "b:c")
    assert item_key("task-1", "item-1~attempt-2") != item_key("task-1", "item-1")

    class FakeReceiver:
        def __init__(self) -> None:
            self.accepted: dict[str, dict[str, str]] = {}
            self.requests = 0

        async def post(self, item_id: str, result: str, *, idempotency_key: str) -> dict[str, str]:
            self.requests += 1
            return self.accepted.setdefault(
                idempotency_key, {"item_id": item_id, "result": result, "key": idempotency_key}
            )

    def make_app(
        db_path: Path,
        responses: list[list[ModelStreamEvent]],
        *,
        clock: Any = None,
        step_store: Any = None,
    ) -> tuple[CayuApp, ScriptedModelProvider]:
        provider = ScriptedModelProvider(responses)
        app = CayuApp(
            session_store=SQLiteSessionStore(db_path),
            task_store=SQLiteTaskStore(db_path, clock=clock, ownership_clock=clock),
            task_step_store=step_store or SQLiteTaskStepStore(db_path),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="reviewer", model="scripted"))
        return app, provider

    async def wait_for_status(
        store: SQLiteTaskStore, task_id: str, target: TaskStatus, stop: asyncio.Event
    ) -> Any:
        try:
            async with asyncio.timeout(15):
                while True:
                    loaded = await store.load_task(task_id)
                    if loaded is not None and loaded.status is target:
                        return loaded
                    await asyncio.sleep(0.02)
        finally:
            stop.set()

    items = [("item-1:a", "Review item 1."), ("item-2~attempt-2", "Review item 2.")]

    # 1. Repeated webhook: admitted twice before drain and once after -> one task, one result/item.
    async def case_repeated_webhook() -> None:
        db = tmp_path / "repeated.db"
        namespace["init_job_db"](db)
        task_id, admitted = namespace["admit_webhook_job"](db, "forge", "evt-1", "job-1", items)
        assert admitted is True
        assert task_id == webhook_task_id("forge", "evt-1")
        dup_id, dup_admitted = namespace["admit_webhook_job"](
            db, "forge", "evt-1", "job-duplicate", [("other", "Should not be written.")]
        )
        assert (dup_id, dup_admitted) == (task_id, False)

        receiver = FakeReceiver()
        app, provider = make_app(
            db,
            [
                [ModelStreamEvent.text_delta("ok-1"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("ok-2"), ModelStreamEvent.completed()],
            ],
        )
        stop = asyncio.Event()
        try:
            worker = asyncio.create_task(
                namespace["run_job_worker"](
                    app,
                    db,
                    receiver.post,
                    worker_id="worker-1",
                    reconcile_abandoned_after_s=1,
                    execution_grace_s=2,
                    stop=stop,
                    poll_interval_s=0.02,
                )
            )
            task = await wait_for_status(app.task_store, task_id, TaskStatus.COMPLETED, stop)
            await asyncio.wait_for(worker, 15)
            assert len(await app.task_store.list_tasks(TaskQuery())) == 1
            assert task.restartable is True
            assert len(receiver.accepted) == 2 and receiver.requests == 2
            assert {r["item_id"]: r["result"] for r in receiver.accepted.values()} == {
                "item-1:a": "ok-1",
                "item-2~attempt-2": "ok-2",
            }
            assert len(provider.requests) == 2
            late_id, late_admitted = namespace["admit_webhook_job"](
                db, "forge", "evt-1", "job-late", items
            )
            assert (late_id, late_admitted) == (task_id, False)
            with contextlib.closing(sqlite3.connect(db)) as conn:
                assert conn.execute("SELECT id FROM jobs").fetchall() == [("job-1",)]
                assert conn.execute("SELECT id FROM task_outbox").fetchall() == []
            # When run_task_worker returns without stop set, run_job_worker stops the outbox too.
            await asyncio.wait_for(
                namespace["run_job_worker"](
                    app,
                    db,
                    receiver.post,
                    worker_id="worker-bounded",
                    stop=None,
                    max_tasks=0,
                ),
                5,
            )
        finally:
            await app.aclose()

    asyncio.run(case_repeated_webhook())

    # 2. Worker lost before the first item: restarted worker completes the job once.
    async def case_lost_before_first_item() -> None:
        db = tmp_path / "lost_before.db"
        namespace["init_job_db"](db)
        task_id, admitted = namespace["admit_webhook_job"](db, "forge", "evt-2", "job-2", items)
        assert admitted is True

        now = [datetime(2026, 1, 1, tzinfo=UTC)]

        def clock() -> datetime:
            return now[0]

        receiver = FakeReceiver()
        first_store = SQLiteTaskStore(db, clock=clock, ownership_clock=clock)
        try:
            await drain_task_outbox(first_store, SQLiteTaskOutbox(db))
            claimed = await first_store.claim_task(
                "worker-lost", TaskQuery(type="webhook-job"), lease_seconds=5
            )
            assert claimed is not None and claimed.id == task_id
            assert claimed.lease_expires_at is not None
            await first_store.mark_claimed_task_execution_started(
                claimed.id, "worker-lost", claimed.lease_expires_at
            )
        finally:
            await first_store.close()

        # Worker-lost is gone and its lease expired past single-worker reconciliation delay.
        now[0] += timedelta(seconds=30)
        app, provider = make_app(
            db,
            [
                [ModelStreamEvent.text_delta("ok-1"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("ok-2"), ModelStreamEvent.completed()],
            ],
            clock=clock,
        )
        stop = asyncio.Event()
        try:
            worker = asyncio.create_task(
                namespace["run_job_worker"](
                    app,
                    db,
                    receiver.post,
                    worker_id="worker-2",
                    reconcile_abandoned_after_s=1,
                    execution_grace_s=2,
                    stop=stop,
                    poll_interval_s=0.02,
                    reclaim_every_s=0.02,
                )
            )
            task = await wait_for_status(app.task_store, task_id, TaskStatus.COMPLETED, stop)
            await asyncio.wait_for(worker, 15)
            assert len(await app.task_store.list_tasks(TaskQuery())) == 1
            assert task.restart_count == 1
            assert len(receiver.accepted) == 2 and receiver.requests == 2
            assert {r["item_id"]: r["result"] for r in receiver.accepted.values()} == {
                "item-1:a": "ok-1",
                "item-2~attempt-2": "ok-2",
            }
            assert len(provider.requests) == 2
        finally:
            await app.aclose()

    asyncio.run(case_lost_before_first_item())

    # 3. Worker lost after receiver accepted item 1 and before the step was saved.
    async def case_lost_after_post_before_step_save() -> None:
        class SimulatedWorkerCrash(BaseException):
            pass

        class CrashOnFirstSaveStepStore(SQLiteTaskStepStore):
            def __init__(self, path: Path) -> None:
                super().__init__(path)
                self.crashed = False

            async def save_step(self, task_id: str, step: str, result: Any) -> Any:
                if not self.crashed:
                    self.crashed = True
                    raise SimulatedWorkerCrash("worker died after post, before save_step")
                return await super().save_step(task_id, step, result)

        db = tmp_path / "lost_after_post.db"
        namespace["init_job_db"](db)
        task_id, admitted = namespace["admit_webhook_job"](db, "forge", "evt-3", "job-3", items)
        assert admitted is True

        now = [datetime(2026, 1, 1, tzinfo=UTC)]

        def clock() -> datetime:
            return now[0]

        receiver = FakeReceiver()

        crashing_steps = CrashOnFirstSaveStepStore(db)
        app1, provider1 = make_app(
            db,
            [[ModelStreamEvent.text_delta("ok-1"), ModelStreamEvent.completed()]],
            clock=clock,
            step_store=crashing_steps,
        )
        try:
            await drain_task_outbox(app1.task_store, SQLiteTaskOutbox(db))
            claimed = await app1.task_store.claim_task(
                "worker-1", TaskQuery(type="webhook-job"), lease_seconds=5
            )
            assert claimed is not None and claimed.lease_expires_at is not None
            await app1.task_store.mark_claimed_task_execution_started(
                claimed.id, "worker-1", claimed.lease_expires_at
            )
            handler = namespace["make_job_handler"](db, receiver.post)
            with pytest.raises(SimulatedWorkerCrash):
                await handler(app1, claimed, "worker-1")
            assert len(receiver.accepted) == 1 and receiver.requests == 1
            assert await crashing_steps.list_steps(task_id) == []
            assert len(provider1.requests) == 1
        finally:
            await app1.aclose()

        # Fresh worker on the same durable stores after lease expiry.
        now[0] += timedelta(seconds=30)
        app2, provider2 = make_app(
            db,
            [[ModelStreamEvent.text_delta("ok-2"), ModelStreamEvent.completed()]],
            clock=clock,
        )
        stop = asyncio.Event()
        try:
            worker = asyncio.create_task(
                namespace["run_job_worker"](
                    app2,
                    db,
                    receiver.post,
                    worker_id="worker-2",
                    reconcile_abandoned_after_s=1,
                    execution_grace_s=2,
                    stop=stop,
                    poll_interval_s=0.02,
                    reclaim_every_s=0.02,
                )
            )
            task = await wait_for_status(app2.task_store, task_id, TaskStatus.COMPLETED, stop)
            await asyncio.wait_for(worker, 15)
            assert len(await app2.task_store.list_tasks(TaskQuery())) == 1
            assert task.restart_count == 1
            # Receiver deduplicated item 1's repeat (3 HTTP calls -> 2 accepted results).
            assert receiver.requests == 3
            assert len(receiver.accepted) == 2
            assert {r["item_id"]: r["result"] for r in receiver.accepted.values()} == {
                "item-1:a": "ok-1",
                "item-2~attempt-2": "ok-2",
            }
            # Item 1's completed session was reused by run_once; worker 2 called the model once.
            assert len(provider2.requests) == 1
        finally:
            await app2.aclose()

    asyncio.run(case_lost_after_post_before_step_save())

    # 4. Cancelling during the first post: that post finishes, and no other item starts.
    async def case_cancel_during_first_post() -> None:
        db = tmp_path / "cancel_in_flight.db"
        namespace["init_job_db"](db)
        task_id, admitted = namespace["admit_webhook_job"](db, "forge", "evt-4", "job-4", items)
        assert admitted is True

        receiver = FakeReceiver()
        first_post_entered = asyncio.Event()
        allow_first_post_finish = asyncio.Event()
        captured_signal: list[Any] = []

        async def blocking_first_post(
            item_id: str, result: str, *, idempotency_key: str
        ) -> dict[str, str]:
            if item_id == items[0][0]:
                captured_signal.append(current_task_cancellation())
                first_post_entered.set()
                await allow_first_post_finish.wait()
            return await receiver.post(item_id, result, idempotency_key=idempotency_key)

        app, provider = make_app(
            db,
            [
                [ModelStreamEvent.text_delta("ok-1"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("ok-2"), ModelStreamEvent.completed()],
            ],
        )
        stop = asyncio.Event()
        cancel_error = {"code": "operator", "message": "stop remaining items"}
        try:
            worker = asyncio.create_task(
                namespace["run_job_worker"](
                    app,
                    db,
                    blocking_first_post,
                    worker_id="worker-1",
                    reconcile_abandoned_after_s=120,
                    execution_grace_s=5,
                    stop=stop,
                    lease_seconds=3,
                    poll_interval_s=0.02,
                )
            )
            await asyncio.wait_for(first_post_entered.wait(), 10)
            await app.task_store.cancel_task(task_id, cancel_error)
            assert len(captured_signal) == 1 and captured_signal[0] is not None
            await asyncio.wait_for(captured_signal[0].wait(), 10)
            allow_first_post_finish.set()

            task = await wait_for_status(app.task_store, task_id, TaskStatus.CANCELLED, stop)
            await asyncio.wait_for(worker, 15)
            assert len(await app.task_store.list_tasks(TaskQuery())) == 1
            assert task.error == cancel_error
            assert len(receiver.accepted) == 1 and receiver.requests == 1
            assert {r["item_id"]: r["result"] for r in receiver.accepted.values()} == {
                "item-1:a": "ok-1"
            }
            # Item 2 never started: only one model call and only item 1's session/step exist.
            assert len(provider.requests) == 1
            assert await app.session_store.load(f"review-{item_key(task_id, items[0][0])}")
            assert await app.session_store.load(f"review-{item_key(task_id, items[1][0])}") is None
            saved_steps = await app.task_step_store.list_steps(task_id)
            assert [step.step for step in saved_steps] == [f"post:{item_key(task_id, items[0][0])}"]
        finally:
            await app.aclose()

    asyncio.run(case_cancel_during_first_post())


def test_lost_worker_and_structured_output_guides_read_finished_verdicts_without_run_once(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from cayu import CayuApp, Message, ResumeRequest, run_to_completion
    from cayu.evals import ScriptedModelProvider, scripted_structured_output
    from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
    from cayu.runtime.execution_profiles import (
        ExecutionProfileAdoptionIntent,
        ExecutionProfileAuthorityDecision,
        ExecutionProfilePolicy,
        ExecutionProfilePolicyAction,
        ExecutionProfilePolicyRequest,
        ExecutionProfilePolicyResult,
    )
    from cayu.storage import SQLiteSessionStore

    assert main(["guide", "lost-worker#reuse-finished-sessions-with-runonce"]) == 0
    run_once_section = capsys.readouterr().out
    assert run_once_section.startswith("## Reuse finished sessions with `run_once`\n")
    assert "check_argument" in run_once_section
    assert "cayu guide structured-output#add-a-check-a-schema-cant-express" in run_once_section

    assert main(["guide", "structured-output#add-a-check-a-schema-cant-express"]) == 0
    assert capsys.readouterr().out.startswith("## Add a check a schema can't express\n")

    assert main(["guide", "lost-worker#read-the-answer-again-later"]) == 0
    read_again_section = capsys.readouterr().out
    assert read_again_section.startswith("### Read the answer again later\n")
    for expected in ("outcome.session_id", "outcome.ok", "KeyError", "pruned"):
        assert expected in read_again_section, expected

    run_once_snippets = re.findall(r"```python\n(.*?)```", run_once_section, re.DOTALL)
    read_again_snippets = re.findall(r"```python\n(.*?)```", read_again_section, re.DOTALL)
    assert len(run_once_snippets) == 2
    assert len(read_again_snippets) == 1
    assert run_once_snippets[1] == read_again_snippets[0]
    assert all("run_tool_call_once" not in block for block in run_once_snippets)

    assert main(["guide", "structured-output"]) == 0
    structured_guide = capsys.readouterr().out
    assert "cayu guide lost-worker#read-the-answer-again-later" in structured_guide
    structured_snippets = re.findall(r"```python\n(.*?)```", structured_guide, re.DOTALL)
    stored_verdict_snippet = structured_snippets[-1]
    assert "async def stored_verdict(" in stored_verdict_snippet

    namespace: dict[str, Any] = {}
    for block in run_once_snippets:
        exec(compile(block, "lost-worker-read-again", "exec"), namespace)
    structured_namespace: dict[str, Any] = {}
    exec(
        compile(stored_verdict_snippet, "structured-output-stored-verdict", "exec"),
        structured_namespace,
    )

    class RefusingProvider(ModelProvider):
        name = "refusing"

        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, request: ModelRequest):
            self.calls += 1
            raise AssertionError(f"provider must not be called: {request.model}")
            yield  # pragma: no cover

    running_entered = asyncio.Event()
    release_running = asyncio.Event()

    class JudgeProvider(ScriptedModelProvider):
        def __init__(self, batches: list[list[ModelStreamEvent]]) -> None:
            super().__init__(batches)
            self._call_index = 0

        async def stream(self, request: ModelRequest):
            call_index = self._call_index
            self._call_index += 1
            if call_index == 0:
                # Attempt 1 fails so run_once advances to ~attempt-2.
                raise RuntimeError("transient outage on attempt 1")
            if call_index == 8:
                # Hold this judge run open so the reader sees a running session.
                running_entered.set()
                await release_running.wait()
            async for event in super().stream(request):
                yield event

    db_path = tmp_path / "verdicts.db"
    task = SimpleNamespace(id="task-1")
    source_1 = "Refunds require manager sign-off within 14 days."
    source_2 = "Draft notes are excluded from release checks."
    source_3 = "Audit logs stay immutable after export."
    source_resumed = "Stored verdict before a plain follow-up turn."
    source_deleted = "Removed session after audit retention."
    source_running = "In-flight session still waiting on the model."

    async def scenario() -> None:
        provider = JudgeProvider(
            [
                # call 1 (finding 1, attempt 2, step 1): quote check refuses fabricated quote.
                list(
                    scripted_structured_output(
                        {"verdict": "confirmed", "quote": "not in the source"}
                    )
                ),
                # call 2 (finding 1, attempt 2, step 2): repaired with verbatim quote.
                list(
                    scripted_structured_output(
                        {"verdict": "confirmed", "quote": "manager sign-off within 14 days"}
                    )
                ),
                # call 3 (finding 2): rejected with verbatim quote.
                list(
                    scripted_structured_output(
                        {"verdict": "rejected", "quote": "excluded from release checks"}
                    )
                ),
                # call 4 (finding 3): confirmed with verbatim quote.
                list(
                    scripted_structured_output(
                        {"verdict": "confirmed", "quote": "immutable after export"}
                    )
                ),
                # call 5 (finding resumed, turn 1): validated structured verdict.
                list(
                    scripted_structured_output({"verdict": "confirmed", "quote": "Stored verdict"})
                ),
                # call 6 (finding resumed, turn 2 without structured output): plain text only.
                [
                    ModelStreamEvent.text_delta("Plain follow-up note."),
                    ModelStreamEvent.completed(),
                ],
                # call 7 (finding deleted): validated verdict, then deleted.
                list(
                    scripted_structured_output({"verdict": "rejected", "quote": "Removed session"})
                ),
                # call 8 (finding running): blocked until reader checks it.
                list(
                    scripted_structured_output(
                        {"verdict": "confirmed", "quote": "In-flight session"}
                    )
                ),
            ]
        )

        class AdoptExplicitRequests(ExecutionProfilePolicy):
            @property
            def identity(self) -> str:
                return "tests:guide:adopt-explicit-requests:v1"

            async def decide(
                self, request: ExecutionProfilePolicyRequest
            ) -> ExecutionProfilePolicyResult:
                if request.intent is None:
                    return ExecutionProfilePolicyResult(
                        action=ExecutionProfilePolicyAction.REJECT,
                        reason="Adoption requires an explicit intent.",
                    )
                return ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.ADOPT,
                    reason=request.intent.reason,
                    authority_decision=(
                        ExecutionProfileAuthorityDecision.AUTHORIZED
                        if request.authority_review_required
                        else ExecutionProfileAuthorityDecision.NOT_REQUIRED
                    ),
                )

        writer_app = CayuApp(
            session_store=SQLiteSessionStore(db_path),
            execution_profile_policy=AdoptExplicitRequests(),
            enable_logging=False,
        )
        writer_app.register_provider(provider, default=True)
        writer_app.register_agent(AgentSpec(name="judge", model="scripted-model"))
        namespace["register_judge_check"](writer_app)

        reader_provider = RefusingProvider()
        reader_app = CayuApp(session_store=SQLiteSessionStore(db_path), enable_logging=False)
        reader_app.register_provider(reader_provider, default=True)
        reader_app.register_agent(AgentSpec(name="judge", model="refused-model"))

        running_task: asyncio.Task[Any] | None = None
        try:
            outcome_1 = await namespace["judge_finding"](writer_app, task, "f-1", source_1)
            assert outcome_1.session_id == "task-1-f-1-judge~attempt-2"
            assert outcome_1.structured_output is not None
            assert outcome_1.structured_output.attempt == 2

            outcome_2 = await namespace["judge_finding"](writer_app, task, "f-2", source_2)
            outcome_3 = await namespace["judge_finding"](writer_app, task, "f-3", source_3)

            resumed_initial = await namespace["judge_finding"](
                writer_app, task, "f-resumed", source_resumed
            )
            resumed_plain = await run_to_completion(
                writer_app,
                ResumeRequest(
                    session_id=resumed_initial.session_id,
                    messages=[Message.text("user", "Add a plain follow-up note.")],
                    structured_output=None,
                    profile_adoption=ExecutionProfileAdoptionIntent(
                        idempotency_key="drop-structured-output",
                        reason="Allow a plain follow-up turn without structured output.",
                        requested_by=ResolutionActor(
                            subject="operator", source=ResolutionActorSource.REQUEST
                        ),
                    ),
                ),
            )
            assert resumed_plain.ok
            assert resumed_plain.structured_output is None

            deleted_outcome = await namespace["judge_finding"](
                writer_app, task, "f-deleted", source_deleted
            )
            await writer_app.delete_session(deleted_outcome.session_id)

            running_task = asyncio.create_task(
                namespace["judge_finding"](writer_app, task, "f-running", source_running)
            )
            await asyncio.wait_for(running_entered.wait(), timeout=10)
            running_session_id = "task-1-f-running-judge"

            # Failed attempt 1 gives None; attempt 2's session_id returns the validated verdict.
            assert await namespace["stored_verdict"](reader_app, "task-1-f-1-judge") is None
            expected_first = {
                "verdict": "confirmed",
                "quote": "manager sign-off within 14 days",
            }
            assert (
                await namespace["stored_verdict"](reader_app, outcome_1.session_id)
                == expected_first
            )
            assert (
                await structured_namespace["stored_verdict"](reader_app, outcome_1.session_id)
                == expected_first
            )

            # Resumed without structured output and still-running sessions both give None.
            assert await namespace["stored_verdict"](reader_app, resumed_plain.session_id) is None
            assert await namespace["stored_verdict"](reader_app, running_session_id) is None

            # Counting verdicts over finished, resumed, running, and failed sessions skips Nones.
            counts = await namespace["count_verdicts"](
                reader_app,
                [
                    outcome_1.session_id,
                    outcome_2.session_id,
                    outcome_3.session_id,
                    resumed_plain.session_id,
                    running_session_id,
                    "task-1-f-1-judge",
                ],
            )
            assert counts == {"confirmed": 2, "rejected": 1}

            # A deleted session raises KeyError from load_events.
            with pytest.raises(KeyError):
                await namespace["stored_verdict"](reader_app, deleted_outcome.session_id)

            assert reader_provider.calls == 0

            release_running.set()
            running_done = await asyncio.wait_for(running_task, timeout=10)
            running_task = None
            assert await namespace["stored_verdict"](reader_app, running_done.session_id) == {
                "verdict": "confirmed",
                "quote": "In-flight session",
            }
            assert reader_provider.calls == 0
        finally:
            release_running.set()
            if running_task is not None:
                await asyncio.gather(running_task, return_exceptions=True)
            await reader_app.aclose()
            await writer_app.aclose()

    asyncio.run(scenario())


def test_lost_worker_and_anatomy_guides_keep_step_claims_readable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["guide", "lost-worker#putting-it-together"]) == 0
    closing = capsys.readouterr().out
    assert closing.startswith("## Putting it together\n")
    closing_blocks = re.findall(r"```python\n(.*?)```", closing, re.DOTALL)
    assert len(closing_blocks) == 1
    assert "steps.clear()" not in closing_blocks[0]

    assert main(["guide", "lost-worker#save-other-steps-with-tasksteps"]) == 0
    save_steps = " ".join(capsys.readouterr().out.split())
    assert "`steps.clear()` removes every saved result and claim under that id." in save_steps
    assert "while a page or another task still reads those steps" in save_steps
    assert "`app.delete_task(task_id)` removes a task's steps with it" in save_steps
    assert "under an id that isn't a task's id stay until `steps.clear()`" in save_steps

    assert main(["guide", "anatomy#what-the-application-database-should-not-copy"]) == 0
    anatomy_table = capsys.readouterr().out
    delivery_rows = [
        line for line in anatomy_table.splitlines() if line.startswith("| Delivery state")
    ]
    assert len(delivery_rows) == 1
    assert "`steps.load(name)`" in delivery_rows[0]
    assert "`steps.claim(name)`" in delivery_rows[0]

    root = Path(__file__).resolve().parents[2]
    triggering = (root / "docs/triggering-runs.md").read_text(encoding="utf-8")
    saved_section = triggering.split("### Saved step results", 1)[1].split("\n### ", 1)[0]
    saved_blocks = re.findall(r"```python\n(.*?)```", saved_section, re.DOTALL)
    assert len(saved_blocks) == 1
    assert "steps.clear()" not in saved_blocks[0]
    saved_normalized = " ".join(saved_section.split())
    assert "`steps.clear()` removes every saved result and claim under that id" in saved_normalized
    assert "`app.delete_task(task_id)` removes a task's steps with it" in saved_normalized


def test_create_task_once_repeat_return_is_documented_and_example_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cayu import CayuApp
    from cayu.tasks import InMemoryTaskStore, TaskQuery, complete_managed_task

    assert main(["guide", "authoring#durable-work"]) == 0
    authoring = capsys.readouterr().out
    assert "```" not in authoring
    authoring_text = " ".join(authoring.split())
    assert "create_task_once" in authoring_text
    assert "returns the task the key already has, with its current status" in authoring_text
    assert "unless that task failed, was cancelled or was skipped with attempts left" in (
        authoring_text
    )
    assert "racing callers need no handling of their own" in authoring_text
    assert "cayu guide lost-worker#restart-the-task-after-the-worker-is-lost" in authoring_text

    assert main(["guide", "long-running#event-retry-policy"]) == 0
    long_running = " ".join(capsys.readouterr().out.split())
    assert "`create_task` raises `TaskEventAlreadyCompleted`" in long_running
    assert (
        "For a key managed only through `create_task_once`, "
        "`create_task_once` returns the completed task instead" in long_running
    )
    assert "returns the latest admitted task" in long_running

    assert main(["guide", "lost-worker#restart-the-task-after-the-worker-is-lost"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("## Restart the task after the worker is lost\n")
    section_text = " ".join(section.split())
    assert "failed, was cancelled or was skipped" in section_text
    assert "default `attempts=1`" in section_text
    assert "When `queued.created` is false and `queued.task` is not `None`" in section_text
    assert "`queued.task.input`" in section_text
    assert "before calling `create_task_once`" in section_text

    snippets = [
        block
        for block in re.findall(r"```python\n(.*?)```", section, re.DOTALL)
        if "create_task_once" in block
    ]
    assert len(snippets) == 1
    assert "run_tool_call_once" not in snippets[0]
    namespace: dict[str, Any] = {}
    exec(compile(snippets[0], "lost-worker-create-task-once-example", "exec"), namespace)
    handle_webhook = namespace["handle_webhook"]

    async def scenario() -> None:
        store = InMemoryTaskStore()
        app = CayuApp(task_store=store, enable_logging=False)
        payload = {"batch": "2026-12-29"}

        first = await handle_webhook(store, "evt-1", payload)
        assert first["created"] is True
        assert first["status"] == "pending"
        assert first["task_id"] is not None
        assert first["result"] is None
        assert len(await store.list_tasks(TaskQuery())) == 1

        queued_repeat = await handle_webhook(store, "evt-1", payload)
        assert queued_repeat == {
            "task_id": first["task_id"],
            "status": "pending",
            "created": False,
            "result": None,
        }
        assert len(await store.list_tasks(TaskQuery())) == 1

        claimed = await store.claim_task("worker-1", TaskQuery(type="batch"))
        assert claimed is not None and claimed.id == first["task_id"]
        await complete_managed_task(store, claimed, "worker-1", {"processed": 2})

        completed_repeat = await handle_webhook(store, "evt-1", payload)
        assert completed_repeat == {
            "task_id": first["task_id"],
            "status": "completed",
            "created": False,
            "result": {"processed": 2},
        }
        assert len(await store.list_tasks(TaskQuery())) == 1

        await app.delete_task(first["task_id"])

        deleted_repeat = await handle_webhook(store, "evt-1", payload)
        assert deleted_repeat == {
            "task_id": None,
            "status": "deleted",
            "created": False,
        }
        assert await store.list_tasks(TaskQuery()) == []
        key_state = await store.load_task_retry_key("webhook:evt-1")
        assert key_state is not None and key_state.attempts == 1

    asyncio.run(scenario())


def test_long_running_weekly_report_and_slack_post_once_guides(capsys) -> None:
    from datetime import UTC, datetime, timedelta

    from cayu import CayuApp
    from cayu.connectors.slack.testing import FakeSlack
    from cayu.tasks import (
        InMemoryTaskStepStore,
        InMemoryTaskStore,
        TaskCreate,
        TaskQuery,
        TaskRecurrence,
        TaskSeries,
        TaskStatus,
        TaskStepUnresolved,
        reconcile_abandoned_tasks,
        run_task_worker,
        series_task_handler,
        task_steps,
    )

    # 1. durable-service-tools#post-to-slack-once resolves and runs against FakeSlack.
    assert main(["guide", "durable-service-tools#post-to-slack-once"]) == 0
    slack_section = capsys.readouterr().out
    assert slack_section.startswith("## Post to Slack once")
    assert "post_once" in slack_section
    assert "find_post" in slack_section
    slack_snippets = re.findall(r"```python\n(.*?)```", slack_section, re.DOTALL)
    assert len(slack_snippets) == 1
    slack_ns: dict[str, Any] = {}
    exec(compile(slack_snippets[0], "durable-service-tools#post-to-slack-once", "exec"), slack_ns)

    async def case_durable_service_slack_post_once() -> None:
        fake = FakeSlack()
        channel = fake.add_channel("digests")
        alerts = fake.add_channel("alerts")
        step_store = InMemoryTaskStepStore()
        steps = task_steps(step_store, "digest-2026-12-21")
        ts1 = await slack_ns["post_slack_digest"](
            fake.client(), steps, channel.id, "2026-12-21", "Daily digest"
        )
        ts2 = await slack_ns["post_slack_digest"](
            fake.client(), steps, channel.id, "2026-12-21", "Daily digest"
        )
        assert ts1 == ts2 == fake.posts[0].ts
        # A second channel or day on the same steps object uses its own step key and still posts.
        ts_other_channel = await slack_ns["post_slack_digest"](
            fake.client(), steps, alerts.id, "2026-12-21", "Daily digest"
        )
        ts_next_day = await slack_ns["post_slack_digest"](
            fake.client(), steps, channel.id, "2026-12-22", "Next day digest"
        )
        assert ts_other_channel == fake.posts[1].ts and ts_other_channel != ts1
        assert ts_next_day == fake.posts[2].ts
        assert len(fake.posts) == 3
        assert not fake.unanswered

    asyncio.run(case_durable_service_slack_post_once())

    # 2. long-running#send-a-scheduled-report-once runs end-to-end against FakeSlack.
    assert main(["guide", "long-running#send-a-scheduled-report-once"]) == 0
    report_section = capsys.readouterr().out
    assert report_section.startswith("## Send a scheduled report once")
    assert "cayu guide durable-service-tools#post-to-slack-once" in report_section
    assert "cayu guide durable-service-tools#write-to-github-once" in report_section
    assert "cayu guide lost-worker#claim-an-effect-with-act_once" in report_section
    assert "propose_tool_call_once" in report_section
    report_snippets = re.findall(r"```python\n(.*?)```", report_section, re.DOTALL)
    assert len(report_snippets) == 2
    ns: dict[str, Any] = {}
    for snippet in report_snippets:
        exec(compile(snippet, "long-running#send-a-scheduled-report-once", "exec"), ns)

    # 2a. Worker lost after Slack accepted the post and before act_once saved the step result.
    async def case_lost_worker_after_slack_post() -> None:
        class SimulatedWorkerCrash(BaseException):
            pass

        class CrashBeforeSlackStepSave(InMemoryTaskStepStore):
            def __init__(self, target_step: str) -> None:
                super().__init__()
                self.target_step = target_step
                self.crashed = False

            async def save_step(self, task_id: str, step: str, result: Any) -> Any:
                if step == self.target_step and not self.crashed:
                    self.crashed = True
                    raise SimulatedWorkerCrash("worker lost after Slack post")
                return await super().save_step(task_id, step, result)

        fake = FakeSlack()
        channel = fake.add_channel("reports")
        # Monday 2026-12-21 09:00 America/New_York == 14:00 UTC (ISO week 2026-W52).
        now = [datetime(2026, 12, 21, 14, 0, tzinfo=UTC)]
        task_store = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        step_store = CrashBeforeSlackStepSave(f"slack:{channel.id}")
        app = CayuApp(task_store=task_store, task_step_store=step_store, enable_logging=False)
        build_calls = 0

        async def build_report(week: str) -> str:
            nonlocal build_calls
            build_calls += 1
            return f"Weekly report for {week}"

        handler = ns["make_weekly_report_handler"](fake.client(), build_report)
        wrapped = series_task_handler(app.task_store, handler)
        try:
            saved = await app.task_store.save_task_series(
                ns["weekly_report_series"](channel.id, start_at=now[0])
            )
            assert saved.next_task_id is not None
            claimed = await app.task_store.claim_task(
                "worker-1", TaskQuery(type="weekly-report"), lease_seconds=5
            )
            assert claimed is not None and claimed.id == saved.next_task_id
            assert claimed.lease_expires_at is not None
            await app.task_store.mark_claimed_task_execution_started(
                claimed.id, "worker-1", claimed.lease_expires_at
            )
            with pytest.raises(SimulatedWorkerCrash):
                await wrapped(app, claimed, "worker-1")

            # Slack received the post, the claim is stored, and the step result is not saved yet.
            assert len(fake.posts) == 1
            steps = task_steps(step_store, "weekly-report-2026-W52")
            assert await steps.claim(f"slack:{channel.id}") is not None
            assert await steps.load(f"slack:{channel.id}") is None

            # Lease expires, expired claims are fenced, and a replacement worker restarts the task.
            now[0] += timedelta(seconds=30)
            await app.task_store.reclaim_expired()
            restarted = await reconcile_abandoned_tasks(
                app.task_store,
                live_worker_ids=set(),
                validator_id="test.registry",
                validator_version="1",
                settlement="restart",
            )
            assert [task.id for task in restarted] == [claimed.id]
            await run_task_worker(
                app,
                app.task_store,
                wrapped,
                worker_id="worker-2",
                query=TaskQuery(type="weekly-report"),
                max_tasks=1,
            )
            finished = await app.task_store.load_task(claimed.id)
            assert finished is not None
            assert finished.status is TaskStatus.COMPLETED
            assert finished.restart_count == 1
            assert finished.result == {
                "week": "2026-W52",
                "channel_id": channel.id,
                "ts": fake.posts[0].ts,
            }
            # find_post reconciled the claim without posting a second message.
            assert len(fake.posts) == 1
            post_calls = [call for call in fake.requests if call.api_method == "chat.postMessage"]
            assert len(post_calls) == 1
            assert build_calls == 1
            assert not fake.unanswered

            # When Slack doesn't show a claimed post, the probe raises LookupError -> TaskStepUnresolved.
            other_channel = fake.add_channel("reports-empty")
            unposted_task = await app.create_task(
                TaskCreate(
                    type="weekly-report",
                    concurrency_key="weekly-report",
                    restartable=True,
                    input={"channel_id": other_channel.id},
                )
            )
            unposted_week = ns["report_week"](unposted_task)
            unresolved_steps = task_steps(step_store, f"weekly-report-{unposted_week}")
            await unresolved_steps.begin(f"slack:{other_channel.id}")
            with pytest.raises(TaskStepUnresolved) as exc_info:
                await handler(app, unposted_task, "worker-2")
            assert isinstance(exc_info.value.__cause__, LookupError)
            assert len(fake.posts) == 1
            assert not fake.unanswered
        finally:
            await app.aclose()

    asyncio.run(case_lost_worker_after_slack_post())

    # 2b. Scheduled run and "run now" in the same week share concurrency_key and post once.
    async def case_scheduled_and_run_now_same_week() -> None:
        from zoneinfo import ZoneInfo

        fake = FakeSlack()
        channel = fake.add_channel("reports")
        ny = ZoneInfo("America/New_York")
        now = [datetime.now(UTC)]
        task_store = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        step_store = InMemoryTaskStepStore()
        app = CayuApp(task_store=task_store, task_step_store=step_store, enable_logging=False)
        active = 0
        max_active = 0

        async def build_report(week: str) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.02)
                return f"Weekly report for {week}"
            finally:
                active -= 1

        handler = ns["make_weekly_report_handler"](fake.client(), build_report)
        wrapped = series_task_handler(app.task_store, handler)
        try:
            # Trigger "run now" and schedule Monday 09:00 America/New_York of that same ISO week.
            manual_task = await ns["run_weekly_report_now"](app, channel.id)
            expected_week = ns["report_week"](manual_task)
            created_ny = manual_task.created_at.astimezone(ny)
            monday_date = created_ny.date() - timedelta(days=created_ny.weekday())
            monday = datetime(
                monday_date.year, monday_date.month, monday_date.day, 9, 0, tzinfo=ny
            ).astimezone(UTC)
            # Saving an updated series with requeue=True replaces a future occurrence queued under
            # an older template (missing concurrency_key, restartable, and channel_id).
            now[0] = monday - timedelta(hours=1)
            older = await app.task_store.save_task_series(
                TaskSeries(
                    series_id="weekly-report",
                    recurrence=TaskRecurrence(
                        cron="0 9 * * MON", timezone="America/New_York", start_at=monday
                    ),
                    task=TaskCreate(type="weekly-report", input={"team": "orders"}),
                )
            )
            assert older.next_task_id is not None
            saved = await app.task_store.save_task_series(
                ns["weekly_report_series"](channel.id, start_at=monday), requeue=True
            )
            assert saved.next_task_id is not None and saved.next_task_id != older.next_task_id
            withdrawn = await app.task_store.load_task(older.next_task_id)
            assert withdrawn is not None and withdrawn.status is TaskStatus.CANCELLED
            assert withdrawn.error is not None
            assert withdrawn.error["code"] == "task_series_occurrence_withdrawn"
            scheduled_task = await app.task_store.load_task(saved.next_task_id)
            assert scheduled_task is not None
            assert scheduled_task.restartable is True
            assert scheduled_task.input == {"channel_id": channel.id}
            assert ns["report_week"](scheduled_task) == expected_week

            # Both tasks are due at Monday + 10 s (within misfire grace) in the same ISO week.
            now[0] = monday + timedelta(seconds=10)

            assert manual_task.id != scheduled_task.id
            assert scheduled_task.concurrency_key == manual_task.concurrency_key == "weekly-report"

            # While one task holds the concurrency_key, a second worker cannot claim the other.
            held = await app.task_store.claim_task(
                "probe-worker", TaskQuery(type="weekly-report"), lease_seconds=5
            )
            assert held is not None
            blocked = await app.task_store.claim_task(
                "other-worker", TaskQuery(type="weekly-report"), lease_seconds=5
            )
            assert blocked is None
            await app.task_store.release_task(
                held.id, "probe-worker", claim_generation=held.claim_generation
            )

            # Run both tasks through one worker with concurrency=2: they serialize and post once.
            await run_task_worker(
                app,
                app.task_store,
                wrapped,
                worker_id="weekly-reports",
                query=TaskQuery(type="weekly-report"),
                concurrency=2,
                max_tasks=2,
            )
            done_scheduled = await app.task_store.load_task(scheduled_task.id)
            done_manual = await app.task_store.load_task(manual_task.id)
            assert done_scheduled is not None and done_scheduled.status is TaskStatus.COMPLETED
            assert done_manual is not None and done_manual.status is TaskStatus.COMPLETED
            assert max_active == 1
            assert len(fake.posts) == 1
            expected = {
                "week": expected_week,
                "channel_id": channel.id,
                "ts": fake.posts[0].ts,
            }
            assert done_scheduled.result == expected
            assert done_manual.result == expected
            assert not fake.unanswered
        finally:
            await app.aclose()

    asyncio.run(case_scheduled_and_run_now_same_week())


def test_anatomy_hide_tool_with_setting_example_runs(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu import CayuApp, run_to_completion
    from cayu.evals import ScriptedModelProvider, model_facing_text
    from cayu.providers import ModelStreamEvent
    from cayu.sessions import SessionStatus
    from cayu.tools import ToolCapabilityCeiling

    assert main(["guide", "anatomy#hide-a-tool-with-a-setting"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("### Hide a tool with a setting")
    assert "cayu guide long-running#approval-before-a-side-effect" in section

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(compile(snippets[0], "anatomy#hide-a-tool-with-a-setting", "exec"), namespace)

    send_question_spec = namespace["SendQuestion"].spec
    send_question_schema = json.dumps(send_question_spec.input_schema, sort_keys=True)

    async def exercise() -> None:
        provider = ScriptedModelProvider(
            [
                # Setting on: model calls send_question, then finishes.
                [
                    ModelStreamEvent.tool_call(
                        name="send_question",
                        arguments={"question": "Which purchase order is this for?"},
                    ),
                    ModelStreamEvent.completed(),
                ],
                [ModelStreamEvent.text_delta("Question sent."), ModelStreamEvent.completed()],
                # Setting off: model first stops early (triggering RequireFinalTool),
                # then calls record_review, then finishes.
                [ModelStreamEvent.text_delta("Still reviewing."), ModelStreamEvent.completed()],
                [
                    ModelStreamEvent.tool_call(
                        name="record_review",
                        arguments={"decision": "approved"},
                    ),
                    ModelStreamEvent.completed(),
                ],
                [ModelStreamEvent.text_delta("Review recorded."), ModelStreamEvent.completed()],
            ]
        )
        app = CayuApp()
        app.register_provider(provider, default=True)
        namespace["register_reviewer"](app)
        try:
            monkeypatch.setenv("REVIEW_QUESTIONS", "true")
            request_on = namespace["review_request"](app, "Check submission 1.")
            assert request_on.tool_capability_ceiling is None
            outcome_on = await run_to_completion(app, request_on)
            assert outcome_on.status is SessionStatus.COMPLETED

            on_requests = list(provider.requests)
            assert len(on_requests) == 2
            assert [tool["name"] for tool in on_requests[0].tools] == [
                "record_review",
                "send_question",
            ]
            assert send_question_schema in json.dumps(on_requests[0].tools, sort_keys=True)

            monkeypatch.setenv("REVIEW_QUESTIONS", "false")
            request_off = namespace["review_request"](app, "Check submission 2.")
            assert request_off.tool_capability_ceiling == ToolCapabilityCeiling(
                tool_names=("record_review",)
            )
            outcome_off = await run_to_completion(app, request_off)
            assert outcome_off.status is SessionStatus.COMPLETED

            off_requests = provider.requests[len(on_requests) :]
            assert len(off_requests) == 3
            saw_reminder = False
            for recorded in off_requests:
                assert [tool["name"] for tool in recorded.tools] == ["record_review"]
                serialized_tools = json.dumps(recorded.tools, sort_keys=True)
                assert "send_question" not in serialized_tools
                assert send_question_spec.description not in serialized_tools
                assert send_question_schema not in serialized_tools

                system_messages = [m for m in recorded.messages if m.role == "system"]
                assert system_messages
                serialized_system = json.dumps(
                    [m.model_dump(mode="json") for m in system_messages],
                    sort_keys=True,
                )
                assert "send_question" not in serialized_system
                assert send_question_spec.description not in serialized_system
                assert send_question_schema not in serialized_system

                serialized_messages = json.dumps(
                    [m.model_dump(mode="json") for m in recorded.messages],
                    sort_keys=True,
                )
                assert "send_question" not in serialized_messages
                assert send_question_spec.description not in serialized_messages
                assert send_question_schema not in serialized_messages

                facing = model_facing_text(recorded)
                assert "send_question" not in facing
                assert send_question_spec.description not in facing
                if "End it by calling one of: record_review." in facing:
                    saw_reminder = True
            assert saw_reminder
        finally:
            await app.aclose()

    asyncio.run(exercise())
