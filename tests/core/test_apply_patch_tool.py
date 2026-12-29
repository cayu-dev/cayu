from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from pathlib import Path

import pytest
from tests.worker_thread_waits import WORKER_WAIT_LIMIT_S, releasing, worker_reaches

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.artifacts.local import LocalArtifactStore
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._invocation_secrets import InvocationSecretTracker
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.requests import RunRequest
from cayu.tools._redaction import InvocationRedactorSnapshot
from cayu.tools._resources import (
    InvocationWorkspaceMutationOwner,
    invocation_workspace_handle,
)
from cayu.tools.base import (
    DurableToolRecoveryAuthority,
    DurableToolRecoveryEvidence,
    ToolContext,
    ToolEffect,
    ToolResult,
    _bind_runtime_tool_invocation_authority,
)
from cayu.tools.patches import ApplyPatchTool, _fit_recovered_patch_evidence, _patch_journal_key
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor
from cayu.workspaces.base import WorkspaceMoveAmbiguousError, WorkspaceMutationResult
from cayu.workspaces.local import LocalWorkspace


def _revision(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


def _context(tmp_path: Path, workspace: LocalWorkspace | None = None) -> ToolContext:
    selected = workspace or LocalWorkspace(tmp_path / "workspace", workspace_id="workspace")
    return ToolContext(
        session_id="session",
        workspace_id=selected.id,
        workspace=selected,
    )


def test_apply_patch_schema_and_effect_contract() -> None:
    tool = ApplyPatchTool()

    assert tool.spec.effect is ToolEffect.EXTERNAL
    assert tool.spec.workspace_mutation is True
    assert tool.spec.parallel_safe is False
    assert tool._publish_arguments is True
    assert tool.schema["additionalProperties"] is False
    operations = tool.schema["properties"]["operations"]
    assert operations["minItems"] == 1
    assert operations["maxItems"] == 100
    assert operations["items"]["additionalProperties"] is False
    assert operations["items"]["properties"]["edits"]["items"]["additionalProperties"] is False


def test_cayu_app_native_apply_patch_publishes_applied_result(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    arguments = {
        "operations": [
            {
                "type": "create",
                "path": "created.txt",
                "content": "private patch body\n",
            }
        ]
    }
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="call_apply_patch",
                    name="apply_patch",
                    arguments=arguments,
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"),
            workspace=LocalWorkspace(root, workspace_id="workspace"),
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[ApplyPatchTool()],
    )

    async def run_and_load():
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="session-native-apply-patch",
                    messages=[Message.text("user", "create the file")],
                )
            )
        ]
        transcript = await store.load_transcript("session-native-apply-patch")
        completed = next(event for event in events if event.type is EventType.TOOL_CALL_COMPLETED)
        tool_call_identity = completed.payload["result"]["structured"]["tool_call_identity"]
        journal = await store.load_session_operation(
            "session-native-apply-patch",
            _patch_journal_key("session-native-apply-patch", tool_call_identity),
        )
        return events, transcript, journal

    events, transcript, journal = asyncio.run(run_and_load())

    assert events[-1].type is EventType.SESSION_COMPLETED
    started = next(event for event in events if event.type is EventType.TOOL_CALL_STARTED)
    assert started.payload["arguments_state"] == "quarantined"
    assert "arguments" not in started.payload
    completed = next(event for event in events if event.type is EventType.TOOL_CALL_COMPLETED)
    assert completed.payload.get("outcome_unknown", False) is False
    assert completed.payload.get("manual_reconciliation_required", False) is False
    assert completed.payload["arguments_state"] == "finalized"
    assert completed.payload["arguments_exact"] is True
    assert completed.payload["arguments"] == arguments
    assert completed.payload["result"]["structured"]["outcome"] == "applied"
    assert journal is not None
    assert journal["state"] == "terminal"
    assert journal["terminal_outcome"] == "applied"
    assert (root / "created.txt").read_text() == "private patch body\n"
    assistant_call = next(
        part for message in transcript for part in message.content if part.type == "tool_call"
    )
    assert assistant_call.arguments == arguments


def test_apply_patch_applies_create_two_updates_move_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    originals = {
        "a.txt": b"alpha = 1\n",
        "b.txt": b"beta = 2\n",
        "legacy.txt": b"legacy\n",
        "obsolete.txt": b"obsolete\n",
    }
    for path, content in originals.items():
        (root / path).write_bytes(content)
    ctx = _context(tmp_path, LocalWorkspace(root, workspace_id="workspace"))

    result = asyncio.run(
        ApplyPatchTool().run(
            ctx,
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(originals["a.txt"]),
                        "edits": [{"old_text": "alpha = 1", "new_text": "alpha = 10"}],
                    },
                    {
                        "type": "update",
                        "path": "b.txt",
                        "expected_revision": _revision(originals["b.txt"]),
                        "edits": [{"old_text": "beta = 2", "new_text": "beta = 20"}],
                    },
                    {"type": "create", "path": "created.txt", "content": "created\n"},
                    {
                        "type": "move",
                        "from_path": "legacy.txt",
                        "to_path": "current.txt",
                        "expected_revision": _revision(originals["legacy.txt"]),
                    },
                    {
                        "type": "delete",
                        "path": "obsolete.txt",
                        "expected_revision": _revision(originals["obsolete.txt"]),
                    },
                ]
            },
        )
    )

    assert result.is_error is False
    assert result.structured["outcome"] == "applied"
    assert result.structured["cross_file_atomic"] is False
    assert result.structured["application_plan"] == [3, 2, 0, 1, 4]
    assert [item["status"] for item in result.structured["operations"]] == [
        "applied",
        "applied",
        "applied",
        "applied",
        "applied",
    ]
    assert result.structured["operations"][3]["move_fidelity"] == "link_unlink"
    assert (root / "a.txt").read_text() == "alpha = 10\n"
    assert (root / "b.txt").read_text() == "beta = 20\n"
    assert (root / "created.txt").read_text() == "created\n"
    assert (root / "current.txt").read_text() == "legacy\n"
    assert not (root / "legacy.txt").exists()
    assert not (root / "obsolete.txt").exists()
    assert "rename from legacy.txt" in result.structured["diff"]


@pytest.mark.parametrize(
    ("operations", "category"),
    [
        (
            [
                {"type": "create", "path": "same.txt", "content": "one"},
                {"type": "create", "path": "SAME.txt", "content": "two"},
            ],
            "move_chain_or_path_collision",
        ),
        (
            [{"type": "create", "path": ".git/config", "content": "unsafe"}],
            "protected_path",
        ),
        (
            [{"type": "create", "path": "C:/host.txt", "content": "unsafe"}],
            "absolute_path",
        ),
        (
            [
                {
                    "type": "move",
                    "from_path": "a",
                    "to_path": "b",
                    "expected_revision": "x",
                    "edits": [],
                }
            ],
            "invalid_operation_shape",
        ),
    ],
)
def test_apply_patch_graph_refusals_write_nothing(
    tmp_path: Path,
    operations: list[dict[str, object]],
    category: str,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    before = tuple(root.iterdir())

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, LocalWorkspace(root, workspace_id="workspace")),
            {"operations": operations},
        )
    )

    assert result.is_error is True
    assert result.structured["outcome"] == "precondition_failed"
    assert result.structured["category"] == category
    assert result.structured["mutated"] is False
    assert tuple(root.iterdir()) == before


def test_apply_patch_preflights_every_update_before_first_write(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    first = b"first = old\n"
    second = b"second = old\n"
    (root / "a.txt").write_bytes(first)
    (root / "b.txt").write_bytes(second)

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, LocalWorkspace(root, workspace_id="workspace")),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(first),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    },
                    {
                        "type": "update",
                        "path": "b.txt",
                        "expected_revision": _revision(second),
                        "edits": [
                            {
                                "old_text": "missing",
                                "new_text": "new",
                                "expected_replacements": 1,
                            }
                        ],
                    },
                ]
            },
        )
    )

    assert result.structured["category"] == "replacement_count_mismatch"
    assert (root / "a.txt").read_bytes() == first
    assert (root / "b.txt").read_bytes() == second


class _SecondReplaceConflictsWorkspace(LocalWorkspace):
    def __init__(self, root: Path) -> None:
        super().__init__(root, workspace_id="workspace")
        self.replace_calls = 0

    async def replace_bytes(self, path: str, content: bytes, *, expected_revision: str):
        self.replace_calls += 1
        if self.replace_calls == 2:
            await self.write_bytes(path, b"concurrent\n")
        return await super().replace_bytes(
            path,
            content,
            expected_revision=expected_revision,
        )


def test_apply_patch_reports_mid_plan_conflict_as_partial(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    first = b"first = old\n"
    second = b"second = old\n"
    (root / "a.txt").write_bytes(first)
    (root / "b.txt").write_bytes(second)
    workspace = _SecondReplaceConflictsWorkspace(root)

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, workspace),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(first),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    },
                    {
                        "type": "update",
                        "path": "b.txt",
                        "expected_revision": _revision(second),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    },
                ]
            },
        )
    )

    assert result.structured["outcome"] == "partial"
    assert [item["status"] for item in result.structured["operations"]] == [
        "applied",
        "conflict",
    ]
    assert result.structured["requires_fresh_read"] is True
    assert (root / "a.txt").read_text() == "first = new\n"
    assert (root / "b.txt").read_text() == "concurrent\n"


class _ChangesBeforeFirstMutationWorkspace(LocalWorkspace):
    def __init__(self, root: Path) -> None:
        super().__init__(root, workspace_id="workspace")
        self.scheduled = False

    async def read_bytes(self, path: str, **kwargs):
        result = await super().read_bytes(path, **kwargs)
        if path == "a.txt" and not self.scheduled:
            self.scheduled = True
            asyncio.get_running_loop().call_soon(
                (self.root / "a.txt").write_bytes,
                b"concurrent\n",
            )
        return result


def test_apply_patch_concurrent_change_before_first_mutation_is_precondition_failure(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    original = b"value = old\n"
    (root / "a.txt").write_bytes(original)
    workspace = _ChangesBeforeFirstMutationWorkspace(root)

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, workspace),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(original),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    }
                ]
            },
        )
    )

    assert result.structured["outcome"] == "precondition_failed"
    assert result.structured["operations"][0]["status"] == "conflict"
    assert (root / "a.txt").read_bytes() == b"concurrent\n"


class _CancelsAfterFirstReplaceWorkspace(LocalWorkspace):
    def __init__(self, root: Path) -> None:
        super().__init__(root, workspace_id="workspace")
        self.replace_calls = 0

    async def replace_bytes(self, path: str, content: bytes, *, expected_revision: str):
        result = await super().replace_bytes(
            path,
            content,
            expected_revision=expected_revision,
        )
        self.replace_calls += 1
        if self.replace_calls == 1:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
        return result


def test_apply_patch_cancellation_between_operations_stops_remaining_plan(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    first = b"first = old\n"
    second = b"second = old\n"
    (root / "a.txt").write_bytes(first)
    (root / "b.txt").write_bytes(second)
    workspace = _CancelsAfterFirstReplaceWorkspace(root)

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, workspace),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(first),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    },
                    {
                        "type": "update",
                        "path": "b.txt",
                        "expected_revision": _revision(second),
                        "edits": [{"old_text": "old", "new_text": "new"}],
                    },
                ]
            },
        )
    )

    assert result.structured["outcome"] == "cancelled"
    assert [item["status"] for item in result.structured["operations"]] == [
        "applied",
        "not_started",
    ]
    assert (root / "a.txt").read_text() == "first = new\n"
    assert (root / "b.txt").read_bytes() == second


class _BlockedThreadReplaceWorkspace(LocalWorkspace):
    def __init__(self, root: Path) -> None:
        super().__init__(root, workspace_id="workspace")
        self.entered = threading.Event()
        self.release = threading.Event()

    async def replace_bytes(self, path: str, content: bytes, *, expected_revision: str):
        def mutate() -> WorkspaceMutationResult:
            before = (self.root / path).read_bytes()
            if _revision(before) != expected_revision:
                raise AssertionError("test mutation received a stale revision")
            self.entered.set()
            if not self.release.wait(timeout=WORKER_WAIT_LIMIT_S):
                raise TimeoutError("test mutation was not released")
            (self.root / path).write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            return WorkspaceMutationResult(
                operation="replace",
                before_revision=expected_revision,
                after_revision=f"sha256:{digest}",
                before_sha256=hashlib.sha256(before).hexdigest(),
                after_sha256=digest,
                before_bytes=len(before),
                after_bytes=len(content),
            )

        return await asyncio.to_thread(mutate)


def test_apply_patch_mutation_facade_waits_for_cancelled_dispatch_and_records_receipt(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    original = b"value = old\n"
    updated = b"value = new\n"
    (root / "a.txt").write_bytes(original)
    raw_workspace = _BlockedThreadReplaceWorkspace(root)

    async def scenario() -> None:
        receipts: list[tuple[str, str, object]] = []
        snapshot = InvocationRedactorSnapshot(0, SecretRedactor())
        facade = invocation_workspace_handle(
            raw_workspace,
            redactor_snapshot_provider=lambda: snapshot,
            capture_observer=lambda _revision: None,
            mutation_owner=InvocationWorkspaceMutationOwner(),
            direct_mutation_observer=lambda method, path, result: receipts.append(
                (method, path, result)
            ),
        )
        assert facade is not None
        ctx = ToolContext(
            session_id="session",
            workspace_id="workspace",
            workspace=facade,
        )
        ctx._bind_runtime_resource_authorities(workspace=raw_workspace, artifact_store=None)
        task = asyncio.create_task(
            ApplyPatchTool().run(
                ctx,
                {
                    "operations": [
                        {
                            "type": "update",
                            "path": "a.txt",
                            "expected_revision": _revision(original),
                            "edits": [{"old_text": "old", "new_text": "new"}],
                        }
                    ]
                },
            )
        )
        await worker_reaches(raw_workspace.entered, task)
        task.cancel()
        await asyncio.sleep(0)
        assert task.done() is False
        raw_workspace.release.set()
        result = await task

        assert result.structured["outcome"] == "cancelled"
        assert result.structured["operations"][0]["status"] == "applied"
        assert (root / "a.txt").read_bytes() == updated
        assert [(method, path) for method, path, _result in receipts] == [
            ("replace_bytes", "a.txt")
        ]

    asyncio.run(releasing(raw_workspace.release, scenario()))


class _AmbiguousMoveWorkspace(LocalWorkspace):
    async def move_if_revision(self, *args, **kwargs):
        result = await super().move_if_revision(*args, **kwargs)
        raise WorkspaceMoveAmbiguousError(result)


def test_apply_patch_reports_lost_move_acknowledgement_as_ambiguous(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    content = b"move me\n"
    (root / "source.txt").write_bytes(content)
    workspace = _AmbiguousMoveWorkspace(root, workspace_id="workspace")

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, workspace),
            {
                "operations": [
                    {
                        "type": "move",
                        "from_path": "source.txt",
                        "to_path": "destination.txt",
                        "expected_revision": _revision(content),
                    }
                ]
            },
        )
    )

    assert result.structured["outcome"] == "ambiguous"
    assert result.structured["operations"][0]["status"] == "unknown"
    assert result.structured["requires_fresh_read"] is True
    assert not (root / "source.txt").exists()
    assert (root / "destination.txt").read_bytes() == content


def test_apply_patch_redacts_diff_and_offloads_full_safe_manifest(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    secret = "patch-secret-canary-ABCDEFGHIJKLMNOP"
    original = (secret + "\nvalue = old\n" + ("x" * 400) + "\n").encode()
    (root / "a.txt").write_bytes(original)
    artifacts = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    ctx = ToolContext(
        session_id="session",
        workspace_id="workspace",
        workspace=LocalWorkspace(root, workspace_id="workspace"),
        artifact_store_id="artifacts",
        artifact_store=artifacts,
        invocation_secret_redactor=lambda: SecretRedactor(secret),
    )

    result = asyncio.run(
        ApplyPatchTool(
            max_diff_preview_bytes=128,
            max_file_diff_preview_bytes=128,
        ).run(
            ctx,
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a.txt",
                        "expected_revision": _revision(original),
                        "edits": [{"old_text": "value = old", "new_text": "value = new"}],
                    }
                ]
            },
        )
    )

    rendered = json.dumps(result.model_dump(mode="json"))
    assert result.structured["outcome"] == "applied"
    assert result.structured["diff_truncated"] is True
    assert result.structured["artifact_status"] == "stored"
    assert result.structured["artifact"]["artifact_id"].startswith("art_")
    assert secret not in rendered
    assert REDACTED_SECRET in rendered


class _RecordingArtifactStore(LocalArtifactStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root, store_id="artifacts")
        self.put_calls = 0

    async def put_bytes(self, *args, **kwargs):
        self.put_calls += 1
        return await super().put_bytes(*args, **kwargs)


def test_apply_patch_seals_dynamic_secret_scope_before_artifact_storage(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    long_path = "/".join(["segment-" + ("x" * 92)] * 6) + "/created.txt"
    arguments = {"operations": [{"type": "create", "path": long_path, "content": "created\n"}]}
    artifacts = _RecordingArtifactStore(tmp_path / "artifacts")
    workspace = LocalWorkspace(root, workspace_id="workspace")
    tracker = InvocationSecretTracker(SecretRedactor())
    tracker.begin_resolution()
    records: dict[str, dict[str, object]] = {}

    async def load_operation(storage_key: str):
        return records.get(storage_key)

    async def compare_and_set_operation(storage_key, expected, desired, secondary):
        assert records.get(storage_key) == expected
        assert secondary == {}
        records[storage_key] = desired
        return desired

    ctx = ToolContext(
        session_id="session",
        agent_name="agent",
        environment_name="coding",
        workspace_id="workspace",
        artifact_store_id="artifacts",
        idempotency_key="tool-invocation",
        workspace=workspace,
        artifact_store=artifacts,
        invocation_secret_snapshot_provider=tracker.snapshot,
        invocation_secret_capture_observer=tracker.record_ambiguous_output_capture,
    )
    ctx._bind_runtime_resource_authorities(workspace=workspace, artifact_store=artifacts)
    _bind_runtime_tool_invocation_authority(
        ctx,
        parent_task_id="task",
        parent_run_epoch=3,
        model_step_id="mstep_00000000000000000000000000000000",
        model_attempt_id="mattempt_00000000000000000000000000000000",
        tool_round_id="tround_00000000000000000000000000000000",
        tool_call_id="call",
        tool_name="apply_patch",
        idempotency_key="tool-invocation",
        effective_arguments=arguments,
        execution_profile_fingerprint="profile",
        environment_allocation_fingerprint="allocation",
        load_durable_operation=load_operation,
        compare_and_set_durable_operation=compare_and_set_operation,
        seal_durable_output=lambda record: record,
        secret_publication_sealer=tracker.seal_for_publication,
    )

    result = asyncio.run(ApplyPatchTool().run(ctx, arguments))

    assert result.is_error is True
    assert result.structured["error"] == "secret_redaction_scope_unstable"
    assert result.structured["workspace_outcome"] == "applied"
    assert artifacts.put_calls == 0
    assert (root / long_path).read_text() == "created\n"


class _AdvancingRedactorArtifactStore(_RecordingArtifactStore):
    def __init__(
        self,
        root: Path,
        *,
        redactor_state: list[SecretRedactor],
        secret: str,
    ) -> None:
        super().__init__(root)
        self.redactor_state = redactor_state
        self.secret = secret

    async def put_bytes(self, *args, **kwargs):
        artifact = await super().put_bytes(*args, **kwargs)
        self.redactor_state[0] = SecretRedactor(self.secret)
        return artifact


def test_apply_patch_removes_artifact_when_static_redactor_changes_during_write(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    secret = "late-patch-secret-ABCDEFGHIJKLMNOP"
    redactor_state = [SecretRedactor()]
    artifacts = _AdvancingRedactorArtifactStore(
        tmp_path / "artifacts",
        redactor_state=redactor_state,
        secret=secret,
    )
    long_path = "/".join(["segment-" + ("x" * 92)] * 6) + "/created.txt"
    ctx = ToolContext(
        session_id="session",
        workspace_id="workspace",
        workspace=LocalWorkspace(root, workspace_id="workspace"),
        artifact_store_id="artifacts",
        artifact_store=artifacts,
        invocation_secret_redactor=lambda: redactor_state[0],
    )

    result = asyncio.run(
        ApplyPatchTool().run(
            ctx,
            {"operations": [{"type": "create", "path": long_path, "content": secret}]},
        )
    )

    assert result.is_error is True
    assert result.structured["error"] == "secret_redaction_scope_unstable"
    assert result.structured["workspace_outcome"] == "applied"
    assert artifacts.put_calls == 1
    assert asyncio.run(artifacts.list()).artifacts == ()


def test_apply_patch_bounds_long_path_projection_and_offloads_manifest(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    long_path = "/".join(["segment-" + ("x" * 92)] * 6) + "/created.txt"
    artifacts = LocalArtifactStore(tmp_path / "artifacts", store_id="artifacts")
    ctx = ToolContext(
        session_id="session",
        workspace_id="workspace",
        workspace=LocalWorkspace(root, workspace_id="workspace"),
        artifact_store_id="artifacts",
        artifact_store=artifacts,
    )

    result = asyncio.run(
        ApplyPatchTool().run(
            ctx,
            {"operations": [{"type": "create", "path": long_path, "content": "created\n"}]},
        )
    )

    operation = result.structured["operations"][0]
    assert result.structured["outcome"] == "applied"
    assert result.structured["manifest_truncated"] is True
    assert result.structured["manifest_truncation_reasons"] == ["path_bytes"]
    assert result.structured["artifact_status"] == "stored"
    assert operation["destination_path"].endswith("[path truncated]")
    assert len(operation["destination_path"].encode()) <= 512
    assert len(operation["destination_path_sha256"]) == 64
    assert len(json.dumps(result.model_dump(mode="json")["structured"]).encode()) <= 1024 * 1024
    assert (root / long_path).read_text() == "created\n"


def test_apply_patch_profile_identity_binds_limits_and_protected_paths() -> None:
    default = ApplyPatchTool()
    changed_limit = ApplyPatchTool(max_file_bytes=1024)
    changed_paths = ApplyPatchTool(protected_entry_names=(".git", ".private"))

    assert default.behavior_profile_id != changed_limit.behavior_profile_id
    assert default.behavior_profile_id != changed_paths.behavior_profile_id
    assert default._execution_profile_material()["cross_file_atomic"] is False


def test_apply_patch_terminal_journal_failure_requires_fresh_read(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = LocalWorkspace(root, workspace_id="workspace")
    arguments = {"operations": [{"type": "create", "path": "created.txt", "content": "created\n"}]}
    records: dict[str, dict[str, object]] = {}

    async def load_operation(storage_key: str):
        return records.get(storage_key)

    async def compare_and_set_operation(storage_key, expected, desired, secondary):
        assert records.get(storage_key) == expected
        assert secondary == {}
        records[storage_key] = desired
        return desired

    def fail_terminal_seal(record):
        del record
        raise RuntimeError("terminal unavailable")

    ctx = ToolContext(
        session_id="session",
        agent_name="agent",
        environment_name="coding",
        workspace_id="workspace",
        idempotency_key="tool-invocation",
        workspace=workspace,
    )
    _bind_runtime_tool_invocation_authority(
        ctx,
        parent_task_id="task",
        parent_run_epoch=3,
        model_step_id="mstep_00000000000000000000000000000000",
        model_attempt_id="mattempt_00000000000000000000000000000000",
        tool_round_id="tround_00000000000000000000000000000000",
        tool_call_id="call",
        tool_name="apply_patch",
        idempotency_key="tool-invocation",
        effective_arguments=arguments,
        execution_profile_fingerprint="profile",
        environment_allocation_fingerprint="allocation",
        load_durable_operation=load_operation,
        compare_and_set_durable_operation=compare_and_set_operation,
        seal_durable_output=fail_terminal_seal,
        secret_publication_sealer=lambda: None,
    )

    result = asyncio.run(ApplyPatchTool().run(ctx, arguments))

    assert result.is_error is True
    assert result.structured == {
        "version": 2,
        "patch_id": result.structured["patch_id"],
        "outcome": "ambiguous",
        "workspace_outcome": "applied",
        "failure_category": "durable_terminal_unavailable",
        "error": "durable_terminal_unavailable",
        "workspace_may_have_changed": True,
        "requires_fresh_read": True,
    }
    assert len(json.dumps(result.model_dump(mode="json")).encode()) < 2_048
    assert next(iter(records.values()))["state"] == "in_progress"
    assert (root / "created.txt").read_text() == "created\n"


def test_apply_patch_refuses_hard_link_move_without_mutating_names(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    content = b"shared\n"
    (root / "source.txt").write_bytes(content)
    os.link(root / "source.txt", root / "alias.txt")

    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path, LocalWorkspace(root, workspace_id="workspace")),
            {
                "operations": [
                    {
                        "type": "move",
                        "from_path": "source.txt",
                        "to_path": "destination.txt",
                        "expected_revision": _revision(content),
                    }
                ]
            },
        )
    )

    assert result.structured["outcome"] == "unsupported"
    assert result.structured["operations"][0]["status"] == "failed"
    assert (root / "source.txt").read_bytes() == content
    assert (root / "alias.txt").read_bytes() == content
    assert not (root / "destination.txt").exists()


def test_apply_patch_durable_recovery_reconstructs_without_replay_and_refuses_drift(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    original = b"value = old\n" * 101
    updated = b"value = new\n" * 101
    (root / "a.txt").write_bytes(original)
    workspace = LocalWorkspace(root, workspace_id="workspace")
    arguments = {
        "operations": [
            {
                "type": "update",
                "path": "a.txt",
                "expected_revision": _revision(original),
                "edits": [
                    {
                        "old_text": "old",
                        "new_text": "new",
                        "expected_replacements": 101,
                    }
                ],
            }
        ]
    }
    records: dict[str, dict[str, object]] = {}

    async def load_operation(storage_key: str):
        return records.get(storage_key)

    async def compare_and_set_operation(storage_key, expected, desired, secondary):
        assert records.get(storage_key) == expected
        assert secondary == {}
        records[storage_key] = desired
        return desired

    ctx = ToolContext(
        session_id="session",
        agent_name="agent",
        environment_name="coding",
        workspace_id="workspace",
        idempotency_key="tool-invocation",
        workspace=workspace,
        metadata={"tool_call_id": "call"},
    )
    _bind_runtime_tool_invocation_authority(
        ctx,
        parent_task_id="task",
        parent_run_epoch=3,
        model_step_id="mstep_00000000000000000000000000000000",
        model_attempt_id="mattempt_00000000000000000000000000000000",
        tool_round_id="tround_00000000000000000000000000000000",
        tool_call_id="call",
        tool_name="apply_patch",
        idempotency_key="tool-invocation",
        effective_arguments=arguments,
        execution_profile_fingerprint="profile",
        environment_allocation_fingerprint="allocation",
        load_durable_operation=load_operation,
        compare_and_set_durable_operation=compare_and_set_operation,
        seal_durable_output=lambda record: record,
        secret_publication_sealer=lambda: None,
    )
    tool = ApplyPatchTool()
    applied = asyncio.run(tool.run(ctx, arguments))
    assert applied.structured["outcome"] == "applied"
    assert applied.structured["operations"][0]["replacement_count"] == 101
    assert (root / "a.txt").read_bytes() == updated

    journal = next(iter(records.values()))
    journal["state"] = "applying"
    journal["active_operation"] = 0
    journal["terminal_outcome"] = None
    journal["failure_category"] = None
    operation = journal["operations"][0]
    operation["status"] = "unknown"
    operation["after_revision_sha256"] = None
    operation["after_sha256"] = None
    operation["after_bytes"] = None

    recovery_authority = DurableToolRecoveryAuthority(
        agent_name="agent",
        environment_name="coding",
        workspace=workspace,
        artifact_reader=None,
        compare_and_set_operation=compare_and_set_operation,
    )

    recovery_arguments = {
        "parent_session_id": "session",
        "parent_run_epoch": 3,
        "execution_profile_fingerprint": "profile",
        "environment_name": "coding",
        "environment_allocation_fingerprint": "allocation",
        "model_step_id": "mstep_00000000000000000000000000000000",
        "model_attempt_id": "mattempt_00000000000000000000000000000000",
        "tool_round_id": "tround_00000000000000000000000000000000",
        "tool_call_id": "call",
        "idempotency_key": "tool-invocation",
        "arguments": arguments,
        "started": True,
        "load_operation": load_operation,
        "recovery_authority": recovery_authority,
    }
    recovered = asyncio.run(tool.reconcile_durable_tool_call(**recovery_arguments))
    assert recovered is not None
    assert recovered.disposition == "confirmed"
    recovered = recovered.result
    assert recovered.structured["outcome"] == "applied"
    assert recovered.structured["recovered"] is True
    assert recovered.structured["operations"][0]["replacement_count"] == 101
    assert recovered.structured["operations"][0]["observed_source_state"] == "present"
    assert (
        recovered.structured["operations"][0]["observed_source_sha256"]
        == hashlib.sha256(updated).hexdigest()
    )
    assert next(iter(records.values()))["state"] == "terminal"
    assert "not replayed" in recovered.content
    assert (root / "a.txt").read_bytes() == updated

    drifted = asyncio.run(
        tool.reconcile_durable_tool_call(
            **{**recovery_arguments, "execution_profile_fingerprint": "changed-profile"}
        )
    )
    assert drifted is not None
    assert drifted.disposition == "unresolved"
    drifted = drifted.result
    assert drifted.structured["outcome"] == "unsupported"
    assert drifted.structured["failure_category"] == "execution_profile_drift"


@pytest.mark.parametrize(
    ("operation", "missing", "unknown", "edit_index"),
    [
        ({"type": "update", "path": "a", "edits": []}, ["expected_revision"], [], None),
        (
            {"type": "create", "path": "a", "expected_revision": "secret"},
            ["content"],
            ["expected_revision"],
            None,
        ),
        (
            {
                "type": "update",
                "path": "a",
                "expected_revision": "secret",
                "edits": [{"old_text": "secret", "path": "secret"}],
            },
            ["new_text"],
            ["path"],
            0,
        ),
        ({"path": "a"}, ["type"], [], None),
    ],
)
def test_patch_shape_diagnostics_write_nothing(tmp_path, operation, missing, unknown, edit_index):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a").write_text("original")
    result = asyncio.run(ApplyPatchTool().run(_context(tmp_path), {"operations": [operation]}))
    assert result.is_error
    assert result.structured["missing_fields"] == missing
    assert result.structured["unknown_fields"] == unknown
    assert result.structured["operation_index"] == 0
    assert result.structured.get("edit_index") == edit_index
    assert result.structured["mutated"] is False
    assert "secret" not in str(result.structured) + result.content
    assert (root / "a").read_text() == "original"
    assert list(root.iterdir()) == [root / "a"]
    if "expected_revision" in missing:
        assert "read_file" in result.content
        assert "returned revision" in result.content


@pytest.mark.parametrize("item", [None, 1, "sensitive", [], {"old_text": "private"}])
def test_patch_malformed_nested_edits(tmp_path, item):
    (tmp_path / "workspace").mkdir()
    result = asyncio.run(
        ApplyPatchTool().run(
            _context(tmp_path),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": "a",
                        "expected_revision": "revision",
                        "edits": [item],
                    }
                ]
            },
        )
    )
    assert result.is_error
    assert result.structured["category"] == "invalid_edit_shape"
    assert result.structured["edit_index"] == 0
    assert result.structured["mutated"] is False


def test_patch_shape_diagnostics_bound_untrusted_keys(tmp_path):
    (tmp_path / "workspace").mkdir()
    operation = {"type": "update", "path": "sensitive path", "edits": []}
    operation.update({f"secret_{index}": "private value" for index in range(10000)})
    result = asyncio.run(ApplyPatchTool().run(_context(tmp_path), {"operations": [operation]}))
    assert result.structured["missing_fields"] == ["expected_revision"]
    assert result.structured["unknown_fields"] == []
    assert result.structured["unknown_fields_omitted"] == 10000
    rendered = result.content + str(result.structured)
    assert len(rendered) < 2000
    assert "secret_" not in rendered
    assert "sensitive path" not in rendered
    assert "private value" not in rendered


def test_patch_missing_revision_can_be_repaired_from_read(tmp_path):
    from cayu.tools.files import ReadFileTool

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a").write_text("before")
    ctx = _context(tmp_path)
    operation = {
        "type": "update",
        "path": "a",
        "edits": [{"old_text": "before", "new_text": "after"}],
    }
    refused = asyncio.run(ApplyPatchTool().run(ctx, {"operations": [operation]}))
    assert refused.structured["missing_fields"] == ["expected_revision"]
    read = asyncio.run(ReadFileTool().run(ctx, {"path": "a"}))
    operation["expected_revision"] = read.structured["revision"]
    applied = asyncio.run(ApplyPatchTool().run(ctx, {"operations": [operation]}))
    assert not applied.is_error
    assert (root / "a").read_text() == "after"


@pytest.mark.parametrize("item", [None, 1, "private", []])
def test_patch_non_object_operation_is_bounded(tmp_path, item):
    (tmp_path / "workspace").mkdir()
    result = asyncio.run(ApplyPatchTool().run(_context(tmp_path), {"operations": [item]}))
    assert result.structured["category"] == "operation_not_object"
    assert result.structured["operation_index"] == 0
    assert result.structured["mutated"] is False
    assert "private" not in result.content


def test_apply_patch_fits_its_diff_preview_to_its_terminal_bound(tmp_path: Path) -> None:
    (tmp_path / "workspace").mkdir()
    ctx = _context(tmp_path)
    tool = ApplyPatchTool(max_terminal_payload_bytes=64 * 1024)

    result = asyncio.run(
        tool.run(
            ctx,
            {
                "operations": [
                    {"type": "create", "path": "big.txt", "content": 'line \\ "x"\n' * 4_000}
                ]
            },
        )
    )

    structured = result.structured
    assert structured is not None
    assert structured["outcome"] == "applied"
    assert len(result.model_dump_json().encode("utf-8")) <= 64 * 1024
    # Fitted before the journal seals its secret scope, not cut afterwards.
    assert "terminal_payload_truncated" not in structured
    assert structured["diff_truncated"] is True
    assert "terminal_payload_bytes" in structured["diff_truncation_reasons"]


def test_apply_patch_recovery_lists_the_operations_its_bound_holds(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    workspace = LocalWorkspace(root, workspace_id="workspace")
    arguments = {
        "operations": [
            {"type": "create", "path": f"created-{index:03d}.txt", "content": "x\n"}
            for index in range(100)
        ]
    }
    records: dict[str, dict[str, object]] = {}

    async def load_operation(storage_key: str):
        return records.get(storage_key)

    async def compare_and_set_operation(storage_key, expected, desired, secondary):
        assert records.get(storage_key) == expected
        records[storage_key] = desired
        return desired

    ctx = ToolContext(
        session_id="session",
        agent_name="agent",
        environment_name="coding",
        workspace_id="workspace",
        idempotency_key="tool-invocation",
        workspace=workspace,
        metadata={"tool_call_id": "call"},
    )
    _bind_runtime_tool_invocation_authority(
        ctx,
        parent_task_id="task",
        parent_run_epoch=3,
        model_step_id="mstep_00000000000000000000000000000000",
        model_attempt_id="mattempt_00000000000000000000000000000000",
        tool_round_id="tround_00000000000000000000000000000000",
        tool_call_id="call",
        tool_name="apply_patch",
        idempotency_key="tool-invocation",
        effective_arguments=arguments,
        execution_profile_fingerprint="profile",
        environment_allocation_fingerprint="allocation",
        load_durable_operation=load_operation,
        compare_and_set_durable_operation=compare_and_set_operation,
        seal_durable_output=lambda record: record,
        secret_publication_sealer=lambda: None,
    )
    bound = 64 * 1024
    tool = ApplyPatchTool(max_terminal_payload_bytes=bound)
    applied = asyncio.run(tool.run(ctx, arguments))
    assert applied.structured["outcome"] == "applied"
    assert len(applied.model_dump_json().encode("utf-8")) <= bound

    recovered = asyncio.run(
        tool.reconcile_durable_tool_call(
            parent_session_id="session",
            parent_run_epoch=3,
            execution_profile_fingerprint="profile",
            environment_name="coding",
            environment_allocation_fingerprint="allocation",
            model_step_id="mstep_00000000000000000000000000000000",
            model_attempt_id="mattempt_00000000000000000000000000000000",
            tool_round_id="tround_00000000000000000000000000000000",
            tool_call_id="call",
            idempotency_key="tool-invocation",
            arguments=arguments,
            started=True,
            load_operation=load_operation,
            recovery_authority=DurableToolRecoveryAuthority(
                agent_name="agent",
                environment_name="coding",
                workspace=workspace,
                artifact_reader=None,
                compare_and_set_operation=compare_and_set_operation,
            ),
        )
    )

    assert recovered is not None
    assert recovered.disposition == "confirmed"
    result = recovered.result
    assert len(result.model_dump_json().encode("utf-8")) <= bound
    assert result.structured["outcome"] == "applied"
    # Recovery lists the leading operations with the same fields live uses.
    assert "operations_truncated" not in result.structured
    assert result.structured["manifest_truncated"] is True
    assert "terminal_payload_bytes" in result.structured["manifest_truncation_reasons"]
    assert result.structured["operation_count"] == 100
    listed = result.structured["operations"]
    assert 0 < len(listed) < 100
    assert [operation["index"] for operation in listed] == list(range(len(listed)))


def test_apply_patch_recovery_falls_back_to_a_result_that_always_fits() -> None:
    bound = 64 * 1024
    structured = {
        "version": 2,
        "recovered": True,
        "patch_id": "patch_" + "0" * 32,
        "outcome": "applied",
        "failure_category": None,
        "session_id": "s" * (bound // 2),
        "tool_call_id": "c" * (bound // 2),
        "operations": [{"index": index, "status": "applied"} for index in range(3)],
        "diff": "",
        "diff_unavailable": True,
        "artifact_status": "unavailable_during_recovery",
        "artifact": None,
        "requires_fresh_read": False,
    }
    evidence = DurableToolRecoveryEvidence(
        "confirmed",
        ToolResult(content="Recovered patch.", structured=structured, is_error=False),
    )

    fitted = _fit_recovered_patch_evidence(evidence, bound)

    # Even an empty listing is too large here, so the short fields remain and
    # the result fits instead of failing the terminal payload limit.
    assert fitted.disposition == "confirmed"
    assert len(fitted.result.model_dump_json().encode("utf-8")) <= bound - 4 * 1024
    assert fitted.result.structured == {
        "version": 2,
        "recovered": True,
        "patch_id": "patch_" + "0" * 32,
        "outcome": "applied",
        "failure_category": None,
        "operation_count": 3,
        "manifest_truncated": True,
        "manifest_truncation_reasons": ["terminal_payload_bytes"],
        "diff": "",
        "diff_unavailable": True,
        "artifact_status": "unavailable_during_recovery",
        "artifact": None,
        "requires_fresh_read": False,
    }
