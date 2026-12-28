"""A sandbox behind managed egress is closed although its files are no longer to be copied."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from tests.runtime.test_egress_factory import _RetryingLifecycleAdapter, _virtual_factory

from cayu.environments._copy_back_guard import CopyBackGuard, CopyBackSettled, copy_back_guard
from cayu.environments.bindings import SyncBinding
from cayu.environments.factory import EnvironmentFactoryRequest
from cayu.workspaces import LocalWorkspace


@pytest.mark.parametrize("settled_at", ["admission", "the first write"])
def test_a_settled_copy_back_still_closes_the_runner(tmp_path: Path, settled_at: str) -> None:
    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    (tmp_path / "source" / "state.txt").write_text("newer")
    source = LocalWorkspace(tmp_path / "source", workspace_id="source")
    inner = SyncBinding(
        target_workspace=LocalWorkspace(tmp_path / "target", workspace_id="fixed-target")
    )
    adapter = _RetryingLifecycleAdapter(first_error=RuntimeError("runner still live"))
    checks = 0

    async def check() -> None:
        nonlocal checks
        checks += 1
        if settled_at == "admission" or checks % 2 == 0:
            raise CopyBackSettled("settled")

    async def workspace_factory(_runner):  # type: ignore[no-untyped-def]
        return source

    async def run() -> None:
        result = await _virtual_factory(
            adapter=adapter, workspace_factory=workspace_factory, inner_binding=inner
        ).create(
            EnvironmentFactoryRequest(
                session_id="late", agent_name="agent", environment_name="egress-env"
            )
        )
        binding, runner = result.environment.binding, result.environment.runner
        assert binding is not None and runner is not None
        bound = await binding.bind(source, runner, session_id="late")
        (tmp_path / "target" / "state.txt").write_text("older")
        # A failed teardown is an error as ever, and the next attempt finishes it.
        for error in ("runner still live", None):
            token = copy_back_guard.set(CopyBackGuard(check))
            try:
                if error is None:
                    assert await binding.finalize(bound, outcome="completed") is None
                else:
                    with pytest.raises(RuntimeError, match=error):
                        await binding.finalize(bound, outcome="completed")
                    assert binding.abandon(bound) is False
            finally:
                copy_back_guard.reset(token)
        assert binding.abandon(bound) is True
        assert adapter.torn_down == 1
        assert inner._states == {}
        assert (tmp_path / "source" / "state.txt").read_text() == "newer"

    asyncio.run(run())
