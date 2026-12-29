import asyncio

import pytest
from tests.core.test_managed_settings_controller import FakeCloud, _app

from cayu.cli._worker_drain import DrainRequest
from cayu.cli.worker import WorkerError, _invoke_worker


@pytest.mark.parametrize("first", ["schema_missing", "unreachable", "drain", "restart"])
def test_worker_startup_waits_for_settings(first, monkeypatch):
    cloud = FakeCloud()
    cloud.schema_missing = first != "unreachable"
    cloud.unreachable = first == "unreachable"
    app, _ = _app(cloud)
    controller = app.managed_settings_controller
    controller.poll_interval = 0.05
    observed = []

    async def entrypoint(app, stop):
        observed.append(app.config.run.max_steps)

    async def watch(drain):
        while controller.status == "stopped":
            await asyncio.sleep(0.01)
        assert observed == []
        if first == "drain":
            drain(DrainRequest(controller.release_id, None, None))
            return
        cloud.schema_missing = False
        cloud.unreachable = False
        if first == "restart":
            cloud.set(config__run__thinking__effort="high")
        else:
            cloud.set(config__run__max_steps=12)

    monkeypatch.setattr("cayu.cli.worker.watch_cloud_drain", watch)

    async def run():
        async with asyncio.timeout(10):
            return await _invoke_worker(entrypoint, app, name="settings", shutdown_grace_seconds=5)

    if first == "restart":
        with pytest.raises(WorkerError, match="Restart the worker"):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == 0
    assert observed == ([] if first in {"drain", "restart"} else [12])
    assert controller.status == "stopped"


@pytest.mark.parametrize("restart", [False, True])
def test_worker_checks_the_separate_evaluation_app_before_dispatch(restart):
    cloud = FakeCloud()
    app, _ = _app(cloud)
    cloud.schema_missing = True
    evaluation, _ = _app(cloud)
    cloud.schema_missing = False
    if restart:
        cloud.set(config__run__thinking__effort="high")
    else:
        cloud.set(config__run__max_steps=12)
    observed = []

    async def entrypoint(app, stop):
        observed.append((app.config.run.max_steps, evaluation.config.run.max_steps))

    async def run():
        return await _invoke_worker(
            entrypoint, app, name="settings", shutdown_grace_seconds=5, eval_apps=(evaluation,)
        )

    if restart:
        with pytest.raises(WorkerError, match="Restart the worker"):
            asyncio.run(run())
        assert not observed
    else:
        assert asyncio.run(run()) == 0
        assert observed == [(12, 12)]
    assert evaluation.managed_settings_controller.status == "stopped"
