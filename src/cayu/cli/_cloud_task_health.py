"""What `cayu cloud service status` says about tasks held by a stopped worker."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cayu.cli._agent_commands import organization_words


def fenced_tasks_warning(
    service: Mapping[str, Any],
    application: str = "AGENT",
    *,
    organization: str | None = None,
    context: Path | None = None,
) -> str | None:
    """A warning naming the Agent's fenced tasks and how to settle them, or None.

    ``organization`` and ``context`` are what the command named, for the command it prints.

    Cayu Cloud returns ``task_health`` in the service status: the latest count the Agent's
    Runtime reported of tasks still claimed after their worker was lost. It is ``null`` until
    Cloud has read one, and an older Cloud doesn't send it.
    """

    health = service.get("task_health")
    if not isinstance(health, Mapping):
        return None
    count = health.get("fenced_after_worker_loss")
    if type(count) is not int or count < 1:
        return None
    command = ["cayu", "task", "fenced", "--application", application]
    if context is not None:
        command += ["--context", str(context)]
    command += organization_words(organization)
    # The Runtime stops counting at 100.
    tasks = f"{count} task" if count == 1 else f"{count} tasks"
    if health.get("complete") is False:
        tasks = f"{tasks} or more"
    return (
        f"{tasks} stayed claimed after the worker running them stopped, as when a deploy or a "
        "pause stops the worker during a task. No worker runs them again until they are settled, "
        "which may happen by itself. "
        f"`{shlex.join(command)}` "
        "says how and when for each: from Cayu "
        "Cloud's record that its worker's run stopped (`--settle` handles eligible tasks), by the "
        "Agent's own worker when it declares it is the only one "
        "(`--reconcile-abandoned-after-seconds`), or by a person, for whom "
        "`cayu inspect --fenced-tasks` gives the step."
    )
