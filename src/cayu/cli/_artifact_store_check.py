"""Report a `LocalArtifactStore` that Cayu Cloud would share between separate machines.

`LocalArtifactStore` orders publication, ownership changes and session-closure claims
with file locks in the temporary directory, which exclude only processes that share one
kernel and one temporary directory. On Cayu Cloud the `[web]` process, the `[worker]`
process and each `[[schedules]]` run are separate tasks that mount the same `/data`, and
a worker with `drain_seconds` runs beside its replacement during a deploy. Those
processes never see each other's locks. :func:`local_artifact_store_findings` reports
an app that registers a `LocalArtifactStore` when `cayu-cloud.toml` declares more than
one such process. `cayu check --deploy` runs it on the app it built.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from cayu.artifacts import LocalArtifactStore
from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

if TYPE_CHECKING:
    from cayu.applications import CayuApp

CODE = "LOCAL_ARTIFACT_STORE_ACROSS_MACHINES"


def local_artifact_store_findings(root: Path, app: CayuApp) -> tuple[ProjectDiagnostic, ...]:
    """Report ``app``'s `LocalArtifactStore`s when `cayu-cloud.toml` runs it on several machines.

    An unreadable manifest reports nothing here; `cayu check --deploy` reports it on its own.
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_project import CloudProjectManifest

    path = root / "cayu-cloud.toml"
    if not path.exists() and not path.is_symlink():
        return ()
    try:
        manifest = CloudProjectManifest.load(path)
    except CloudApiError:
        return ()
    processes: list[str] = []
    if manifest.web is not None:
        processes.append("[web]")
    if manifest.worker is not None:
        processes.append("[worker]")
        if manifest.worker.drain_seconds is not None:
            processes.append("the draining [worker] of the release it replaces")
    if manifest.schedules:
        count = len(manifest.schedules)
        processes.append(f"{count} [[schedules]] run{'' if count == 1 else 's'}")
    # Two schedules can run at the same time, each in a container of its own.
    if len(processes) < 2 and len(manifest.schedules) < 2:
        return ()
    environments = sorted(
        registration.spec.name
        for registration in app.list_environment_registrations()
        if isinstance(registration.environment.artifact_store, LocalArtifactStore)
        and registration.environment.artifact_store.shared_lock is None
    )
    if not environments:
        return ()
    names = ", ".join(environments)
    subject, verb = (
        ("The environment", "keeps") if len(environments) == 1 else ("The environments", "keep")
    )
    return (
        ProjectDiagnostic(
            code=CODE,
            severity=DiagnosticSeverity.INFO,
            subject="artifact store",
            path="cayu-cloud.toml",
            message=(
                f"{subject} {names} {verb} artifacts in a LocalArtifactStore, and "
                "cayu-cloud.toml runs the app in "
                f"separate processes that share /data: {', '.join(processes)}. "
                "LocalArtifactStore orders publication, pins, deletion and session "
                "closure only between processes on one machine, so a session deleted in "
                "one process can miss an artifact another process publishes into it at "
                "the same time, and the artifact outlives the session."
            ),
            hint=(
                "Keep artifacts in a store whose exclusion spans machines, such as "
                "S3ArtifactStore, before more than one of these processes publishes "
                "artifacts or deletes sessions."
            ),
            tags=("deploy",),
            parameters={"environments": environments, "processes": processes},
            documentation_anchor="cayu guide diagnostics#local-artifact-store-across-machines",
            verification_command="cayu check --deploy",
        ),
    )
