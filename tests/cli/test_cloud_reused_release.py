"""`cayu cloud deploy` of unchanged source that Cayu Cloud resolves to an earlier Release.

Cloud answers an unchanged-source deploy with the Release it already built. When that
Release was promoted long ago, no promotion finalizer is going to publish it again, so
the deploy must either start the Agent service itself or say why it can't, instead of
polling a missing service until the wait expires.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cayu.cli import _cloud_project as cloud_project
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_evidence import EvidenceRecorder

_MANIFEST = """
schema_version = 2
application = "smoke-agent"
name = "Smoke Agent"
version = "0.1.0"
entrypoint = "python -m smoke"
capabilities = ["model.generate"]
cpu_millis = 512
memory_mb = 1024
timeout_seconds = 600
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"
[web]
command = "python -m smoke.web"
port = 8000
"""


def _project(tmp_path: Path) -> cloud_project.ResolvedCloudProject:
    return cloud_project.ResolvedCloudProject(
        root=None,
        manifest_path=tmp_path / "cayu-cloud.toml",
        manifest=cloud_project.CloudProjectManifest.loads(_MANIFEST),
        repository="https://github.com/example/smoke-agent",
        revision="c" * 40,
    )


def _not_found() -> CloudApiError:
    return CloudApiError(
        "api_request_rejected", "Cayu Cloud API returned HTTP 404.", status_code=404
    )


class ReusingCloud:
    """Cloud whose deployment create replays an earlier Release."""

    def __init__(
        self,
        *,
        replay_status: str = "promoted",
        current: str | None = "dep_existing",
        service: dict[str, Any] | None = None,
        starting_reads: int = 1,
        publication_error: dict[str, Any] | None = None,
    ) -> None:
        self.replay_status = replay_status
        self.current = current
        self.service = service
        self.starting_reads = starting_reads
        self.publication_error = publication_error
        # What Cloud records of the session choice the Release publishes under.
        self.session_fields: dict[str, Any] = {}
        self.requests: list[tuple[str, str]] = []
        self.payloads: dict[str, Any] = {}

    def _agent(self) -> dict[str, Any]:
        return {
            "current_deployment_id": self.current,
            "id": "smoke-agent",
            "name": "Smoke Agent",
            "revision": 7,
        }

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        self.requests.append((method, path))
        if "payload" in kwargs:
            self.payloads[f"{method} {path}"] = kwargs["payload"]
        if path == "/v1/applications":
            return {"items": [self._agent()]}
        if method == "GET" and path == "/v1/applications/smoke-agent":
            return self._agent()
        if method == "POST" and path.endswith("/dep_existing/rollback"):
            self.current = "dep_existing"
            payload = kwargs.get("payload") or {}
            if "session_policy" in payload:
                self.session_fields = {
                    "session_policy": {
                        "acknowledge_sessions": [],
                        "mode": payload["session_policy"],
                        "source": "explicit",
                        "wait_seconds": 900,
                    },
                    "session_preflight": {"state": "clear"},
                }
            return {**self._agent(), "revision": 8}
        if method == "POST" and path.endswith("/dep_existing/retry"):
            # Cloud publishes the Release again and selects it once its checks pass.
            self.publication_error = None
            self.replay_status = "promoted"
            self.current = "dep_existing"
            self.service = {"deployment_id": "dep_existing", "issues": [], "status": "deploying"}
            return {"id": "dep_existing", "publication_error": None, "status": "promoted"}
        if method == "POST" and path.endswith("/deployments"):
            return {"id": "dep_existing", "status": self.replay_status}
        if method == "POST" and path.endswith("/dep_existing/promote"):
            self.replay_status = "promoted"
            self.current = "dep_existing"
            return {"current_deployment_id": "dep_existing", "id": "smoke-agent", "revision": 8}
        if method == "GET" and path.endswith("/deployments/dep_existing"):
            return {
                "id": "dep_existing",
                "publication_error": self.publication_error,
                "status": self.replay_status,
                **self.session_fields,
            }
        if method == "PUT" and path.endswith("/service"):
            # Cloud queues publication of the selected Release.
            self.service = {"deployment_id": self.current, "issues": [], "status": "deploying"}
            return dict(self.service)
        if method == "GET" and path.endswith("/service"):
            if self.service is None:
                raise _not_found()
            if self.service["status"] == "deploying":
                if self.starting_reads:
                    self.starting_reads -= 1
                else:
                    self.service = {**self.service, "status": "running"}
            return dict(self.service)
        if method == "GET" and path.endswith("/models"):
            return {}
        raise AssertionError(f"unexpected Cloud request: {method} {path}")

    def count(self, method: str, suffix: str) -> int:
        return sum(1 for m, p in self.requests if m == method and p.endswith(suffix))


def _deploy(
    client: ReusingCloud,
    tmp_path: Path,
    *,
    no_wait: bool = False,
    sleeps: list[float] | None = None,
) -> dict[str, Any]:
    clock = iter(range(0, 10_000, 5))
    return cloud_cli._deploy(
        SimpleNamespace(
            application=None,
            no_promote=False,
            no_wait=no_wait,
            poll_seconds=5.0,
            wait_seconds=600.0,
        ),
        client=client,  # type: ignore[arg-type]
        recorder=EvidenceRecorder(tmp_path / "evidence"),
        project=_project(tmp_path),
        sleep=(lambda _: None) if sleeps is None else sleeps.append,
        monotonic=lambda: float(next(clock)),
    )


def test_reused_selected_release_without_a_service_starts_it(tmp_path: Path) -> None:
    client = ReusingCloud(service=None)

    result = _deploy(client, tmp_path)["result"]

    assert client.count("PUT", "/service") == 1
    assert result["service_publication_requested"] is True
    assert result["service"] == {"deployment_id": "dep_existing", "issues": [], "status": "running"}
    assert result["service_publication_pending"] is False
    assert client.count("POST", "/promote") == 0


def test_reused_selected_release_without_a_service_starts_it_without_waiting(
    tmp_path: Path,
) -> None:
    client = ReusingCloud(service=None)
    sleeps: list[float] = []

    result = _deploy(client, tmp_path, no_wait=True, sleeps=sleeps)["result"]

    assert client.count("PUT", "/service") == 1
    assert result["service_publication_requested"] is True
    assert result["service"]["status"] == "deploying"
    assert result["service_publication_pending"] is False
    assert sleeps == []


def test_reused_release_already_running_is_left_alone(tmp_path: Path) -> None:
    client = ReusingCloud(
        service={"deployment_id": "dep_existing", "issues": [], "status": "running"}
    )

    result = _deploy(client, tmp_path)["result"]

    assert client.count("PUT", "/service") == 0
    assert result["service_publication_requested"] is False
    assert result["service"]["status"] == "running"


@pytest.mark.parametrize("no_wait", [False, True])
@pytest.mark.parametrize("transient_read", [False, True])
def test_reused_selected_sleeping_release_succeeds_without_waking(
    tmp_path: Path, no_wait: bool, transient_read: bool
) -> None:
    client = ReusingCloud(
        service={"deployment_id": "dep_existing", "issues": [], "status": "sleeping"}
    )
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if (
            transient_read
            and method == "GET"
            and path.endswith("/service")
            # The first read is the deploy's check for running tasks, before the upload.
            and client.count("GET", "/service") == 1
        ):
            client.requests.append((method, path))
            raise CloudApiError(
                "api_request_rejected", "Cayu Cloud API returned HTTP 503.", status_code=503
            )
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]
    sleeps: list[float] = []
    result = _deploy(client, tmp_path, no_wait=no_wait, sleeps=sleeps)["result"]

    assert client.count("PUT", "/service") == 0
    assert client.count("POST", "/promote") == 0
    assert client.count("POST", "/service/wake") == 0
    assert result["service_publication_requested"] is False
    if no_wait and transient_read:
        assert result["service_publication_pending"] is True
        assert result["service"] is None
    else:
        assert result["service"]["status"] == "sleeping"
        assert result["service_publication_pending"] is False
        assert result["message"] == "The Agent is asleep and wakes on its next request."
    assert sleeps == ([5.0] if transient_read and not no_wait else [])


def test_sleeping_service_does_not_finish_a_fresh_release(tmp_path: Path) -> None:
    client = ReusingCloud(
        replay_status="smoke_tested",
        service={"deployment_id": "dep_existing", "issues": [], "status": "sleeping"},
    )
    sleeps: list[float] = []
    with pytest.raises(cloud_cli._CloudServiceStillRunningError):
        _deploy(client, tmp_path, sleeps=sleeps)
    assert sleeps
    assert client.count("PUT", "/service") == 0


@pytest.mark.parametrize("reread", [False, True])
@pytest.mark.parametrize("status", ["running", "sleeping"])
def test_selected_release_another_release_still_serves_is_published(
    tmp_path: Path, reread: bool, status: str
) -> None:
    # A deploy selected the Release and stopped before Cloud queued its publication, so the
    # service still runs the Release before it.
    client = ReusingCloud(
        current="dep_old" if reread else "dep_existing",
        service={"deployment_id": "dep_old", "issues": [], "status": status},
    )
    # Cloud checked the sessions and nothing holds the publication.
    client.session_fields = {"session_preflight": {"state": "clear"}}
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "GET" and path == "/v1/applications/smoke-agent":
            # Selected after this deploy read the Agent.
            client.current = "dep_existing"
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("PUT", "/service") == 1
    assert client.count("POST", "/rollback") == 0
    assert client.count("POST", "/retry") == 0
    assert result["service_publication_requested"] is True
    assert result["service"] == {"deployment_id": "dep_existing", "issues": [], "status": "running"}
    assert "selected_existing_release" not in result


@pytest.mark.parametrize(
    "preflight",
    [
        # Cloud holds the publication for the serving release's unfinished sessions.
        {"message": "Waiting for 1 unfinished session.", "state": "waiting"},
        # Cloud hasn't checked the sessions yet: its own publication is still to come.
        None,
    ],
)
def test_selected_release_cloud_is_still_publishing_is_not_published_again(
    tmp_path: Path, preflight: dict[str, Any] | None
) -> None:
    client = ReusingCloud(
        current="dep_existing",
        service={"deployment_id": "dep_old", "issues": [], "status": "running"},
    )
    client.session_fields = {} if preflight is None else {"session_preflight": preflight}

    result = _deploy(client, tmp_path, no_wait=True)["result"]

    assert client.count("PUT", "/service") == 0
    assert result["service_publication_requested"] is False
    assert result["service_publication_pending"] is True


@pytest.mark.parametrize("no_wait", [False, True])
@pytest.mark.parametrize("current", ["dep_newer", None])
def test_reused_release_that_is_not_selected_is_selected_and_published(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    current: str | None,
    no_wait: bool,
) -> None:
    client = ReusingCloud(
        current=current,
        service=None
        if current is None
        else {"deployment_id": current, "issues": [], "status": "running"},
    )

    result = _deploy(client, tmp_path, no_wait=no_wait)["result"]

    # Selected at the revision read afresh, as `rollback` selects it, then published.
    assert client.payloads[
        "POST /v1/applications/smoke-agent/deployments/dep_existing/rollback"
    ] == {"expected_application_revision": 7}
    rollback = client.requests.index(
        ("POST", "/v1/applications/smoke-agent/deployments/dep_existing/rollback")
    )
    assert client.requests.index(("PUT", "/v1/applications/smoke-agent/service")) > rollback
    assert client.count("PUT", "/service") == 1
    assert client.count("POST", "/retry") == 0
    assert result["selected_existing_release"] == {
        "deployment_id": "dep_existing",
        "previous_deployment_id": current,
    }
    assert result["application"]["current_deployment_id"] == "dep_existing"
    assert result["service_publication_requested"] is True
    assert result["service"]["deployment_id"] == "dep_existing"
    assert result["service"]["status"] == ("deploying" if no_wait else "running")
    assert result["service_publication_pending"] is False
    assert (
        "cayu cloud: This source is already Release dep_existing; Cayu Cloud selected it "
        "again and is publishing it."
    ) in capsys.readouterr().err


def test_reused_release_superseded_while_it_waited_is_selected_again(tmp_path: Path) -> None:
    # Another Release was selected while this one's publication waited for sessions.
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
    )
    client.session_fields = {
        "session_preflight": {
            "message": "Another release was selected.",
            "state": "superseded",
        }
    }

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/dep_existing/rollback") == 1
    assert client.count("PUT", "/service") == 1
    assert result["selected_existing_release"] == {
        "deployment_id": "dep_existing",
        "previous_deployment_id": "dep_newer",
    }
    assert result["service"] == {"deployment_id": "dep_existing", "issues": [], "status": "running"}


def test_reused_release_the_agent_selected_since_is_left_as_it_is(tmp_path: Path) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_existing", "issues": [], "status": "running"},
    )
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "GET" and path == "/v1/applications/smoke-agent":
            # Another deploy selected it after this one read the Agent.
            client.current = "dep_existing"
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/rollback") == 0
    assert client.count("POST", "/retry") == 0
    assert client.count("PUT", "/service") == 0
    assert "selected_existing_release" not in result
    assert result["service_publication_requested"] is False
    assert result["service"]["status"] == "running"


_REFUSED_PUBLICATION = {
    "code": "unfinished_sessions",
    "hint": "Answer or finish the sessions and retry.",
    "message": "Sessions on the serving release are mid-step.",
}


def test_reused_release_whose_publication_was_refused_is_retried(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
        publication_error=_REFUSED_PUBLICATION,
    )

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/dep_existing/retry") == 1
    assert client.count("POST", "/rollback") == 0
    # Cloud publishes a retried Release itself.
    assert client.count("PUT", "/service") == 0
    assert result["retry"] == {
        "deployment_id": "dep_existing",
        "failure_code": "unfinished_sessions",
        "previous_deployment_id": "dep_existing",
        "reason": "Sessions on the serving release are mid-step.",
    }
    assert "selected_existing_release" not in result
    assert result["service"] == {"deployment_id": "dep_existing", "issues": [], "status": "running"}
    assert "is publishing it again and selects it once its checks pass" in (capsys.readouterr().err)


@pytest.mark.parametrize(
    ("publication_error", "flag"),
    [
        (
            {
                "acknowledge_sessions": ["*"],
                "code": "unfinished_sessions",
                "hint": "Answer or finish the sessions and retry.",
                "message": "Sessions on the serving release are mid-step.",
            },
            "--acknowledge-session '*'",
        ),
        (
            {
                "acknowledge_breaking": [115],
                "code": "storage_breaking_acknowledgement_required",
                "hint": "Acknowledge breaking storage revision 115 and retry.",
                "message": "This release needs a breaking storage migration.",
            },
            "--acknowledge-breaking 115",
        ),
    ],
)
def test_reused_release_whose_publication_needs_an_acknowledgement_is_not_retried(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    publication_error: dict[str, Any],
    flag: str,
) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
        publication_error=publication_error,
    )

    with pytest.raises(CloudApiError) as raised:
        _deploy(client, tmp_path)

    # Without the acknowledgement Cloud would refuse the retry again.
    assert client.count("POST", "/retry") == 0
    assert client.count("POST", "/rollback") == 0
    assert client.count("PUT", "/service") == 0
    assert cloud_cli._cloud_failure(raised.value) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "service_publication_failed"
    assert error["message"].startswith(publication_error["message"])
    assert f"`cayu cloud deploy` again with `{flag}`" in error["message"] or (
        f"with `cayu cloud deploy {flag}` retries it." in error["message"]
    )


@pytest.mark.parametrize(
    ("status", "current", "publication_error"),
    [
        # Refused before Cloud selected it, for unfinished sessions.
        ("smoke_tested", "dep_old", _REFUSED_PUBLICATION),
        # Selected, then its publication failed.
        (
            "promoted",
            "dep_existing",
            {
                "code": "database_migration_failed",
                "hint": "Read the migration output in the release logs.",
                "message": "The database migration failed.",
            },
        ),
    ],
)
def test_redeploying_a_release_whose_publication_was_refused_retries_it(
    tmp_path: Path, status: str, current: str, publication_error: dict[str, Any]
) -> None:
    client = ReusingCloud(
        replay_status=status,
        current=current,
        service={"deployment_id": "dep_old", "issues": [], "status": "running"},
        publication_error=publication_error,
    )
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/deployments"):
            client.requests.append((method, path))
            # Cloud answers unchanged source with the Release it refused to publish.
            return {"id": "dep_existing", "publication_error": publication_error, "status": status}
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/dep_existing/retry") == 1
    assert client.count("POST", "/promote") == 0
    assert client.count("POST", "/rollback") == 0
    assert client.count("PUT", "/service") == 0
    assert result["retry"]["failure_code"] == publication_error["code"]
    assert result["service"] == {"deployment_id": "dep_existing", "issues": [], "status": "running"}


def test_selecting_a_reused_release_carries_and_checks_the_session_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
    )
    clock = iter(range(0, 10_000, 5))

    result = cloud_cli._deploy(
        SimpleNamespace(
            application=None,
            no_promote=False,
            no_wait=False,
            poll_seconds=5.0,
            session_policy="block",
            wait_seconds=600.0,
        ),
        client=client,  # type: ignore[arg-type]
        recorder=EvidenceRecorder(tmp_path / "evidence"),
        project=_project(tmp_path),
        sleep=lambda _: None,
        monotonic=lambda: float(next(clock)),
    )["result"]

    assert client.payloads[
        "POST /v1/applications/smoke-agent/deployments/dep_existing/rollback"
    ] == {
        "expected_application_revision": 7,
        "session_policy": "block",
    }
    # Cloud applied the choice, so nothing says it didn't.
    assert "not_applied" not in result
    assert result["deployment"]["session_policy"]["mode"] == "block"
    assert "did not apply" not in capsys.readouterr().err


def test_reused_release_whose_publication_cannot_be_retried_stops_with_clouds_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
        publication_error={
            "code": "candidate_expired",
            "hint": "Change `version` in cayu-cloud.toml and deploy again.",
            "message": "This Release's runtime is no longer kept.",
            "retryable": False,
        },
    )

    with pytest.raises(CloudApiError) as raised:
        _deploy(client, tmp_path)

    assert client.count("POST", "/retry") == 0
    assert client.count("POST", "/rollback") == 0
    assert client.count("PUT", "/service") == 0
    assert cloud_cli._cloud_failure(raised.value) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "service_publication_failed"
    assert error["message"] == (
        "This Release's runtime is no longer kept. Change `version` in cayu-cloud.toml and "
        "deploy again."
    )
    assert "retry" not in error["commands"]


def test_reused_release_cloud_refuses_to_select_says_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
    )
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/rollback"):
            client.requests.append((method, path))
            raise CloudApiError(
                "api_request_rejected",
                "Cayu Cloud API returned HTTP 409.",
                status_code=409,
                detail="The release's runtime artifact is no longer retained.",
            )
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    with pytest.raises(CloudApiError) as raised:
        _deploy(client, tmp_path)

    assert client.count("PUT", "/service") == 0
    assert cloud_cli._cloud_failure(raised.value) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "release_not_selected"
    assert error["current_deployment_id"] == "dep_newer"
    assert error["message"] == (
        "This source is already Release dep_existing, but the Agent's selected Release is "
        "dep_newer and Cayu Cloud can't select the reused one: The release's runtime "
        "artifact is no longer retained. To build a new Release, change the source or "
        "`version` in cayu-cloud.toml."
    )
    assert "rollback" not in error["message"]
    assert error["commands"] == {
        "status": "cayu cloud service status --application smoke-agent",
    }


def test_new_source_builds_a_new_release_while_another_is_selected(tmp_path: Path) -> None:
    client = ReusingCloud(
        replay_status="accepted",
        current="dep_newer",
        service={"deployment_id": "dep_newer", "issues": [], "status": "running"},
    )
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if (
            method == "GET"
            and path.endswith("/deployments/dep_existing")
            and client.replay_status == "accepted"
        ):
            client.replay_status = "smoke_tested"
        if method == "POST" and path.endswith("/dep_existing/promote"):
            client.service = {"deployment_id": "dep_existing", "issues": [], "status": "running"}
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/dep_existing/promote") == 1
    assert client.count("POST", "/rollback") == 0
    assert client.count("POST", "/retry") == 0
    assert "selected_existing_release" not in result
    assert result["service"]["deployment_id"] == "dep_existing"


def test_freshly_promoted_release_leaves_publication_to_cloud(tmp_path: Path) -> None:
    client = ReusingCloud(replay_status="smoke_tested", current=None, service=None)
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "GET" and path.endswith("/service") and client.service is None:
            client.requests.append((method, path))
            # Cloud's promotion finalizer publishes the service on its own.
            client.service = {"deployment_id": "dep_existing", "issues": [], "status": "deploying"}
            raise _not_found()
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("POST", "/dep_existing/promote") == 1
    assert client.count("PUT", "/service") == 0
    assert result["service_publication_requested"] is False
    assert result["service"]["status"] == "running"


def test_transient_service_read_keeps_polling_instead_of_publishing(tmp_path: Path) -> None:
    client = ReusingCloud(
        service={"deployment_id": "dep_existing", "issues": [], "status": "running"}
    )
    original = client.request
    unavailable = {"reads": 1}

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if path.endswith("/service") and (method == "PUT" or unavailable["reads"]):
            client.requests.append((method, path))
            if method == "GET":
                unavailable["reads"] -= 1
            raise CloudApiError(
                "api_request_rejected", "Cayu Cloud API returned HTTP 503.", status_code=503
            )
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert client.count("PUT", "/service") == 0
    assert result["service_publication_requested"] is False
    assert result["service"]["status"] == "running"


def test_promoted_retry_found_from_a_failed_original_is_treated_as_reused(
    tmp_path: Path,
) -> None:
    client = ReusingCloud(current="dep_retry", service=None)
    original = client.request
    family = {
        "manifest_digest": "d" * 64,
        "policy_version": "v1",
    }

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/deployments"):
            client.requests.append((method, path))
            # Unchanged source replays the failed original Release...
            return {"id": "dep_existing", "status": "failed", "version": "0.1.0", **family}
        if method == "GET" and path.endswith("/deployments"):
            client.requests.append((method, path))
            # ...whose retry was promoted and selected by an earlier deploy.
            return {
                "items": [
                    {
                        "created_at": "2026-10-04T00:00:00Z",
                        "id": "dep_retry",
                        "status": "promoted",
                        "version": "0.1.0-retry-1",
                        **family,
                    }
                ],
                "next_cursor": None,
            }
        if method == "GET" and path.endswith("/deployments/dep_retry"):
            client.requests.append((method, path))
            return {"id": "dep_retry", "publication_error": None, "status": "promoted"}
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert result["deployment"]["id"] == "dep_retry"
    assert client.count("PUT", "/service") == 1
    assert result["service_publication_requested"] is True
    assert result["service"]["status"] == "running"


def test_unchanged_source_says_which_release_already_has_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The Agent's selected Release already has this source and its web process sleeps.
    # The deploy says so and returns without waiting.
    client = ReusingCloud(
        service={"deployment_id": "dep_existing", "issues": [], "status": "sleeping"}
    )
    sleeps: list[float] = []

    result = _deploy(client, tmp_path, sleeps=sleeps)["result"]

    assert sleeps == []
    assert result["unchanged_source"] == {
        "deployment_id": "dep_existing",
        "message": (
            "This source is unchanged: Cayu Cloud already built it as Release dep_existing, "
            "so it reused that Release instead of building a new one. To build a new "
            "Release, change the source or `version` in cayu-cloud.toml."
        ),
        "status": "promoted",
    }
    assert f"cayu cloud: {result['unchanged_source']['message']}" in capsys.readouterr().err


def test_unchanged_source_still_building_is_followed_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        replay_status="image_built",
        current="dep_older",
        service={"deployment_id": "dep_older", "issues": [], "status": "running"},
    )
    original = client.request
    statuses = iter(["image_built", "image_built", "smoke_tested"])

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if (
            method == "GET"
            and path.endswith("/deployments/dep_existing")
            and client.replay_status != "promoted"
        ):
            client.replay_status = next(statuses)
        if method == "POST" and path.endswith("/dep_existing/promote"):
            client.service = {"deployment_id": "dep_existing", "issues": [], "status": "running"}
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert result["deployment"]["status"] == "promoted"
    assert result["unchanged_source"]["status"] == "image_built"
    err = capsys.readouterr().err
    assert (
        "cayu cloud: This source is already Release dep_existing, which Cayu Cloud reports "
        "as `image_built`, so this deploy follows that Release instead of building a new one."
    ) in err
    # The wait says what it waits for once, not on every unchanged poll.
    assert err.count("Waiting up to 600s for Release dep_existing to be ready") == 1


def test_a_new_release_is_not_reported_as_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(replay_status="accepted", current=None, service=None)
    original = client.request

    def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if (
            method == "GET"
            and path.endswith("/deployments/dep_existing")
            and client.replay_status == "accepted"
        ):
            client.replay_status = "smoke_tested"
        if method == "POST" and path.endswith("/dep_existing/promote"):
            client.service = {"deployment_id": "dep_existing", "issues": [], "status": "running"}
        return original(method, path, **kwargs)

    client.request = request  # type: ignore[method-assign]

    result = _deploy(client, tmp_path)["result"]

    assert result["deployment"]["status"] == "promoted"
    assert "unchanged_source" not in result
    assert "unchanged" not in capsys.readouterr().err


def test_a_reused_release_whose_service_never_settles_ends_the_wait_and_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = ReusingCloud(
        service={"deployment_id": "dep_existing", "issues": [], "status": "stopping"}
    )
    sleeps: list[float] = []

    with pytest.raises(cloud_cli._CloudServiceStillRunningError) as raised:
        _deploy(client, tmp_path, sleeps=sleeps)

    # Bounded by --wait-seconds (600 here), polled every --poll-seconds.
    assert 0 < len(sleeps) <= 600 / 5
    assert cloud_cli._cloud_failure(raised.value) == 2
    streams = capsys.readouterr()
    waiting_for = (
        "the Agent's service on Release dep_existing to be running; Cayu Cloud reports it as "
        "`stopping`"
    )
    assert streams.err.count(f"cayu cloud: Waiting up to 600s for {waiting_for}.") == 1
    error = json.loads(streams.out)["error"]
    assert error["category"] == "service_still_starting"
    assert error["status"] == "stopping"
    assert f"The CLI was waiting for {waiting_for}." in error["message"]


def test_a_service_wait_names_the_release_it_waits_for_and_the_one_still_serving(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Client:
        def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            if path.endswith("/deployments/dep_new"):
                return {"id": "dep_new", "publication_error": None, "status": "promoted"}
            return {"deployment_id": "dep_old", "issues": [], "status": "running"}

    clock = iter(range(0, 10_000, 5))
    with pytest.raises(cloud_cli._CloudServiceStillRunningError) as raised:
        cloud_cli._wait_for_service(
            Client(),  # type: ignore[arg-type]
            application_id="smoke-agent",
            initial={"deployment_id": "dep_old", "issues": [], "status": "running"},
            expected_deployment_id="dep_new",
            poll_seconds=5.0,
            wait_seconds=20.0,
            sleep=lambda _: None,
            monotonic=lambda: float(next(clock)),
        )

    waiting_for = "the Agent's service to run Release dep_new; it still runs Release dep_old"
    assert capsys.readouterr().err.count(f"Waiting up to 20s for {waiting_for}.") == 1
    assert f"The CLI was waiting for {waiting_for}." in str(raised.value)
