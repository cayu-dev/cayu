"""`cayu cloud deploy` and promoted Compound changes its source would drop.

Cayu Cloud refuses a deploy whose source drops a change a person promoted (HTTP 409
`drops_kept_change`). The deploy shows the changes and the two ways forward: pull each change
into the source, or deploy again acknowledging each with `--acknowledge-dropped-change`, which
is sent as `acknowledge_dropped_changes` wherever a Release is created and nowhere else.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, _cloud_project, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_AGENT = "smoke-agent"
_APP = f"/v1/applications/{_AGENT}"
_CREATE = ("POST", f"{_APP}/deployments")
_UPLOADS = ("POST", "/v1/source-bundles/uploads")
_UPLOAD_URL = "https://uploads.example.test/signed"
_REPOSITORY = "acme/desk-repo"
_BUILD = ("POST", f"{_APP}/deployments/repository")
_PREVIEW = ("POST", "/v1/repositories/manifest")
_SHA = "1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b"
_CHANGE = "a" * 64
_OTHER = "b" * 64
_MISSION = "m-0123456789abcdef"
_PROMOTED_IN = "dep_candidate1"
_BUNDLE = b"agent-archive"
_DIGEST = hashlib.sha256(_BUNDLE).hexdigest()

_MANIFEST = """
schema_version = 1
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
"""

Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    """Cloud's answers to each route, in order; the last one stands once the others are used."""

    def __init__(self, routes: dict[tuple[str, str], list[Answer]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "uploads.example.test":
            return httpx.Response(200)
        answers = self.routes.get((request.method, request.url.path))
        if answers is None:
            raise AssertionError(f"unexpected {request.method} {request.url.path}")
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        return answer if isinstance(answer, httpx.Response) else answer(request)

    def sent(self, route: tuple[str, str]) -> list[httpx.Request]:
        return [r for r in self.requests if (r.method, r.url.path) == route]


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], list[Answer]]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.setenv("CAYU_CLOUD_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_ORGANIZATION", raising=False)
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "agent"
    project.mkdir()
    resolved = _cloud_project.ResolvedCloudProject(
        root=project,
        manifest_path=project / "cayu-cloud.toml",
        manifest=_cloud_project.CloudProjectManifest.loads(_MANIFEST),
        repository="cayu-cloud://source-bundles/sha256/" + _DIGEST,
        revision=_DIGEST[:40],
        bundle=_BUNDLE,
        content_digest="sha256:" + _DIGEST,
        git_source={"commit_sha": "c" * 40, "branch": "main", "remote_url": None, "dirty": False},
    )
    monkeypatch.setattr(cloud_cli, "resolve_project", lambda *_args, **_kwargs: resolved)
    monkeypatch.setattr(cloud_cli, "_deploy_check", lambda *_args, **_kwargs: None)

    def install(routes: dict[tuple[str, str], list[Answer]]) -> _Cloud:
        fake = _Cloud(routes)
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _agents() -> httpx.Response:
    return httpx.Response(
        200, json={"items": [{"id": _AGENT, "name": "Smoke Agent", "revision": 1}]}
    )


def _upload() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "content_digest": "sha256:" + _DIGEST,
            "repository": "cayu-cloud://source-bundles/sha256/" + _DIGEST,
            "revision": _DIGEST[:40],
            "size_bytes": len(_BUNDLE),
            "upload_url": _UPLOAD_URL,
        },
    )


def _release(request: httpx.Request | None = None) -> httpx.Response:
    return httpx.Response(201, json={"id": "dep_new1", "status": "accepted"})


def _local_routes(*create: Answer) -> dict[tuple[str, str], list[Answer]]:
    return {
        ("GET", "/v1/applications"): [_agents()],
        _UPLOADS: [_upload()],
        _CREATE: list(create) or [_release],
    }


def _refusal(status: int, code: str, message: str, **extra: object) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message, **extra}})


def _dropped(*changes: str, paths: int = 2, mission: str = _MISSION) -> httpx.Response:
    listed = [f"agent/prompts/p{index}.md" for index in range(paths)]
    return _refusal(
        409,
        "drops_kept_change",
        f"This source would drop change {changes[0]} of mission {_MISSION}, promoted in "
        f"Release {_PROMOTED_IN} (agent/prompts/p0.md). Put the change in the source you "
        "deploy, or deploy again acknowledging it by id (acknowledge_dropped_changes).",
        changes=[
            {
                "change_id": change,
                "mission_id": mission,
                "release_id": _PROMOTED_IN,
                "paths": listed[:20],
                "paths_total": paths,
            }
            for change in changes
        ],
    )


def _validation(location: str, kind: str = "extra_forbidden") -> httpx.Response:
    return httpx.Response(
        422,
        json={
            "detail": [
                {
                    "type": kind,
                    "loc": location.split("."),
                    "msg": "Extra inputs are not permitted",
                }
            ]
        },
    )


def _deploy(*options: str, source: str = "agent") -> int:
    return main(["cloud", "deploy", source, "--no-wait", *options])


def _sent(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


def _error(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)["error"]


def test_no_acknowledgement_is_sent_without_the_flag(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes())
    assert _deploy() == 0
    (create,) = fake.sent(_CREATE)
    assert "acknowledge_dropped_changes" not in _sent(create)


def test_a_local_deploy_sends_each_change_once_and_its_repeat_replays_the_same_request(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes())
    options = (
        "--acknowledge-dropped-change",
        _OTHER,
        "--acknowledge-dropped-change",
        _CHANGE,
        "--acknowledge-dropped-change",
        _OTHER,
    )
    assert _deploy(*options) == 0
    capsys.readouterr()
    assert _deploy(*options) == 0

    first, second = fake.sent(_CREATE)
    assert _sent(first)["acknowledge_dropped_changes"] == [_CHANGE, _OTHER]
    assert _sent(second) == _sent(first)
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]


def test_the_acknowledgement_is_part_of_the_key_only_when_given(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes())
    assert _deploy() == 0
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 0
    without, given = fake.sent(_CREATE)
    assert without.headers["Idempotency-Key"] == cloud_cli._deployment_idempotency_key(
        application_id=_AGENT, version="0.1.0", revision=_DIGEST[:40]
    )
    assert given.headers["Idempotency-Key"] != without.headers["Idempotency-Key"]


def test_a_resend_without_the_git_statement_keeps_the_acknowledgement(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes(_validation("body.git_source"), _release))
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 0
    first, second = fake.sent(_CREATE)
    assert "git_source" in _sent(first) and "git_source" not in _sent(second)
    assert _sent(second)["acknowledge_dropped_changes"] == [_CHANGE]
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]


def test_a_staged_candidate_sends_the_acknowledgement(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    candidate = httpx.Response(
        201,
        json={
            "id": "dep_new1",
            "status": "accepted",
            "candidate": {"evaluated_against_deployment_id": None},
        },
    )
    fake = cloud(_local_routes(candidate))
    _deploy(
        "--no-promote",
        "--evaluated-against",
        "none",
        "--acknowledge-dropped-change",
        _CHANGE,
    )
    (create,) = fake.sent(_CREATE)
    assert _sent(create)["acknowledge_dropped_changes"] == [_CHANGE]
    assert "candidate" in _sent(create)


@pytest.mark.parametrize(
    "value",
    ["A" * 64, "a" * 63, "a" * 65, "g" * 64, "a" * 40, ""],
    ids=["uppercase", "short", "long", "not-hex", "commit-sha", "empty"],
)
def test_a_change_id_that_isnt_one_is_refused_before_anything_is_sent(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str], value: str
) -> None:
    fake = cloud(_local_routes())
    assert _deploy("--acknowledge-dropped-change", value) == 2
    error = _error(capsys)
    assert error["category"] == "invalid_input"
    assert "64 lowercase hexadecimal" in error["message"]
    assert fake.requests == []


def test_many_changes_are_sent_and_clouds_refusal_is_shown_in_its_words(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    detail = [
        {
            "loc": ["body", "acknowledge_dropped_changes"],
            "msg": "List is past a fake bound",
            "type": "x",
        }
    ]
    fake = cloud(_local_routes(httpx.Response(422, json={"detail": detail})))
    many = [f"{index:064x}" for index in range(300)]
    options = [item for change in many for item in ("--acknowledge-dropped-change", change)]
    assert _deploy(*options) == 2
    (create,) = fake.sent(_CREATE)
    assert _sent(create)["acknowledge_dropped_changes"] == sorted(many)
    assert "List is past a fake bound" in _error(capsys)["message"]


def test_distinct_changes_one_given_twice_are_sent_once(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes())
    many = [f"{index:064x}" for index in range(32)]
    options = [item for change in many for item in ("--acknowledge-dropped-change", change)]
    assert _deploy(*options, "--acknowledge-dropped-change", many[0]) == 0
    (create,) = fake.sent(_CREATE)
    assert _sent(create)["acknowledge_dropped_changes"] == sorted(many)


def test_a_refusal_shows_the_changes_and_both_ways_forward(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE, _OTHER, paths=25)))
    assert main(["cloud", "--api-key-file", "key.txt", "deploy", "agent", "--no-wait"]) == 2

    error = _error(capsys)
    assert error["category"] == "api_request_rejected"
    assert error["code"] == "drops_kept_change"
    assert error["message"].startswith(f"This source would drop change {_CHANGE}")
    assert "Nothing was deployed" in error["message"]
    assert len(error["message"].encode()) <= 1024
    first, second = error["changes"]
    assert first == {
        "change_id": _CHANGE,
        "mission_id": _MISSION,
        "release_id": _PROMOTED_IN,
        "paths": [f"agent/prompts/p{index}.md" for index in range(20)],
        "paths_total": 25,
    }
    assert second["change_id"] == _OTHER
    assert error["next"] == {
        "keep": [
            f"cayu cloud --api-key-file key.txt compound changes pull {_MISSION} {change} "
            "--path agent"
            for change in (_CHANGE, _OTHER)
        ],
        "drop": (
            "cayu cloud --api-key-file key.txt deploy --no-wait "
            f"--acknowledge-dropped-change {_CHANGE} --acknowledge-dropped-change {_OTHER} agent"
        ),
    }


def test_the_drop_command_adds_only_changes_not_yet_acknowledged(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_OTHER)))
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 2
    error = _error(capsys)
    assert error["next"]["drop"] == (
        f"cayu cloud deploy --no-wait --acknowledge-dropped-change {_CHANGE} "
        f"--acknowledge-dropped-change {_OTHER} agent"
    )
    assert error["next"]["keep"] == [
        f"cayu cloud compound changes pull {_MISSION} {_OTHER} --path agent"
    ]


_TOKEN = "-".join(("not", "a", "real", "token"))


def test_credentials_in_a_source_url_are_never_repeated(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE)))
    source = f"https://someone:{_TOKEN}@git.example.test:8443/acme/app.git?x=1"
    assert _deploy(source=source) == 2
    captured = capsys.readouterr()
    assert _TOKEN not in captured.out and _TOKEN not in captured.err
    assert "someone" not in captured.out
    error = json.loads(captured.out)["error"]
    bare = shlex.quote("https://git.example.test:8443/acme/app.git?x=1")
    assert error["next"]["drop"] == (
        f"cayu cloud deploy --no-wait --acknowledge-dropped-change {_CHANGE} {bare}"
    )
    assert error["next"]["keep"] == [
        f"cayu cloud compound changes pull {_MISSION} {_CHANGE} --path {bare}"
    ]
    assert "user name or password in a URL was left out" in error["note"]
    assert error["note"] in error["message"]


def test_an_scp_like_address_with_a_password_is_never_suggested(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE)))
    assert _deploy(source=f"someone:{_TOKEN}@git.example.test:acme/app.git") == 2
    captured = capsys.readouterr()
    assert _TOKEN not in captured.out and _TOKEN not in captured.err
    error = json.loads(captured.out)["error"]
    assert "drop" not in error["next"] and error["next"]["keep"] == []
    assert f"adding {'--acknowledge-dropped-change'} CHANGE_ID" in error["note"]


def test_words_with_spaces_or_quotes_are_quoted(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE)))
    assert _deploy("--application", _AGENT, source="my agent's dir") == 2
    error = _error(capsys)
    assert error["next"]["drop"] == (
        f"cayu cloud deploy --application {_AGENT} --no-wait "
        f"--acknowledge-dropped-change {_CHANGE} 'my agent'\"'\"'s dir'"
    )
    assert error["next"]["keep"] == [
        f"cayu cloud compound changes pull {_MISSION} {_CHANGE} --path 'my agent'\"'\"'s dir'"
    ]


def test_a_source_that_looks_like_an_option_comes_after_the_options(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE)))
    assert main(["cloud", "deploy", "--no-wait", "--", "-agent"]) == 2
    error = _error(capsys)
    assert error["next"]["drop"].endswith(f"--acknowledge-dropped-change {_CHANGE} -- -agent")
    assert error["next"]["keep"][0].endswith("--path=-agent")


def test_a_mission_id_not_in_a_mission_ids_shape_is_never_put_in_a_command(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_local_routes(_dropped(_CHANGE, mission="m-1; rm -rf ~")))
    assert _deploy() == 2
    error = _error(capsys)
    assert error["changes"][0]["mission_id"] is None
    assert error["next"]["keep"] == []
    assert "rm -rf" not in json.dumps(error)
    assert f"No pull command is suggested for {_CHANGE}" in error["note"]
    assert error["next"]["drop"].endswith(f"--acknowledge-dropped-change {_CHANGE} agent")


def test_many_changes_get_one_drop_command(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    many = [f"{index:064x}" for index in range(33)]
    cloud(_local_routes(_dropped(*many)))
    assert _deploy() == 2
    error = _error(capsys)
    assert len(error["changes"]) == 33 and len(error["next"]["keep"]) == 33
    assert error["next"]["drop"].count("--acknowledge-dropped-change") == 33


def test_a_refusal_whose_changes_cant_be_read_still_says_what_to_do(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = _refusal(
        409,
        "drops_kept_change",
        "This source would drop a change.",
        changes=[{"change_id": "not-an-id", "mission_id": _MISSION}],
    )
    cloud(_local_routes(refusal))
    assert _deploy() == 2
    error = _error(capsys)
    assert error["code"] == "drops_kept_change"
    assert error["changes"] == []
    assert "next" not in error
    assert "--acknowledge-dropped-change CHANGE_ID" in error["message"]


def test_an_api_key_that_acknowledges_is_refused_as_cloud_says(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "A signed-in person acknowledges dropping a promoted Compound change; an API key can't."
    )
    cloud(_local_routes(_refusal(403, "person_required", message)))
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 2
    error = _error(capsys)
    assert error["code"] == "person_required"
    assert message in error["message"]


def test_an_older_cloud_that_doesnt_check_stops_instead_of_deploying_without_it(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_local_routes(_validation("body.acknowledge_dropped_changes")))
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 2
    error = _error(capsys)
    assert error["category"] == "dropped_change_acknowledgement_unsupported"
    assert "without --acknowledge-dropped-change" in error["message"]
    assert len(fake.sent(_CREATE)) == 1


def test_an_older_cloud_refusing_both_new_fields_stops_too(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    both = httpx.Response(
        422,
        json={
            "detail": [
                {"type": "extra_forbidden", "loc": ["body", "git_source"], "msg": "Extra"},
                {
                    "type": "extra_forbidden",
                    "loc": ["body", "acknowledge_dropped_changes"],
                    "msg": "Extra",
                },
            ]
        },
    )
    fake = cloud(_local_routes(both))
    assert _deploy("--acknowledge-dropped-change", _CHANGE) == 2
    assert _error(capsys)["category"] == "dropped_change_acknowledgement_unsupported"
    assert len(fake.sent(_CREATE)) == 1


# A repository Cayu Cloud builds -----------------------------------------------------------


def _preview() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "application": _AGENT,
            "connection": "acme-builds",
            "manifest_path": "cayu-cloud.toml",
            "name": "Smoke Agent",
            "ref": None,
            "repository": _REPOSITORY,
            "revision": _SHA,
            "version": "0.1.0",
        },
    )


def _repository_release() -> httpx.Response:
    return httpx.Response(
        201,
        json={
            "id": "dep_repo1",
            "status": "accepted",
            "version": "0.1.0",
            "manifest": {"runtime": None},
            "repository_source": {
                "archive_digest": "sha256:" + "c" * 64,
                "commit_sha": _SHA,
                "connection": "acme-builds",
                "manifest_path": "cayu-cloud.toml",
                "ref": None,
            },
        },
    )


def _repository_routes(*build: httpx.Response) -> dict[tuple[str, str], list[Answer]]:
    return {
        _PREVIEW: [_preview()],
        ("GET", "/v1/applications"): [_agents()],
        _BUILD: list(build) or [_repository_release()],
    }


def test_a_repository_build_sends_the_acknowledgement_and_its_repeat_replays_it(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_repository_routes())
    assert _deploy(source=_REPOSITORY) == 0
    options = ("--acknowledge-dropped-change", _CHANGE, "--acknowledge-breaking", "7")
    assert _deploy(*options, source=_REPOSITORY) == 0
    assert _deploy(*options, source=_REPOSITORY) == 0
    without, first, second = fake.sent(_BUILD)
    assert "acknowledge_dropped_changes" not in _sent(without)
    assert _sent(first)["acknowledge_dropped_changes"] == [_CHANGE]
    assert _sent(first)["acknowledge_breaking"] == [7]
    assert _sent(second) == _sent(first)
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]
    assert first.headers["Idempotency-Key"] != without.headers["Idempotency-Key"]


def test_a_refused_repository_build_shows_the_changes_and_both_ways_forward(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_repository_routes(_dropped(_CHANGE)))
    assert _deploy(source=_REPOSITORY) == 2
    error = _error(capsys)
    assert error["code"] == "drops_kept_change"
    assert [change["change_id"] for change in error["changes"]] == [_CHANGE]
    # Pulled into a checkout of the repository, which has no path here.
    assert error["next"] == {
        "keep": [f"cayu cloud compound changes pull {_MISSION} {_CHANGE}"],
        "drop": (
            f"cayu cloud deploy --no-wait --acknowledge-dropped-change {_CHANGE} {_REPOSITORY}"
        ),
    }


def test_an_older_cloud_with_repository_builds_stops_too(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_repository_routes(_validation("body.acknowledge_dropped_changes")))
    assert _deploy("--acknowledge-dropped-change", _CHANGE, source=_REPOSITORY) == 2
    assert _error(capsys)["category"] == "dropped_change_acknowledgement_unsupported"


def test_an_organization_chosen_through_the_environment_is_named_in_every_command(
    cloud: Callable[..., _Cloud],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_test")
    cloud(_local_routes(_dropped(_CHANGE)))
    assert _deploy() == 2
    error = _error(capsys)
    assert error["next"]["drop"] == (
        "cayu cloud --organization org_test deploy --no-wait "
        f"--acknowledge-dropped-change {_CHANGE} agent"
    )
    assert error["next"]["keep"] == [
        f"cayu cloud --organization org_test compound changes pull {_MISSION} {_CHANGE} "
        "--path agent"
    ]


def test_a_key_file_chosen_through_the_environment_is_named_and_an_api_url_is_noted(
    cloud: Callable[..., _Cloud],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    key_file = tmp_path / "keys" / "agent-key"
    monkeypatch.setenv("CAYU_CLOUD_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example")
    cloud(_local_routes(_dropped(_CHANGE)))
    assert _deploy() == 2
    error = _error(capsys)
    assert error["next"]["drop"].startswith(f"cayu cloud --api-key-file {key_file} deploy ")
    assert error["next"]["keep"][0].startswith(
        f"cayu cloud --api-key-file {key_file} compound changes pull "
    )
    assert "rely on CAYU_CLOUD_API_URL being set" in error["note"]
    assert "https://cloud.example" not in error["note"]


def test_a_repository_manifest_in_a_subdirectory_is_pulled_into_that_directory(
    cloud: Callable[..., _Cloud], capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(_repository_routes(_dropped(_CHANGE, _OTHER)))
    assert _deploy("--manifest-path", "desk/cayu-cloud.toml", source=_REPOSITORY) == 2
    error = _error(capsys)
    assert error["next"]["keep"] == [
        f"cayu cloud compound changes pull {_MISSION} {change} --path desk"
        for change in (_CHANGE, _OTHER)
    ]
    assert error["next"]["drop"] == (
        "cayu cloud deploy --manifest-path desk/cayu-cloud.toml --no-wait "
        f"--acknowledge-dropped-change {_CHANGE} --acknowledge-dropped-change {_OTHER} "
        f"{_REPOSITORY}"
    )
