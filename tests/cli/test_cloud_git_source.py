"""`cayu cloud deploy` states where a local source came from in git: the commit, the branch,
the remote it pushes to without credentials, and whether the upload has uncommitted changes."""

from __future__ import annotations

import argparse
import dataclasses
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from tests.cli.test_cloud_reused_release import _MANIFEST, ReusingCloud, _project

from cayu.cli import _cloud_project as cloud_project
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_evidence import EvidenceRecorder
from cayu.cli._cloud_git_source import public_remote_url
from cayu.cli._cloud_releases import release_summary, render_application
from cayu.cli._git_location import GIT_LOCATION_VARIABLES

# Built from labels, so nothing here reads as a real credential.
_SECRET = "-".join(("not", "a", "real", "secret"))


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def _sources(root: Path) -> None:
    """What every deployable project holds: its manifest, its build inputs and its code."""

    (root / "cayu-cloud.toml").write_text(_MANIFEST)
    (root / "pyproject.toml").write_text('[project]\nname = "smoke"\nversion = "0.1.0"\n')
    (root / "uv.lock").write_text("version = 1\n")
    (root / "app.py").write_text("print('hello')\n")


def _resolve(root: Path, manifest: str = "cayu-cloud.toml") -> cloud_project.ResolvedCloudProject:
    return cloud_project.resolve_project(
        str(root), manifest_path=Path(manifest), revision=None, git_provenance=True
    )


def _state(root: Path, manifest: str = "cayu-cloud.toml") -> dict[str, object] | None:
    """The statement a deploy of ``root`` captures with its bundle."""

    return _resolve(root, manifest).git_source


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout of `main` with one commit, an `origin` and a `.gitignore`, under its own
    Git configuration."""

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "agent"
    root.mkdir()
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "config", "user.name", "Example")
    _git(root, "config", "user.email", "example@example.com")
    (root / ".gitignore").write_text("data/\n")
    _sources(root)
    _git(root, "add", ".")
    _git(root, "commit", "--quiet", "-m", "Start")
    _git(root, "remote", "add", "origin", "https://github.com/example/app.git")
    return root


def test_deploy_uses_the_selected_checkout_even_from_a_git_hook(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other"
    _git(tmp_path, "init", "--quiet", str(other))
    (other / "data").mkdir()
    (other / "data" / "local.txt").write_text("tracked elsewhere")
    _git(other, "add", ".")
    _git(
        other,
        "-c",
        "user.name=Example",
        "-c",
        "user.email=example@example.com",
        "commit",
        "--quiet",
        "-m",
        "Other",
    )
    (checkout / "data").mkdir()
    (checkout / "data" / "local.txt").write_text("ignored here")
    expected = _resolve(checkout)
    assert expected.bundle and expected.git_source
    git_dir = other / ".git"
    paths = {
        "GIT_WORK_TREE": other,
        "GIT_INDEX_FILE": git_dir / "index",
        "GIT_OBJECT_DIRECTORY": git_dir / "objects",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": git_dir / "objects",
    }
    for key in GIT_LOCATION_VARIABLES:
        with monkeypatch.context() as env:
            env.setenv(key, str(paths.get(key, git_dir)))
            assert key not in cloud_project.source_command_environment()
            actual = _resolve(checkout)
            assert actual.bundle == expected.bundle, key
            assert actual.git_source == expected.git_source, key


def test_outside_a_checkout_nothing_is_stated(tmp_path: Path) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    _sources(folder)
    assert _state(folder) is None


def test_a_checkout_without_a_commit_states_nothing(tmp_path: Path) -> None:
    _sources(tmp_path)
    _git(tmp_path, "init", "--quiet")
    assert _state(tmp_path) is None


def test_a_clean_checkout_states_its_commit_branch_and_remote(checkout: Path) -> None:
    assert _state(checkout) == {
        "commit_sha": _git(checkout, "rev-parse", "HEAD"),
        "branch": "main",
        "remote_url": "https://github.com/example/app.git",
        "dirty": False,
    }


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda root: (root / "app.py").write_text("print('changed')\n"), id="modified"
        ),
        pytest.param(lambda root: (root / "app.py").unlink(), id="deleted"),
        pytest.param(lambda root: (root / "new.py").write_text("x = 1\n"), id="untracked"),
    ],
)
def test_a_change_the_upload_carries_makes_it_dirty(checkout: Path, change: Any) -> None:
    change(checkout)
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is True


def test_changes_the_upload_leaves_out_keep_it_clean(checkout: Path) -> None:
    (checkout / "data").mkdir()
    (checkout / "data" / "big.csv").write_text("ignored\n")
    (checkout / ".env").write_text("NAME=value\n")
    (checkout / "__pycache__").mkdir()
    (checkout / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\0")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is False


def test_only_changes_under_the_project_count(checkout: Path) -> None:
    project = checkout / "agents" / "desk"
    project.mkdir(parents=True)
    _sources(project)
    _git(checkout, "add", ".")
    _git(checkout, "commit", "--quiet", "-m", "Desk")
    (checkout / "app.py").write_text("print('elsewhere')\n")
    stated = _state(project)
    assert stated is not None and stated["dirty"] is False
    (project / "app.py").write_text("print('changed')\n")
    stated = _state(project)
    assert stated is not None and stated["dirty"] is True


def test_a_detached_checkout_states_no_branch(checkout: Path) -> None:
    _git(checkout, "checkout", "--quiet", "--detach")
    stated = _state(checkout)
    assert stated is not None and stated["branch"] is None
    assert stated["remote_url"] == "https://github.com/example/app.git"


def test_the_remote_is_the_one_the_branch_pushes_to_without_its_credentials(
    checkout: Path,
) -> None:
    _git(checkout, "remote", "add", "fork", f"https://someone:{_SECRET}@git.example.com/me/app.git")
    _git(checkout, "config", "branch.main.remote", "fork")
    stated = _state(checkout)
    assert stated is not None and stated["remote_url"] == "https://git.example.com/me/app.git"
    _git(checkout, "remote", "set-url", "--push", "fork", "git@git.example.com:me/app.git")
    stated = _state(checkout)
    assert stated is not None and stated["remote_url"] == "ssh://git.example.com/me/app.git"
    _git(checkout, "config", "branch.main.pushRemote", "origin")
    stated = _state(checkout)
    assert stated is not None and stated["remote_url"] == "https://github.com/example/app.git"
    assert _SECRET not in repr(_state(checkout))


def test_a_branch_tracking_a_local_branch_or_a_missing_remote_states_no_remote(
    checkout: Path,
) -> None:
    _git(checkout, "config", "branch.main.remote", ".")
    stated = _state(checkout)
    assert stated is not None and stated["remote_url"] is None
    _git(checkout, "config", "branch.main.remote", "gone")
    stated = _state(checkout)
    assert stated is not None and stated["remote_url"] is None


@pytest.mark.parametrize(
    ("remote", "public"),
    [
        ("https://github.com/example/app.git", "https://github.com/example/app.git"),
        (
            f"https://someone:{_SECRET}@github.com/example/app.git",
            "https://github.com/example/app.git",
        ),
        (f"https://{_SECRET}@github.com/example/app.git", "https://github.com/example/app.git"),
        (f"http://someone:{_SECRET}@git.example.com:8080/app", "http://git.example.com:8080/app"),
        (
            "https://github.com/example/app.git?token=label#top",
            "https://github.com/example/app.git",
        ),
        (
            f"ssh://git:{_SECRET}@git.example.com:2222/team/app.git",
            "ssh://git.example.com:2222/team/app.git",
        ),
        ("git+ssh://git@git.example.com/team/app.git", "ssh://git.example.com/team/app.git"),
        ("git://git.example.com/app.git", "git://git.example.com/app.git"),
        ("git@github.com:example/app.git", "ssh://github.com/example/app.git"),
        ("github.com:example/app.git", "ssh://github.com/example/app.git"),
        ("someone@git.example.com:/srv/git/app.git", "ssh://git.example.com/srv/git/app.git"),
        ("https://[2001:db8::1]:8443/app.git", "https://[2001:db8::1]:8443/app.git"),
    ],
)
def test_a_remote_url_keeps_its_host_and_path_only(remote: str, public: str) -> None:
    assert public_remote_url(remote) == public


@pytest.mark.parametrize(
    "remote",
    [
        "/srv/git/app.git",
        "../app.git",
        "file:///srv/git/app.git",
        "C:/repositories/app.git",
        "ext::ssh -i key host app.git",
        "https://github.com",
        "https://github.com/",
        "https://github.com:port/app.git",
        # A password holding `/` or `@` puts part of it in what reads as the path.
        f"https://someone:{_SECRET}/x@github.com/app.git",
        f"someone:{_SECRET}@github.com:example/app.git",
        "https://github.com/a b.git",
        "https://github.com/" + "a" * 1100,
        "",
    ],
)
def test_a_remote_url_that_cant_be_read_with_certainty_is_left_out(remote: str) -> None:
    assert public_remote_url(remote) is None


class _StatingCloud(ReusingCloud):
    """Cloud that records each create request, refuses the first with ``refusal`` and answers
    the Release with what it recorded of the git statement."""

    def __init__(self, refusal: CloudApiError | None = None) -> None:
        super().__init__(
            service={"deployment_id": "dep_existing", "issues": [], "status": "running"}
        )
        self.refusal = refusal
        self.creates: list[tuple[dict[str, Any], str | None]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/deployments"):
            self.creates.append((dict(kwargs["payload"]), kwargs.get("idempotency_key")))
            if self.refusal is not None:
                refusal, self.refusal = self.refusal, None
                raise refusal
            answer = super().request(method, path, **kwargs)
            return {**answer, "git_source": kwargs["payload"].get("git_source")}
        return super().request(method, path, **kwargs)


def _deploy(
    client: _StatingCloud,
    root: Path,
    *,
    captured: cloud_project.ResolvedCloudProject | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Deploy ``root`` with the statement ``resolve_project`` captured with its bundle
    (``captured``, or a fresh resolve), to a Cloud that takes no upload."""

    captured = captured or _resolve(root)
    clock = iter(range(0, 10_000, 5))
    return cloud_cli._deploy(
        argparse.Namespace(
            application=None,
            no_promote=False,
            no_wait=False,
            poll_seconds=5.0,
            wait_seconds=600.0,
            **options,
        ),
        client=cast("CloudApiClient", client),
        recorder=EvidenceRecorder(root.parent / "evidence"),
        project=dataclasses.replace(_project(root), root=root, git_source=captured.git_source),
        sleep=lambda _: None,
        monotonic=lambda: float(next(clock)),
    )


def test_a_deploy_from_a_checkout_sends_and_reports_its_git_source(checkout: Path) -> None:
    client = _StatingCloud()
    result = _deploy(client, checkout)["result"]
    stated = _state(checkout)
    assert stated is not None
    ((payload, _),) = client.creates
    assert payload["git_source"] == stated
    assert result["source"]["git"] == stated
    assert result["source"]["git_recorded"] is True


def test_no_git_provenance_sends_nothing(checkout: Path) -> None:
    client = _StatingCloud()
    result = _deploy(client, checkout, no_git_provenance=True)["result"]
    ((payload, _),) = client.creates
    assert "git_source" not in payload
    assert result["source"]["git"] is None
    assert result["source"]["git_recorded"] is False


def test_a_deploy_outside_a_checkout_sends_nothing(tmp_path: Path) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    _sources(folder)
    client = _StatingCloud()
    result = _deploy(client, folder)["result"]
    ((payload, _),) = client.creates
    assert "git_source" not in payload
    assert result["source"]["git"] is None


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("extra_forbidden", "doesn't record where a release's source came from in git"),
        ("value_error", "refused this CLI's statement"),
    ],
)
def test_a_cloud_that_refuses_the_statement_gets_the_same_request_without_it(
    checkout: Path, capsys: pytest.CaptureFixture[str], kind: str, said: str
) -> None:
    refusal = CloudApiError(
        "api_request_rejected",
        "Cayu Cloud API returned HTTP 422.",
        status_code=422,
        rejected_fields=(("body.git_source", kind),),
    )
    client = _StatingCloud(refusal)
    result = _deploy(client, checkout)["result"]
    (first, first_key), (second, second_key) = client.creates
    assert "git_source" in first and "git_source" not in second
    assert first_key == second_key
    assert {key: value for key, value in first.items() if key != "git_source"} == second
    assert result["source"]["git_recorded"] is False
    assert said in capsys.readouterr().err


def test_any_other_refusal_is_not_sent_again(checkout: Path) -> None:
    refusal = CloudApiError(
        "api_request_rejected",
        "Cayu Cloud API returned HTTP 422.",
        status_code=422,
        rejected_fields=(("body.git_source", "extra_forbidden"), ("body.version", "too_long")),
    )
    client = _StatingCloud(refusal)
    with pytest.raises(CloudApiError):
        _deploy(client, checkout)
    assert len(client.creates) == 1


def test_applications_show_says_where_the_selected_release_came_from() -> None:
    release = {
        "id": "dep_1",
        "version": "0.1.0",
        "status": "promoted",
        "created_at": "2026-11-30T10:00:00Z",
        "git_source": {
            "commit_sha": "a" * 40,
            "branch": "main",
            "remote_url": "https://github.com/example/app.git",
            "dirty": True,
        },
    }
    shown = {
        "application": {"id": "app", "name": "App", "lifecycle": "active"},
        "selected_release": release_summary(release),
        "pending_releases": [],
    }
    assert release_summary(release)["git_source"] == release["git_source"]
    assert (
        "  Uploaded from git: commit aaaaaaaaaaaa on main of https://github.com/example/app.git, "
        "with uncommitted changes"
    ) in render_application({"result": shown}).splitlines()
    assert release_summary({**release, "git_source": None})["git_source"] is None


def test_the_statement_describes_the_bundle_not_the_checkout_at_upload(checkout: Path) -> None:
    commit = _git(checkout, "rev-parse", "HEAD")
    captured = _resolve(checkout)
    # Between building the bundle and sending the release, a file changes and a new commit
    # is checked out on another branch.
    (checkout / "app.py").write_text("print('later')\n")
    _git(checkout, "checkout", "--quiet", "-b", "later")
    _git(checkout, "commit", "--quiet", "-am", "Later")
    client = _StatingCloud()
    _deploy(client, checkout, captured=captured)
    ((payload, _),) = client.creates
    assert payload["git_source"] == {
        "commit_sha": commit,
        "branch": "main",
        "remote_url": "https://github.com/example/app.git",
        "dirty": False,
    }


def test_only_a_deploy_asks_for_the_statement(checkout: Path) -> None:
    resolved = cloud_project.resolve_project(
        str(checkout), manifest_path=Path("cayu-cloud.toml"), revision=None
    )
    assert resolved.git_source is None


def test_an_ignored_manifest_the_deploy_adds_makes_it_dirty(checkout: Path) -> None:
    (checkout / ".gitignore").write_text("data/\ncayu-cloud.toml\n")
    _git(checkout, "rm", "--quiet", "--cached", "cayu-cloud.toml")
    _git(checkout, "commit", "--quiet", "-am", "Keep the manifest local")
    assert (checkout / "cayu-cloud.toml").exists()
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is True


def test_a_manifest_outside_the_tracked_files_makes_it_dirty(checkout: Path) -> None:
    (checkout / ".gitignore").write_text("data/\ndeploy/\n")
    (checkout / "deploy").mkdir()
    (checkout / "deploy" / "staging.toml").write_text(_MANIFEST)
    _git(checkout, "commit", "--quiet", "-am", "Ignore deploy/")
    stated = _state(checkout, "deploy/staging.toml")
    assert stated is not None and stated["dirty"] is True
    # Tracked and unchanged, the same manifest is clean.
    _git(checkout, "add", "--force", "deploy/staging.toml")
    _git(checkout, "commit", "--quiet", "-m", "Track it")
    stated = _state(checkout, "deploy/staging.toml")
    assert stated is not None and stated["dirty"] is False


def test_a_nested_repository_and_an_edited_submodule_keep_it_clean(
    checkout: Path, tmp_path: Path
) -> None:
    library = tmp_path / "library"
    library.mkdir()
    _git(library, "init", "--quiet", "--initial-branch=main")
    _git(library, "config", "user.name", "Example")
    _git(library, "config", "user.email", "example@example.com")
    (library / "lib.py").write_text("x = 1\n")
    _git(library, "add", ".")
    _git(library, "commit", "--quiet", "-m", "Library")
    _git(
        checkout,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "--quiet",
        str(library),
        "vendor/library",
    )
    _git(checkout, "commit", "--quiet", "-m", "Add the library")
    (checkout / "vendor" / "library" / "lib.py").write_text("x = 2\n")
    helper = checkout / "helper"
    helper.mkdir()
    _git(helper, "init", "--quiet")
    (helper / "tool.py").write_text("y = 1\n")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is False


def test_odd_file_names_are_compared_exactly(checkout: Path) -> None:
    for name in ("with space.py", "-leading-dash.py"):
        (checkout / name).write_text("z = 1\n")
    _git(checkout, "add", "--", "with space.py", "-leading-dash.py")
    _git(checkout, "commit", "--quiet", "-m", "Odd names")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is False
    (checkout / "-leading-dash.py").write_text("z = 2\n")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is True
    (checkout / "-leading-dash.py").write_text("z = 1\n")
    (checkout / "with space.py").unlink()
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is True


def test_a_symlink_is_compared_by_its_target(checkout: Path) -> None:
    (checkout / "link.py").symlink_to("app.py")
    _git(checkout, "add", "link.py")
    _git(checkout, "commit", "--quiet", "-m", "Link")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is False
    (checkout / "link.py").unlink()
    (checkout / "link.py").symlink_to("pyproject.toml")
    stated = _state(checkout)
    assert stated is not None and stated["dirty"] is True
