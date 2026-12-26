"""`cayu cloud bundle` writes the bytes `cayu cloud deploy` would upload, of the working tree or
of a commit, with the deploy's own checks and neither a login nor the network."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_bundle, main
from cayu.cli import cloud as cloud_cli

_MANIFEST = """schema_version = 2
application = "bundle-agent"
name = "Bundle Agent"
version = "1.2.3"
entrypoint = "python app.py"
capabilities = []
cpu_millis = 1000
memory_mb = 2048
timeout_seconds = 900
environment = "python"
compatibility = "cayu>=0.1,<1"
policy_version = "cayu-egress-v1"
"""


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(root: Path, message: str = "Change") -> str:
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _write_project(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cayu-cloud.toml").write_text(_MANIFEST)
    (root / "pyproject.toml").write_text('[project]\nname = "bundle-agent"\nversion = "1.2.3"\n')
    (root / "uv.lock").write_text("version = 1\n")
    (root / "app.py").write_text("print('hello')\n")
    (root / "run.sh").write_text("#!/bin/sh\n")
    (root / "run.sh").chmod(0o755)
    (root / "link.py").symlink_to("app.py")
    (root / "nested").mkdir()
    (root / "nested" / "é.txt").write_text("text\n")


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Git without the machine's configuration, and no way to a login or the network."""

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_CONFIG_GLOBAL", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)

    def refuse(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("bundle reached for a login or the network")

    monkeypatch.setattr(cloud_cli, "_cloud_client", refuse)
    monkeypatch.setattr(cloud_cli, "_selected_context_path", refuse)
    monkeypatch.setattr(cloud_cli, "EvidenceRecorder", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "agent"
    _write_project(root)
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "config", "user.name", "Example")
    _git(root, "config", "user.email", "example@example.com")
    _commit(root, "Start")
    return root


Bundle = Callable[..., dict[str, Any]]


@pytest.fixture
def output(tmp_path: Path) -> Path:
    return tmp_path / "out" / "agent.tar.gz"


@pytest.fixture
def bundle(output: Path, capsys: pytest.CaptureFixture[str]) -> Bundle:
    """Run the command, writing to ``output`` anew; a refusal (``refused``) writes nothing."""

    def run(root: object, *options: object, to: Path = output, refused: bool = False) -> Any:
        output.unlink(missing_ok=True)
        capsys.readouterr()
        arguments = ["cloud", "bundle", str(root), "--output", str(to), *map(str, options)]
        assert main(arguments) == (2 if refused else 0)
        answer = json.loads(capsys.readouterr().out)
        assert answer["ok"] is not refused
        assert not (refused and output.exists())
        return answer["error" if refused else "result"]

    return run


def _members(path: Path) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(path, mode="r:gz") as archive:
        return {member.name.removeprefix("source/"): member for member in archive}


def _content(path: Path, name: str) -> bytes:
    with tarfile.open(path, mode="r:gz") as archive:
        stream = archive.extractfile(f"source/{name}")
        assert stream is not None
        return stream.read()


def _object(root: Path, kind: str, content: bytes) -> str:
    """Write an object to Git as it is, without Git checking it."""

    command = ["git", "-C", str(root), "hash-object", "-t", kind, "--literally", "-w", "--stdin"]
    return subprocess.run(command, input=content, check=True, capture_output=True).stdout.decode()[
        :-1
    ]


def _tree(root: Path, *entries: tuple[str, str, str]) -> str:
    return _object(
        root,
        "tree",
        b"".join(
            f"{mode} {name}".encode() + b"\0" + bytes.fromhex(blob) for mode, name, blob in entries
        ),
    )


def _hostile_commit(root: Path, *entries: tuple[str, str, str]) -> str:
    """A commit of the project's own top-level files at HEAD and of ``entries``."""

    own = []
    for line in _git(root, "ls-tree", "HEAD").splitlines():
        header, _, name = line.partition("\t")
        mode, kind, blob = header.split()
        if kind == "blob":
            own.append((mode, name, blob))
    return _git(root, "commit-tree", "-m", "Hostile", _tree(root, *own, *entries))


def _uploaded_by_deploy(root: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    """The bytes `cayu cloud deploy ROOT` sends to the upload address."""

    sent: list[bytes] = []

    class Uploaded(Exception):
        pass

    class Client:
        api_url = "https://cloud.example.com"

        def request(self, method: str, path: str, **options: Any) -> dict[str, Any]:
            if path == "/v1/source-bundles/uploads":
                digest = options["payload"]["content_digest"].removeprefix("sha256:")
                return {
                    **options["payload"],
                    "repository": f"cayu-cloud://source-bundles/sha256/{digest}",
                    "revision": digest[:40],
                    "upload_url": "https://uploads.example.com/bundle",
                }
            raise AssertionError(f"{method} {path}")

        def upload_bytes(self, _url: str, content: bytes) -> None:
            sent.append(content)
            raise Uploaded

    class Recorder:
        def __init__(self, _directory: Path) -> None:
            pass

        def preflight(self) -> None:
            pass

    with monkeypatch.context() as patch:
        patch.setattr(cloud_cli, "EvidenceRecorder", Recorder)
        patch.setattr(cloud_cli, "_selected_context_path", lambda _context: None)
        patch.setattr(cloud_cli, "_cloud_client", lambda *_args, **_kwargs: Client())
        patch.setattr(cloud_cli, "_require_acting_organization", lambda *_args: None)
        patch.setattr(cloud_cli, "_changed_agent", lambda *_args, **_kwargs: None)
        patch.setattr(
            cloud_cli, "_resolve_application", lambda *_args, **_kwargs: {"id": "bundle-agent"}
        )
        with pytest.raises(Uploaded):
            main(["cloud", "deploy", str(root)])
    return sent[0]


def test_the_file_is_what_deploy_uploads(
    checkout: Path, output: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    (checkout / "untracked.py").write_text("x = 1\n")
    (checkout / ".env").write_text("EXAMPLE=placeholder\n")
    # Neither a malformed Organization nor a broken login configuration is read.
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "nonsense")
    result = bundle(checkout)
    monkeypatch.delenv("CAYU_CLOUD_ORGANIZATION")

    written = output.read_bytes()
    assert written == _uploaded_by_deploy(checkout, monkeypatch)
    assert result == {
        "application": "bundle-agent",
        "version": "1.2.3",
        "manifest": "cayu-cloud.toml",
        "output": str(output),
        "content_digest": "sha256:" + hashlib.sha256(written).hexdigest(),
        "size_bytes": len(written),
    }
    assert "untracked.py" in _members(output) and ".env" not in _members(output)
    assert list(output.parent.iterdir()) == [output]


def test_one_commit_gives_the_same_bytes_from_any_checkout(
    checkout: Path, tmp_path: Path, output: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "elsewhere" / "deeper" / "copy"
    subprocess.run(["git", "clone", "--quiet", str(checkout), str(other)], check=True)
    for index, path in enumerate(sorted(other.rglob("*"))):
        if ".git" not in path.parts and not path.is_symlink():
            os.utime(path, (1_000_000 + index, 1_000_000 + index))
            path.chmod(0o700 if path.is_dir() or path.stat().st_mode & 0o100 else 0o600)
    commit = _git(checkout, "rev-parse", "HEAD")
    bundles = {_uploaded_by_deploy(checkout, monkeypatch)}
    for root in (checkout, other):
        assert "commit" not in bundle(root)
        bundles.add(output.read_bytes())
        assert bundle(root, "--revision", "HEAD")["commit"] == commit
        bundles.add(output.read_bytes())

    assert len(bundles) == 1
    members = _members(output)
    assert members["run.sh"].mode == 0o755 and members["app.py"].mode == 0o644
    assert members["link.py"].issym() and members["link.py"].linkname == "app.py"
    assert "nested/é.txt" in members


def test_a_revision_is_read_from_git_and_leaves_the_checkout_alone(
    checkout: Path, output: Path, bundle: Bundle
) -> None:
    (checkout / ".gitignore").write_text("ignored.txt\n")
    (checkout / "ignored.txt").write_text("tracked although ignored\n")
    (checkout / ".env").write_text("EXAMPLE=placeholder\n")
    (checkout / "build").mkdir()
    (checkout / "build" / "output.txt").write_text("built\n")
    _git(checkout, "add", "--force", "ignored.txt", ".env", "build/output.txt")
    commit = _commit(checkout)
    # The manifest and the build inputs are the commit's: the working tree's are broken.
    (checkout / "cayu-cloud.toml").write_text("not toml [")
    (checkout / "uv.lock").unlink()
    (checkout / "app.py").write_text("staged\n")
    _git(checkout, "add", "app.py")
    (checkout / "app.py").write_text("edited\n")
    index = (checkout / ".git" / "index").read_bytes()

    result = bundle(checkout, "--revision", "main", "--skip-deploy-check")

    assert result["commit"] == commit
    assert _content(output, "app.py") == b"print('hello')\n"
    assert "ignored.txt" in _members(output)
    assert not {".env", "build/output.txt"} & set(_members(output))
    assert (checkout / ".git" / "index").read_bytes() == index
    assert (checkout / "app.py").read_text() == "edited\n"
    # And the other way around: what is wrong with the commit isn't repaired by the checkout.
    broken = _commit(checkout)
    _git(checkout, "checkout", commit, "--", ".")
    assert bundle(checkout, "--revision", broken, refused=True)["category"] == "manifest_invalid"


def test_a_revision_holds_what_git_stores_and_names_what_it_lacks(
    checkout: Path, tmp_path: Path, output: Path, bundle: Bundle
) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 5\n"
    marker = tmp_path / "filter-ran"
    (checkout / "model.bin").write_text(pointer)
    (checkout / "stamp.txt").write_text("$Format:%H$\n")
    _commit(checkout)
    (checkout / ".gitattributes").write_text(
        "model.bin filter=noisy\napp.py export-ignore\nstamp.txt export-subst\n"
    )
    _git(checkout, "config", "filter.noisy.smudge", f"touch '{marker}'; cat")
    _git(checkout, "add", ".gitattributes")
    submodule = _git(checkout, "rev-parse", "HEAD")
    _git(checkout, "update-index", "--add", "--cacheinfo", f"160000,{submodule},vendored")
    _git(checkout, "commit", "--quiet", "-m", "Attributes and a submodule")

    [submodules, pointers] = bundle(checkout, "--revision", "HEAD")["warnings"]

    assert submodules.endswith(": vendored") and pointers.endswith(": model.bin")
    assert _content(output, "stamp.txt") == b"$Format:%H$\n"
    assert _content(output, "model.bin").decode() == pointer
    assert "app.py" in _members(output) and "vendored" not in _members(output)
    assert not marker.exists()


def test_a_project_in_a_subdirectory_is_packed_alone(
    checkout: Path, output: Path, bundle: Bundle
) -> None:
    project = checkout / "agents" / "desk"
    _write_project(project)
    (project / "desk.toml").write_text(_MANIFEST.replace("bundle-agent", "desk-agent"))
    _commit(checkout)
    # Only the project's own folder has to hold the commit's files.
    (checkout / "app.py").write_text("edited\n")

    result = bundle(project, "--revision", "HEAD", "--manifest", project / "desk.toml")
    committed = output.read_bytes()
    bundle(project, "--manifest", "desk.toml")

    assert (result["manifest"], result["application"]) == ("desk.toml", "desk-agent")
    assert not any(name.startswith("agents") for name in _members(output))
    assert output.read_bytes() == committed
    # The same folder at a commit that predates it.
    error = bundle(project, "--revision", "HEAD~1", refused=True)
    assert error["category"] == "manifest_unavailable"


def test_what_this_repository_does_not_hold_is_refused(
    checkout: Path, tmp_path: Path, bundle: Bundle
) -> None:
    for revision in ("nowhere", "", "--all", "HEAD:app.py", "0" * 40):
        error = bundle(checkout, f"--revision={revision}", refused=True)
        assert error["category"] == "source_revision_invalid"
    _write_project(tmp_path / "plain")
    for root in (tmp_path / "plain", "https://github.com/example/app"):
        error = bundle(root, "--revision", "HEAD", refused=True)
        assert error["category"] == "source_invalid"
    # A partial clone would fetch the file it lacks.
    _git(checkout, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "partial"
    options = ["--quiet", "--no-checkout", "--filter=blob:none"]
    _git(checkout, "clone", *options, checkout.as_uri(), str(clone))
    error = bundle(clone, "--revision", "HEAD", refused=True)
    assert error["category"] == "source_unavailable"


def _serve_project(checkout: Path, *, auth: str) -> None:
    """A `cayu serve` project, whose deploy check imports its auth target."""

    (checkout / "cayu-cloud.toml").write_text(
        _MANIFEST + '[web]\ncommand = "cayu serve --host 0.0.0.0"\nport = 8000\n'
    )
    (checkout / "pyproject.toml").write_text(
        '[project]\nname = "bundle-agent"\nversion = "1.2.3"\ndependencies = ["cayu[server]"]\n'
        '[tool.cayu]\nfactory = "bundled_auth_example:app"\n'
        '[tool.cayu.serve]\nauth = "bundled_auth_example:auth"\n'
    )
    (checkout / "bundled_auth_example.py").write_text(auth)


_BROKEN = "auth = 'not callable'\n"
_WORKING = "def auth(request): ...\n"


@pytest.mark.parametrize("options", [[], ["--revision", "HEAD"]], ids=["tree", "revision"])
def test_the_deploy_check_decides_what_is_written(
    checkout: Path, bundle: Bundle, options: list[str]
) -> None:
    _serve_project(checkout, auth=_BROKEN)
    _commit(checkout)
    error = bundle(checkout, *options, refused=True)
    assert error["category"] == "deploy_check_failed"
    assert "Nothing was written" in error["message"]
    _serve_project(checkout, auth=_WORKING)
    _commit(checkout)
    assert bundle(checkout, *options)["deploy_check"]["status"] == "passed"


def test_the_deploy_check_needs_a_checkout_with_the_commits_files(
    checkout: Path, tmp_path: Path, bundle: Bundle
) -> None:
    imported = tmp_path / "imported"
    (checkout / ".gitignore").write_text("ignored.txt\n")
    _serve_project(checkout, auth=_WORKING)
    commit = _commit(checkout)
    (checkout / "ignored.txt").write_text("in neither bundle\n")
    bundle(checkout, "--revision", commit)

    _serve_project(checkout, auth=f"open({str(imported)!r}, 'w')\n{_WORKING}")
    (checkout / "run.sh").chmod(0o644)
    (checkout / "app.py").unlink()
    _git(checkout, "rm", "--quiet", "--cached", "app.py")
    for number in range(6):
        (checkout / f"new{number}.py").write_text("")
    error = bundle(checkout, "--revision", commit, refused=True)
    assert error["category"] == "deploy_check_not_on_commit"
    assert (
        "changed: bundled_auth_example.py, run.sh; missing: app.py; "
        "extra: new0.py, new1.py, new2.py, new3.py, new4.py and 1 more."
    ) in error["message"]
    assert f"git worktree add <dir> {commit}" in error["message"]
    skipped = bundle(checkout, "--revision", commit, "--skip-deploy-check")
    assert skipped["deploy_check"] == {"status": "skipped"}
    assert not imported.exists()

    # A checkout that can't be packed doesn't hold the commit either.
    (checkout / "uv.lock").unlink()
    error = bundle(checkout, "--revision", commit, refused=True)
    assert error["category"] == "deploy_check_not_on_commit"
    assert "uv.lock" in error["message"]


def test_only_a_check_that_can_import_the_project_needs_the_commits_checkout(
    checkout: Path, output: Path, bundle: Bundle
) -> None:
    plain = _git(checkout, "rev-parse", "HEAD")
    manifest = (checkout / "cayu-cloud.toml").read_text()
    _serve_project(checkout, auth="raise SystemExit('imported')\n")
    served = _commit(checkout)
    # The commit has no web process, the checkout does: nothing is checked, nothing compared.
    assert "deploy_check" not in bundle(checkout, "--revision", plain)
    # A web process that the check doesn't cover, and a worker, whose check reads its files.
    (checkout / "cayu-cloud.toml").write_text(manifest + '[web]\ncommand = "app"\nport = 80\n')
    other_web = _commit(checkout)
    (checkout / "cayu-cloud.toml").write_text(manifest + '[worker]\ncommand = "cayu worker"\n')
    worker = _commit(checkout)
    # So is uv.lock, whatever the commit runs, and it is the commit's that counts.
    (checkout / "cayu-cloud.toml").write_text(manifest)
    (checkout / "uv.lock").write_text('version = 1\n[[package]]\nname = "old-name"\n'
        'version = "1.2.3"\nsource = { virtual = "." }\n')  # fmt: skip
    outdated = _commit(checkout)
    _git(checkout, "checkout", "--quiet", plain)
    assert "deploy_check" not in bundle(checkout, "--revision", other_web)
    for commit, finding in (
        (worker, "WORKER_COMMAND_INVALID"),
        (outdated, "DEPLOY_LOCK_OUT_OF_DATE"),
    ):
        error = bundle(checkout, "--revision", commit, refused=True)
        assert finding in [item["code"] for item in error["deploy_check"]["blocking"]]
    # The commit has a web process and the checkout doesn't.
    error = bundle(checkout, "--revision", served, refused=True)
    assert error["category"] == "deploy_check_not_on_commit"
    assert "changed: cayu-cloud.toml" in error["message"]


def test_the_checkouts_links_do_not_choose_what_a_commit_gives(
    checkout: Path, tmp_path: Path, output: Path, bundle: Bundle
) -> None:
    for name in ("prod", "dev"):
        _write_project(checkout / name)
        manifest = _MANIFEST.replace("bundle-agent", f"{name}-agent")
        (checkout / name / "cayu-cloud.toml").write_text(manifest)
    link = checkout / "current"
    link.symlink_to("prod")
    commit = _commit(checkout)
    link.unlink()
    link.symlink_to("dev")
    outside = tmp_path / "shortcut"
    outside.symlink_to(checkout)
    options = ("--revision", commit)
    for root, manifest in (
        (checkout, "current/cayu-cloud.toml"),
        (checkout, link / "cayu-cloud.toml"),
        (outside, link / "cayu-cloud.toml"),
        (checkout, outside / "current" / "cayu-cloud.toml"),
    ):
        result = bundle(root, *options, "--manifest", manifest)
        assert (result["application"], result["manifest"]) == ("prod-agent", "prod/cayu-cloud.toml")
    # A folder that is itself such a link is refused; one behind a link elsewhere is not.
    for root in (link, outside / "current"):
        error = bundle(root, *options, refused=True)
        assert error["category"] == "source_invalid"
        assert str(checkout / "dev") in error["message"]
    assert bundle(outside / "prod", *options)["application"] == "prod-agent"
    # Nor may a link in the commit lead out of it.
    link.unlink()
    link.symlink_to(checkout / "dev")
    error = bundle(
        checkout, "--revision", _commit(checkout), "--manifest", "current/cayu-cloud.toml",
        refused=True,
    )  # fmt: skip
    assert error["category"] == "manifest_invalid"


def _agents(checkout: Path) -> str:
    """A commit with the projects `agents/prod` and `agents/dev`, whose links named `current`
    lead to prod; in the checkout they then lead to dev."""

    agents = checkout / "agents"
    for name in ("prod", "dev"):
        _write_project(agents / name)
        manifest = _MANIFEST.replace("bundle-agent", f"{name}-agent")
        (agents / name / "cayu-cloud.toml").write_text(manifest)
    (agents / "current").symlink_to("prod")
    (agents / "dev" / "folder" / "deep").mkdir(parents=True)
    (agents / "dev" / "folder" / "deep" / "x.toml").write_text(_MANIFEST)
    (agents / "dev" / "folder" / "x.toml").write_text(_MANIFEST.replace("bundle-", "folder-"))
    (agents / "dev" / "x.toml").write_text(_MANIFEST.replace("bundle-", "top-"))
    (agents / "dev" / "inner").symlink_to("folder/deep")
    commit = _commit(checkout)
    (agents / "current").unlink()
    (agents / "current").symlink_to("dev")
    (agents / "dev" / "inner").unlink()
    (agents / "dev" / "inner").mkdir()
    return commit


@pytest.fixture
def links(checkout: Path, tmp_path: Path) -> Path:
    """Links outside the repository, some leading into the middle of it."""

    folder = tmp_path / "links"
    folder.mkdir()
    for name, target in {
        "top": checkout,
        "agents": checkout / "agents",
        "relative": "../agent/agents",
        "chain": "relative/../agents",
        "through": checkout / "agents" / "current",
        "loop": "loop/x",
        "back": "agents/dev/..",
    }.items():
        (folder / name).symlink_to(target)
    # In the repository, a link that leads out of it, and one there that leads back in.
    (checkout / "out").symlink_to(folder)
    return folder


@pytest.mark.parametrize(
    "source",
    [
        "links/top/agents/dev",
        "links/agents/dev",
        "links/relative/dev",
        "links/chain/dev",
        "links/back/dev",
        "links/agents/../agents/dev",
        "agent/agents/prod/../dev",
        "agent/../links/agents/dev",
    ],
)
def test_a_link_outside_the_repository_is_followed(
    checkout: Path, tmp_path: Path, links: Path, bundle: Bundle, source: str
) -> None:
    commit = _agents(checkout)
    named = f"{tmp_path}/{source}"
    result = bundle(named, "--revision", commit)
    assert (result["application"], result["manifest"]) == ("dev-agent", "cayu-cloud.toml")
    for root in (checkout / "agents" / "dev", named):
        manifest = f"{named}/x.toml"
        assert bundle(root, "--revision", commit, "--manifest", manifest)["application"] == (
            "top-agent"
        )


@pytest.mark.parametrize(
    "source",
    [
        "agent/agents/current",
        "links/top/agents/current",
        "links/agents/current",
        "links/relative/current",
        "links/chain/current",
        "links/back/current",
        "links/through",
        "links/agents/current/../dev",
        "agent/out/agents/dev",
        "links/top/out/agents/dev",
    ],
)
def test_a_link_inside_the_repository_is_refused(
    checkout: Path,
    tmp_path: Path,
    links: Path,
    bundle: Bundle,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    commit = _agents(checkout)
    named = f"{tmp_path}/{source}"
    options = ("--revision", commit)
    monkeypatch.chdir(tmp_path)
    for root in (named, source):
        error = bundle(root, *options, refused=True)
        assert error["category"] == "source_invalid"
        assert "is a link in the repository" in error["message"]
    manifest = f"{named}/cayu-cloud.toml"
    error = bundle(checkout / "agents" / "dev", *options, "--manifest", manifest, refused=True)
    assert error["category"] == "manifest_invalid"
    assert "is a link in the repository" in error["message"]
    # Without a commit the checkout's links are what is asked for.
    assert bundle(named)["application"] == "dev-agent"


def test_a_manifest_path_is_read_as_the_system_would_in_the_commit(
    checkout: Path, tmp_path: Path, links: Path, bundle: Bundle
) -> None:
    dev = checkout / "agents" / "dev"
    options = ("--revision", _agents(checkout), "--manifest")
    for manifest, application in {
        # `inner` is a link in the commit and a folder in the checkout.
        "inner/x.toml": "bundle-agent",
        "inner/../x.toml": "folder-agent",
        "inner/../../x.toml": "top-agent",
        "folder/../x.toml": "top-agent",
        "absent/../x.toml": "top-agent",
        "../dev/x.toml": "top-agent",
    }.items():
        for path in (manifest, dev / manifest, links / "agents" / "dev" / manifest):
            assert bundle(dev, *options, path)["application"] == application
    for manifest in (
        "../prod/cayu-cloud.toml",
        "../current/cayu-cloud.toml",
        "folder/../../dev/x.toml",
        links / "loop" / "x.toml",
        tmp_path / "x.toml",
    ):
        assert bundle(dev, *options, manifest, refused=True)["category"] == "manifest_invalid"
    # The last one is `dev/x.toml` in the checkout, where `inner` isn't a link.
    for manifest in ("../dev", "inner", "absent.toml", "inner/../../dev/x.toml"):
        assert bundle(dev, *options, manifest, refused=True)["category"] == "manifest_unavailable"


def test_an_output_path_is_read_as_the_system_would(
    checkout: Path, links: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    (checkout / "agents").mkdir()
    result = bundle(checkout, to=links / "agents" / ".." / "here.gz")
    assert result["output"] == str(checkout / "here.gz")
    assert (checkout / "here.gz").is_file() and "is inside the project" in result["warnings"][0]
    # No such user: an ordinary name, as in a shell.
    monkeypatch.chdir(links)
    assert bundle("~no-such-user", refused=True)["category"] == "source_invalid"


def test_a_repository_whose_working_tree_is_elsewhere_is_refused(
    checkout: Path, tmp_path: Path, bundle: Bundle
) -> None:
    # Git would list the whole commit for any folder outside that working tree.
    (tmp_path / "tree").mkdir()
    _git(checkout, "config", "core.worktree", str(tmp_path / "tree"))
    error = bundle(checkout / "nested", "--revision", "HEAD", refused=True)
    assert error["category"] == "source_invalid"
    assert str(tmp_path / "tree") in error["message"]


@pytest.mark.parametrize("options", [[], ["--revision", "HEAD"]], ids=["tree", "revision"])
@pytest.mark.parametrize("serves", [True, False], ids=["imports", "files"])
def test_no_temporary_file_is_ever_packed(
    checkout: Path,
    output: Path,
    bundle: Bundle,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    serves: bool,
) -> None:
    if serves:
        _serve_project(checkout, auth=_WORKING)
        _commit(checkout)
    bundle(checkout)
    expected = output.read_bytes()
    temporary = checkout / "tmp"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    check, publish = cloud_cli._deploy_check, _cloud_bundle._publish_new
    seen: list[list[str]] = []

    def another_run() -> None:
        # What a run started now, or after this one was killed here, would pack.
        seen.append([path.name for path in (*temporary.iterdir(), *checkout.glob(".cayu-*"))])
        assert _cloud_bundle.resolve_project(
            str(checkout), manifest_path=None, revision=None
        ).bundle == expected  # fmt: skip

    def checking(project: Any, **settings: Any) -> Any:
        another_run()
        return check(project, **settings)

    def publishing(partial: str, target: Path) -> None:
        another_run()
        publish(partial, target)

    monkeypatch.setattr(cloud_cli, "_deploy_check", checking)
    monkeypatch.setattr(_cloud_bundle, "_publish_new", publishing)
    inside = checkout / "agent.tar.gz"
    bundle(checkout, *options, to=inside)
    assert inside.read_bytes() == expected
    # The commit's files are there only while the check reads them; then only the output's.
    assert [len(names) for names in seen] == [1 if options and not serves else 0, 1]
    assert list(temporary.iterdir()) == [] and not list(checkout.glob(".cayu-*"))


def test_a_folder_outside_git_is_packed_without_temporary_files(
    checkout: Path, tmp_path: Path, output: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = tmp_path / "plain"
    _write_project(plain)
    monkeypatch.setattr(tempfile, "tempdir", str(plain))
    bundle(plain)
    committed = output.read_bytes()
    bundle(checkout, "--revision", "HEAD")
    assert output.read_bytes() == committed


def test_the_settings_above_the_temporary_directory_do_not_count(
    checkout: Path, tmp_path: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (checkout / "cayu-cloud.toml").open("a") as manifest:
        manifest.write('[worker]\ncommand = "cayu worker"\n')
    _commit(checkout)
    (checkout / "pyproject.toml").write_text("not toml [")
    monkeypatch.setattr(tempfile, "tempdir", str(checkout))
    assert "deploy_check" not in bundle(checkout, "--revision", "HEAD")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "absent"))
    error = bundle(checkout, "--revision", "HEAD", refused=True)
    assert error["category"] == "source_unavailable"


def test_the_checkouts_git_settings_do_not_change_what_a_commit_gives(
    checkout: Path, output: Path, bundle: Bundle
) -> None:
    bundle(checkout, "--revision", "HEAD")
    expected = output.read_bytes()
    (checkout / ".gitignore").write_text("*\n")
    (checkout / ".gitattributes").write_text("* text eol=crlf export-ignore\n")
    (checkout / ".git" / "info" / "attributes").write_text("* text eol=crlf\n")
    _git(checkout, "sparse-checkout", "set", "--no-cone", "/run.sh")
    assert not (checkout / "app.py").exists()
    bundle(checkout, "--revision", "HEAD")
    assert output.read_bytes() == expected


def test_a_checkout_whose_files_git_converts_is_not_the_commit(
    checkout: Path, bundle: Bundle
) -> None:
    _serve_project(checkout, auth=_WORKING)
    (checkout / ".gitattributes").write_text("app.py text eol=crlf\n")
    _commit(checkout)
    (checkout / "app.py").unlink()
    _git(checkout, "checkout", "--", "app.py")
    assert _git(checkout, "status", "--porcelain") == ""
    error = bundle(checkout, "--revision", "HEAD", refused=True)
    assert error["category"] == "deploy_check_not_on_commit"
    assert "changed: app.py." in error["message"]


def test_an_edit_during_the_deploy_check_is_refused(
    checkout: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_project(checkout, auth=_WORKING)
    _commit(checkout)
    check = cloud_cli._deploy_check
    edited = "written-by-the-check.txt"

    def check_and_edit(project: Any, **options: Any) -> Any:
        assert project.root == checkout
        (checkout / edited).write_text("new\n")
        return check(project, **options)

    monkeypatch.setattr(cloud_cli, "_deploy_check", check_and_edit)
    bundle(checkout, "--revision", "HEAD")
    (checkout / edited).unlink()
    edited = "app.py"
    error = bundle(checkout, "--revision", "HEAD", refused=True)
    assert error["category"] == "deploy_check_not_on_commit"
    assert "changed: app.py" in error["message"]


def test_an_existing_output_is_kept(checkout: Path, tmp_path: Path, bundle: Bundle) -> None:
    taken = tmp_path / "taken.tar.gz"
    taken.write_text("mine")
    dangling = tmp_path / "dangling.tar.gz"
    dangling.symlink_to("nowhere")
    for path in (taken, dangling, tmp_path):
        assert bundle(checkout, to=path, refused=True)["category"] == "output_exists"
    assert taken.read_text() == "mine"
    assert dangling.is_symlink() and not dangling.exists()


def test_a_failed_or_beaten_write_leaves_no_partial_file(
    checkout: Path, tmp_path: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "written" / "agent.tar.gz"
    publish, unlink = _cloud_bundle._publish_new, os.unlink

    def full_disk(_descriptor: int) -> None:
        assert not target.exists()
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(_cloud_bundle.os, "fsync", full_disk)
        assert bundle(checkout, to=target, refused=True)["category"] == "output_unwritable"
    assert list(target.parent.iterdir()) == []

    def beaten(temporary: str, path: Path) -> None:
        path.write_text("theirs")
        publish(temporary, path)

    with monkeypatch.context() as patch:
        patch.setattr(_cloud_bundle, "_publish_new", beaten)
        assert bundle(checkout, to=target, refused=True)["category"] == "output_exists"
    assert [path.read_text() for path in target.parent.iterdir()] == ["theirs"]

    def refuse(path: Any, **options: Any) -> None:
        if ".cayu-bundle-" in str(path):
            raise PermissionError(13, "Permission denied")
        unlink(path, **options)

    # Once the file is written, nothing can fail any more.
    monkeypatch.setattr(_cloud_bundle.os, "unlink", refuse)
    bundle(checkout)


def test_a_bundle_inside_the_project_never_holds_itself(
    checkout: Path, tmp_path: Path, bundle: Bundle
) -> None:
    here = checkout / "agent.tar.gz"
    inside = bundle(checkout, to=here)
    assert "agent.tar.gz" not in _members(here)
    # It would be part of the next one, which the result says; dist/ never is.
    assert "is inside the project" in inside["warnings"][0]
    here.unlink()
    left_out = bundle(checkout, to=checkout / "dist" / "agent.tar.gz")
    assert "warnings" not in left_out
    assert (
        inside["content_digest"] == left_out["content_digest"] == bundle(checkout)["content_digest"]
    )
    (checkout / ".gitignore").write_text("*.tar.gz\n")
    assert "warnings" not in bundle(checkout, to=here)
    # When Git can't answer there is no warning, and a commit needs no index.
    (checkout / ".git" / "index").write_bytes(b"bad")
    options = ("--revision", "HEAD", "--skip-deploy-check")
    assert "warnings" not in bundle(checkout, *options, to=checkout / "second.gz")


@pytest.mark.parametrize("options", [[], ["--revision", "HEAD"]], ids=["tree", "revision"])
def test_git_location_variables_do_not_choose_the_repository(
    checkout: Path,
    tmp_path: Path,
    output: Path,
    bundle: Bundle,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
) -> None:
    second = tmp_path / "second"
    subprocess.run(["git", "clone", "--quiet", str(checkout), str(second)], check=True)
    (checkout / "app.py").unlink()
    _commit(checkout)
    monkeypatch.setenv("GIT_DIR", str(checkout / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(checkout))
    monkeypatch.setenv("GIT_INDEX_FILE", str(checkout / ".git" / "index"))
    bundle(second, *options)
    assert "app.py" in _members(output)
    assert os.environ["GIT_DIR"] == str(checkout / ".git")


@pytest.mark.parametrize("case", ["link-and-folder", "twice", "parent"])
def test_a_commit_cannot_write_outside_its_snapshot(
    checkout: Path, tmp_path: Path, bundle: Bundle, case: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = _object(checkout, "blob", str(outside).encode())
    blob = _object(checkout, "blob", b"escaped")
    folder = _tree(checkout, ("100644", "file", blob))
    entries = {
        "link-and-folder": [("120000", "zz", link), ("40000", "zz", folder)],
        "twice": [("120000", "zz", link), ("100644", "zz", blob)],
        "parent": [("40000", "..", folder)],
    }[case]
    commit = _hostile_commit(checkout, *entries)
    error = bundle(checkout, "--revision", commit, "--skip-deploy-check", refused=True)
    assert error["category"] == "source_invalid"
    assert "unsafe path" in error["message"]

    # The writer alone, as when a file system folds two names the tree kept apart.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    files = [_cloud_bundle._CommittedFile(name, 0o120000, link) for name in ("a", "a/b", "a/c/d")]
    with pytest.raises(_cloud_bundle.CloudApiError, match="Could not write"):
        _cloud_bundle._write_snapshot(checkout, snapshot, files, commit=commit)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(
    "name", [".git", ".GIT", ".git ", ".git.", ".g\u200cit", "git~1", ".git::$INDEX_ALLOCATION"]
)
def test_a_commit_cannot_bring_a_git_directory(checkout: Path, bundle: Bundle, name: str) -> None:
    config = _tree(checkout, ("100644", "config", _object(checkout, "blob", b"[core]\n")))
    commit = _hostile_commit(checkout, ("40000", "zz", _tree(checkout, ("40000", name, config))))
    error = bundle(checkout, "--revision", commit, "--skip-deploy-check", refused=True)
    assert error["category"] == "source_invalid"


@pytest.mark.parametrize("name", ["..\\x", "C:\\x", "C:x", "file:stream", "NUL", "trailing."])
def test_names_windows_reads_otherwise_are_refused_there(
    checkout: Path, output: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    commit = _hostile_commit(checkout, ("100644", name, _object(checkout, "blob", b"x")))
    options = ("--revision", commit, "--skip-deploy-check")
    # Elsewhere each is an ordinary name.
    bundle(checkout, *options)
    assert name in _members(output)
    monkeypatch.setattr(_cloud_bundle, "_WINDOWS", True)
    assert bundle(checkout, *options, refused=True)["category"] == "source_invalid"


def test_git_runs_only_in_the_checkout(
    checkout: Path, bundle: Bundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The commit's own files could make its snapshot a repository whose settings run programs.
    commands: list[list[str]] = []
    start = subprocess.Popen.__init__

    def record(self: Any, args: Any, *rest: Any, **options: Any) -> None:
        commands.append([str(item) for item in args])
        start(self, args, *rest, **options)

    monkeypatch.setattr(subprocess.Popen, "__init__", record)
    bundle(checkout, "--revision", "HEAD")
    assert commands
    assert all(command[:3] == ["git", "-C", str(checkout)] for command in commands)
