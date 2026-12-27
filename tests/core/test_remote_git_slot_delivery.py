"""Remote Git delivery through a connection slot: no `git` over the network, no credential."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.core.test_remote_git_delivery import (
    _coding_publication,
    _git,
    _remote_fixture,
    _request,
)

from cayu.connections import ConnectionCallError, ConnectionResponse
from cayu.connectors.github.checkouts import checkout_head
from cayu.connectors.github.testing import reply as _answer
from cayu.delivery import (
    RemoteGitBrokerProfile,
    RemoteGitDeliveryAdmissionError,
    RemoteGitDeliveryBroker,
    RemoteGitDeliveryRepository,
    RemoteGitDeliveryState,
    RemoteGitRemoteConfig,
    RemoteGitSlotCredentials,
    approve_remote_git_delivery,
    remote_git_broker_behavior_fingerprint,
)
from cayu.delivery._github_git import GitHubGit, GitHubGitFailed, NewCommit
from cayu.delivery.git import _file_changes

DESTINATION = "refs/heads/cayu/delivery-1"
REPOSITORY = "acme/widgets"
Answer = Callable[[], ConnectionResponse]


class GitHubOverBareRepository:
    """GitHub's Git Data API over a real bare repository, so every id is Git's own."""

    def __init__(self, remote: Path) -> None:
        self.remote = remote
        self.calls: list[tuple[str, str]] = []
        #: Runs in place of the call it names, or before it when it returns None.
        self.instead: dict[tuple[str, str], Callable[[], ConnectionResponse | None]] = {}
        self.truncate = False

    @property
    def writes(self) -> list[tuple[str, str]]:
        return [call for call in self.calls if call[0] != "GET"]

    def _run(self, *arguments: str, stdin: bytes = b"", **env: str) -> bytes | None:
        done = subprocess.run(
            [shutil.which("git") or "git", *arguments],
            cwd=self.remote,
            input=stdin,
            capture_output=True,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin", "GIT_CONFIG_NOSYSTEM": "1", **env},
        )
        return done.stdout if done.returncode == 0 else None

    async def request(
        self, slot: str, method: str, path: str, *, query=None, headers=None, body=b""
    ) -> ConnectionResponse:
        assert slot == "github"
        assert headers["x-cayu-github-repository"] == REPOSITORY
        assert "authorization" not in {name.lower() for name in headers}
        prefix = f"/repos/{REPOSITORY}/git/"
        assert path.startswith(prefix)
        route = path.removeprefix(prefix)
        self.calls.append((method, route))
        instead = self.instead.get((method, route.split("/")[0]))
        if instead is not None and (answer := instead()) is not None:
            return answer
        payload = json.loads(body) if body else {}
        return self._serve(method, route, query or {}, headers, payload)

    def _serve(
        self, method: str, route: str, query: dict, headers: dict, payload: dict[str, Any]
    ) -> ConnectionResponse:
        kind, _, name = route.partition("/")
        if (method, kind) == ("GET", "ref"):
            found = self._run("rev-parse", "--verify", "--quiet", f"refs/{name}")
            if found is None:
                return _answer(404)
            target = {"type": "commit", "sha": found.decode().strip()}
            return _answer(200, {"ref": f"refs/{name}", "object": target})
        if (method, kind) == ("GET", "commits"):
            tree = self._run("rev-parse", "--verify", f"{name}^{{tree}}")
            if tree is None:
                return _answer(404)
            return _answer(200, {"sha": name, "tree": {"sha": tree.decode().strip()}})
        if (method, kind) == ("GET", "trees"):
            recursive = "recursive" in query
            if recursive and self.truncate:
                return _answer(200, {"sha": name, "tree": [], "truncated": True})
            listed = self._run("ls-tree", "-z", "-l", *(["-r", "-t"] if recursive else []), name)
            assert listed is not None
            entries = []
            for line in listed.decode().split("\0")[:-1]:
                described, path = line.split("\t", 1)
                mode, kind_, sha, size = described.split()
                entry = {"path": path, "mode": mode, "type": kind_, "sha": sha}
                entries.append(entry if size == "-" else {**entry, "size": int(size)})
            return _answer(200, {"sha": name, "tree": entries, "truncated": False})
        if (method, kind) == ("GET", "blobs"):
            assert headers["accept"] == "application/vnd.github.raw+json"
            content = self._run("cat-file", "blob", name)
            if content is None:
                return _answer(404)
            return ConnectionResponse(status=200, headers=(), body=content)
        if (method, kind) == ("POST", "blobs"):
            assert payload["encoding"] == "base64"
            return _answer(201, {"sha": self._store(base64.b64decode(payload["content"]))})
        if (method, kind) == ("POST", "trees"):
            return _answer(201, {"sha": self._tree(payload)})
        if (method, kind) == ("POST", "commits"):
            parents = [part for parent in payload["parents"] for part in ("-p", parent)]
            author, committer = payload["author"], payload["committer"]
            commit = self._run(
                "commit-tree",
                payload["tree"],
                *parents,
                stdin=payload["message"].encode(),
                GIT_AUTHOR_NAME=author["name"],
                GIT_AUTHOR_EMAIL=author["email"],
                GIT_AUTHOR_DATE=author["date"],
                GIT_COMMITTER_NAME=committer["name"],
                GIT_COMMITTER_EMAIL=committer["email"],
                GIT_COMMITTER_DATE=committer["date"],
            )
            assert commit is not None
            return _answer(201, {"sha": commit.decode().strip()})
        if (method, kind) == ("POST", "refs"):
            made = self._run("update-ref", payload["ref"], payload["sha"], "0" * 40)
            return _answer(422 if made is None else 201, {"ref": payload["ref"]})
        assert (method, kind) == ("PATCH", "refs")
        assert payload["force"] is False
        ref = f"refs/{name}"
        if self._run("merge-base", "--is-ancestor", ref, payload["sha"]) is None:
            return _answer(422, {"message": "Update is not a fast forward"})
        self._run("update-ref", ref, payload["sha"])
        return _answer(200, {"ref": ref})

    def _store(self, content: bytes) -> str:
        stored = self._run("hash-object", "-w", "--stdin", stdin=content)
        assert stored is not None
        return stored.decode().strip()

    def _tree(self, payload: dict[str, Any]) -> str:
        index = str(self.remote / "api-index")
        self._run("read-tree", payload["base_tree"], GIT_INDEX_FILE=index)
        for entry in payload["tree"]:
            sha = self._store(entry["content"].encode()) if "content" in entry else entry["sha"]
            line = f"{entry['mode'] if sha else '0'} {sha or '0' * 40}\t{entry['path']}\0"
            fed = self._run(
                "update-index", "-z", "--index-info", stdin=line.encode(), GIT_INDEX_FILE=index
            )
            assert fed is not None
        tree = self._run("write-tree", GIT_INDEX_FILE=index)
        assert tree is not None
        return tree.decode().strip()


class Delivery:
    """A publication, and brokers for it with only a slot."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        seeded: Callable[[Path], None] | None = None,
        baseline: Callable[[str, str], str] | None = None,
    ) -> None:
        self.tmp_path = tmp_path
        self.remote, self.base = _remote_fixture(tmp_path)
        source = tmp_path / "source"
        source.mkdir()
        (source / "app.py").write_text("VALUE = 'before'\n", encoding="utf-8")
        if seeded is not None:
            seed = tmp_path / "seed"
            for root in (seed, source):
                seeded(root)
            _git(seed, "add", "-A")
            identity = ("-c", "user.name=T", "-c", "user.email=t@example.invalid")
            _git(seed, *identity, "commit", "--quiet", "-m", "more")
            _git(seed, "push", "--quiet", str(self.remote), "HEAD:refs/heads/main")
            self.base = _git(seed, "rev-parse", "HEAD")
        self.source = source
        self.workspace, self.product, self.coding, self.store = asyncio.run(
            _coding_publication(tmp_path, source, baseline_commit=self._head(baseline))
        )
        self.github = GitHubOverBareRepository(self.remote)
        self.request = _request(self.product, self.base)

    def _head(self, baseline: Callable[[str, str], str] | None) -> str:
        """The source's ``HEAD``: the base itself, or what ``baseline`` makes of its tree."""

        tree = _git(self.remote, "rev-parse", f"{self.base}^{{tree}}")
        return self.base if baseline is None else baseline(self.base, tree)

    def broker(self, *, slot: str = "github") -> RemoteGitDeliveryBroker:
        remote = RemoteGitRemoteConfig(
            alias="origin",
            remote_identity="fixture-remote",
            url=f"https://github.example/{REPOSITORY}.git",
            default_branch_ref="refs/heads/main",
            credentials=RemoteGitSlotCredentials("none", self.github, slot),
        )
        return RemoteGitDeliveryBroker(
            RemoteGitBrokerProfile(
                broker_id="fixture-broker",
                repository_id="fixture-repository",
                broker_repository_id="fixture-broker-repository",
                root=self.tmp_path / "broker",
                git_executable=shutil.which("git") or "/usr/bin/git",
                behavior_fingerprint=remote_git_broker_behavior_fingerprint(),
                remotes={"origin": remote},
            ),
            repository=RemoteGitDeliveryRepository(self.store),
            coding_repository=self.coding,
        )

    def prepare(self):
        broker = self.broker()
        prepared = asyncio.run(
            broker.prepare(self.request, self.product, source_workspace=self.workspace)
        )
        return broker, approve_remote_git_delivery(self.request, prepared, approval_id="approved")

    def run(self, broker, approval):
        return asyncio.run(
            broker.run(
                self.request, self.product, source_workspace=self.workspace, approval=approval
            )
        ).result

    def at(self, ref: str) -> str:
        return _git(self.remote, "for-each-ref", "--format=%(objectname)", ref)


def test_a_slot_pushes_the_exact_commit_once(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    assert delivery.github.writes == []

    pushed = delivery.run(broker, approval)

    assert pushed.state is RemoteGitDeliveryState.PUSHED
    assert delivery.at(DESTINATION) == pushed.local_commit == pushed.next_commit
    assert _git(delivery.remote, "rev-parse", f"{DESTINATION}^") == delivery.base
    assert _git(delivery.remote, "show", f"{DESTINATION}:app.py") == "VALUE = 'after'"
    assert delivery.github.writes == [("POST", "trees"), ("POST", "commits"), ("POST", "refs")]
    # A finished delivery is read back, not sent again.
    assert delivery.run(broker, approval) == pushed
    assert len(delivery.github.writes) == 3


def test_a_checkout_made_through_the_slot_is_delivered_on_githubs_commit(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path, baseline=checkout_head)
    broker, approval = delivery.prepare()
    pushed = delivery.run(broker, approval)

    assert delivery.product.candidate.initial_git.head_revision != delivery.base
    assert pushed.state is RemoteGitDeliveryState.PUSHED
    assert _git(delivery.remote, "rev-parse", f"{DESTINATION}^") == delivery.base


def test_a_checkout_of_another_commit_is_refused(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path, baseline=lambda commit, tree: checkout_head("1" * 40, tree))
    with pytest.raises(RemoteGitDeliveryAdmissionError, match="retained coding baseline"):
        delivery.prepare()


def test_a_slot_makes_the_commit_git_itself_makes(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    pushed = delivery.run(broker, approval)
    commit = delivery.request.commit
    message = commit.message
    made = subprocess.run(
        ["git", "commit-tree", f"{pushed.local_commit}^{{tree}}", "-p", delivery.base],
        cwd=delivery.remote,
        input=message.encode(),
        capture_output=True,
        check=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "GIT_AUTHOR_NAME": commit.author_name,
            "GIT_AUTHOR_EMAIL": commit.author_email,
            "GIT_AUTHOR_DATE": commit.authored_at,
            "GIT_COMMITTER_NAME": commit.committer_name,
            "GIT_COMMITTER_EMAIL": commit.committer_email,
            "GIT_COMMITTER_DATE": commit.authored_at,
        },
    )
    assert made.stdout.decode().strip() == pushed.local_commit


@pytest.mark.parametrize("truncate", [False, True])
def test_unchanged_files_stay_and_are_not_read(tmp_path: Path, truncate: bool) -> None:
    def seeded(root: Path) -> None:
        (root / "nested" / "deep").mkdir(parents=True)
        (root / "nested" / "deep" / "raw.bin").write_bytes(b"\xff\x00\x01")
        (root / "nested" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        (root / "nested" / "run.sh").chmod(0o755)

    delivery = Delivery(tmp_path, seeded=seeded)
    delivery.github.truncate = truncate
    broker, approval = delivery.prepare()
    pushed = delivery.run(broker, approval)

    assert pushed.state is RemoteGitDeliveryState.PUSHED
    changed = _git(delivery.remote, "diff-tree", "-r", "--name-only", delivery.base, DESTINATION)
    assert changed == "app.py"
    # Only the parent's version of the changed file, for the reviewed diff.
    assert len([call for call in delivery.github.calls if call[1].startswith("blobs/")]) == 1


@pytest.mark.parametrize("moved", [False, True])
def test_an_existing_branch_moves_only_from_the_approved_commit(
    tmp_path: Path, moved: bool
) -> None:
    delivery = Delivery(tmp_path)
    _git(delivery.remote, "update-ref", DESTINATION, delivery.base)
    repository = delivery.request.repository.model_copy(
        update={"expected_destination_commit": delivery.base}
    )
    delivery.request = type(delivery.request).model_validate(
        {
            **delivery.request.model_dump(mode="json", exclude={"request_fingerprint"}),
            "repository": repository.model_dump(mode="json"),
        }
    )
    broker, approval = delivery.prepare()
    if moved:
        # Somebody else's commit arrives after the last look at the branch.
        identity = ("-c", "user.name=T", "-c", "user.email=t@example.invalid")
        other = _git(
            delivery.remote, *identity, "commit-tree", f"{delivery.base}^{{tree}}", "-p",
            delivery.base, "-m", "other",
        )  # fmt: skip
        delivery.github.instead["POST", "commits"] = lambda: (
            _git(delivery.remote, "update-ref", DESTINATION, other) or None
        )
    result = delivery.run(broker, approval)
    if moved:
        assert result.state is not RemoteGitDeliveryState.PUSHED
        assert delivery.at(DESTINATION) == other
        assert "PATCH" not in {method for method, _ in delivery.github.calls}
    else:
        assert result.state is RemoteGitDeliveryState.PUSHED
        assert delivery.at(DESTINATION) == result.local_commit


def _lost() -> ConnectionResponse:
    raise ConnectionCallError("lost")


def _refused(code: str) -> Answer:
    def answer() -> ConnectionResponse:
        raise ConnectionCallError("refused", code=code)

    return answer


@pytest.mark.parametrize("route", ["trees", "commits", "refs"])
@pytest.mark.parametrize(
    "failure",
    [
        _lost,
        _refused("too_many_calls"),
        _refused("credential_unavailable"),
        lambda: _answer(502),
        lambda: _answer(429),
        lambda: _answer(403, {"message": "You have exceeded a secondary rate limit."}),
    ],
    ids=["no-answer", "too-many-calls", "credential", "502", "429", "secondary-limit"],
)
def test_an_unsettled_push_is_ambiguous_and_can_be_run_again(
    tmp_path: Path, route: str, failure: Answer
) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    delivery.github.instead["POST", route] = failure

    unsettled = delivery.run(broker, approval)

    assert unsettled.state is RemoteGitDeliveryState.AMBIGUOUS
    assert delivery.at(DESTINATION) == ""
    assert delivery.github.writes.count(("POST", route)) == 1
    delivery.github.instead.clear()
    pushed = delivery.run(broker, approval)
    assert pushed.state is RemoteGitDeliveryState.PUSHED
    assert delivery.at(DESTINATION) == pushed.local_commit


def test_a_push_whose_answer_was_lost_is_found_not_repeated(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()

    def push_then_lose() -> ConnectionResponse:
        commit = _git(
            delivery.remote, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype) %(objectname)"
        )  # fmt: skip
        made = [line.split()[1] for line in commit.splitlines() if line.startswith("commit ")]
        (new,) = set(made) - {delivery.base}
        _git(delivery.remote, "update-ref", DESTINATION, new)
        return _lost()

    delivery.github.instead["POST", "refs"] = push_then_lose
    first = delivery.run(broker, approval)
    second = delivery.run(broker, approval)

    assert second.state is RemoteGitDeliveryState.PUSHED
    assert first.state in {RemoteGitDeliveryState.PUSHED, RemoteGitDeliveryState.AMBIGUOUS}
    assert delivery.github.writes.count(("POST", "refs")) == 1


@pytest.mark.parametrize(
    "failure",
    [
        _refused("scope_not_allowed"),
        _refused("connection_unbound"),
        lambda: _answer(403),
        lambda: _answer(422),
    ],
    ids=["scope", "unbound", "403", "422"],
)
def test_a_refused_push_failed(tmp_path: Path, failure: Answer) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    delivery.github.instead["POST", "refs"] = failure

    result = delivery.run(broker, approval)

    assert result.state is RemoteGitDeliveryState.FAILED
    assert delivery.at(DESTINATION) == ""


def test_files_that_are_not_text_and_removed_ones_are_pushed_exactly(tmp_path: Path) -> None:
    remote, base = _remote_fixture(tmp_path)
    seed = tmp_path / "seed"
    (seed / "raw.bin").write_bytes(b"\xff\x00\x01")
    (seed / "app.py").unlink()
    (seed / "app.py").mkdir()
    (seed / "app.py" / "main.py").write_text("caf\u00e9\r\n", encoding="utf-8", newline="")
    _git(seed, "add", "-A")
    tree = _git(seed, "write-tree")
    changes = _file_changes(
        _git(seed, "diff-tree", "-r", "-z", "--no-renames", f"{base}^{{tree}}", tree), seed
    )
    github = GitHubOverBareRepository(remote)
    git = GitHubGit(github, "github", REPOSITORY)
    person = {"name": "T", "email": "t@example.invalid", "date": "2026-08-30T12:00:00Z"}

    async def store(sha: str) -> None:
        parent_tree = await git.commit_tree(base)
        commit = NewCommit(sha, tree, base, "message\n", person, person)
        await git.store(commit, parent_tree=parent_tree, changes=changes)

    # The tree is stored as Git made it; the commit's made-up id is then refused.
    with pytest.raises(GitHubGitFailed, match="commit_differs"):
        asyncio.run(store("0" * 40))
    assert _git(remote, "cat-file", "-t", tree) == "tree"
    assert github.writes == [("POST", "blobs"), ("POST", "trees"), ("POST", "commits")]


@pytest.mark.parametrize("route", ["trees", "commits"])
def test_no_branch_names_an_object_github_stored_differently(tmp_path: Path, route: str) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    delivery.github.instead["POST", route] = lambda: _answer(201, {"sha": "0" * 40})

    result = delivery.run(broker, approval)

    assert result.state is RemoteGitDeliveryState.FAILED
    assert ("POST", "refs") not in delivery.github.writes


def test_an_approval_holds_for_its_slot_only(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path)
    _, approval = delivery.prepare()

    with pytest.raises(RemoteGitDeliveryAdmissionError):
        delivery.run(delivery.broker(slot="other"), approval)

    assert delivery.github.writes == []


@pytest.mark.parametrize(
    "url",
    [
        "https://github.example/acme",
        "https://github.example/acme/widgets/more",
        "https://github.example/acme/..",
        "http://github.example/acme/widgets",
    ],
)
def test_a_slot_needs_a_repository_url(url: str) -> None:
    with pytest.raises(ValueError):
        RemoteGitRemoteConfig(
            alias="origin",
            remote_identity="fixture-remote",
            url=url,
            default_branch_ref="refs/heads/main",
            credentials=RemoteGitSlotCredentials("none", GitHubOverBareRepository(Path("."))),
        )


def test_a_failed_cleanup_never_hides_a_cancellation() -> None:
    class Closing:
        def __init__(self) -> None:
            self.called = asyncio.Event()

        async def request(self, *arguments, **settings):
            self.called.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise ConnectionCallError("close failed", code="upstream_failed")

    async def scenario() -> None:
        connections = Closing()
        call = asyncio.create_task(GitHubGit(connections, "github", REPOSITORY).branch(DESTINATION))
        await connections.called.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

    asyncio.run(scenario())


@pytest.mark.parametrize("landed", [False, True])
def test_a_push_nobody_can_look_up_yet_is_ambiguous(tmp_path: Path, landed: bool) -> None:
    delivery = Delivery(tmp_path)
    broker, approval = delivery.prepare()
    serve = delivery.github._serve

    def push_then_go_down(method, route, *rest):
        if (method, route) != ("POST", "refs"):
            return serve(method, route, *rest)
        if landed:
            serve(method, route, *rest)
        delivery.github.instead["GET", "ref"] = lambda: _answer(429)
        return _answer(201 if landed else 429, {})

    delivery.github._serve = push_then_go_down
    unknown = delivery.run(broker, approval)

    assert unknown.state is RemoteGitDeliveryState.AMBIGUOUS
    assert (unknown.reason_code, unknown.destination_after) == ("push_unobserved", None)
    delivery.github._serve = serve
    delivery.github.instead.clear()
    assert delivery.run(broker, approval).state is RemoteGitDeliveryState.PUSHED
    assert delivery.github.writes.count(("POST", "refs")) == (1 if landed else 2)


def test_the_list_of_changed_files_may_pass_the_output_limit(tmp_path: Path) -> None:
    delivery = Delivery(tmp_path)
    broker, _ = delivery.prepare()
    (root,) = (path.parent for path in broker.profile.root.rglob(".git"))
    limits = delivery.request.limits
    text = "x" * (limits.output_limit_bytes + 1)

    async def echo(limit: int | None) -> bool:
        result, _ = await broker._git(
            delivery.request, "echo", ("stripspace",), cwd=root, stdin=text,
            output_limit_bytes=limit,
        )  # fmt: skip
        return result.stdout_truncated

    assert asyncio.run(echo(None))
    assert not asyncio.run(echo(limits.max_manifest_bytes))
