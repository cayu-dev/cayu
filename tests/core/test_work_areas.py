"""What each workspace and runner Cayu ships works on, and which of them share any of it.

A class added to ``src/cayu`` without a row here fails ``test_every_shipped_class_has_a_row``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from hashlib import sha256
from itertools import product
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Any

import pytest

import cayu
from cayu._work_areas import (
    _READERS,
    BranchOverlay,
    HostFolder,
    NamedResource,
    UnknownArea,
    relate_areas,
    relate_folders,
)
from cayu.egress._docker_reconnect import _OwnedDockerRunner
from cayu.egress.cloud_agent_broker_adapter import _AgentBrokerSandboxRunner
from cayu.egress.kubernetes_sandbox_adapter import _EgressSandboxRunner
from cayu.egress.runtime import _EgressManagedRunner
from cayu.environments.deferred import DeferredRunner
from cayu.runners.aws_lambda_microvm import LambdaMicroVMRunner
from cayu.runners.base import Runner
from cayu.runners.docker import DockerRunner, docker_host_mount
from cayu.runners.e2b import E2BRunner
from cayu.runners.kubernetes_sandbox import KubernetesSandboxRunner
from cayu.runners.launched import LaunchedRunner
from cayu.runners.local import LocalRunner
from cayu.sandbox_broker.runner import BrokeredSandboxRunner, BrokeredSandboxWorkspace
from cayu.tools._resources import InvocationWorkspaceHandle
from cayu.tools._runner import InvocationRunnerHandle, _InvocationRunnerAdapter
from cayu.workspaces._local_branch import LocalWorkspaceBranch
from cayu.workspaces._runner_branch import RunnerWorkspaceBranch
from cayu.workspaces.e2b import E2BWorkspace
from cayu.workspaces.local import LocalWorkspace
from cayu.workspaces.runner import RunnerWorkspace


def _bare(kind: type, **fields: Any) -> Any:
    """An instance with only what names its resource, for a class that needs a live service."""

    made = kind.__new__(kind)
    for name, value in fields.items():
        setattr(made, name, value)
    return made


def _brokered(kind: type) -> Callable[[Path], Any]:
    settings = SimpleNamespace(api_url="https://broker.example", application_id="app")
    return lambda folder: _bare(
        kind,
        _client=SimpleNamespace(settings=settings),
        sandbox=SimpleNamespace(id=folder.name),
    )


def _full_id(name: str) -> str:
    return sha256(name.encode()).hexdigest()


def _docker(folder: Path, **options: Any) -> DockerRunner:
    options = {"docker_path": "docker", "_container_id": _full_id(folder.name), **options}
    return DockerRunner(folder.name, **options)


def _e2b(given: str, answered: str | None) -> E2BRunner:
    return _bare(E2BRunner, sandbox_id=given, _sandbox=SimpleNamespace(sandbox_id=answered))


# What stands on its own: how to make one for a folder, and how it stands to another of its
# kind and to an unrelated host folder.
ON_ITS_OWN: dict[str, tuple[type, Callable[[Path], Any], str, str]] = {
    "local": (LocalRunner, LocalRunner, "separate", "separate"),
    "docker": (DockerRunner, lambda f: _docker(f, _host_mount=()), "separate", "separate"),
    "docker with a mount": (
        DockerRunner,
        lambda f: _docker(f, _host_mount=docker_host_mount(str(f))),
        "separate",
        "separate",
    ),
    "docker made elsewhere": (DockerRunner, _docker, "unknown", "unknown"),
    "docker reconnected": (
        _OwnedDockerRunner,
        lambda f: _OwnedDockerRunner(
            f.name, docker_path="docker", _container_id=_full_id(f.name), _host_mount=()
        ),
        "separate",
        "separate",
    ),
    "e2b": (E2BRunner, lambda f: _e2b(f.name, f.name), "separate", "separate"),
    "lambda": (
        LambdaMicroVMRunner,
        lambda f: _bare(LambdaMicroVMRunner, microvm_id=f.name),
        "separate",
        "separate",
    ),
    "kubernetes": (
        KubernetesSandboxRunner,
        lambda f: _bare(KubernetesSandboxRunner, namespace="n", name=f.name),
        "separate",
        "separate",
    ),
    "kubernetes with egress": (
        _EgressSandboxRunner,
        lambda f: _bare(_EgressSandboxRunner, namespace="n", name=f.name),
        "separate",
        "separate",
    ),
    "brokered": (
        BrokeredSandboxRunner,
        _brokered(BrokeredSandboxRunner),
        "separate",
        "separate",
    ),
    "brokered with egress": (
        _AgentBrokerSandboxRunner,
        _brokered(_AgentBrokerSandboxRunner),
        "separate",
        "separate",
    ),
}

ID = _full_id("one")
OTHER_ID = _full_id("two")


def _container(name: str, container_id: str | None = None) -> DockerRunner:
    return DockerRunner(name, docker_path="docker", _container_id=container_id, _host_mount=())


def _microvm(microvm_id: str) -> LambdaMicroVMRunner:
    return _bare(LambdaMicroVMRunner, microvm_id=microvm_id)


def _pod(namespace: str, name: str) -> KubernetesSandboxRunner:
    return _bare(KubernetesSandboxRunner, namespace=namespace, name=name)


def _broker(sandbox_id: str, url: str = "https://broker.example") -> BrokeredSandboxRunner:
    return _bare(
        BrokeredSandboxRunner,
        _client=SimpleNamespace(settings=SimpleNamespace(api_url=url, application_id="app")),
        sandbox=SimpleNamespace(id=sandbox_id),
    )


class _Forwards(LocalRunner):
    """An application's own wrapper: it keeps what it wraps and forwards a key."""

    resource_key: Any = None
    _work_areas = Runner._work_areas


def _keyed(key: Any) -> Runner:
    wrapper = _Forwards(Path.cwd())
    wrapper.resource_key = key
    return wrapper


# Every way one resource can be named, for each class that names a resource. The full form is
#   Docker      the 64 hex digits of the id, as ``docker run`` and ``docker inspect`` print it;
#   E2B         the id the service answered with, which the SDK's sandbox object holds;
#   Lambda      the id the service answered with, which ``from_existing`` compares;
#   Kubernetes  namespace and name, which the cluster takes only in full and in one spelling;
#   broker      the id in the broker's record.
NAMES: dict[str, tuple[Any, Any, str]] = {
    "docker: two ids": (_container("a", ID), _container("b", OTHER_ID), "separate"),
    "docker: id and name": (_container("a", ID), _container("a"), "same"),
    "docker: id given as the name": (_container("a", ID), _container(ID), "same"),
    "docker: id and another name": (_container("a", ID), _container("alias"), "unknown"),
    "docker: id and the start of it": (_container("a", ID), _container(ID[:12]), "unknown"),
    "docker: id and its start in capitals": (
        _container("a", ID),
        _container(ID[:12].upper()),
        "unknown",
    ),
    "docker: id and its last digit missing": (_container("a", ID), _container(ID[:63]), "unknown"),
    "docker: two names": (_container("a"), _container("project-a-1"), "unknown"),
    "docker: a name used again": (_container("a", ID), _container("a", OTHER_ID), "separate"),
    "e2b: two ids": (_e2b("one", "one"), _e2b("two", "two"), "separate"),
    "e2b: with a client id": (_e2b("one", "one"), _e2b("one-client", "one-client"), "same"),
    "e2b: as the service answered": (_e2b("one", "one"), _e2b("ONE", "one"), "same"),
    "e2b: no answer kept": (_e2b("one", "one"), _e2b("two", None), "unknown"),
    "lambda: two ids": (_microvm("one"), _microvm("two"), "separate"),
    "lambda: an ARN": (_microvm("one"), _microvm("arn:example:one"), "unknown"),
    "kubernetes: two names": (_pod("n", "one"), _pod("n", "two"), "separate"),
    "kubernetes: two namespaces": (_pod("n", "one"), _pod("m", "one"), "separate"),
    "broker: two ids": (_broker("one"), _broker("two"), "separate"),
    "broker: two addresses": (_broker("one"), _broker("one", "https://b.example/"), "same"),
    "two kinds": (_container("a"), _microvm("arn:example:one"), "separate"),
    "a kind of the application's own": (_keyed(("box", "1")), _keyed(("box", "2")), "unknown"),
    "that kind and one Cayu knows": (_keyed(("box", "1")), _container("a", ID), "separate"),
}

RUNNER_WRAPPERS: dict[type, Callable[[Any], Any]] = {
    LaunchedRunner: lambda runner: _bare(LaunchedRunner, _runner=runner),
    _EgressManagedRunner: lambda runner: _bare(_EgressManagedRunner, _runner=runner),
    DeferredRunner: lambda runner: _bare(
        DeferredRunner, _deferred=SimpleNamespace(materialized_runner=runner)
    ),
    _InvocationRunnerAdapter: lambda runner: _InvocationRunnerAdapter(
        InvocationRunnerHandle(runner, redactor_snapshot_provider=lambda: None)
    ),
}

WORKSPACES_OF_A_RUNNER: dict[type, Callable[[Any], Any]] = {
    RunnerWorkspace: RunnerWorkspace,
    BrokeredSandboxWorkspace: lambda runner: _bare(
        BrokeredSandboxWorkspace, _runner=runner, cwd=None
    ),
    # Its root is a path in its runner, which for a local one is the runner's folder.
    E2BWorkspace: lambda runner: _bare(
        E2BWorkspace, _runner=runner, root=str(getattr(runner._work_areas()[0], "path", "/work"))
    ),
    InvocationWorkspaceHandle: lambda runner: _handle(RunnerWorkspace(runner)),
}

# Tested one by one below.
OTHER_WORKSPACES: set[type] = {LocalWorkspace, LocalWorkspaceBranch, RunnerWorkspaceBranch}
# Bases without a resource of their own.
ABSTRACT = {"SidecarProtocolRunner", "RunnerBoundWorkspace", "WorkspaceBranch"}


def _handle(workspace: Any) -> InvocationWorkspaceHandle:
    return InvocationWorkspaceHandle(
        workspace, redactor_snapshot_provider=lambda: None, capture_observer=lambda _: None
    )


def _relate(ours: Any, theirs: Any) -> str:
    return relate_areas(ours._work_areas(), theirs._work_areas())[0]


def _folder(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    return folder


def test_every_shipped_class_has_a_row() -> None:
    """Read from the source, so a module that needs an optional package counts too."""

    bases: dict[str, set[str]] = {}
    for path in Path(cayu.__file__).parent.rglob("*.py"):
        if "data" in path.relative_to(Path(cayu.__file__).parent).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef):
                named = {ast.unparse(base).split("[")[0].split(".")[-1] for base in node.bases}
                bases.setdefault(node.name, set()).update(named)
    shipped = {"Runner", "Workspace"}
    while more := {name for name, of in bases.items() if of & shipped} - shipped:
        shipped |= more
    rows = {row[0] for row in ON_ITS_OWN.values()}
    rows |= {*RUNNER_WRAPPERS, *WORKSPACES_OF_A_RUNNER, *OTHER_WORKSPACES}
    assert shipped - {"Runner", "Workspace"} == {row.__name__ for row in rows} | ABSTRACT


@pytest.mark.parametrize("kind", ON_ITS_OWN)
def test_a_wrapper_works_on_what_it_wraps(tmp_path: Path, kind: str) -> None:
    """Every runner under every wrapper, and under two, compared both ways with the bare one."""

    _, make, another, host_folder = ON_ITS_OWN[kind]
    one, two = _folder(tmp_path, "one"), _folder(tmp_path, "two")
    unrelated = LocalWorkspace(_folder(tmp_path, "unrelated"))
    bare, other = make(one), make(two)
    wrapped = [bare, *(wrap(bare) for wrap in RUNNER_WRAPPERS.values())]
    wrapped += [outer(inner(bare)) for outer, inner in product(RUNNER_WRAPPERS.values(), repeat=2)]
    wrapped += [
        workspace(runner)
        for workspace, runner in product(WORKSPACES_OF_A_RUNNER.values(), tuple(wrapped))
    ]
    for holder in wrapped:
        assert _relate(bare, holder) == _relate(holder, bare) == "same", holder
        assert _relate(other, holder) == _relate(holder, other) == another, holder
        assert _relate(unrelated, holder) == _relate(holder, unrelated) == host_folder, holder


# What the public contract lets an application's wrapper give as its own ``resource_key``: the
# key of the runner it keeps, of a workspace over that runner, or of a branch of either. Then
# what it may make of one by mistake, and nothing at all.
FORWARDED: dict[str, Callable[[tuple[object, ...]], Any]] = {
    "the runner's": lambda key: key,
    "a workspace's": lambda key: ("runner", key, "/work"),
    "a workspace's, of a workspace": lambda key: ("runner", ("runner", key, "/work"), "/work/a"),
    "without its last part": lambda key: key[:-1],
    "with a part more": lambda key: (*key, "more"),
    "with a part changed to another type": lambda key: (*key[:-1], None),
    "only its kind and its id": lambda key: (key[0], key[-1]),
    "inside a key of its own": lambda key: ("mine", key),
    "its class instead": lambda key: (_Forwards, "name", str(key[-1])),
    "as a list": list,
    "nothing": lambda key: None,
}


@pytest.mark.parametrize("how", FORWARDED)
@pytest.mark.parametrize("kind", ON_ITS_OWN)
def test_a_forwarded_key_never_tells_a_resource_apart_from_itself(
    tmp_path: Path, kind: str, how: str
) -> None:
    folder = _folder(tmp_path, "one")
    bare = ON_ITS_OWN[kind][1](folder)
    # A local runner has no key; a workspace over it has the folder's.
    key = bare.resource_key or RunnerWorkspace(bare).resource_key
    assert key is not None
    forwarded = _keyed(FORWARDED[how](key))
    relations = {_relate(bare, forwarded), _relate(forwarded, bare)}
    whole = how in {"the runner's", "a workspace's", "a workspace's, of a workspace"}
    assert relations == {"same"} if whole else relations <= {"same", "unknown", "containing"}


@pytest.mark.parametrize("kind", ON_ITS_OWN)
def test_a_forwarded_key_tells_two_apart_only_in_the_full_form(tmp_path: Path, kind: str) -> None:
    _, make, another, _ = ON_ITS_OWN[kind]
    one, two = make(_folder(tmp_path, "one")), make(_folder(tmp_path, "two"))
    key = two.resource_key or RunnerWorkspace(two).resource_key
    if kind == "e2b":
        # The public key may hold what a caller passed, not what the service answered.
        another = "unknown"
    if kind == "docker with a mount":
        # The key doesn't say which folders of the host the other container has.
        another = "unknown"
    assert _relate(one, _keyed(key)) == _relate(_keyed(key), one) == another


def test_a_forwarded_container_may_have_any_folder_mounted(tmp_path: Path) -> None:
    runner = _docker(tmp_path, _host_mount=docker_host_mount(str(tmp_path)))
    forwarded = _keyed(runner.resource_key)
    assert _relate(LocalWorkspace(tmp_path), runner) == "same"
    assert _relate(LocalWorkspace(tmp_path), forwarded) == "unknown"


def test_a_forwarded_branch_key_is_that_branch(tmp_path: Path) -> None:
    source = RunnerWorkspace(_container("a", ID))
    branch = _bare(RunnerWorkspaceBranch, _source=source, _branch_id="b")
    forwarded = _keyed(branch.resource_key)
    assert _relate(branch, forwarded) == _relate(forwarded, branch) == "same"
    assert _relate(source, forwarded) == "separate"
    local = _bare(
        LocalWorkspaceBranch,
        _private_root=_folder(tmp_path, "private"),
        _source_key=("local", str(tmp_path / "source")),
        _branch_id="b",
        _durable=None,
    )
    assert _relate(local, _keyed(local.resource_key)) == "unknown"
    local._durable = object()
    assert _relate(local, _keyed(local.resource_key)) == "same"


def test_every_kind_cayu_gives_has_a_reader(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "one")
    kinds = {key[0] for _, make, *_ in ON_ITS_OWN.values() if (key := make(folder).resource_key)}
    assert kinds | {"local", "runner", "local-workspace-branch", "runner-workspace-branch"} == set(
        _READERS
    )


def test_a_sandbox_that_does_not_exist_yet_can_not_be_told_apart(tmp_path: Path) -> None:
    waiting = RUNNER_WRAPPERS[DeferredRunner](None)
    relation, reason = relate_areas(waiting._work_areas(), LocalWorkspace(tmp_path)._work_areas())
    assert relation == "unknown" and reason is not None and "first" in reason


def test_a_mounted_folder_is_the_containers_and_the_hosts(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "mounted")
    writes = _docker(folder, _host_mount=docker_host_mount(str(folder)))
    reads = _docker(folder, _host_mount=docker_host_mount(str(folder), read_only=True))
    for on_host in (LocalWorkspace(folder), LocalRunner(folder)):
        assert _relate(on_host, writes) == _relate(writes, on_host) == "same"
        # A place that can only read the session's folder changes nothing there, but a place
        # that writes a folder the session's container reads does.
        assert _relate(on_host, reads) == "separate"
        assert _relate(reads, on_host) == "same"


@pytest.mark.parametrize("names", NAMES)
def test_two_names_are_two_resources_only_when_both_are_full(names: str) -> None:
    one, other, relation = NAMES[names]
    assert _relate(one, other) == _relate(other, one) == relation
    if relation == "unknown":
        _, reason = relate_areas(one._work_areas(), other._work_areas())
        assert reason is not None and ("can be any" in reason or "can name one thing" in reason)


def test_a_branch_is_one_whichever_name_its_sandbox_has() -> None:
    def branch(runner: Any, name: str = "b") -> tuple[BranchOverlay]:
        return (BranchOverlay((name,), runner._work_areas()),)

    known, named = _container("a", ID), _container("a")
    assert relate_areas(branch(known), branch(named))[0] == "same"
    assert relate_areas(branch(known), branch(_container(ID[:12])))[0] == "unknown"
    assert relate_areas(branch(known), branch(_container("b", OTHER_ID)))[0] == "separate"
    assert relate_areas(branch(known), branch(named, "c"))[0] == "separate"


def test_a_local_branch_is_apart_from_its_source(tmp_path: Path) -> None:
    source = LocalWorkspace(_folder(tmp_path, "source"))
    branch = _bare(LocalWorkspaceBranch, _private_root=_folder(tmp_path, "private"), id="b")
    assert _relate(source, branch) == _relate(branch, source) == "separate"
    assert _relate(branch, _handle(branch)) == "same"


def test_a_sandbox_branch_is_apart_until_the_whole_sandbox_is_there(tmp_path: Path) -> None:
    runner = ON_ITS_OWN["e2b"][1](tmp_path / "box")
    source = _bare(RunnerWorkspace, _runner=runner, cwd=None)
    first, second = (BranchOverlay((name,), source._work_areas()) for name in ("first", "second"))
    assert relate_areas(source._work_areas(), (first,))[0] == "separate"
    assert relate_areas((first,), (second,))[0] == "separate"
    assert relate_areas((first,), (first,))[0] == "same"
    # The session works in the branch, and the place can run commands in its sandbox.
    assert relate_areas((first,), runner._work_areas())[0] == "containing"


def test_a_class_that_names_no_resource_is_unknown(tmp_path: Path) -> None:
    class Plain(LocalWorkspace):
        resource_key = None
        _work_areas = LocalWorkspace.__mro__[1]._work_areas

    relation, reason = relate_areas(
        LocalWorkspace(tmp_path)._work_areas(), Plain(tmp_path)._work_areas()
    )
    assert relation == "unknown"
    assert reason == "Plain does not say what it works on; define its resource_key"


def test_the_closest_relation_wins() -> None:
    box, other = (NamedResource(("e2b", id), unclear=None) for id in "12")
    unknown = UnknownArea("nobody said")
    assert relate_areas((box, other), (unknown, box)) == ("same", None)
    assert relate_areas((box,), (other, unknown)) == ("unknown", "nobody said")
    assert relate_areas((), (box,)) == ("separate", None)
    assert relate_areas((box,), (HostFolder(PurePosixPath("/a")),))[0] == "separate"


@pytest.mark.parametrize(
    ("ours", "theirs", "relation"),
    [
        (r"C:\work\project", r"c:\WORK\Project", "same"),
        (r"C:\work\project", r"c:\work\PROJECT\src", "inside"),
        (r"C:\work\project\src", r"C:\Work", "containing"),
        (r"C:\work\project", r"C:\work\project-copy", "separate"),
        (r"C:\work\project", r"D:\work\project", "separate"),
        (r"C:\work", "C:/work/project", "inside"),
    ],
)
def test_windows_folders_are_compared_by_windows_rules(
    ours: str, theirs: str, relation: str
) -> None:
    assert relate_folders(PureWindowsPath(ours), PureWindowsPath(theirs)) == relation


def test_a_folder_with_two_paths_is_one_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _folder(tmp_path, "home")
    copy = _folder(tmp_path, "copy")
    inner = _folder(home, "src")
    (tmp_path / "link").symlink_to(home)
    assert relate_folders(home, tmp_path / "link" / "src") == "inside"
    assert relate_folders(home, copy) == "separate"
    assert relate_folders(home, tmp_path / "home-2") == "separate"

    # A bind mount can't be made without root: another path that answers as ``home`` does.
    stat = Path.stat
    monkeypatch.setattr(Path, "stat", lambda path, **kw: stat(home if path == copy else path, **kw))
    assert relate_folders(home, copy) == "same"
    assert relate_folders(home, copy / "deeper") == "inside"
    assert relate_folders(inner, copy) == "containing"
