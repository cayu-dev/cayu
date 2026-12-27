"""What a workspace or a runner works on, and whether two of them share any of it.

Every ``Workspace`` and ``Runner`` answers ``_work_areas()``. A class that doesn't know what
it works on answers ``UnknownArea``, never nothing, so a caller that must keep two apart can
refuse. Storage an application mounts into two remote sandboxes itself is not visible here.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Literal, TypeAlias


@dataclass(frozen=True)
class HostFolder:
    """A folder of this host. ``path`` is None for folders the holder can't name."""

    path: PurePath | None
    writable: bool = True


@dataclass(frozen=True)
class NamedResource:
    """A whole sandbox, or anything else with an identity of its own.

    ``key`` starts with the kind of resource. Two different keys of a kind are two resources
    only when both are in the one full form its service gives. ``aliases`` are other names
    known to mean this resource. ``unclear`` completes "Cayu can't tell, because ..."; it is
    None only where ``_READERS`` found the full form, so a key nobody wrote a reader for is
    never told apart from another of its kind.
    """

    key: tuple[object, ...]
    aliases: frozenset[tuple[object, ...]] = frozenset()
    unclear: str | None = (
        "two resource_keys of one kind can name one thing, and Cayu knows no full form of these"
    )


@dataclass(frozen=True)
class BranchOverlay:
    """A branch's private changes, kept inside the areas of the workspace it came from.

    ``key`` names the branch within that workspace, which has names of its own.
    """

    key: tuple[object, ...]
    inside: tuple[WorkArea, ...]


@dataclass(frozen=True)
class UnknownArea:
    """``reason`` completes "Cayu can't tell, because ..."."""

    reason: str


WorkArea: TypeAlias = "HostFolder | NamedResource | BranchOverlay | UnknownArea"
AreaRelation: TypeAlias = Literal["same", "inside", "containing", "unknown", "separate"]
_CLOSEST_FIRST: tuple[AreaRelation, ...] = ("same", "inside", "containing", "unknown", "separate")


def areas_of_key(
    key: tuple[object, ...] | None, owner: object, *, answered: tuple[object, ...] | None = None
) -> tuple[WorkArea, ...]:
    """The areas a public ``resource_key`` names, whoever forwards it.

    A runner, a workspace over it and an application's wrapper that forwards either's key all
    pass here, so one resource gets one name. ``answered`` is the same key as the service
    itself gave it, for a kind whose public key may hold what a caller passed.
    """

    name = type(owner).__name__
    if key is None:
        return (UnknownArea(f"{name} does not say what it works on; define its resource_key"),)
    if type(key) is tuple and key and type(key[0]) is str:
        read = _READERS.get(key[0])
        if read is not None:
            areas = read(key, owner)
            if areas is not None and answered is not None:
                return _as_answered(areas, read(answered, owner))
            if areas is not None:
                return areas
        elif not any(isinstance(part, (tuple, type)) for part in key):
            # A kind of the application's own.
            return (NamedResource(key),)
    return (
        UnknownArea(
            f"Cayu can't read the resource_key of {name}; forward the key of what it wraps as it is"
        ),
    )


def container_area(reference: str, name: str | None = None) -> NamedResource:
    """Docker finds a container by its full id, its name or any unique start of its id."""

    full = _DOCKER_ID.fullmatch(reference) is not None
    return NamedResource(
        ("docker", reference),
        frozenset() if name is None else frozenset({("docker", name)}),
        None
        if full
        else (
            "a container given by its name or by part of its id can be any container; make "
            "it with DockerRunner.create, or give its full id, which "
            "docker inspect --format '{{.Id}}' prints"
        ),
    )


_DOCKER_ID = re.compile(r"[0-9a-f]{64}")
_LAMBDA_ID = re.compile(r"[A-Za-z0-9_-]+")
_KUBERNETES_NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")

_Areas: TypeAlias = "tuple[WorkArea, ...] | None"


def _texts(key: tuple[object, ...], count: int) -> tuple[str, ...] | None:
    """The parts after the kind, when there are ``count`` and each is a nonempty string."""

    parts = tuple(part for part in key[1:] if type(part) is str and part)
    return parts if len(parts) == count == len(key) - 1 else None


def _read_docker(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 1)
    # The key doesn't say which folders of the host the container has.
    return None if parts is None else (container_area(parts[0]), HostFolder(None))


def _read_e2b(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 1)
    if parts is None:
        return None
    # Older ids carry a client id after a dash.
    return (
        NamedResource(
            ("e2b", parts[0].partition("-")[0]),
            frozenset({key}),
            "an E2B sandbox id the service has not answered with can be any sandbox",
        ),
    )


def _read_lambda(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 1)
    if parts is None:
        return None
    full = _LAMBDA_ID.fullmatch(parts[0]) is not None
    unclear = "a Lambda MicroVM given by its ARN can be any MicroVM; give its id"
    return (NamedResource(key, unclear=None if full else unclear),)


def _read_kubernetes(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 2)
    if parts is None or not all(_KUBERNETES_NAME.fullmatch(part) for part in parts):
        return None
    return (NamedResource(key, unclear=None),)


def _read_brokered(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 3)
    # The id is the broker's record's. One broker can have several addresses, so the address
    # doesn't tell two sandboxes apart.
    return None if parts is None else (NamedResource((key[0], parts[2]), unclear=None),)


def _read_local(key: tuple[object, ...], owner: object) -> _Areas:
    parts = _texts(key, 1)
    return None if parts is None else (HostFolder(Path(parts[0])),)


def _read_runner(key: tuple[object, ...], owner: object) -> _Areas:
    # A workspace's folder in a runner: commands there reach every folder.
    return areas_of_key(key[1], owner) if len(key) == 3 and isinstance(key[1], tuple) else None


def _read_runner_branch(key: tuple[object, ...], owner: object) -> _Areas:
    if len(key) != 3 or not isinstance(key[1], tuple):
        return None
    return (BranchOverlay((key[2],), areas_of_key(key[1], owner)),)


def _read_local_branch(key: tuple[object, ...], owner: object) -> _Areas:
    # Only a durable branch's key says where its own copy is.
    if len(key) != 4 or type(key[3]) is not str or not key[3]:
        return None
    return (HostFolder(Path(key[3])),)


#: How to read each kind of ``resource_key`` Cayu gives, and which of them are the full form.
#: Another shape of one of these kinds can't be read, and so can't be told apart.
_READERS: dict[str, Callable[[tuple[object, ...], object], _Areas]] = {
    "cayu-cloud-sandbox": _read_brokered,
    "docker": _read_docker,
    "e2b": _read_e2b,
    "kubernetes-sandbox": _read_kubernetes,
    "lambda-microvm": _read_lambda,
    "local": _read_local,
    "local-workspace-branch": _read_local_branch,
    "runner": _read_runner,
    "runner-workspace-branch": _read_runner_branch,
}


def _as_answered(given: tuple[WorkArea, ...], answered: _Areas) -> tuple[WorkArea, ...]:
    """The service's own name for a resource, with what a caller passed as another name."""

    if answered is None:
        return given
    names = {name for area in given if isinstance(area, NamedResource) for name in _names(area)}
    return tuple(
        NamedResource(area.key, area.aliases | names, None)
        if isinstance(area, NamedResource)
        else area
        for area in answered
    )


def _names(area: NamedResource) -> frozenset[tuple[object, ...]]:
    return area.aliases | {area.key}


def relate_areas(
    ours: Iterable[WorkArea], theirs: Iterable[WorkArea]
) -> tuple[AreaRelation, str | None]:
    """How ``theirs`` stands to ``ours``, the closest first, with an unknown area's reason."""

    mine = tuple(ours)
    found = [_relate(one, other) for one in mine for other in theirs]
    relation = min(
        (relation for relation, _ in found), key=_CLOSEST_FIRST.index, default="separate"
    )
    return relation, next((reason for name, reason in found if name == relation), None)


def _relate(ours: WorkArea, theirs: WorkArea) -> tuple[AreaRelation, str | None]:
    for area in (ours, theirs):
        if isinstance(area, UnknownArea):
            return "unknown", area.reason
    if isinstance(ours, BranchOverlay):
        if isinstance(theirs, BranchOverlay):
            if ours.key != theirs.key:
                return "separate", None
            relation, reason = relate_areas(ours.inside, theirs.inside)
            return (relation if relation in {"separate", "unknown"} else "same"), reason
        relation, reason = relate_areas(ours.inside, (theirs,))
        return ("containing" if relation in {"same", "inside"} else relation), reason
    if isinstance(theirs, BranchOverlay):
        # Its writes stay in the overlay until someone publishes the branch.
        return "separate", None
    if isinstance(ours, HostFolder) and isinstance(theirs, HostFolder):
        if not theirs.writable:
            return "separate", None
        if ours.path is None or theirs.path is None:
            return "unknown", (
                "a container it did not create may have any folder of this host mounted; "
                "make the container with DockerRunner.create"
            )
        return relate_folders(ours.path, theirs.path), None
    if isinstance(ours, NamedResource) and isinstance(theirs, NamedResource):
        if ours.key == theirs.key or ours.key in theirs.aliases or theirs.key in ours.aliases:
            return "same", None
        unclear = ours.unclear or theirs.unclear
        if ours.key[0] == theirs.key[0] and unclear is not None:
            return "unknown", unclear
        return "separate", None
    return "separate", None


def relate_folders(ours: PurePath, theirs: PurePath) -> AreaRelation:
    """Compare two folders by path, in their own path rules, and by identity on disk."""

    if isinstance(ours, Path) and isinstance(theirs, Path):
        ours, theirs = ours.resolve(), theirs.resolve()
    if ours == theirs:
        return "same"
    if theirs.is_relative_to(ours):
        return "inside"
    if ours.is_relative_to(theirs):
        return "containing"
    if isinstance(ours, Path) and isinstance(theirs, Path):
        # Letter case or a bind mount gives one folder two paths.
        mine, other = _identities(ours), _identities(theirs)
        if mine[0] is not None and mine[0] in other:
            return "same" if mine[0] == other[0] else "inside"
        if other[0] is not None and other[0] in mine:
            return "containing"
    return "separate"


def _identities(path: Path) -> list[tuple[int, int] | None]:
    """Device and file number of a folder and of each folder above it; None if unreadable."""

    found: list[tuple[int, int] | None] = []
    for folder in (path, *path.parents):
        try:
            status = folder.stat()
        except OSError:
            found.append(None)
        else:
            found.append((status.st_dev, status.st_ino) if status.st_ino else None)
    return found
