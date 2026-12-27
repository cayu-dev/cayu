"""What a sync copy-back did to its source, for its error and for the attempt after it."""

from __future__ import annotations

import hashlib
import tarfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, BinaryIO, cast

from cayu.workspaces.base import WorkspaceGitMode

if TYPE_CHECKING:
    from io import BufferedReader

# A file as it was sent to the source: SHA-256, size and Git mode.
SentFile = tuple[str, int, WorkspaceGitMode | None]
# By path. None is a deletion.
SentFiles = Mapping[str, SentFile | None]

# A file as a workspace shows it. Whatever it doesn't tell is None.
SeenFile = tuple[str | None, int, str | None]


class FileMatch(Enum):
    """Whether a file holds what is known of it. It has no truth value, so that whoever asks
    also says what to do when nothing can tell."""

    SAME = auto()
    DIFFERENT = auto()
    CANT_TELL = auto()

    def __bool__(self) -> bool:
        raise TypeError("A FileMatch is compared with `is`: it can also be CANT_TELL.")


def compare_files(known: tuple[str, int, str | None] | None, seen: SeenFile | None) -> FileMatch:
    """Compare what was sent or measured with what is there. ``None`` is no file.

    The only place where a copy-back compares content. A mode that is None in ``known``
    was never sent, and isn't asked for."""

    if known is None or seen is None:
        return FileMatch.SAME if known is seen else FileMatch.DIFFERENT
    pairs = [
        (known_field, seen_field)
        for known_field, seen_field in zip(known, seen, strict=True)
        if known_field is not None
    ]
    if any(seen_field not in (None, known_field) for known_field, seen_field in pairs):
        return FileMatch.DIFFERENT
    if any(seen_field is None for _, seen_field in pairs):
        return FileMatch.CANT_TELL
    return FileMatch.SAME


# An error is read by people: it names a screenful of paths and counts the rest.
_SHOWN_PATHS = 20


async def _nothing_to_do() -> None:
    return None


def staged_file(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
    git_mode: Callable[[tarfile.TarInfo], WorkspaceGitMode] | None,
) -> SentFile | None:
    """What a staged file will be sent as, read in pieces: nothing reserves room for it whole."""

    content = tar.extractfile(member)
    if content is None:
        return None
    with content:
        digest = hashlib.file_digest(cast("BufferedReader", content), "sha256")
    return digest.hexdigest(), member.size, None if git_mode is None else git_mode(member)


@dataclass(slots=True)
class SyncPublication:
    """What one copy-back did to the source so far.

    A path is in flight from just before it is sent until the source has answered, and the
    answer is recorded with it. So a pass that stops, however it stops, has nothing to look up."""

    # Copy-in asks nothing back later, so what it sends needs no recognizing.
    recognizes: bool = True
    # Runs once everything to write is staged, and before the first write.
    before_write: Callable[[], Awaitable[None]] = _nothing_to_do
    # The most a deletion before the first write reads, while the archive is staged.
    minimum_transient_bytes: int = 0
    # Each file as it was sent.
    written: dict[str, SentFile | None] = field(default_factory=dict)
    deleted: set[str] = field(default_factory=set)
    in_flight: SentFiles = field(default_factory=dict)

    def sending(
        self, call: Callable[[], Awaitable[object]], sent: SentFiles, *, deletes: bool = False
    ) -> Callable[[], Awaitable[None]]:
        """``call``, with ``sent`` in flight while it runs and recorded once it returns."""

        async def send() -> None:
            self.in_flight = sent
            await call()
            self.answered(deletes=deletes)

        return send

    def answered(self, *, deletes: bool = False) -> None:
        if deletes:
            self.deleted.update(self.in_flight)
        else:
            self.written.update(self.in_flight)
        self.in_flight = {}

    def file(
        self, path: str, content: bytes, git_mode: WorkspaceGitMode | None = None
    ) -> SentFiles:
        if not self.recognizes:
            return {path: None}
        return {path: (hashlib.sha256(content).hexdigest(), len(content), git_mode)}

    def archive(
        self,
        open_reader: Callable[[], BinaryIO],
        paths: tuple[str, ...],
        git_mode: Callable[[tarfile.TarInfo], WorkspaceGitMode] | None,
    ) -> SentFiles:
        """The files of a staged archive, which a bulk write sends at once."""

        sent: dict[str, SentFile | None] = dict.fromkeys(paths)
        if not self.recognizes:
            return sent
        with open_reader() as reader, tarfile.open(fileobj=reader, mode="r") as tar:
            for member in tar:
                sent[member.name] = staged_file(tar, member, git_mode)
        return sent

    def note_on(self, error: BaseException, *, only_in_flight: bool = False) -> None:
        """Say on ``error`` what the pass it stopped had done to the source."""

        parts = (
            ("had already written", () if only_in_flight else self.written),
            ("had deleted, or found already gone,", () if only_in_flight else self.deleted),
            ("doesn't know whether its change arrived for", self.in_flight),
        )
        said = [
            f"{what} {len(paths)} source files: "
            + ", ".join(repr(path) for path in sorted(paths)[:_SHOWN_PATHS])
            + (", ..." if len(paths) > _SHOWN_PATHS else "")
            for what, paths in parts
            if paths
        ]
        if said:
            error.add_note(f"SyncBinding {'; '.join(said)}.")


def unsettled_to_json(unsettled: SentFiles) -> list[list[str | int | None]]:
    return [[path, *(sent or ())] for path, sent in sorted(unsettled.items())]


def unsettled_from_json(raw: object) -> dict[str, SentFile | None]:
    parsed: dict[str, SentFile | None] = {}
    for item in raw if type(raw) is list else [raw]:
        match item:
            case [str(path)]:
                parsed[path] = None
            case [str(path), str(digest), int(size), None | "100644" | "100755" as git_mode]:
                parsed[path] = digest, size, git_mode
            case _:
                raise ValueError("SyncBinding recovery unsettled file is invalid.")
    return parsed
