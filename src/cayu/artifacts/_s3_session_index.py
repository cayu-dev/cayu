"""Find an S3 store's artifacts by session without fetching everyone's metadata.

The artifact's ``metadata.json`` stays authoritative. Beside it an artifact may
have index entries, empty objects keyed

    <artifact id>/session-index-<owner>-<metadata ETag digest>

where ``<owner>`` is the SHA-256 of the artifact's ``session_id`` (``none``
without one) and the digest is the SHA-256 of the ETag of the metadata object
that was read. Every publication writes metadata that names a fresh content
generation, so its ETag differs from every other publication's; an entry
therefore proves the owner of exactly one publication, and only while the
listing still shows that ETag on ``metadata.json``. A deleted, republished or
otherwise replaced publication has no proving entry and is read.

Entries are written only by listings, after reading the metadata they describe;
publication, deletion, pins and claims don't write or remove them, and releases
that don't know them ignore them. A listing still enumerates every key under
the prefix, as before, but fetches metadata only for the requested sessions'
artifacts and for artifacts no entry proves yet, and leaves an entry for each
of those so the next listing doesn't fetch it again.

A listing never changes the keys it is still paging through: on a backend
whose continuation tokens count keys, an insert or delete would shift the next
page and drop or repeat an artifact. It collects the entries to write and to
remove, one key each, and applies them after it has read its last page. A
listing that stops before then leaves them for the next one.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Collection
from contextlib import aclosing
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from cayu.artifacts.base import ArtifactMetadata

if TYPE_CHECKING:
    from cayu.artifacts.aws_s3 import S3ArtifactStore

_ENTRY_PATTERN = re.compile(r"\Asession-index-([0-9a-f]{64}|none)-([0-9a-f]{64})\Z")
_NO_OWNER = "none"


def owner_key(session_id: str | None) -> str:
    """The part of an entry's key that tells which session owns the artifact."""

    if session_id is None:
        return _NO_OWNER
    return sha256(session_id.encode()).hexdigest()


def _etag_digest(etag: str) -> str:
    return sha256(etag.encode()).hexdigest()


@dataclass
class _Group:
    """The keys one listing found under one artifact id."""

    artifact_id: str
    metadata_etag: str | None = None
    has_metadata: bool = False
    has_content: bool = False
    # The keys before these were handed on at the end of the previous page.
    continued: bool = False
    entries: list[tuple[str, str, str]] = field(default_factory=list)


async def iter_session_artifacts(
    store: S3ArtifactStore, client: Any, session_ids: Collection[str]
) -> AsyncGenerator[ArtifactMetadata, None]:
    """Yield every visible artifact that may belong to one of ``session_ids``.

    Artifacts an entry proves to belong to another owner are skipped without
    fetching them; every other committed artifact is fetched and yielded for
    the caller's filters. Check uncommitted content against its session owner
    and reservation before reporting a broken publication.
    """

    from cayu.artifacts.access import visible

    wanted = frozenset(owner_key(session_id) for session_id in session_ids)
    writes: list[str] = []
    removals: list[str] = []
    async for group in _iter_groups(store, client):
        # Without an ETag in the listing no entry can prove anything, so entries
        # are neither used, removed nor written for this artifact.
        indexable = not group.has_metadata or group.metadata_etag is not None
        current = None if group.metadata_etag is None else _etag_digest(group.metadata_etag)
        proven = {owner for _, owner, digest in group.entries if digest == current}
        if indexable and not group.continued:
            # An entry for a publication that is gone proves nothing again.
            removals.extend(key for key, _, digest in group.entries if digest != current)
        if not group.has_metadata:
            if group.has_content:
                await store._check_content_without_metadata(
                    client, group.artifact_id, sessions=session_ids
                )
            continue
        if len(proven) == 1 and not proven <= wanted:
            continue
        try:
            artifact, _, etag = await store._read_publication_with_etag(client, group.artifact_id)
        except FileNotFoundError:
            await store._require_no_surviving_content(
                client, group.artifact_id, sessions=session_ids
            )
            continue
        if indexable and len(proven) != 1 and etag is not None:
            writes.append(
                store._artifact_key(
                    group.artifact_id,
                    f"session-index-{owner_key(artifact.session_id)}-{_etag_digest(etag)}",
                )
            )
        if visible(artifact):
            yield artifact
    await _maintain(store, client, writes, removals)


async def _maintain(
    store: S3ArtifactStore, client: Any, writes: list[str], removals: list[str]
) -> None:
    """Write and remove entries once the listing has read its last page.

    Each failure only costs a fetch on a later listing. The first one stops the
    rest of that kind, so a principal that may read but not write the prefix
    spends one refused request per listing; a client without the single-object
    calls spends none.
    """

    from cayu.artifacts.aws_s3 import _run_s3_sync_call

    put_object = getattr(client, "put_object", None)
    delete_object = getattr(client, "delete_object", None)
    if callable(put_object):
        for key in writes:
            try:
                await _run_s3_sync_call(
                    None,
                    put_object,
                    Bucket=store.bucket,
                    Key=key,
                    Body=b"",
                    ContentType="application/octet-stream",
                    **store._encryption_options(),
                )
            except Exception:
                break
    if callable(delete_object):
        for key in removals:
            try:
                await _run_s3_sync_call(None, delete_object, Bucket=store.bucket, Key=key)
            except Exception:
                break


async def _iter_groups(store: S3ArtifactStore, client: Any) -> AsyncGenerator[_Group, None]:
    """Group the listed keys by artifact id; S3 lists one id's keys together.

    Each page's groups are handed on before the next page is requested, so
    metadata is fetched page by page. An id whose keys run on into the next page
    continues there in a group marked ``continued``.
    """

    from cayu.artifacts.aws_s3 import _GENERATION_CONTENT_PATTERN

    handed_on: str | None = None
    async with aclosing(store._list_artifact_pages(client)) as pages:
        async for page in pages:
            group: _Group | None = None
            for artifact_id, filename, item in page:
                if group is None or group.artifact_id != artifact_id:
                    if group is not None:
                        yield group
                    group = _Group(artifact_id, continued=artifact_id == handed_on)
                if filename == "metadata.json":
                    group.has_metadata = True
                    etag = item.get("ETag")
                    group.metadata_etag = etag if type(etag) is str and etag else None
                elif filename == "content" or _GENERATION_CONTENT_PATTERN.fullmatch(filename):
                    group.has_content = True
                elif (match := _ENTRY_PATTERN.fullmatch(filename)) is not None:
                    group.entries.append((item["Key"], match.group(1), match.group(2)))
            if group is not None:
                yield group
                handed_on = group.artifact_id
