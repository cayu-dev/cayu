"""S3 listings by session fetch only that session's metadata once each artifact is placed."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Any

import pytest
from tests.artifacts.test_aws_s3 import _ClientError, _S3Client

from cayu.artifacts import ArtifactScope, ArtifactStoreUnavailableError, S3ArtifactStore
from cayu.artifacts.aws_s3 import _publication_body

SESSION = "session-a"


class _ListingS3Client(_S3Client):
    """Lists each key with its ETag, as S3 does, and counts metadata fetches."""

    def __init__(self) -> None:
        super().__init__()
        self.with_etags = True
        self.heads = 0

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        self.heads += 1
        return super().head_object(**kwargs)

    page_size: int | None = None

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        response = super().list_objects_v2(**kwargs)
        if self.with_etags:
            for item in response["Contents"]:
                item["ETag"] = sha256(self.objects[(kwargs["Bucket"], item["Key"])]).hexdigest()
        if self.page_size is not None:
            start = int(kwargs.get("ContinuationToken", "0"))
            end = start + self.page_size
            truncated = end < len(response["Contents"])
            response["Contents"] = response["Contents"][start:end]
            response["IsTruncated"] = truncated
            if truncated:
                response["NextContinuationToken"] = str(end)
        return response

    def delete_object(self, **kwargs: Any) -> dict[str, Any]:
        self.objects.pop((kwargs["Bucket"], kwargs["Key"]), None)
        return {}

    def metadata_fetches(self) -> int:
        return sum(1 for call in self.get_calls if call["Key"].endswith("/metadata.json"))

    def entry_keys(self) -> list[str]:
        return sorted(key for _, key in self.objects if "/session-index-" in key)


def _store(client: _S3Client) -> S3ArtifactStore:
    return S3ArtifactStore("bucket", prefix="artifacts", client=client)


async def _fill(store: S3ArtifactStore, *, others: int) -> tuple[list[Any], list[Any]]:
    own = [
        await store.put_bytes(b"own", filename=f"own-{index}.txt", session_id=SESSION)
        for index in range(3)
    ]
    other = [
        await store.put_bytes(b"other", filename=f"other-{index}.txt", session_id=f"s-{index}")
        for index in range(others)
    ]
    other.append(
        await store.put_bytes(
            b"env", filename="env.txt", scope=ArtifactScope.ENVIRONMENT, environment_name="prod"
        )
    )
    return own, other


async def _session_listing(store: S3ArtifactStore, client: _ListingS3Client, session=SESSION):
    client.get_calls.clear()
    client.heads = 0
    listing = await store.list(scope=ArtifactScope.SESSION, session_id=session)
    return listing, client.metadata_fetches()


def test_session_listing_fetches_only_its_own_metadata_once_artifacts_are_placed() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, other = await _fill(store, others=40)

        first, first_reads = await _session_listing(store, client)
        second, second_reads = await _session_listing(store, client)

        assert {item.id for item in first.artifacts} == {item.id for item in own}
        assert second.artifacts == first.artifacts and second.total_count == 3
        # The first listing places every artifact; later ones fetch only the session's.
        assert first_reads == len(own) + len(other)
        assert second_reads == len(own)
        assert len(client.entry_keys()) == len(own) + len(other)
        # Content listed beside its metadata needs no separate check.
        assert client.heads == 0

        late = await store.put_bytes(b"late", filename="late.txt", session_id="s-late")
        _, third_reads = await _session_listing(store, client)
        assert third_reads == len(own) + 1  # the new artifact is fetched once to place it
        _, fourth_reads = await _session_listing(store, client)
        assert fourth_reads == len(own)
        assert late.id not in {item.id for item in second.artifacts}

    asyncio.run(run())


def test_count_session_artifacts_uses_the_same_placement() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        await _fill(store, others=10)
        await store.count_session_artifacts([SESSION, "s-1"])
        client.get_calls.clear()

        counts = await store.count_session_artifacts([SESSION, "s-1"])

        assert counts == {SESSION: 3, "s-1": 1}
        assert client.metadata_fetches() == 4

    asyncio.run(run())


def test_listing_without_etags_fetches_everything_and_writes_no_entries() -> None:
    async def run():
        client = _ListingS3Client()
        client.with_etags = False
        store = _store(client)
        own, other = await _fill(store, others=5)

        for _ in range(2):
            listing, reads = await _session_listing(store, client)
            assert {item.id for item in listing.artifacts} == {item.id for item in own}
            assert reads == len(own) + len(other)
        assert client.entry_keys() == []

    asyncio.run(run())


def test_an_entry_for_a_replaced_publication_proves_nothing() -> None:
    """A writer that keeps no entries republishes an id into the listed session."""

    async def run():
        client = _ListingS3Client()
        store = _store(client)
        _, other = await _fill(store, others=3)
        await _session_listing(store, client)
        moved = other[0]
        assert moved.session_id == "s-0"
        metadata_key = ("bucket", f"artifacts/{moved.id}/metadata.json")
        generation = next(
            key.split("/")[2]
            for _, key in client.objects
            if key.startswith(f"artifacts/{moved.id}/") and key.endswith("/content")
        )
        # Rewrite the committed metadata as another release could: same id, another
        # session, a new object. The entry left for the earlier publication stays.
        client.objects[metadata_key] = _publication_body(
            moved.model_copy(update={"session_id": SESSION}), generation
        )

        listing, _ = await _session_listing(store, client)

        assert moved.id in {item.id for item in listing.artifacts}
        listing, reads = await _session_listing(store, client)
        assert moved.id in {item.id for item in listing.artifacts}
        assert reads == 4  # the three own artifacts and the republished one

    asyncio.run(run())


def test_artifacts_from_a_writer_without_entries_are_always_fetched() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, _ = await _fill(store, others=3)
        await _session_listing(store, client)
        # An older release publishes into the session and writes no entry.
        client.put_calls.clear()
        older = await store.put_bytes(b"older", filename="older.txt", session_id=SESSION)
        assert not any("/session-index-" in call["Key"] for call in client.put_calls)

        listing, reads = await _session_listing(store, client)

        assert {item.id for item in listing.artifacts} == {item.id for item in [*own, older]}
        assert reads == 4

    asyncio.run(run())


def test_a_deleted_artifact_leaves_an_entry_that_the_next_listing_removes() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, other = await _fill(store, others=3)
        await _session_listing(store, client)
        await store.delete(own[0].id)
        await store.delete(other[0].id)
        assert any(own[0].id in key for key in client.entry_keys())

        listing, reads = await _session_listing(store, client)

        assert {item.id for item in listing.artifacts} == {own[1].id, own[2].id}
        assert reads == 2
        assert not any(own[0].id in key or other[0].id in key for key in client.entry_keys())

    asyncio.run(run())


def test_a_refused_entry_write_costs_reads_not_artifacts() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, other = await _fill(store, others=5)
        refused = []

        def put_object(**kwargs):
            if "/session-index-" in kwargs["Key"]:
                refused.append(kwargs["Key"])
                raise _ClientError("AccessDenied")
            return _ListingS3Client.put_object(client, **kwargs)

        client.put_object = put_object  # type: ignore[method-assign]
        for _ in range(2):
            listing, reads = await _session_listing(store, client)
            assert {item.id for item in listing.artifacts} == {item.id for item in own}
            assert reads == len(own) + len(other)
        # One refused write per listing, then the listing stops writing.
        assert len(refused) == 2
        assert client.entry_keys() == []

    asyncio.run(run())


def test_listing_by_session_without_scope_includes_environment_artifacts_of_the_session() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, _ = await _fill(store, others=2)
        tied = await store.put_bytes(
            b"tied",
            filename="tied.txt",
            scope=ArtifactScope.ENVIRONMENT,
            environment_name="prod",
            session_id=SESSION,
        )
        await store.list(session_id=SESSION)
        client.get_calls.clear()

        any_scope = await store.list(session_id=SESSION)
        session_only = await store.list(scope=ArtifactScope.SESSION, session_id=SESSION)

        assert {item.id for item in any_scope.artifacts} == {item.id for item in [*own, tied]}
        assert {item.id for item in session_only.artifacts} == {item.id for item in own}
        assert client.metadata_fetches() == 8

    asyncio.run(run())


def test_content_without_metadata_only_fails_its_owners_listing() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        _, other = await _fill(store, others=2)
        await _session_listing(store, client)
        # A partial deletion of another session's artifact left its content behind.
        del client.objects[("bucket", f"artifacts/{other[0].id}/metadata.json")]

        assert (await store.list(session_id=SESSION)).artifacts
        with pytest.raises(ArtifactStoreUnavailableError, match=other[0].id):
            await store.list(session_id=other[0].session_id)
        with pytest.raises(ArtifactStoreUnavailableError, match=other[0].id):
            await store.list()

    asyncio.run(run())


def test_claim_lists_through_the_entries_and_sees_late_publications() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, _ = await _fill(store, others=20)
        await _session_listing(store, client)
        late = await store.put_bytes(b"late", filename="late.txt", session_id=SESSION)
        client.get_calls.clear()

        claim = await store.claim_session_closure(
            SESSION, "a" * 64, max_records=100, max_bytes=1_000_000
        )

        assert {item.artifact_id for item in claim.artifacts} == {item.id for item in [*own, late]}
        assert client.metadata_fetches() == 4

    asyncio.run(run())


def test_entries_do_not_disturb_reads_deletes_or_whole_store_listings() -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, other = await _fill(store, others=2)
        await _session_listing(store, client)

        assert (await store.read_bytes(own[0].id)).content == b"own"
        assert (await store.list()).total_count == len(own) + len(other)
        await store.delete(own[0].id)
        with pytest.raises(FileNotFoundError):
            await store.read_bytes(own[0].id)
        assert (await store.list()).total_count == len(own) + len(other) - 1

    asyncio.run(run())


@pytest.mark.parametrize("page_size", [1, 2, 3, 5])
def test_an_artifact_split_across_pages_is_listed_once_and_keeps_its_entry(page_size) -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, _ = await _fill(store, others=6)
        client.page_size = page_size
        await _session_listing(store, client)

        for _ in range(3):
            listing, reads = await _session_listing(store, client)
            assert sorted(item.id for item in listing.artifacts) == sorted(item.id for item in own)
            # A split artifact may be fetched again; one per page boundary at most.
            pages = -(-len(client.objects) // page_size)
            assert len(own) <= reads <= len(own) + pages

        client.page_size = None
        _, reads = await _session_listing(store, client)
        assert reads == len(own)

    asyncio.run(run())


def test_removing_stale_entries_does_not_shift_offset_pages_past_a_live_artifact() -> None:
    """Index upkeep waits until a listing has read its last page."""

    async def run():
        client = _ListingS3Client()
        store = _store(client)
        published = [
            await store.put_bytes(b"own", filename=f"own-{index}.txt", session_id=SESSION)
            for index in range(3)
        ]
        await _session_listing(store, client)
        for artifact in sorted(published, key=lambda item: item.id)[:2]:
            await store.delete(artifact.id)
        live = max(published, key=lambda item: item.id)
        client.page_size = 8

        listing = await store.list(scope=ArtifactScope.SESSION, session_id=SESSION)
        assert [item.id for item in listing.artifacts] == [live.id]
        claim = await store.claim_session_closure(
            SESSION, "b" * 64, max_records=100, max_bytes=1_000_000
        )
        assert [item.artifact_id for item in claim.artifacts] == [live.id]

    asyncio.run(run())


@pytest.mark.parametrize("page_size", [2, 3, 4, 7])
def test_writing_entries_on_a_cold_listing_does_not_count_an_artifact_twice(page_size) -> None:
    async def run():
        client = _ListingS3Client()
        store = _store(client)
        own, _ = await _fill(store, others=4)
        client.page_size = page_size

        listing = await store.list(scope=ArtifactScope.SESSION, session_id=SESSION)

        assert sorted(item.id for item in listing.artifacts) == sorted(item.id for item in own)
        assert listing.total_count == len(own)
        assert len(client.entry_keys()) == len(own) + 5

    asyncio.run(run())


def test_a_client_without_single_object_writes_lists_without_indexing() -> None:
    class _ReadClient:
        """Only the operations a listing needed before entries existed."""

        def __init__(self, backing: _ListingS3Client) -> None:
            self.list_objects_v2 = backing.list_objects_v2
            self.get_object = backing.get_object
            self.head_object = backing.head_object
            self.delete_objects = backing.delete_objects

    async def run():
        client = _ListingS3Client()
        writer = _store(client)
        own, other = await _fill(writer, others=3)
        await _session_listing(writer, client)
        await writer.delete(other[0].id)  # leaves a stale entry
        reader = _store(_ReadClient(client))
        await writer.put_bytes(b"new", filename="new.txt", session_id="s-new")  # unplaced

        for _ in range(2):
            listing = await reader.list(scope=ArtifactScope.SESSION, session_id=SESSION)
            assert sorted(item.id for item in listing.artifacts) == sorted(item.id for item in own)
        assert await reader.count_session_artifacts([SESSION]) == {SESSION: 3}

    asyncio.run(run())


@pytest.mark.parametrize("committed", [True, False])
def test_operator_reconciles_only_the_stopped_session_upload(committed, monkeypatch, capsys):
    import argparse

    from cayu.cli.artifact import add_artifact_parser, run_artifact

    client = _ListingS3Client()
    store = _store(client)

    async def lost_writer():
        own, others = await _fill(store, others=1)
        item = others[0]
        gate = store._closure_gate(client, item.session_id)
        gate.reserve("a" * 32, item.id, "b" * 64)
        if not committed:
            del client.objects[("bucket", f"artifacts/{item.id}/metadata.json")]
        assert len((await store.list(session_id=SESSION)).artifacts) == len(own)
        assert (await store.count_session_artifacts([SESSION]))[SESSION] == len(own)
        assert len((await store.list()).artifacts) == len(own) + 1 + int(committed)
        await store.claim_session_closure(SESSION, "c" * 64, max_records=10, max_bytes=1000000)
        with pytest.raises(ValueError, match="quiesced"):
            await store.claim_session_closure(
                item.session_id, "d" * 64, max_records=10, max_bytes=1000000
            )
        return item

    item = asyncio.run(lost_writer())
    parser = argparse.ArgumentParser()
    add_artifact_parser(parser.add_subparsers())
    monkeypatch.setattr("cayu.artifacts.S3ArtifactStore", lambda *a, **k: _store(client))
    args = ["artifact", "reconcile-s3", item.id, "--bucket", "bucket", "--prefix", "artifacts"]
    for flags in ([], ["--writers-stopped"]):
        assert run_artifact(parser.parse_args(args + flags)) == 0
        assert capsys.readouterr().out.strip() == item.id + (
            " committed" if committed else " interrupted"
        )
        state, _ = store._closure_gate(client, item.session_id).read()
        assert bool(state["active"]) == (not flags)

    async def check():
        reopened = _store(client)
        claim = await reopened.claim_session_closure(
            item.session_id, "d" * 64, max_records=10, max_bytes=1000000
        )
        assert len(claim.artifacts) == int(committed)
        assert await reopened.reconcile_write(item.id, writers_stopped=True) == (
            "committed" if committed else "absent"
        )
        if committed:
            assert (await reopened.read_bytes(item.id)).content == b"other"
        else:
            assert not reopened._content_generations(client, item.id)

    asyncio.run(check())


def test_an_upload_waiting_to_commit_does_not_affect_another_session():
    from tests.artifacts.test_aws_s3 import _BlockingMetadataCommitS3Client

    async def scenario():
        client = _BlockingMetadataCommitS3Client()
        store = _store(client)
        writing = asyncio.create_task(
            store.put_bytes(b"partial", filename="work.txt", session_id="writer")
        )
        try:
            assert await asyncio.to_thread(client.metadata_commit_started.wait, 1)
            assert not (await store.list(session_id=SESSION)).artifacts
            assert await store.count_session_artifacts([SESSION]) == {SESSION: 0}

            async def consume(batch):
                raise AssertionError("No committed artifact")

            assert await store.scan_metadata(consume, session_id=SESSION) == 0
            assert await store.scan_metadata(consume) == 0
        finally:
            client.release_metadata_commit.set()
            await writing
        assert len((await store.list()).artifacts) == 1

    asyncio.run(scenario())


def test_lost_admission_without_owner_needs_the_session_id():
    client = _ListingS3Client()
    store = _store(client)
    gate = store._closure_gate(client, SESSION)
    artifact_id = "art_" + "a" * 32
    gate.reserve("b" * 32, artifact_id, "d" * 64)
    with pytest.raises(ValueError, match="No owner"):
        asyncio.run(store.reconcile_write(artifact_id, writers_stopped=True))
    assert gate.read()[0]["active"]
    assert (
        asyncio.run(store.reconcile_write(artifact_id, session_id=SESSION, writers_stopped=True))
        == "interrupted"
    )
    assert not gate.read()[0]["active"]
