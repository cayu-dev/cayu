"""Identity of qualified local artifact storage, without filesystem IO."""

from cayu.artifacts.local import LocalArtifactStore


def local_artifact_store_identity(store: LocalArtifactStore) -> dict[str, object]:
    """The store's physical identity, for checks within one live process."""
    return {
        "id": store.id,
        "root": str(store.root),
        "root_identity": [str(part) for part in store._root_identity],
    }


def local_artifact_store_profile_identity(store: LocalArtifactStore) -> dict[str, object]:
    """What an execution profile pins: the store's declared id, or none.

    The directory's path and inode differ in every container that runs the
    same application, so they say where the bytes live, not how it behaves.
    An id derived from the path is left out for the same reason.
    """
    return {"store_id": store.id if store._declared_store_id else None}
