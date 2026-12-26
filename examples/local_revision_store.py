"""Keep each finished version of a folder as an immutable, content-named revision."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from cayu.workspaces import LocalRevisionNotFoundError, LocalRevisionStore


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "agent"
        (folder / "prompts").mkdir(parents=True)
        (folder / "prompts" / "system.md").write_text("Be brief.\n")

        # An application keeps the store on a disk that outlives the process.
        store = LocalRevisionStore(Path(directory) / "revisions")
        ignore = shutil.ignore_patterns(".git", "__pycache__")
        first = await store.add_revision(folder, ignore=ignore)

        # Equal files are the same revision, stored once.
        assert (await store.add_revision(folder, ignore=ignore)).id == first.id

        # Later edits make another revision and leave the first as it was.
        (folder / "prompts" / "system.md").write_text("Explain every step.\n")
        second = await store.add_revision(folder, ignore=ignore)
        assert second.id != first.id

        # Any process that knows the id can open it. Opening checks every file.
        found = await store.open_revision(first.id)
        print((found.path / "prompts" / "system.md").read_text(), end="")

        # Nothing is deleted unless the application asks for it.
        for revision_id in (await store.list_revisions()).revision_ids:
            await store.delete_revision(revision_id)
        try:
            await store.open_revision(first.id)
        except LocalRevisionNotFoundError:
            pass
        else:
            raise RuntimeError("The deleted revision is still there.")


if __name__ == "__main__":
    asyncio.run(main())
