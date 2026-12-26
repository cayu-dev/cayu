"""Work in a folder made from a revision, and find it again by its id."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from cayu.workspaces import LocalRevisionStore, LocalWorkspace


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "agent"
        (folder / "prompts").mkdir(parents=True)
        (folder / "prompts" / "system.md").write_text("Be brief.\n")
        root = Path(directory) / "revisions"
        parent = await LocalRevisionStore(root).add_revision(folder)

        # The branch is an ordinary folder, so commands and workspaces work in it.
        branch = await LocalRevisionStore(root).create_branch("candidate-7", parent=parent.id)
        workspace = LocalWorkspace(branch.path)
        await workspace.write_bytes("prompts/system.md", b"Be kind.\n")
        await workspace.write_bytes("prompts/tools.md", b"Use few tools.\n")

        # Another process needs only the store's folder and the id.
        store = LocalRevisionStore(root)
        branch = await store.open_branch("candidate-7")
        for change in await branch.changes():
            print(change.operation, change.path)

        # The result is a revision of its own, and the parent is as it was.
        result = await store.add_revision(branch.path)
        assert result.id != parent.id
        await parent.verify()

        # Nothing is deleted unless the application asks for it.
        await store.delete_branch(branch.id)
        for revision_id in (await store.list_revisions()).revision_ids:
            await store.delete_revision(revision_id)


if __name__ == "__main__":
    asyncio.run(main())
