"""Store a branch's files, check them and seal exactly those as its one result."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from cayu.workspaces import LocalBranchDraft, LocalRevisionStore


def only_prompts(draft: LocalBranchDraft) -> None:
    """Refuse by raising. ``draft.path`` holds the files, should a rule need them."""

    for change in draft.changes:
        if not change.path.startswith("prompts/"):
            raise PermissionError(f"{change.path} is outside prompts/")


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "agent"
        (folder / "prompts").mkdir(parents=True)
        (folder / "prompts" / "system.md").write_text("Be brief.\n")
        store = LocalRevisionStore(Path(directory) / "revisions")
        parent = await store.add_revision(folder)

        branch = await store.create_branch("candidate-7", parent=parent.id)
        (branch.path / "prompts" / "system.md").write_text("Be kind.\n")
        (branch.path / "tools").mkdir()
        (branch.path / "tools" / "run.sh").write_text("#!/bin/sh\n")

        # The process that did the work stores the files. The seal needs only their id, so
        # another machine that shares the disk could make it. A refusal leaves the branch
        # open, and it can be corrected.
        refused = await store.add_revision(branch.path)
        try:
            await branch.seal(refused.id, check=only_prompts)
        except PermissionError as error:
            print("refused:", error)
        (branch.path / "tools" / "run.sh").unlink()
        finished = await store.add_revision(branch.path)
        sealed = await branch.seal(finished.id, check=only_prompts)
        print((sealed.revision.path / "prompts" / "system.md").read_text(), end="")

        # Asked again, also by another process, the answer is the recorded one.
        reopened = await store.open_branch("candidate-7")
        again = await reopened.seal(refused.id, check=only_prompts)
        assert again.already_sealed
        assert again.revision.id == sealed.revision.id

        # Nothing is deleted unless the application asks for it.
        await store.delete_branch(branch.id)
        for revision_id in (await store.list_revisions()).revision_ids:
            await store.delete_revision(revision_id)


if __name__ == "__main__":
    asyncio.run(main())
