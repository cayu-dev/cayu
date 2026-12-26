"""What the parts that read a Git repository on this host share."""

from __future__ import annotations

import os
import re

_COMMIT_ID_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", re.ASCII)
# Variables that would point Git at another repository, object store or transport.
GIT_ENV_REMOVE = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_EXTERNAL_DIFF",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_WORK_TREE",
)


def require_commit_id(revision: object) -> str:
    if type(revision) is not str or _COMMIT_ID_PATTERN.fullmatch(revision) is None:
        raise ValueError("revision must be a full lowercase commit id.")
    return revision


def host_git_read_environment(**variables: str) -> dict[str, str]:
    """This process's environment, set so that Git only reads the repository it is run in.

    The user's and the system's configuration, replacement objects, fetching what a partial
    clone lacks, optional locks and prompts are off. ``variables`` are what one caller sets
    besides.
    """

    environment = {name: value for name, value in os.environ.items() if name not in GIT_ENV_REMOVE}
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
            # Git translates its messages, the "error: " in front included, and callers read them.
            "LC_ALL": "C",
        }
    )
    environment.update(variables)
    return environment
