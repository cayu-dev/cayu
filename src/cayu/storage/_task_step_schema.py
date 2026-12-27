"""Revision-136 schema for saved task step results."""

from __future__ import annotations

import sqlite3

from cayu.tasks.steps import TASK_STEP_CLAIM_PREFIX

TASK_STEPS_TABLE = "cayu_task_steps"
TASK_STEPS_REVISION = 136

# One row per (task, step). ``result_json`` is the canonical compact JSON text,
# kept as text on both backends so a result reads back byte for byte. The row
# has no foreign key to the task: step stores are optional and may live beside
# any task store, and a task's steps are deleted explicitly.
SQLITE_TASK_STEP_DDL = f"""
    CREATE TABLE IF NOT EXISTS {TASK_STEPS_TABLE} (
        task_id TEXT COLLATE BINARY NOT NULL,
        step TEXT COLLATE BINARY NOT NULL,
        result_json TEXT NOT NULL,
        saved_at_ms INTEGER NOT NULL,
        PRIMARY KEY (task_id, step)
    );
"""

POSTGRES_TASK_STEP_DDL: tuple[str, ...] = (
    f"""CREATE TABLE IF NOT EXISTS {TASK_STEPS_TABLE} (
        task_id TEXT COLLATE "C" NOT NULL,
        step TEXT COLLATE "C" NOT NULL,
        result_json TEXT NOT NULL,
        saved_at_ms BIGINT NOT NULL,
        PRIMARY KEY (task_id, step)
    )""",
)


def _task_step_sizes_select(result_bytes: str) -> str:
    """The columns of ``task_step_size``, without reading a result into the answer.

    ``result_bytes`` measures ``result_json``. Only a claim's content is returned, and
    whether the step it claims has a result is one key lookup.
    """

    prefix = len(TASK_STEP_CLAIM_PREFIX)
    is_claim = f"substr(listed.step, 1, {prefix}) = '{TASK_STEP_CLAIM_PREFIX}'"
    return (
        f"SELECT listed.task_id, listed.step, listed.saved_at_ms, {result_bytes}, "
        f"CASE WHEN {is_claim} THEN listed.result_json END, "
        f"CASE WHEN {is_claim} THEN EXISTS (SELECT 1 FROM {TASK_STEPS_TABLE} AS claimed "
        "WHERE claimed.task_id = listed.task_id "
        f"AND claimed.step = substr(listed.step, {prefix + 1})) ELSE 1 = 0 END "
        f"FROM {TASK_STEPS_TABLE} AS listed"
    )


def sqlite_task_step_sizes_query(library: tuple[int, ...] = sqlite3.sqlite_version_info) -> str:
    """One page of sizes, for ``(task_id, after, after, limit)``, on a UTF-8 database.

    SQLite before 3.43 has no ``octet_length``; Python uses the system's library on many
    Linux distributions, which can be older. There SQLite reads each result to measure
    it, and still doesn't return it.

    ``saved_at_ms`` stands after the result in the row, so SQLite walks a large result's
    pages to reach it. At most that is a page of results at their size limit, read from
    the file but not copied, parsed or returned.
    """

    measured = (
        "octet_length(listed.result_json)"
        if library >= (3, 43)
        else "length(CAST(listed.result_json AS BLOB))"
    )
    return (
        f"{_task_step_sizes_select(measured)} "
        "WHERE listed.task_id = ? AND (? IS NULL OR listed.step > ?) ORDER BY listed.step LIMIT ?"
    )


POSTGRES_TASK_STEP_SIZES_QUERY = (
    f"{_task_step_sizes_select('octet_length(listed.result_json)')} "
    "WHERE listed.task_id = %s AND (%s::text IS NULL OR listed.step > %s::text) "
    "ORDER BY listed.step LIMIT %s"
)


__all__ = [
    "POSTGRES_TASK_STEP_DDL",
    "POSTGRES_TASK_STEP_SIZES_QUERY",
    "SQLITE_TASK_STEP_DDL",
    "TASK_STEPS_REVISION",
    "TASK_STEPS_TABLE",
    "sqlite_task_step_sizes_query",
]
