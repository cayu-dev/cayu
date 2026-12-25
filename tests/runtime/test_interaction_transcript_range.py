"""A result range is found by absolute index, whatever retention removed."""

import asyncio
from types import SimpleNamespace

import pytest

from cayu.messages import MessageRole
from cayu.runtime._interaction_transcript_range import interaction_transcript_range


class Rows:
    def __init__(self, indexes):
        self.indexes = indexes
        self.reads = 0

    async def query_transcript(self, query):
        self.reads += 1
        page = self.indexes[query.offset : query.offset + query.limit]
        return SimpleNamespace(
            records=[SimpleNamespace(index=index) for index in page],
            total_records=len(self.indexes),
        )


def find(rows, from_index=0):
    return asyncio.run(
        interaction_transcript_range(rows, "s", "i", MessageRole.ASSISTANT, from_index=from_index)
    )


@pytest.mark.parametrize(
    ("indexes", "from_index", "expected"),
    [
        ([], 0, (None, None)),
        ([4], 0, (4, 4)),
        ([1, 3, 5], 0, (1, 5)),
        ([1, 3], 2, (3, 3)),
        ([1, 3, 5, 7], 4, (5, 7)),
        # Retention removed the row at 1, then every inherited row.
        ([3, 5, 7], 4, (5, 7)),
        ([5, 7], 4, (5, 7)),
        # The fork wrote no answer of its own.
        ([1, 3], 4, (None, None)),
        ([1], 4, (None, None)),
    ],
)
def test_range_starts_at_the_first_retained_row_from_the_index(indexes, from_index, expected):
    assert find(Rows(indexes), from_index) == expected


def test_every_boundary_of_a_long_history_takes_few_reads():
    indexes = list(range(1, 2001, 2))
    for from_index in range(0, 2003, 7):
        rows = Rows(indexes)
        own = [index for index in indexes if index >= from_index]
        assert find(rows, from_index) == ((own[0], own[-1]) if own else (None, None))
        assert rows.reads <= 12
