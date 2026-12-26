"""``github_read_file`` and ``github_list_issues`` on a fake GitHub: what they answer, how a long
file is cut and read on, and that they stay in the repositories they were given."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest
from tests.connector_broker_support import context

from cayu.connectors import github
from cayu.connectors._common import ANSWER_BUDGET_BYTES
from cayu.connectors.github.testing import FakeGitHub, reply
from cayu.tools import Tool, ToolResult, terminal_payload_limit, tool_result_payload_bytes
from cayu.tools._terminal_bounds import TERMINAL_PAYLOAD_FIT_MARGIN_BYTES, tool_result_fits

REPO = "acme/widgets"


def _fake() -> FakeGitHub:
    fake = FakeGitHub(login="acme-keeper[bot]")
    fake.add_repository(REPO)
    fake.add_branch(REPO, "main", ["a1" * 20])
    return fake


def _tool(fake: FakeGitHub, name: str, **settings: Any) -> Tool:
    return next(tool for tool in github.tools(fake, **settings) if tool.name == name)


def _run(fake: FakeGitHub, name: str, **args: Any) -> ToolResult:
    return asyncio.run(_tool(fake, name).run(context(), {"repository": REPO, **args}))


def _read(fake: FakeGitHub, path: str, **args: Any) -> Mapping[str, Any]:
    result = _run(fake, "github_read_file", path=path, **args)
    assert not result.is_error, result.content
    assert result.structured is not None
    return result.structured


def _error(result: ToolResult) -> Mapping[str, Any]:
    assert result.is_error and result.structured is not None
    return result.structured


# ---------------------------------------------------------------- github_read_file


def test_a_file_is_read_with_the_blob_it_was_at_the_ref() -> None:
    fake = _fake()
    fake.set_file(REPO, "src/app.py", "π = 3\nprint(π)\n".encode(), ref="main")
    fake.add_commit(REPO, "b2" * 20, branch="main")
    fake.set_file(REPO, "src/app.py", b"print(3)\r\nprint(4)", ref="main")

    result = _run(fake, "github_read_file", path="/src/app.py", ref="a1" * 20)
    newest = _read(fake, "src/app.py")

    sha = fake.add_blob(REPO, "π = 3\nprint(π)\n".encode())
    assert result.structured == {
        "repository": REPO,
        "path": "src/app.py",
        "ref": "a1" * 20,
        "sha": sha,
        "size": 17,
        "text": "π = 3\nprint(π)\n",
        "start_line": 1,
        "lines": 2,
        "total_lines": 2,
        "next_line": None,
    }
    assert json.loads(result.content) == result.structured
    # The text is exactly the file's, carriage returns and missing last line feed included.
    assert newest["text"] == "print(3)\r\nprint(4)"
    assert len(fake.requests) == 2 and not fake.unanswered


def test_a_file_is_read_a_range_of_lines_at_a_time() -> None:
    fake = _fake()
    # A form feed ends no line, as git counts them.
    fake.set_file(REPO, "a.txt", b"one\ntwo\x0c\nthree\n", ref="main")

    middle = _read(fake, "a.txt", start_line=2, lines=1)
    rest = _read(fake, "a.txt", start_line=middle["next_line"], lines=9)

    assert (middle["text"], middle["next_line"], middle["total_lines"]) == ("two\x0c\n", 3, 3)
    assert (rest["text"], rest["lines"], rest["next_line"]) == ("three\n", 1, None)
    past = _run(fake, "github_read_file", path="a.txt", start_line=4)
    assert _error(past)["error"] == "invalid_arguments" and "last line, 3" in past.content
    fake.set_file(REPO, "empty", b"", ref="main")
    empty = _read(fake, "empty")
    assert (empty["text"], empty["lines"], empty["next_line"]) == ("", 0, None)


def test_a_file_past_the_tools_bound_is_cut_between_lines_and_read_on() -> None:
    fake = _fake()
    bound = terminal_payload_limit(None)
    assert _tool(fake, "github_read_file").spec.max_terminal_payload_bytes == bound
    # Over 1 MB, so GitHub leaves its content out and the blob is read. Quotes are escaped
    # twice in the result's content.
    content = "".join(f'{number:07d} "quoted" line\n' for number in range(60_000))
    fake.set_file(REPO, "big.txt", content.encode(), ref="main")

    seen, start = "", 1
    while start is not None:
        result = _run(
            fake, "github_read_file", path="big.txt", start_line=start, lines=len(content)
        )
        assert tool_result_payload_bytes(result) <= bound
        assert result.structured is not None and not result.is_error
        assert result.structured["text"].endswith("\n")
        seen, start = seen + result.structured["text"], result.structured["next_line"]

    assert seen == content
    reads = [call.path for call in fake.requests]
    assert len(reads) == 4  # two reads of the file, each its contents and its blob
    assert reads[1] == f"/repos/{REPO}/git/blobs/{fake.add_blob(REPO, content.encode())}"
    assert not fake.unanswered


def test_without_lines_a_file_over_the_answer_budget_is_read_in_parts() -> None:
    fake = _fake()
    content = "".join(f'{number:05d} "quoted" é\n' for number in range(5_000))
    fake.set_file(REPO, "a.txt", content.encode(), ref="main")

    seen, start, sizes = "", 1, []
    while start is not None:
        result = _run(fake, "github_read_file", path="a.txt", start_line=start)
        assert result.structured is not None and "line_cut" not in result.structured
        sizes.append(len(result.content.encode()))
        seen, start = seen + result.structured["text"], result.structured["next_line"]

    assert seen == content
    assert max(sizes) <= ANSWER_BUDGET_BYTES
    # Each part but the last has no room for two more lines.
    assert min(sizes[:-1]) > ANSWER_BUDGET_BYTES - 100
    # A call that says how many lines it wants gets them, however large.
    asked = _run(fake, "github_read_file", path="a.txt", lines=5_000)
    assert asked.structured is not None and asked.structured["text"] == content
    assert len(asked.content.encode()) > ANSWER_BUDGET_BYTES


def test_a_file_just_over_the_budget_is_cut_and_one_at_it_is_whole() -> None:
    fake = _fake()

    def read(length: int) -> ToolResult:
        fake.set_file(REPO, "a", b"first\n" + b"x" * length, ref="main")
        return _run(fake, "github_read_file", path="a")

    beside = len(read(10_000).content.encode()) - 10_000
    at, over = (read(ANSWER_BUDGET_BYTES - beside + more) for more in (0, 1))

    assert at.structured is not None and over.structured is not None
    assert len(at.content.encode()) == ANSWER_BUDGET_BYTES
    assert (at.structured["lines"], at.structured["next_line"]) == (2, None)
    assert (over.structured["text"], over.structured["next_line"]) == ("first\n", 2)


def test_a_first_line_over_the_budget_is_cut_and_read_whole_when_asked_for() -> None:
    fake = _fake()
    line = "x" * (ANSWER_BUDGET_BYTES + 1) + "\n"
    fake.set_file(REPO, "a", (line + "last\n").encode(), ref="main")

    result = _run(fake, "github_read_file", path="a")
    whole = _read(fake, "a", lines=1)

    cut = result.structured
    assert cut is not None and cut["line_cut"] is True
    assert line.startswith(cut["text"]) and (cut["lines"], cut["next_line"]) == (1, 2)
    assert ANSWER_BUDGET_BYTES - 100 < len(result.content.encode()) <= ANSWER_BUDGET_BYTES
    assert whole["text"] == line and "line_cut" not in whole


def test_a_line_longer_than_the_bound_is_cut_and_says_so() -> None:
    fake = _fake()
    fake.set_file(REPO, "min.js", b"x" * 1_200_000 + b"\nlast\n", ref="main")

    first = _read(fake, "min.js", lines=2)

    assert first["line_cut"] is True
    assert set(first["text"]) == {"x"} and 0 < len(first["text"]) < 1_200_000
    assert (first["lines"], first["next_line"]) == (1, 2)
    assert _read(fake, "min.js", start_line=2)["text"] == "last\n"


def test_a_first_line_that_fits_is_never_cut() -> None:
    fake = _fake()
    # A result holds each of these characters twice, beside a few hundred bytes of fields.
    most = (terminal_payload_limit(None) - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES) // 2
    cut: list[int] = []
    # Around the longest first line that fits: whole up to there, cut from there on, and no
    # place between where it is cut though it would have fitted by itself.
    for length in range(most - 600, most, 60):
        fake.set_file(REPO, "a", b"x" * length + b"\n" + b"z\n" * 1_000, ref="main")
        answer = _read(fake, "a", lines=1_001)
        alone = _read(fake, "a", lines=1)
        assert answer.get("line_cut") == alone.get("line_cut")
        assert answer["text"].startswith(alone["text"])
        if "line_cut" in answer:
            cut.append(length)
        else:
            assert answer["text"].endswith("\n")
    assert cut and cut[0] > most - 600


def test_every_character_is_measured_as_the_runtime_measures_it() -> None:
    fake = _fake()
    odd = "".join(map(chr, range(1, 0x100))).replace("\n", "") + "\u2028\ufeff\U0001f600\n"
    fake.set_file(REPO, "odd", (odd * 4_000).encode(), ref="main")

    result = _run(fake, "github_read_file", path="odd", lines=4_000)

    assert result.structured is not None and result.structured["next_line"] is not None
    size, bound = tool_result_payload_bytes(result), terminal_payload_limit(None)
    assert tool_result_fits(result, bound)
    # Nor is room for a whole further line left over.
    assert size + 4 * len(odd.encode()) > bound - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES


def test_a_directory_answers_its_entries() -> None:
    fake = _fake()
    fake.set_file(REPO, "src/app.py", b"x", ref="main")
    fake.set_file(REPO, "src/lib/util.py", b"yy", ref="main")

    listed = _read(fake, "src/")
    root = _read(fake, "/")

    assert [(entry["name"], entry["type"], entry["size"]) for entry in listed["entries"]] == [
        ("app.py", "file", 1),
        ("lib", "dir", 0),
    ]
    assert listed["complete"] is True
    assert (root["path"], [entry["name"] for entry in root["entries"]]) == ("/", ["src"])
    assert fake.requests[-1].path == f"/repos/{REPO}/contents"
    assert not fake.unanswered


def test_a_root_with_no_files_is_empty_and_an_unknown_ref_is_not_found() -> None:
    fake = _fake()
    assert _read(fake, "/")["entries"] == []
    for path in ("/", "a"):
        missing = _run(fake, "github_read_file", path=path, ref="nope")
        assert _error(missing)["error"] == "github_not_found"
    assert not fake.unanswered


def test_a_directory_github_lists_only_part_of_is_incomplete() -> None:
    fake = _fake()
    for number in range(1_001):
        fake.set_file(REPO, f"many/{number:04d}", b"", ref="main")
    listed = _read(fake, "many")
    assert (len(listed["entries"]), listed["complete"]) == (1_000, False)


def test_what_isnt_a_text_file_says_what_it_is() -> None:
    fake = _fake()
    for name, content in (("latin", b"caf\xe9"), ("nul", b"a\x00b")):
        fake.set_file(REPO, name, content, ref="main")
        error = _error(_run(fake, "github_read_file", path=name))
        assert (error["error"], error["size"]) == ("not_text", len(content))
    fake.route("GET", r"contents/vendored", lambda *_: reply(200, {"type": "submodule"}))
    assert _error(_run(fake, "github_read_file", path="vendored"))["error"] == "not_a_file"
    assert _error(_run(fake, "github_read_file", path="gone"))["error"] == "github_not_found"

    fake.set_file(REPO, "big", b"x" * 1_100_000, ref="main")
    fake.refuse("upstream_response_too_large", "GET", "*/git/blobs/*")
    too_large = _error(_run(fake, "github_read_file", path="big"))
    assert (too_large["error"], too_large["size"]) == ("file_too_large", 1_100_000)


@pytest.mark.parametrize(
    "path",
    ["", " ", "..", "../../../other/private/contents/key", "a/../b", "a//b", "./a", "\ud800"],
)
def test_a_path_that_could_leave_the_repository_is_refused_unsent(path: str) -> None:
    fake = _fake()
    assert _error(_run(fake, "github_read_file", path=path))["error"] == "invalid_arguments"
    assert fake.requests == []


def test_a_paths_own_characters_never_become_the_urls() -> None:
    fake = _fake()
    for path in ("a b#1?.txt", "100%25.txt", "%2e%2e/x"):
        fake.set_file(REPO, path, path.encode(), ref="main")
        assert _read(fake, path)["text"] == path
    assert all(call.path.startswith(f"/repos/{REPO}/contents/") for call in fake.requests)


# -------------------------------------------------------------- github_list_issues


def test_issues_are_listed_by_state_labels_and_date_without_pull_requests() -> None:
    fake = _fake()
    old = datetime(2026, 1, 1, tzinfo=UTC)
    fake.add_issue(REPO, 1, title="Old", labels=["bug"], created_at=old, updated_at=old)
    fake.add_issue(REPO, 2, title="Crash", body="b" * 3_000, labels=["bug", "ui"])
    fake.add_issue(REPO, 3, title="Done", labels=["bug"], state="closed")
    fake.add_pull(REPO, 4, labels=["bug"])

    def numbers(**args: Any) -> list[int]:
        result = _run(fake, "github_list_issues", **args)
        assert result.structured is not None and not result.is_error, result.content
        return [issue["number"] for issue in result.structured["issues"]]

    assert sorted(numbers()) == [1, 2]
    assert sorted(numbers(state="all")) == [1, 2, 3]
    assert numbers(labels=["bug", "ui"]) == [2]
    assert numbers(since="2026-01-01T02:00:00+01:00") == [2]
    assert fake.requests[-1].query["since"] == "2026-01-01T01:00:00Z"
    # GitHub's dates are whole seconds: an issue dated at that second may be from later in it.
    assert numbers(since="2026-01-01T00:00:00Z", sort="updated")[-1] == 1
    assert sorted(numbers(since="2026-01-01T00:00:00.5Z")) == [1, 2]
    assert fake.requests[-1].query["since"] == "2026-01-01T00:00:00Z"
    assert numbers(since="2026-01-01T00:00:01Z") == [2]

    answer = _run(fake, "github_list_issues", labels=["ui"]).structured
    assert answer is not None
    [crash] = answer["issues"]
    assert (crash["title"], crash["labels"], crash["state"]) == ("Crash", ["bug", "ui"], "open")
    assert len(crash["body"]) == 2_000 and crash["body_shortened"] is True
    assert {call.path for call in fake.requests} == {f"/repos/{REPO}/issues"}
    assert not fake.unanswered


def test_issues_are_read_a_page_at_a_time_counting_the_pull_requests() -> None:
    fake = _fake()
    for number in range(1, 4):
        fake.add_issue(REPO, number)
    fake.add_pull(REPO, 4)

    seen, page = [], 1
    while page is not None:
        answer = _run(fake, "github_list_issues", limit=2, page=page).structured
        assert answer is not None
        seen.append((len(answer["issues"]), answer["pull_requests_left_out"]))
        page = answer["next_page"]

    assert sum(issues for issues, _ in seen) == 3 and sum(pulls for _, pulls in seen) == 1
    assert len(fake.requests) == len(seen) == 2


def test_a_full_page_of_long_issues_fits() -> None:
    fake = _fake()
    for number in range(1, 101):
        fake.add_issue(REPO, number, title="t" * 100, body="b" * 5_000)
    answer = _run(fake, "github_list_issues", limit=100).structured
    assert answer is not None and len(answer["issues"]) == 100
    assert 0 < len(answer["issues"][0]["body"]) < 2_000


@pytest.mark.parametrize(
    "args",
    [
        {"state": "merged"},
        {"sort": "comments"},
        {"labels": "bug"},
        {"labels": ["a,b"]},
        {"since": "yesterday"},
        {"since": "2026-01-01T00:00:00"},
        {"since": "9999-12-31T23:59:59-01:00"},
        {"limit": 101},
        {"page": 0},
    ],
)
def test_a_filter_github_would_misread_is_refused_unsent(args: dict[str, Any]) -> None:
    fake = _fake()
    assert _error(_run(fake, "github_list_issues", **args))["error"] == "invalid_arguments"
    assert fake.requests == []


@pytest.mark.parametrize(
    ("name", "args"), [("github_read_file", {"path": "a"}), ("github_list_issues", {})]
)
def test_the_tools_read_only_the_repositories_they_were_given(
    name: str, args: dict[str, Any]
) -> None:
    fake = _fake()
    fake.add_repository("acme/other")
    tool = _tool(fake, name, repositories=[REPO])
    refused = asyncio.run(tool.run(context(), {"repository": "acme/other", **args}))
    assert _error(refused)["error"] == "repository_not_allowed"
    assert fake.requests == []
