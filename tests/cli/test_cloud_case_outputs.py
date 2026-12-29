"""`cayu cloud cases check-output`: one structured-output field, from a person's own word."""

from __future__ import annotations

import argparse
import io
import json
from unittest.mock import Mock

import httpx
import pytest
from tests.cli.test_cloud_case_writes import _WRITES, _json, _Terminal, _text
from tests.cli.test_cloud_case_writes import cloud as cloud

from cayu.cli import main
from cayu.cli._cloud_case_outputs import output_case_command, render_output_case

PATH = f"{_WRITES}/output-case"
COMMAND = [
    *["check-output", "--application", "example-agent", "--session", "review-1"],
    *["--field", "/verdict"],
]
ANSWER = {
    "application_id": "example-agent",
    "agent": "reviewer",
    "job": {"job_id": "job-1", "status": "queued"},
}


def redirected(monkeypatch, text="Review it.\n"):
    monkeypatch.setattr("sys.stdin", io.StringIO(text))


@pytest.mark.parametrize(
    ("options", "expected", "exact"),
    [
        (["--expected", "drop"], "drop", False),
        (["--expected", "false", "--exact"], "false", True),
        (["--expected-json", "false"], False, False),
        (["--expected-json", "2.5"], 2.5, False),
    ],
)
def test_it_sends_the_field_and_the_private_request(
    cloud, monkeypatch, capsys, options, expected, exact
):
    fake = cloud({("POST", PATH): httpx.Response(202, json=ANSWER)})
    redirected(monkeypatch)
    code, output = _json(
        [*COMMAND, *options, "--agent", "reviewer", "--idempotency-key", "one"], capsys
    )
    assert code == 0 and output["idempotency_key"] == "one"
    (request,) = [item for item in fake.requests if item.method == "POST"]
    assert request.headers["Idempotency-Key"] == "one"
    assert request.url.params["agent"] == "reviewer"
    assert json.loads(request.content) == {
        "session_id": "review-1",
        "request": "Review it.",
        "field": "/verdict",
        "expected": expected,
        "exact": exact,
    }


def test_the_answer_names_the_next_commands_and_not_the_request(cloud, monkeypatch, capsys):
    cloud({("POST", PATH): httpx.Response(202, json=ANSWER)})
    redirected(monkeypatch)
    code, out, _ = _text([*COMMAND, "--expected", "drop"], capsys)
    assert code == 0
    assert "`cayu cloud cases writes show --application example-agent --wait job-1`" in out
    assert "`cayu cloud cases list --application example-agent`" in out
    assert "Review it" not in out and "drop" not in out


@pytest.mark.parametrize(
    ("scope", "words"),
    [
        (["--organization", "acme"], ["--organization", "acme"]),
        (["--context", "staging.json"], ["--context", "staging.json"]),
        (["--api-key-file", "key"], []),
        (
            ["--context", "a b.json", "--organization", "-acme"],
            ["--context", "'a b.json'", "--organization=-acme"],
        ),
    ],
)
def test_the_next_commands_keep_the_context_and_the_organization(scope, words, monkeypatch):
    redirected(monkeypatch)
    arguments = argparse.Namespace(
        **{"session": "review-1", "field": "/verdict", "exact": False, "agent": None},
        **{"expected": "drop", "expected_json": None, "idempotency_key": "one"},
    )
    output = output_case_command(
        arguments,
        client=Mock(**{"request.return_value": ANSWER}),
        application_id="example-agent",
        recovery_arguments=scope,
    )
    prefix = " ".join(["cayu", "cloud", *words, "cases"])
    assert output["job_command"] == (
        f"{prefix} writes show --application example-agent --wait job-1"
    )
    assert output["list_command"] == f"{prefix} list --application example-agent"
    text = render_output_case(output)
    assert output["job_command"] in text and output["list_command"] in text


def test_the_dispatcher_passes_its_scope_on(cloud, monkeypatch, capsys):
    cloud({("POST", PATH): httpx.Response(202, json=ANSWER)})
    redirected(monkeypatch)
    assert (
        main(["cloud", "--organization", "org_test", "cases", *COMMAND, "--expected", "drop"]) == 0
    )
    assert "cayu cloud --organization org_test cases list" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("written", "sent"),
    [
        ("Review it.", "Review it."),
        ("Review it.\n", "Review it."),
        ("Review it.\r\n", "Review it."),
        ("Review it.\n\n", "Review it.\n"),
        ("Review it.\r\n\r\n", "Review it.\r\n"),
        ("One.\r\nTwo.\r\n", "One.\r\nTwo."),
        ("Review it. \n", "Review it. "),
        ("Review it.\r", "Review it.\r"),
    ],
)
def test_only_the_files_own_last_line_ending_is_dropped(cloud, monkeypatch, capsys, written, sent):
    fake = cloud({("POST", PATH): httpx.Response(202, json=ANSWER)})
    # As a redirected file is read: with its line endings as they are.
    stream = io.TextIOWrapper(io.BytesIO(written.encode()), encoding="utf-8", newline="")
    monkeypatch.setattr("sys.stdin", stream)
    code, _ = _json([*COMMAND, "--expected", "drop"], capsys)
    assert code == 0 and fake.posts()[0]["request"] == sent


@pytest.mark.parametrize(
    "options",
    [
        ["--expected-json", "drop"],
        ["--expected-json", "[1]"],
        ["--expected-json", "null"],
        ["--expected-json", "NaN"],
        ["--expected-json", "1" + "0" * 400],
    ],
)
def test_a_value_of_another_shape_is_a_usage_error(cloud, monkeypatch, capsys, options):
    fake = cloud({})
    redirected(monkeypatch)
    code, _ = _json([*COMMAND, *options], capsys)
    assert code == 2 and fake.posts() == []


def test_the_request_must_be_redirected(cloud, monkeypatch, capsys):
    fake = cloud({})
    for stdin in (_Terminal("Review it.\n"), io.StringIO("\n")):
        monkeypatch.setattr("sys.stdin", stdin)
        code, _ = _json([*COMMAND, "--expected", "drop"], capsys)
        assert code == 2 and fake.posts() == []


@pytest.mark.parametrize(
    ("response", "category"),
    [
        (httpx.Response(404, json={"detail": "Not Found"}), "output_cases_not_offered"),
        (
            httpx.Response(
                409,
                json={"detail": {"code": "output_cases_unsupported", "message": "Update it."}},
            ),
            "output_cases_unsupported",
        ),
    ],
)
def test_an_older_cloud_or_compass_says_so(cloud, monkeypatch, capsys, response, category):
    cloud({("POST", PATH): response})
    redirected(monkeypatch)
    code, output = _json([*COMMAND, "--expected", "drop"], capsys)
    assert code != 0 and category in json.dumps(output["error"])
    assert "Review it" not in json.dumps(output)
