from __future__ import annotations

import base64
import json
import subprocess

import pytest

from cayu.egress._docker_diagnostics import docker_setup_failure
from cayu.runtime._diagnostics import exception_diagnostic
from cayu.sessions._call_inspection import redact_inspection_value
from cayu.vaults import REDACTED_SECRET, SecretRedactor
from cayu.vaults._credential_shapes import mask_credential_shapes

# A GitHub App installation token in the newer form, a JWT after the prefix.
_INSTALLATION_TOKEN = "ghs_5486236_eyJhbGciOiJFUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.c2lnbmF0dXJl"
_BASIC = base64.b64encode(f"x-access-token:{_INSTALLATION_TOKEN}".encode()).decode()


def _git_timeout() -> subprocess.TimeoutExpired:
    return subprocess.TimeoutExpired(
        [
            "git",
            "-c",
            f"http.extraheader=AUTHORIZATION: basic {_BASIC}",
            "clone",
            "--quiet",
            "https://github.com/owner/repository.git",
        ],
        120,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"Authorization: Basic {_BASIC}", "Authorization: [M]"),
        (f"AUTHORIZATION: basic {_BASIC}", "AUTHORIZATION: [M]"),
        ("authorization: Bearer abc.def.ghi", "authorization: [M]"),
        ("Authorization: token gho_abcdefgh12345678", "Authorization: [M]"),
        ("Authorization: bare-credential-1234", "Authorization: [M]"),
        (f"http.extraheader=AUTHORIZATION: basic {_BASIC}", "http.extraheader=AUTHORIZATION: [M]"),
        ("authorization=Bearer abc123", "authorization=[M]"),
        ('{"Authorization": "Bearer abc123", "x": 1}', '{"Authorization": "[M]", "x": 1}'),
        ("{'authorization': 'Basic abc123'}", "{'authorization': '[M]'}"),
        ("Authorization:\nBasic abc123", "Authorization:\n[M]"),
    ],
)
def test_an_authorization_value_is_masked_with_its_scheme(text: str, expected: str) -> None:
    assert mask_credential_shapes(text, "[M]") == expected


def test_git_access_tokens_are_masked_plain_and_base64() -> None:
    assert mask_credential_shapes(f"credential {_BASIC} end", "[M]") == "credential [M] end"
    assert (
        mask_credential_shapes(
            f"https://x-access-token:{_INSTALLATION_TOKEN}@github.com/o/r.git", "[M]"
        )
        == "https://[M]@github.com/o/r.git"
    )


@pytest.mark.parametrize(
    "token",
    [
        _INSTALLATION_TOKEN,
        "ghp_abcdefgh12345678",
        "github_pat_11AB_cdefgh12345678",
        "sk-abcdefgh1234",
    ],
)
def test_prefixed_tokens_are_masked_whole(token: str) -> None:
    assert mask_credential_shapes(f"token {token} rejected", "[M]") == "token [M] rejected"


def test_text_without_credentials_is_unchanged() -> None:
    text = "unauthorized: authentication required; the task's checkout failed"
    assert mask_credential_shapes(text, "[M]") == text


def test_a_durable_exception_diagnostic_drops_a_command_lines_authorization_header() -> None:
    message = exception_diagnostic(_git_timeout()).message

    assert _BASIC not in message and _INSTALLATION_TOKEN not in message
    assert f"AUTHORIZATION: {REDACTED_SECRET}'" in message
    assert message.endswith("timed out after 120 seconds")


def test_inspection_masks_the_whole_authorization_value() -> None:
    shown = redact_inspection_value(str(_git_timeout()))

    assert _BASIC not in shown and "basic" not in shown
    assert "'http.extraheader=AUTHORIZATION: [REDACTED]', 'clone'" in shown


def test_docker_diagnostics_mask_an_extraheader_authorization() -> None:
    failure = docker_setup_failure(
        ["run"], 1, f"fatal: config http.extraheader=Authorization: Basic {_BASIC} rejected"
    )

    assert _BASIC not in failure and "Basic" not in failure


def test_a_registered_secret_is_removed_whole_before_shapes_are_masked() -> None:
    secret = "sk-abcdefgh!ReallySecretPassword"

    message = exception_diagnostic(
        RuntimeError(f"Login failed for {secret}"), redactor=SecretRedactor(secret)
    ).message

    assert message == f"Login failed for {REDACTED_SECRET}"


@pytest.mark.parametrize(
    "text",
    [
        "password='hunter2-unterminated",
        'password=\\"hunter2\\"',
        "password=hun'ter2secret",
        'secret=abc"def123',
    ],
)
def test_inspection_masks_awkwardly_quoted_assignments_whole(text: str) -> None:
    shown = redact_inspection_value(text)

    assert "hunter2" not in shown and "ter2secret" not in shown and "def123" not in shown


@pytest.mark.parametrize(
    "text",
    [
        'Authorization: Bearer "tok12345"',
        "Bearer\ntok12345",
        "Authorization: Basic abc'tok12345",
    ],
)
def test_quoted_and_wrapped_bearer_credentials_are_masked(text: str) -> None:
    assert "tok12345" not in mask_credential_shapes(text, "[M]")


@pytest.mark.parametrize(
    "stderr",
    [
        "HTTP_AUTHORIZATION: Basic dXNlcjpzZWNyZXQ=",
        "proxy_authorization: Bearer dXNlcjpzZWNyZXQ=",
        'Authorization: Basic "dXNlcjpzZWNyZXQ="',
    ],
)
def test_docker_diagnostics_mask_suffixed_names_and_quoted_credentials(stderr: str) -> None:
    assert "dXNlcjpzZWNyZXQ" not in docker_setup_failure(["run"], 1, stderr)


def test_inspection_masks_both_copies_of_a_json_tool_answer() -> None:
    from cayu.connectors._common import answer_result

    marker = 'placeholder "with quotes"'
    result = answer_result({"items": [{"password": marker, "label": "雪"}]})
    shown = redact_inspection_value(result.model_dump(mode="json"))
    expected = {"items": [{"password": "[REDACTED]", "label": "雪"}]}
    assert shown["structured"] == expected
    assert json.loads(shown["content"]) == expected


def test_inspection_redacts_json_keys_without_reformatting_ordinary_messages() -> None:
    encoded = r'[{"pass\u0077ord":"placeholder","count":12}]'
    assert json.loads(redact_inspection_value(encoded)) == [{"password": "[REDACTED]", "count": 12}]
    for message in (' { "text" : "雪" } ', "[a plain message]", "[REDACTED]"):
        assert redact_inspection_value(message) == message


def test_inspection_preserves_literal_unicode_in_nested_json_text() -> None:
    label = "雪" * 1024
    answer = json.dumps({"password": "placeholder", "label": label}, ensure_ascii=False)
    for _ in range(4):
        answer = json.dumps([answer], ensure_ascii=False)
    shown = redact_inspection_value(answer)
    assert label in shown
    for _ in range(4):
        (shown,) = json.loads(shown)
    assert json.loads(shown) == {"password": "[REDACTED]", "label": label}


def test_inspection_hides_ambiguous_json_and_handles_unpaired_surrogates() -> None:
    duplicate = '{"password":"placeholder","password":"[REDACTED]"}'
    assert redact_inspection_value(duplicate) == "[REDACTED]"
    encoded = r'{"password":"placeholder","other":"\ud800"}'
    shown = redact_inspection_value(encoded)
    assert json.loads(shown.encode("utf-8")) == {"password": "[REDACTED]", "other": "\ud800"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "https://reader:sample%40value@example.invalid:8080/p",
            "https://reader:***@example.invalid:8080/p",
        ),
        ("redis://:example@localhost", "redis://:***@localhost"),
        ("postgresql://user:a:b@c@host/db", "postgresql://user:***@host/db"),
        ("postgres://app:a/b@host/db", "postgres://app:***@host/db"),
        ("postgresql://app:a?b@host/db", "postgresql://app:***@host/db"),
        ("postgresql://app:a#b@host/db", "postgresql://app:***@host/db"),
        ("ssh://user@host/path", "ssh://user@host/path"),
        ("https://host:80/p?to=a@b", "https://host:80/p?to=a@b"),
        ('["https://host:80","a@b"]', '["https://host:80","a@b"]'),
    ],
)
def test_inspection_masks_url_passwords(text: str, expected: str) -> None:
    assert redact_inspection_value(text) == expected
    assert redact_inspection_value(expected) == expected


def test_inspection_masks_mapping_keys_without_losing_entries_or_numeric_ratios() -> None:
    first = "ghp_" + "x" * 16
    second = "ghp_" + "y" * 16
    ratios = {"chars_per_token": 3.5, "binary_bytes_per_token": 4, "json_chars_per_token": 2}
    original = {first: "one", second: "two", "context_pressure": ratios}
    assert redact_inspection_value(original) == {
        "[REDACTED]": "one",
        "[REDACTED]_2": "two",
        "context_pressure": ratios,
    }
    assert original[first] == "one"


def test_inspection_preserves_json_boundaries_after_masking_fields() -> None:
    prompt = '{"note":"password=","status":"ok","prompt":"Enter password:"}'
    assert redact_inspection_value(prompt) == prompt
    answer = {**json.loads(prompt), "password": "example"}
    shown = redact_inspection_value(json.dumps(answer))
    assert json.loads(shown) == {**answer, "password": "[REDACTED]"}


@pytest.mark.parametrize("key", ["HTTP_AUTHORIZATION", "Proxy-Authorization"])
@pytest.mark.parametrize(
    "value", ["Basic example", ["Basic example"], ["Basic first", "Basic second"]]
)
def test_inspection_masks_authorization_headers_in_structured_and_json_results(key, value) -> None:
    headers = {key: value}
    expected = {key: "[REDACTED]"}
    assert redact_inspection_value(headers) == expected
    assert json.loads(redact_inspection_value(json.dumps(headers))) == expected


def test_inspection_masks_private_keys_across_lines_in_structured_and_json_results() -> None:
    begin = "-----BEGIN " + "PRIVATE KEY-----"
    end = "-----END " + "PRIVATE KEY-----"
    lines = ["before", begin, "example first", "example last", end, "after"]
    original = {"stdout_lines": lines, "status": "ok"}
    masked = "[REDACTED PRIVATE KEY]"
    expected = {"stdout_lines": ["before", masked, masked, masked, masked, "after"], "status": "ok"}
    assert redact_inspection_value(original) == expected
    assert json.loads(redact_inspection_value(json.dumps(original))) == expected
    assert redact_inspection_value(
        [f"one {begin}sample{end} two {begin}", f"example{end} three"]
    ) == [f"one {masked} two {masked}", f"{masked} three"]
    assert redact_inspection_value({"lines": [begin, "example"], "status": "ok"}) == {
        "lines": [masked, masked],
        "status": "ok",
    }
    assert redact_inspection_value("independent") == "independent"


def test_incomplete_private_key_cannot_mask_sibling_fields_or_content_blocks() -> None:
    begin = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    first = {
        "content": begin,
        "type": "tool_result",
        "tool_call_id": "call-1",
        "structured": {"exit_code": "0", "path": "example"},
    }
    second = {"type": "text", "text": "next block"}
    payload = {"content": [first, second], "status": "ok"}
    expected = {
        "content": [{**first, "content": "[REDACTED PRIVATE KEY]"}, second],
        "status": "ok",
    }
    assert redact_inspection_value(payload) == expected
    assert json.loads(redact_inspection_value(json.dumps(payload))) == expected
