"""`cayu cloud gateway delegations show|grant|revoke` over Cayu Cloud's delegation API."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud
from tests.cli.test_cloud_gateway import _ended_sign_in

from cayu.cli import main

cloud = _cloud

_ME = "/v1/me"


_FIRST_PAGE = "/v1/organization/members?limit=100"


_SECOND_PAGE = "/v1/organization/members?limit=100&cursor=page-2"


_DELEGATION = "/v1/gateway/delegations/user_2"


_IDENTITY = {
    "organization_id": "org_1",
    "gateway_keys_available": True,
    "gateway_personal_keys_available": True,
}


_POLICY = {
    "allowed_models": ["claude-sonnet", "claude-haiku"],
    "allowed_agents": [],
    "allow_unbound": True,
    "scopes": ["inference"],
    "expires_at": "2030-01-01T00:00:00Z",
    "max_key_lifetime_limit_nano_usd": 25_000_000_000,
    "max_active_keys": 3,
}


_MAXIMUM = "max_key_lifetime_limit_nano_usd"


_ACTIVE = "max_active_keys"


def _member(user_id: str, email: str, **changes: object) -> dict[str, Any]:
    return {
        "created_at": None,
        "email": email,
        "first_name": None,
        "last_name": None,
        "membership_id": f"om_{user_id.removeprefix('user_')}",
        "name": email.split("@")[0],
        "role": "developer",
        "roles": ["developer"],
        "status": "active",
        "user_id": user_id,
        **changes,
    }


_ADMIN = _member("user_1", "admin@example.com", role="admin", roles=["admin"])


_DEVELOPER = _member("user_2", "Dev@Example.com")


def _members(*pages: list[dict[str, Any]]) -> dict[tuple[str, str], httpx.Response]:
    """The member listing as ``pages``, each but the last pointing at the next, on an install
    whose `/v1/me` says it enforces personal-key limits (a test may answer `/v1/me` itself)."""

    paths = [_FIRST_PAGE, _SECOND_PAGE]
    return {
        ("GET", _ME): _limits_on(),
        **{
            ("GET", paths[index]): httpx.Response(
                200,
                json={"items": items, "next_cursor": "page-2" if index < len(pages) - 1 else None},
            )
            for index, items in enumerate(pages)
        },
    }


def _grant(revision: int = 1, **changes: object) -> dict[str, Any]:
    return {
        "organization_id": "org_1",
        "member_id": "user_2",
        "revision": revision,
        "membership_generation": "om_2",
        "enabled": True,
        **_POLICY,
        **changes,
    }


def _held(grant: dict[str, Any] | None) -> httpx.Response:
    return httpx.Response(200, json={"delegation": grant})


class _Delegation:
    """Cloud's delegation for user_2: reads answer the current revision; a PUT answers with
    ``put`` (a response, or an exception to raise) and, when ``publishes``, becomes the
    current revision first."""

    def __init__(
        self,
        current: dict[str, Any] | None,
        *,
        put: httpx.Response | Exception | None = None,
        publishes: bool = True,
        after: dict[str, Any] | None = None,
    ) -> None:
        self.current, self.put, self.publishes, self.after = current, put, publishes, after
        self.puts: list[dict[str, Any]] = []
        self.reads = 0

    def read(self, _request: httpx.Request) -> httpx.Response:
        self.reads += 1
        return _held(self.current)

    def write(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.puts.append(body)
        if self.publishes:
            published = {key: value for key, value in body.items() if key != "expected_revision"}
            stored = _grant(body["expected_revision"] + 1, **published)
            # Cloud keeps the limits a PUT names, and no others.
            for name in (_MAXIMUM, _ACTIVE):
                if name not in published:
                    stored.pop(name)
            self.current = self.after or stored
        if isinstance(self.put, Exception):
            raise self.put
        if self.put is not None:
            return self.put
        receipt = {
            "actor_id": "user_1",
            "expected_revision": body["expected_revision"],
            "delegation": self.current,
        }
        return httpx.Response(200, json={"publication": receipt})

    def routes(self) -> dict[tuple[str, str], Callable[[httpx.Request], httpx.Response]]:
        return {("GET", _DELEGATION): self.read, ("PUT", _DELEGATION): self.write}


def _policy_file(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({**_POLICY, **changes}))
    return path


def _without_limits(grant: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in grant.items() if key not in {_MAXIMUM, _ACTIVE}}


def _unlimited_policy(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(_without_limits(_POLICY) | changes))
    return path


def _limits_on() -> httpx.Response:
    return httpx.Response(200, json={**_IDENTITY, "gateway_personal_key_limits": True})


def _limits_off() -> httpx.Response:
    return httpx.Response(200, json={**_IDENTITY, "gateway_personal_key_limits": False})


def _grant_args(path: Path, revision: int = 0, *extra: str) -> list[str]:
    """`grant` for user_2 from the policy file at ``path``, replacing ``revision``."""

    return [
        "grant",
        "--user",
        "user_2",
        "--file",
        str(path),
        "--expected-revision",
        str(revision),
        *extra,
    ]


_REFUSED = httpx.Response(
    403,
    json={
        "error": {
            "code": "forbidden",
            "message": "The requested inference operation is not permitted.",
            "request_id": "key-delegation",
            "retryable": False,
        }
    },
)


def _validation(*fields: str) -> httpx.Response:
    return httpx.Response(
        422,
        json={
            "detail": [
                {"loc": ["body", field], "msg": f"Value error, bad {field}", "type": "value_error"}
                for field in fields
            ]
        },
    )


_GONE = "/v1/gateway/delegations/gone%40example.com"


def _run(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, dict[str, Any], str]:
    code = main(["cloud", "gateway", "delegations", *arguments])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


# show


def test_show_finds_a_member_by_email_on_a_later_page_and_says_they_have_none(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    by_email = "/v1/gateway/delegations/dev%40example.COM"
    fake = cloud(
        {
            **_members([_ADMIN], [_DEVELOPER]),
            ("GET", _DELEGATION): _held(None),
            ("GET", by_email): _held(None),
        }
    )

    code, output, _ = _run(["show", "--user", "dev@example.COM", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert result["member"]["user_id"] == "user_2"
    assert result["member"]["membership_id"] == "om_2"
    assert (result["delegation"], result["revision"], result["state"]) == (None, 0, "none")
    assert [request.url.raw_path.decode() for request in fake.requests] == [
        _FIRST_PAGE,
        _SECOND_PAGE,
        # No one who has left holds a delegation under that email as their user id.
        by_email,
        _DELEGATION,
    ]


def test_show_prints_the_delegation_and_the_revision_to_change_it_from(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({**_members([_ADMIN, _DEVELOPER]), ("GET", _DELEGATION): _held(_grant(3))})

    assert main(["cloud", "gateway", "delegations", "show", "--user", "user_2"]) == 0

    text = capsys.readouterr().out
    assert "Delegation: in force" in text
    assert "Revision: 3 (pass --expected-revision 3 to change it)" in text
    assert "Models: claude-sonnet, claude-haiku" in text
    assert "Keys without an Agent: allowed" in text


@pytest.mark.parametrize(
    ("member", "grant", "state"),
    [
        (_DEVELOPER, _grant(2, membership_generation="om_old"), "stale"),
        (_DEVELOPER, _grant(2, enabled=False), "disabled"),
        (_DEVELOPER, _grant(2, expires_at="2020-01-01T00:00:00Z"), "expired"),
        (_member("user_2", "dev@example.com", status="inactive"), _grant(2), "member_absent"),
        (_member("user_2", "dev@example.com", roles=["member"]), _grant(2), "role_ineligible"),
    ],
)
def test_show_says_why_a_delegation_is_not_in_force(
    cloud,
    capsys: pytest.CaptureFixture[str],
    member: dict[str, Any],
    grant: dict[str, Any],
    state: str,
) -> None:
    cloud({**_members([member]), ("GET", _DELEGATION): _held(grant)})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert code == 0
    assert output["result"]["state"] == state


@pytest.mark.parametrize(
    ("member", "state"),
    [
        ({"roles": None, "role": "member"}, "role_ineligible"),
        ({"roles": None, "role": "developer"}, "active"),
        ({"roles": None, "role": None}, "active"),
    ],
)
def test_show_judges_the_role_as_the_listing_gives_it(
    cloud, capsys: pytest.CaptureFixture[str], member: dict[str, Any], state: str
) -> None:
    listed = {key: value for key, value in _DEVELOPER.items() if key not in member} | {
        key: value for key, value in member.items() if value is not None
    }
    cloud({**_members([listed]), ("GET", _DELEGATION): _held(_grant(2))})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert (code, output["result"]["state"]) == (0, state)


def test_an_expiry_without_an_offset_is_not_taken_as_in_force(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = _grant(2, expires_at="2030-01-01T00:00:00")
    cloud({**_members([_DEVELOPER]), ("GET", _DELEGATION): _held(grant)})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert (code, output["result"]["state"]) == (0, "expired")


def test_show_reads_a_departed_member_s_delegation_by_user_id(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({**_members([_ADMIN]), ("GET", _DELEGATION): _held(_grant(3))})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert code == 0
    result = output["result"]
    assert (result["member"], result["revision"], result["state"]) == (None, 3, "member_absent")


def test_a_selector_two_members_answer_to_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two members' emails differ only in case.
    twin = _member("user_3", "DEV@example.com")
    fake = cloud(_members([_DEVELOPER], [twin]))

    code, output, _ = _run(["show", "--user", "dev@example.com"], capsys)

    assert code == 2
    assert output["error"]["category"] == "member_ambiguous"
    assert output["error"]["user_ids"] == ["user_2", "user_3"]
    assert all(request.url.path.endswith("members") for request in fake.requests)


@pytest.mark.parametrize(
    "answer",
    [_held(None), httpx.Response(404, json={"detail": "Not Found"})],
    ids=["no delegation", "not found"],
)
@pytest.mark.parametrize("action", [["show"], ["revoke", "--expected-revision", "1"]])
def test_a_selector_no_one_answers_to_is_not_found(
    cloud, capsys: pytest.CaptureFixture[str], action: list[str], answer: httpx.Response
) -> None:
    cloud(
        {
            **_members([_ADMIN]),
            ("GET", _GONE): answer,
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
        }
    )

    code, output, _ = _run([action[0], "--user", "gone@example.com", *action[1:]], capsys)

    assert code == 2
    assert output["error"]["category"] == "member_not_found"


def test_a_selector_one_member_s_user_id_and_another_s_email_is_refused(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # An OIDC user id may look like an email: here it is another member's email.
    by_id = _member("dev@example.com", "first@example.com")
    cloud(_members([by_id], [_DEVELOPER]))

    code, output, _ = _run(["show", "--user", "dev@example.com"], capsys)

    assert code == 2
    assert output["error"]["category"] == "member_ambiguous"
    assert output["error"]["user_ids"] == ["dev@example.com", "user_2"]


def test_member_pages_that_repeat_a_cursor_stop(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    looping = httpx.Response(200, json={"items": [], "next_cursor": "page-2"})
    cloud({("GET", _FIRST_PAGE): looping, ("GET", _SECOND_PAGE): looping})

    code, output, _ = _run(["show", "--user", "user_2"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"


def test_someone_who_is_not_an_admin_is_told_who_reads_delegations(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            **_members([_DEVELOPER]),
            ("GET", _DELEGATION): httpx.Response(
                403,
                json={
                    "error": {
                        "code": "forbidden",
                        "message": "Not permitted.",
                        "request_id": "key-delegation",
                        "retryable": False,
                    }
                },
            ),
        }
    )

    code, output, _ = _run(["show", "--user", "user_2"], capsys)

    assert code == 2
    assert output["error"]["category"] == "organization_admin_required"
    assert "keys allowance" in output["error"]["message"]


@pytest.mark.parametrize(
    ("identity", "category", "said"),
    [
        (
            {**_IDENTITY, "gateway_personal_keys_available": False},
            "gateway_management_off",
            "personal keys or their delegations",
        ),
        ({"organization_id": "org_1"}, "gateway_management_unavailable", "older than"),
    ],
)
def test_a_cloud_without_delegations_says_why(
    cloud,
    capsys: pytest.CaptureFixture[str],
    identity: dict[str, Any],
    category: str,
    said: str,
) -> None:
    cloud(
        {
            **_members([_DEVELOPER]),
            ("GET", _DELEGATION): httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", _ME): httpx.Response(200, json=identity),
        }
    )

    code, output, _ = _run(["show", "--user", "user_2"], capsys)

    assert code == 2
    assert output["error"]["category"] == category
    assert said in output["error"]["message"]


def test_a_missing_delegation_route_is_still_explained(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    off = {**_IDENTITY, "gateway_personal_keys_available": False}
    cloud(
        {
            **_members([_ADMIN]),
            ("GET", _GONE): httpx.Response(404, json={"detail": "Not Found"}),
            ("GET", _ME): httpx.Response(200, json=off),
        }
    )

    code, output, _ = _run(["show", "--user", "gone@example.com"], capsys)

    assert code == 2
    assert output["error"]["category"] == "gateway_management_off"


def test_a_state_whose_sign_in_ended_says_to_sign_in(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unlimited = _without_limits(_grant(2))
    cloud(
        {
            **_members([_DEVELOPER]),
            ("GET", _DELEGATION): _held(unlimited),
            ("GET", _ME): _ended_sign_in,
        }
    )

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert code == 2
    assert output["error"]["category"] == "login_expired"


# grant


def test_a_first_grant_replaces_revision_zero_binds_the_membership_and_is_read_back(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_ADMIN], [_DEVELOPER]), **delegation.routes()})

    code, output, err = _run(
        [
            "grant",
            "--user",
            "dev@example.com",
            "--file",
            str(_policy_file(tmp_path, expires_at="2030-01-01T01:00:00+01:00")),
            "--expected-revision",
            "0",
        ],
        capsys,
    )

    assert code == 0
    assert delegation.puts == [
        {
            "expected_revision": 0,
            "membership_generation": "om_2",
            "enabled": True,
            **_POLICY,
        }
    ]
    # Where it acts, then what it does, before it does it.
    assert "acting in Organization Test Organization (org_test)" in err
    assert "grant for Dev@Example.com (user_2), membership om_2, revision 0 -> 1" in err
    result = output["result"]
    assert (result["revision"], result["state"], result["verified"]) == (1, "active", True)
    assert result["publication"]["expected_revision"] == 0
    assert output["organization"]["id"] == "org_test"
    assert delegation.reads == 2


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"enabled": True}, "fields it may not set: enabled"),
        ({"membership_generation": "om_9"}, "fields it may not set: membership_generation"),
        ({"expires_at": "2020-01-01T00:00:00Z"}, "in the past"),
        ({"expires_at": "2030-01-01T00:00:00"}, "with its offset"),
        ({"allow_unbound": False}, "allows no keys"),
        ({"allowed_models": []}, "allowed_models must list 1 to 256"),
        ({"allowed_models": ["a", "a"]}, "names an id twice"),
        ({"allowed_agents": ["has space"]}, "Each of allowed_agents"),
        ({"scopes": ["admin"]}, "scopes must list"),
        ({"allow_unbound": "yes"}, "true or false"),
    ],
)
def test_a_policy_file_cloud_would_refuse_is_refused_before_anything_is_sent(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    changes: dict[str, object],
    said: str,
) -> None:
    fake = cloud({})
    path = _policy_file(tmp_path, **changes)

    code, output, _ = _run(_grant_args(path), capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert said in output["error"]["message"]
    assert fake.requests == []


def test_a_grant_against_a_newer_revision_shows_it_and_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(_grant(2, allowed_models=["claude-haiku"]))
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert (error["category"], error["code"]) == ("delegation_conflict", "delegation_conflict")
    assert (error["revision"], error["expected_revision"]) == (2, 0)
    assert error["differences"] == ["allowed_models"]
    assert "--expected-revision 2" in error["message"]
    assert delegation.puts == []


def test_a_grant_cloud_refuses_as_changed_reads_the_new_revision(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    conflict = httpx.Response(
        409,
        json={"error": {"code": "delegation_conflict", "message": "Reload delegation metadata."}},
    )
    delegation = _Delegation(None, put=conflict, publishes=False)

    def raced(request: httpx.Request) -> httpx.Response:
        answer = delegation.write(request)
        delegation.current = _grant(1, scopes=["inference", "receipts"])
        return answer

    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("PUT", _DELEGATION): raced})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert error["category"] == "delegation_conflict"
    assert error["revision"] == 1
    assert error["differences"] == ["scopes"]
    assert "--expected-revision 1" in error["message"]
    assert len(delegation.puts) == 1


def test_a_grant_changed_again_before_its_read_back_is_not_reported_as_in_force(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None, after=_grant(2, enabled=False))
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "delegation_changed"
    assert output["error"]["revision"] == 2


def test_a_member_who_rejoined_since_they_were_listed_is_not_granted(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rejoined = _member("user_2", "dev@example.com", membership_id="om_2b")
    delegation = _Delegation(_grant(1))
    cloud({**_members([rejoined]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path), 1, "--membership-id", "om_2"),
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "membership_changed"
    assert delegation.puts == []


def test_a_rejoined_member_s_old_grant_shows_stale_and_a_new_grant_binds_the_new_membership(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rejoined = _member("user_2", "dev@example.com", membership_id="om_2b")
    delegation = _Delegation(_grant(1))
    cloud({**_members([rejoined]), **delegation.routes()})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)
    assert (code, output["result"]["state"]) == (0, "stale")

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path), 1),
        capsys,
    )

    assert code == 0
    assert delegation.puts[0]["membership_generation"] == "om_2b"
    assert output["result"]["state"] == "active"


@pytest.mark.parametrize(
    "member",
    [
        _member("user_2", "dev@example.com", membership_id=None),
        _member("user_2", "dev@example.com", status="pending"),
    ],
)
def test_a_member_without_an_active_membership_is_not_granted(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, member: dict[str, Any]
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([member]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    assert output["error"]["category"] == "member_not_eligible"
    assert delegation.puts == []


@pytest.mark.parametrize(
    ("caller_role", "relisted", "said"),
    [
        ("admin", _member("user_2", "dev@example.com", roles=["member"]), "role (member)"),
        ("admin", _member("user_2", "dev@example.com", membership_id="om_2b"), "left and joined"),
        ("admin", None, "membership changed"),
        ("developer", _DEVELOPER, "you aren't one here"),
        ("admin", _DEVELOPER, "expiry must be in the future"),
    ],
)
def test_a_grant_cloud_refuses_says_why_from_a_fresh_read(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    caller_role: str,
    relisted: dict[str, Any] | None,
    said: str,
) -> None:
    delegation = _Delegation(None, put=_REFUSED, publishes=False)
    listings = iter([[_DEVELOPER], [] if relisted is None else [relisted]])
    fake = cloud(
        {
            **delegation.routes(),
            ("GET", _FIRST_PAGE): lambda _request: httpx.Response(
                200, json={"items": next(listings), "next_cursor": None}
            ),
            ("GET", _ME): httpx.Response(
                200, json={**_IDENTITY, "gateway_personal_key_limits": True, "role": caller_role}
            ),
        }
    )

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert (error["category"], error["code"]) == ("delegation_refused", "forbidden")
    assert said in error["message"]
    assert "nothing was changed" in error["message"]
    assert [request.method for request in fake.requests].count("PUT") == 1


def test_an_empty_roles_list_reads_as_no_role(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None, put=_REFUSED, publishes=False)
    listings = iter([[_DEVELOPER], [_member("user_2", "dev@example.com", roles=[], role=None)]])
    cloud(
        {
            **delegation.routes(),
            ("GET", _FIRST_PAGE): lambda _request: httpx.Response(
                200, json={"items": next(listings), "next_cursor": None}
            ),
            ("GET", _ME): httpx.Response(
                200, json={**_IDENTITY, "gateway_personal_key_limits": True, "role": "admin"}
            ),
        }
    )

    code, output, _ = _run(_grant_args(_policy_file(tmp_path)), capsys)

    assert code == 2
    assert "role (none)" in output["error"]["message"]


def test_the_refusal_diagnosis_reads_who_acts_afresh(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # The grant read /v1/me as a member before; the diagnosis reads it again and finds an admin.
    identities = iter(
        [
            httpx.Response(
                200, json={**_IDENTITY, "role": "member", "gateway_personal_key_limits": False}
            ),
            httpx.Response(200, json={**_IDENTITY, "role": "admin"}),
        ]
    )
    delegation = _Delegation(None, put=_REFUSED, publishes=False)
    fake = cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _ME): lambda _request: next(identities),
        }
    )

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 2
    assert "you aren't one here" not in output["error"]["message"]
    assert [r.url.path for r in fake.requests].count("/v1/me") == 2


def test_a_refused_grant_whose_diagnosis_meets_an_ended_sign_in_lists_every_reason(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None, put=_REFUSED, publishes=False)
    identities = iter([lambda _request: _limits_on(), _ended_sign_in])
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _ME): lambda request: next(identities)(request),
        }
    )

    code, output, _ = _run(_grant_args(_policy_file(tmp_path)), capsys)

    assert code == 2
    message = output["error"]["message"]
    assert output["error"]["category"] == "delegation_refused"
    assert "you aren't one here; or" in message
    assert len(delegation.puts) == 1


@pytest.mark.parametrize(
    ("field", "limited", "me"),
    [
        ("allowed_models", True, _limits_on()),
        ("max_active_keys", True, _limits_on()),
        ("max_active_keys", False, _limits_off()),
    ],
)
def test_a_grant_cloud_refuses_as_invalid_shows_clouds_reason(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    field: str,
    limited: bool,
    me: httpx.Response,
) -> None:
    delegation = _Delegation(None, put=_validation(field), publishes=False)
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): me})
    path = _policy_file(tmp_path) if limited else _unlimited_policy(tmp_path)

    code, output, err = _run(_grant_args(path), capsys)

    assert code == 2
    assert f"bad {field}" in output["error"]["message"]
    assert len(delegation.puts) == 1
    # Nothing was granted, so there is nothing to warn about.
    assert "doesn't enforce personal-key limits" not in err


def test_a_cloud_older_than_maximums_refusing_the_grant_says_so(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    invalid = httpx.Response(
        422, json={"error": {"code": "invalid_input", "message": "Invalid Gateway request."}}
    )
    delegation = _Delegation(None, put=invalid, publishes=False)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path)),
        capsys,
    )

    assert code == 2
    # A refusal with Cloud's own code stands as Cloud gave it.
    assert (output["error"]["category"], output["error"]["code"]) == (
        "api_request_rejected",
        "invalid_input",
    )
    assert "Invalid Gateway request" in output["error"]["message"]
    assert "older" not in output["error"]["message"]
    assert len(delegation.puts) == 1


def test_a_grant_for_another_organization_is_refused_before_anything_is_read(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = cloud({})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path), 0, "--organization", "org_other"),
        capsys,
    )

    assert code == 2
    assert "org_other" in output["error"]["message"]
    assert fake.requests == []


def test_grant_help_names_the_required_limits(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "gateway", "delegations", "grant", "--help"])

    text = " ".join(capsys.readouterr().out.split())
    assert "max_key_lifetime_limit_usd" in text
    assert "max_active_keys" in text


# Lost answers and read-backs


@pytest.mark.parametrize(
    "lost",
    [
        httpx.Response(503, json={"detail": "unavailable"}),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_a_lost_answer_read_back_as_published_is_reported_once_as_success(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, lost: Any
) -> None:
    delegation = _Delegation(_grant(1), put=lost)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path, scopes=["inference", "receipts"]), 1),
        capsys,
    )

    assert code == 0
    result = output["result"]
    assert (result["revision"], result["verified"], result["answer_lost"]) == (2, True, True)
    assert len(delegation.puts) == 1


@pytest.mark.parametrize(
    "lost",
    [
        httpx.Response(500, json={"detail": "boom"}),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_a_lost_answer_not_read_back_as_published_is_uncertain_and_never_sent_again(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, lost: Any
) -> None:
    delegation = _Delegation(_grant(1), put=lost, publishes=False)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(
        _grant_args(_policy_file(tmp_path), 1),
        capsys,
    )

    assert code == 2
    error = output["error"]
    assert error["category"] == "delegation_outcome_unknown"
    assert (error["revision"], error["expected_revision"], error["read_back"]) == (1, 1, True)
    assert "wasn't sent again" in error["message"]
    assert len(delegation.puts) == 1


@pytest.mark.parametrize(
    ("failed_read", "sign_in"),
    [(lambda _request: httpx.Response(503, json={}), False), (_ended_sign_in, True)],
    ids=["unavailable", "sign-in ended"],
)
def test_a_lost_answer_whose_read_back_fails_too_is_uncertain(
    cloud,
    capsys: pytest.CaptureFixture[str],
    failed_read: Callable[[httpx.Request], httpx.Response],
    sign_in: bool,
) -> None:
    delegation = _Delegation(_grant(3), put=httpx.Response(502, json={}), publishes=False)
    reads = iter([lambda _request: _held(_grant(3)), failed_read])
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _DELEGATION): lambda request: next(reads)(request),
        }
    )

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "3"], capsys)

    assert code == 2
    error = output["error"]
    assert (error["category"], error["read_back"]) == ("delegation_outcome_unknown", False)
    # It claims no state or revision it didn't read.
    assert "state" not in error
    assert "revision" not in error
    assert error["member"]["user_id"] == "user_2"
    assert ("Sign in again" in error["message"]) is sign_in
    assert len(delegation.puts) == 1


@pytest.mark.parametrize(
    ("current", "arguments"),
    [
        (None, ["grant"]),
        (_grant(3), ["revoke", "--user", "user_2", "--expected-revision", "3"]),
    ],
)
def test_an_acknowledged_write_whose_read_back_fails_keeps_its_publication(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    current: dict[str, Any] | None,
    arguments: list[str],
) -> None:
    delegation = _Delegation(current)
    reads = iter([_held(current), httpx.Response(503, json={"detail": "down"})])
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _DELEGATION): lambda _request: next(reads),
        }
    )
    if arguments == ["grant"]:
        arguments = _grant_args(_policy_file(tmp_path))

    code, output, _ = _run(arguments, capsys)

    assert code == 2
    error = output["error"]
    assert error["category"] == "delegation_unverified"
    assert error["acknowledged"] is True
    assert error["publication"]["delegation"]["revision"] == error["expected_revision"] + 1
    assert "check the revision before acting again" in error["message"]
    assert "state" not in error
    assert len(delegation.puts) == 1


@pytest.mark.parametrize(
    ("current", "arguments"),
    [
        (None, ["grant"]),
        (_grant(3), ["revoke", "--user", "user_2", "--expected-revision", "3"]),
    ],
)
def test_an_acknowledged_write_whose_sign_in_ends_before_its_read_back_says_so(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    current: dict[str, Any] | None,
    arguments: list[str],
) -> None:
    delegation = _Delegation(current)
    reads = iter([lambda _request: _held(current), _ended_sign_in])
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _DELEGATION): lambda request: next(reads)(request),
        }
    )
    if arguments == ["grant"]:
        arguments = _grant_args(_policy_file(tmp_path))

    code, output, _ = _run(arguments, capsys)

    assert code == 2
    error = output["error"]
    assert (error["category"], error["acknowledged"]) == ("delegation_unverified", True)
    assert error["publication"]["delegation"]["revision"] == error["expected_revision"] + 1
    assert "Sign in again" in error["message"]
    assert "check the revision before acting again" in error["message"]
    assert len(delegation.puts) == 1


# revoke


def test_revoke_publishes_the_current_restrictions_turned_off(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    current = _grant(3, allowed_agents=["agent_1"], allow_unbound=False)
    delegation = _Delegation(current)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, err = _run(["revoke", "--user", "user_2", "--expected-revision", "3"], capsys)

    assert code == 0
    (put,) = delegation.puts
    restrictions = {key: current[key] for key in put if key != "expected_revision"}
    assert put == {"expected_revision": 3, **restrictions, "enabled": False}
    assert put["allowed_agents"] == ["agent_1"]
    assert put["allow_unbound"] is False
    assert "revoke for Dev@Example.com (user_2), membership om_2, revision 3 -> 4" in err
    result = output["result"]
    assert (result["revision"], result["state"], result["changed"]) == (4, "disabled", True)


def test_revoke_reaches_a_member_who_has_left_by_user_id(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    delegation = _Delegation(_grant(1))
    cloud({**_members([_ADMIN]), **delegation.routes()})

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "1"], capsys)

    assert code == 0
    assert delegation.puts[0]["enabled"] is False
    assert delegation.puts[0]["membership_generation"] == "om_2"
    assert output["result"]["member"] is None


def test_a_member_s_email_that_is_also_a_departed_member_s_user_id_is_ambiguous(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    departed = _Delegation(_grant(1, member_id="gone@example.com"))
    fake = cloud(
        {
            **_members([_member("user_3", "gone@example.com")]),
            ("GET", _GONE): departed.read,
            ("PUT", _GONE): departed.write,
        }
    )

    code, output, _ = _run(
        ["revoke", "--user", "gone@example.com", "--expected-revision", "1"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == "member_ambiguous"
    assert output["error"]["user_ids"] == ["gone@example.com", "user_3"]
    assert "PUT" not in [request.method for request in fake.requests]


def test_a_departed_member_whose_user_id_holds_an_at_sign_can_be_revoked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = _grant(1, member_id="gone@example.com")
    delegation = _Delegation(
        grant, after=_without_limits({**grant, "revision": 2, "enabled": False})
    )
    cloud(
        {
            **_members([_ADMIN]),
            ("GET", _GONE): delegation.read,
            ("PUT", _GONE): delegation.write,
        }
    )

    code, output, _ = _run(
        ["revoke", "--user", "gone@example.com", "--expected-revision", "1"], capsys
    )

    assert code == 0
    assert output["result"]["member"] is None
    assert delegation.puts[0]["enabled"] is False


@pytest.mark.parametrize(("current", "expected"), [(_grant(2, enabled=False), "2"), (None, "0")])
def test_revoking_what_is_already_off_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str], current: dict[str, Any] | None, expected: str
) -> None:
    delegation = _Delegation(current)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", expected], capsys)

    assert code == 0
    assert output["result"]["changed"] is False
    assert delegation.puts == []


def test_revoke_against_a_newer_revision_changes_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    delegation = _Delegation(_grant(4))
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "3"], capsys)

    assert code == 2
    assert output["error"]["category"] == "delegation_conflict"
    assert output["error"]["differences"] == ["enabled"]
    assert delegation.puts == []


def test_a_refused_revoke_of_a_departed_member_blames_no_membership(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    delegation = _Delegation(_grant(1), put=_REFUSED, publishes=False)
    cloud(
        {
            **_members([_ADMIN]),
            **delegation.routes(),
            ("GET", _ME): httpx.Response(200, json={**_IDENTITY, "role": "admin"}),
        }
    )

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "1"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert "membership changed" not in message
    assert "refused turning it off without naming why" in message
    assert "only an Organization admin" not in message


def test_a_delegation_without_a_membership_generation_can_still_be_revoked(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grant = {k: v for k, v in _grant(2).items() if k != "membership_generation"}
    delegation = _Delegation(
        grant, after=_without_limits({**grant, "revision": 3, "enabled": False})
    )
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, _, err = _run(["revoke", "--user", "user_2", "--expected-revision", "2"], capsys)

    assert code == 0
    assert "membership None" in err
    assert delegation.puts[0]["enabled"] is False


def test_an_outcome_is_reported_even_when_its_state_cannot_be_read(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # A revoke against a newer revision of a delegation without limits: the conflict is what
    # is reported, though reading the install for its state ends in a sign-in error.
    unlimited = _without_limits(_grant(4))
    delegation = _Delegation(unlimited)
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _ME): _ended_sign_in,
        }
    )

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "3"], capsys)

    assert code == 2
    error = output["error"]
    assert (error["category"], error["revision"], error["state"]) == (
        "delegation_conflict",
        4,
        "limits_unknown",
    )


# The admin's limits


def test_a_maximum_in_usd_is_converted_exactly_and_announced(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})
    path = tmp_path / "policy.json"
    policy = _without_limits(_POLICY) | {"max_key_lifetime_limit_usd": "0.300000001", _ACTIVE: 3}
    path.write_text(json.dumps(policy))

    code, output, err = _run(_grant_args(path), capsys)

    assert code == 0
    assert delegation.puts[0][_MAXIMUM] == 300_000_001
    assert "at most $0.300000001 per key" in err
    assert output["result"]["delegation"][_MAXIMUM] == 300_000_001


@pytest.mark.parametrize(
    ("maximum", "said"),
    [
        ({}, "There is no default"),
        ({_MAXIMUM: 1, "max_key_lifetime_limit_usd": "1"}, "not both"),
        ({"max_key_lifetime_limit_usd": 25.5}, "must be a USD string"),
        ({"max_key_lifetime_limit_usd": "25.1234567891"}, "must be a USD string"),
        ({_MAXIMUM: 2.5}, "whole number of nano-USD"),
        ({_MAXIMUM: True}, "whole number of nano-USD"),
        ({_MAXIMUM: 0}, "more than zero"),
        ({_MAXIMUM: 2**53}, "at most 9007199254740991"),
        ({"max_key_lifetime_limit_usd": "9007200"}, "at most 9007199.254740991"),
    ],
)
def test_a_policy_file_needs_one_exact_maximum(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    maximum: dict[str, object],
    said: str,
) -> None:
    fake = cloud({})
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(_without_limits(_POLICY) | {_ACTIVE: 3} | maximum))

    code, output, _ = _run(_grant_args(path), capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert said in output["error"]["message"]
    assert fake.requests == []


@pytest.mark.parametrize(
    ("value", "present"),
    [(None, False), (0, True), (257, True), (2.0, True), ("3", True), (True, True)],
)
def test_a_policy_file_needs_an_active_key_limit_from_1_to_256(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, value: object, present: bool
) -> None:
    fake = cloud({})
    policy = _without_limits(_POLICY) | {_MAXIMUM: _POLICY[_MAXIMUM]}
    if present:
        policy[_ACTIVE] = value
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))

    code, output, _ = _run(_grant_args(path), capsys)

    assert code == 2
    said = "a whole number from 1 to 256" if present else "There is no default"
    assert "max_active_keys" in output["error"]["message"]
    assert said in output["error"]["message"]
    assert fake.requests == []


@pytest.mark.parametrize(
    ("limits", "said"),
    [
        ({_MAXIMUM: None, _ACTIVE: None}, None),
        ({_MAXIMUM: None, _ACTIVE: 3}, "one of the two limits but not the other"),
        ({"max_key_lifetime_limit_usd": "5", _ACTIVE: None}, "one of the two limits"),
    ],
)
def test_null_limits_in_a_policy_file_are_no_limits(
    cloud,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    limits: dict[str, object],
    said: str | None,
) -> None:
    delegation = _Delegation(None, after=_without_limits(_grant(1)))
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): _limits_off()})

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path, **limits)), capsys)

    if said is None:
        assert code == 0
        assert _MAXIMUM not in delegation.puts[0]
    else:
        assert code == 2
        assert said in output["error"]["message"]
        assert delegation.puts == []


def test_a_grant_sends_and_announces_the_active_key_limit_and_show_prints_it(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, err = _run(
        _grant_args(_policy_file(tmp_path, max_active_keys=256)),
        capsys,
    )

    assert code == 0
    assert delegation.puts[0][_ACTIVE] == 256
    assert "and 256 active keys" in err
    assert output["result"]["state"] == "active"

    assert main(["cloud", "gateway", "delegations", "show", "--user", "user_2"]) == 0
    assert "Most active keys: 256" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("missing", "said"),
    [
        ({_MAXIMUM}, "Most per key: no admin maximum"),
        ({_ACTIVE}, "Most active keys: no admin limit"),
        ({_MAXIMUM, _ACTIVE}, "Most per key: no admin maximum"),
    ],
)
def test_show_says_which_limit_a_delegation_lacks(
    cloud, capsys: pytest.CaptureFixture[str], missing: set[str], said: str
) -> None:
    grant = {key: value for key, value in _grant(2).items() if key not in missing}
    fake = cloud({**_members([_DEVELOPER]), ("GET", _DELEGATION): _held(grant)})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)
    assert (code, output["result"]["state"]) == (0, "no_maximum")
    # The install is asked about limits once, and only for a delegation missing one.
    assert [r.url.path for r in fake.requests].count("/v1/me") == 1

    assert main(["cloud", "gateway", "delegations", "show", "--user", "user_2"]) == 0
    text = capsys.readouterr().out
    assert said in text
    assert "no new personal key is made under it until an admin grants it again" in text


@pytest.mark.parametrize(
    ("me", "enforced", "said"),
    [
        (_limits_on(), True, "Most per key: $25.00\n"),
        (_limits_off(), False, "Most per key: $25.00 (stored; this install doesn't enforce it)"),
        (httpx.Response(503, json={"detail": "down"}), None, "couldn't be read"),
    ],
    ids=["on", "off", "unread"],
)
def test_show_says_whether_the_install_enforces_the_limits_a_delegation_stores(
    cloud,
    capsys: pytest.CaptureFixture[str],
    me: httpx.Response,
    enforced: bool | None,
    said: str,
) -> None:
    cloud({**_members([_DEVELOPER]), ("GET", _DELEGATION): _held(_grant(2)), ("GET", _ME): me})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)
    # The delegation is in force either way; whether its limits bind is said beside it.
    assert (code, output["result"]["state"]) == (0, "active")
    assert output["result"]["limits_enforced"] is enforced

    assert main(["cloud", "gateway", "delegations", "show", "--user", "user_2"]) == 0
    assert said in capsys.readouterr().out


@pytest.mark.parametrize(
    ("identity", "state"),
    [
        ({"gateway_personal_key_limits": True}, "no_maximum"),
        ({"gateway_personal_key_limits": False}, "active"),
        ({}, "active"),
        (None, "limits_unknown"),
    ],
    ids=["enforced", "not enforced", "not reported", "unread"],
)
def test_show_a_delegation_without_limits_by_whether_the_install_enforces_them(
    cloud, capsys: pytest.CaptureFixture[str], identity: dict[str, object] | None, state: str
) -> None:
    unlimited = _without_limits(_grant(2))
    me = (
        httpx.Response(503, json={"detail": "down"})
        if identity is None
        else httpx.Response(200, json={**_IDENTITY, **identity})
    )
    cloud({**_members([_DEVELOPER]), ("GET", _DELEGATION): _held(unlimited), ("GET", _ME): me})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)

    assert (code, output["result"]["state"]) == (0, state)


def test_limits_answered_as_null_are_no_limits(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    grant = _grant(2, **{_MAXIMUM: None, _ACTIVE: None})
    delegation = _Delegation(grant)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(["show", "--user", "user_2", "--json"], capsys)
    assert (code, output["result"]["state"]) == (0, "no_maximum")
    assert _MAXIMUM not in output["result"]["delegation"]

    code, _, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "2"], capsys)
    assert code == 0
    (put,) = delegation.puts
    assert _MAXIMUM not in put
    assert _ACTIVE not in put


@pytest.mark.parametrize(
    "me", [_limits_off(), httpx.Response(200, json=_IDENTITY)], ids=["off", "absent"]
)
def test_a_grant_with_limits_where_the_install_does_not_keep_them_is_refused_here(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, me: httpx.Response
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): me})

    code, output, _ = _run(_grant_args(_policy_file(tmp_path)), capsys)

    assert code == 2
    error = output["error"]
    assert error["category"] == "delegation_limits_not_kept"
    assert "doesn't keep delegation limits" in error["message"]
    assert "Grant it without both limits" in error["message"]
    # Refused here, before any PUT, as Cloud would refuse it.
    assert delegation.puts == []


def test_a_grant_with_limits_goes_ahead_without_reading_enforcement(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _ME): httpx.Response(503, json={"detail": "down"}),
        }
    )

    code, _, _ = _run(_grant_args(_policy_file(tmp_path)), capsys)

    assert code == 0
    assert len(delegation.puts) == 1


def test_a_grant_without_limits_on_an_install_that_enforces_them_is_refused_here(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, err = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 2
    assert output["error"]["category"] == "delegation_limits_required"
    assert "max_active_keys" in output["error"]["message"]
    assert delegation.puts == []
    assert "doesn't enforce" not in err


def test_a_grant_without_limits_when_enforcement_cannot_be_read_is_refused_here(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud(
        {
            **_members([_DEVELOPER]),
            **delegation.routes(),
            ("GET", _ME): httpx.Response(503, json={"detail": "down"}),
        }
    )

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 2
    assert output["error"]["category"] == "delegation_limits_unknown"
    assert "run the command again" in output["error"]["message"]
    assert delegation.puts == []


def test_a_grant_without_limits_whose_sign_in_ended_says_to_sign_in(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None)
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): _ended_sign_in})

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 2
    assert output["error"]["category"] == "login_expired"
    assert delegation.puts == []


@pytest.mark.parametrize(
    ("me", "install"),
    [
        (_limits_off(), "this install doesn't enforce personal-key limits"),
        (httpx.Response(200, json=_IDENTITY), "this Cayu Cloud doesn't report personal-key limits"),
    ],
    ids=["off", "absent"],
)
def test_a_grant_without_either_limit_warns_and_sends_neither(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path, me: httpx.Response, install: str
) -> None:
    delegation = _Delegation(None, after=_without_limits(_grant(1)))
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): me})

    code, output, err = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 0
    (put,) = delegation.puts
    assert _MAXIMUM not in put
    assert _ACTIVE not in put
    assert "no admin limit on its keys" in err
    (warning,) = output["result"]["warnings"]
    assert warning.startswith(install)
    assert "Agent and Organization caps" in warning
    assert f"cayu cloud: {warning}" in err
    # The install doesn't enforce limits, so the delegation is in force without them.
    assert (output["result"]["verified"], output["result"]["state"]) == (True, "active")


def test_a_grant_leaving_out_limits_the_delegation_holds_is_a_difference(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A newer revision with limits; the grant, without them, conflicts and names them.
    delegation = _Delegation(_grant(2))
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): _limits_off()})

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path), 1), capsys)

    assert code == 2
    assert output["error"]["category"] == "delegation_conflict"
    assert set(output["error"]["differences"]) >= {_MAXIMUM, _ACTIVE}


def test_a_read_back_keeping_limits_the_grant_left_out_is_not_verified(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    delegation = _Delegation(None, after=_grant(1))
    cloud({**_members([_DEVELOPER]), **delegation.routes(), ("GET", _ME): _limits_off()})

    code, output, _ = _run(_grant_args(_unlimited_policy(tmp_path)), capsys)

    assert code == 2
    assert output["error"]["category"] == "delegation_changed"


def test_a_revoke_sends_no_limits(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    delegation = _Delegation(_grant(3))
    fake = cloud({**_members([_DEVELOPER]), **delegation.routes()})

    code, output, _ = _run(["revoke", "--user", "user_2", "--expected-revision", "3"], capsys)

    assert code == 0, output
    # Cloud keeps no limits on a delegation turned off; its other restrictions stay.
    (put,) = delegation.puts
    assert (put["enabled"], _MAXIMUM in put, _ACTIVE in put) == (False, False, False)
    assert put["allowed_models"] == _POLICY["allowed_models"]
    assert output["result"]["verified"] is True
    assert _ME not in [r.url.path for r in fake.requests]
