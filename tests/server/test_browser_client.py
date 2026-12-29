from __future__ import annotations

# ruff: noqa: E402
import re
import shutil
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cayu.applications import CayuApp
from cayu.server import (
    AuthenticatedAccess,
    BasicAuth,
    OpenAccess,
    ServerApiConfig,
    ServerConfig,
    create_server,
    mount_cayu,
)
from cayu.server.contracts import (
    BROWSER_CLIENT_GUIDE_TOPIC,
    BROWSER_CLIENT_VERSION,
    SERVER_CONTRACT_VERSION,
)

_CLIENT_DIR = Path(__file__).resolve().parents[2] / "src" / "cayu" / "server" / "browser_client"


def _exported_constant(source: str, name: str) -> str:
    # Matches `export const NAME = "1"` in the module and `export declare const NAME: "1"`
    # in the declarations.
    match = re.search(rf'^export (?:declare )?const {name}(?:: | = )"([^"]*)"', source, re.M)
    assert match is not None, name
    return match.group(1)


def test_mount_cayu_serves_the_browser_client_and_its_types() -> None:
    server = FastAPI()
    mount_cayu(server, CayuApp(), access=OpenAccess())
    client = TestClient(server)

    module = client.get("/cayu/client.js")
    assert module.status_code == 200
    assert module.headers["content-type"] == "text/javascript; charset=utf-8"
    assert module.headers["cache-control"] == "no-cache"
    assert module.headers["x-content-type-options"] == "nosniff"
    assert module.content == (_CLIENT_DIR / "client.js").read_bytes()
    assert "export async function connect" in module.text

    types = client.get("/cayu/client.d.ts")
    assert types.status_code == 200
    assert types.headers["content-type"] == "application/typescript; charset=utf-8"
    assert types.content == (_CLIENT_DIR / "client.d.ts").read_bytes()

    revalidated = client.get("/cayu/client.js", headers={"If-None-Match": module.headers["etag"]})
    assert revalidated.status_code == 304
    assert revalidated.content == b""

    head = client.head("/cayu/client.js")
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(module.content))

    assert client.get("/cayu/", follow_redirects=False).status_code == 200
    assert "/cayu/client.js" not in client.get("/openapi.json").json()["paths"]


def test_contract_advertises_the_browser_client() -> None:
    server = FastAPI()
    mount_cayu(server, CayuApp(), path="/ops", dashboard=False, access=OpenAccess())
    client = TestClient(server)

    contract = client.get("/ops/api/contract").json()
    assert contract["client"] == {
        "module_url": "/ops/client.js",
        "types_url": "/ops/client.d.ts",
        "version": BROWSER_CLIENT_VERSION,
        "guide_topic": BROWSER_CLIENT_GUIDE_TOPIC,
    }
    assert BROWSER_CLIENT_GUIDE_TOPIC == "app-ui"
    assert client.get("/ops/client.js").status_code == 200


def test_browser_client_is_behind_the_mount_access_dependency() -> None:
    server = FastAPI()
    mount_cayu(
        server,
        CayuApp(),
        access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="secret-password")
        ),
    )
    client = TestClient(server)

    assert client.get("/cayu/client.js").status_code == 401
    assert client.get("/cayu/client.d.ts").status_code == 401
    accepted = client.get("/cayu/client.js", auth=("operator", "secret-password"))
    assert accepted.status_code == 200


def test_create_server_serves_the_client_next_to_its_api() -> None:
    default = TestClient(create_server(CayuApp(), config=ServerConfig.local_development()))
    assert default.get("/api/contract").json()["client"]["module_url"] == "/client.js"
    assert default.get("/client.js").status_code == 200
    assert default.get("/cayu/", follow_redirects=False).status_code == 200

    nested = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.local_development(api=ServerApiConfig(path="/cayu/api")),
        )
    )
    assert nested.get("/cayu/api/contract").json()["client"]["types_url"] == "/cayu/client.d.ts"
    assert nested.get("/cayu/client.js").status_code == 200

    # The module finds the API at ./api, so another API layout does not serve it.
    other = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.local_development(api=ServerApiConfig(path="/v1")),
        )
    )
    advertised = other.get("/v1/contract").json()["client"]
    assert advertised["module_url"] is None
    assert advertised["types_url"] is None
    assert other.get("/client.js").status_code == 404


@pytest.mark.parametrize("entrance", ["server", "mount"])
def test_browser_client_is_versioned_with_the_server_contract(entrance: str, tmp_path) -> None:
    if entrance == "server":
        app = create_server(CayuApp(), config=ServerConfig.local_development())
        prefix = ""
    else:
        app = FastAPI()
        mount_cayu(app, CayuApp(), path="/ops", access=OpenAccess())
        prefix = "/ops"
    client = TestClient(app)
    contract = client.get(f"{prefix}/api/contract").json()
    module_response = client.get(contract["client"]["module_url"])
    types_response = client.get(contract["client"]["types_url"])
    assert module_response.status_code == types_response.status_code == 200
    module, types = module_response.text, types_response.text

    assert (
        _exported_constant(module, "CONTRACT_VERSION")
        == contract["contract_version"]
        == SERVER_CONTRACT_VERSION
    ), "Update CONTRACT_VERSION in served client.js with the server contract version."
    assert (
        _exported_constant(module, "CLIENT_VERSION")
        == contract["client"]["version"]
        == BROWSER_CLIENT_VERSION
    )
    assert _exported_constant(types, "CLIENT_VERSION") == BROWSER_CLIENT_VERSION
    assert "eval_suite_views" in contract["capabilities"]["surfaces"]
    display = contract["capabilities"]["surfaces"]["tool_display"]
    assert display["read"]["enabled"] is True
    assert display["mutate"]["enabled"] is False
    assert "cayu guide app-ui" in module


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Executed in the Node-enabled dashboard lane"
)
@pytest.mark.parametrize("entrance", ["server", "mount"])
def test_served_browser_client_connects_to_real_contract(entrance, tmp_path):
    if entrance == "server":
        app = create_server(CayuApp(), config=ServerConfig.local_development())
        prefix = ""
    else:
        app = FastAPI()
        mount_cayu(app, CayuApp(), path="/ops", access=OpenAccess())
        prefix = "/ops"
    client = TestClient(app)
    contract = client.get(f"{prefix}/api/contract").json()
    module = client.get(contract["client"]["module_url"]).text
    # Execute the served module, not a copied constant, against the real contract.
    import json
    import subprocess

    node = shutil.which("node")
    assert node is not None, "Node is required to exercise the shipped browser client."
    module_path = tmp_path / "client.mjs"
    module_path.write_text(module)
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps(contract))
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            """
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {connect, CONTRACT_VERSION} = await import(pathToFileURL(process.argv[1]));
const contract = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const options = {apiBaseUrl:'http://localhost/api', fetch:async()=>new Response(JSON.stringify(contract), {headers:{'content-type':'application/json'}})};
const connected = await connect(options);
if (CONTRACT_VERSION !== connected.contract.contract_version || CONTRACT_VERSION !== connected.contract.versioning.contract_version || !Object.hasOwn(connected.contract.capabilities.surfaces, 'eval_suite_views')) {
  throw new Error('Shipped client must connect to the eval-read contract');
}
if (connected.contract.capabilities.surfaces.session_trace?.read?.enabled !== true || connected.contract.capabilities.surfaces.session_trace?.mutate?.enabled !== false) {
  throw new Error('Shipped client must retain the read-only trace capability');
}
if (connected.contract.capabilities.surfaces.tool_display?.read?.enabled !== true || connected.contract.capabilities.surfaces.tool_display?.mutate?.enabled !== false) {
  throw new Error('Shipped client must retain the read-only tool display capability');
}
if (connected.contract.capabilities.surfaces.session_followups?.mutate?.enabled !== true) {
  throw new Error('Shipped client must retain the follow-up capability');
}
contract.contract_version = String(Number(CONTRACT_VERSION) + 1);
let rejected = false;
try { await connect(options); } catch (error) { rejected = error.kind === 'contract'; }
if (!rejected) throw new Error('Mismatched server must be rejected');
""",
            str(module_path),
            str(contract_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_WATCH_RECORDED_INBOX = """
import {readFileSync} from 'node:fs';
import {mock} from 'node:test';
import {pathToFileURL} from 'node:url';
const {connect} = await import(pathToFileURL(process.argv[1]));
const {contract, reads} = JSON.parse(readFileSync(process.argv[2], 'utf8'));
mock.timers.enable({apis: ['setTimeout', 'Date'], now: 1_000_000});
const answer = (body) => new Response(JSON.stringify(body), {headers: {'content-type': 'application/json'}});
let read = -1, page = 0;
const client = await connect({apiBaseUrl: 'http://localhost/api', fetch: async (input) => {
  const url = new URL(String(input));
  if (url.pathname.endsWith('/contract')) return answer(contract);
  if (url.searchParams.has('cursor')) page += 1;
  else { read += 1; page = 0; }
  return answer(reads[read][page]);
}});
const reported = [];
const stop = client.watchInbox({onChange: () => {
  reported.push(read);
}, onError: (error) => { throw error; }});
const settle = async () => { for (let i = 0; i < 30; i += 1) await new Promise((done) => setImmediate(done)); };
await settle();
while (read < reads.length - 1) { mock.timers.tick(15_000); await settle(); }
stop();
console.log(JSON.stringify(reported));
"""


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Executed in the Node-enabled dashboard lane"
)
def test_watch_inbox_reports_what_changed_in_real_answers_and_nothing_else(
    tmp_path, monkeypatch
) -> None:
    """Every kind of item read several times, and an open notice raised with other values."""

    import json
    import subprocess
    from datetime import UTC, datetime, timedelta

    from tests.server.test_server_inbox import _app, _as, _authenticate, _pause, _portal

    from cayu import Message, RunRequest
    from cayu.deadlines import ExecutionDeadline
    from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.notices import InMemoryNoticeStore, NoticeQuestion
    from cayu.storage import InMemoryKnowledgeStore

    scope = KnowledgeAccessScope.privileged()
    proposal = KnowledgeEntry(
        id="proposal", title="Ship on Fridays", text="No.", status=KnowledgeStatus.PENDING
    )
    app = _app(
        notice_store=InMemoryNoticeStore(),
        knowledge_store=InMemoryKnowledgeStore([proposal], access_scope=scope),
        knowledge_access_scope=scope,
        expires_in_seconds=3600,
    )
    server = create_server(app, config=ServerConfig.protected(_authenticate))
    reads: list[list[dict]] = []
    expected: list[int] = []

    with TestClient(server) as client:

        def read(times: int, *, changed: bool) -> None:
            if changed:
                expected.append(len(reads))
            for _ in range(times):
                pages, cursor = [], None
                while not pages or cursor is not None:
                    answer = client.get(
                        "/api/inbox",
                        params={} if cursor is None else {"cursor": cursor},
                        headers=_as("signer"),
                    )
                    assert answer.status_code == 200, answer.text
                    pages.append(answer.json())
                    cursor = pages[-1]["next_cursor"]
                reads.append(pages)

        def raise_notice(key="nightly-scan", **values) -> None:
            async def run() -> None:
                await app.raise_notice(key, **values)

            _portal(client).call(run)

        async def run_with_a_deadline() -> None:
            async for _event in app.run(
                RunRequest(
                    agent_name="approver",
                    session_id="timed-session",
                    messages=[Message.text("user", "go")],
                    execution_deadline=ExecutionDeadline.after(3600),
                )
            ):
                pass

        contract = client.get("/api/contract", headers=_as("signer")).json()
        _portal(client).call(run_with_a_deadline)
        _pause(client, app, "question-session", "asker")
        _pause(client, app, "approval-session", "approver")
        values = {"title": "The nightly scan failed", "text": "Disk full."}
        raise_notice(**values)
        answer_by = datetime.now(UTC) + timedelta(hours=1)
        raise_notice("go-on", title="Go on?", question=NoticeQuestion(answer_by=answer_by))
        read(4, changed=True)
        kinds = {item["kind"] for page in reads[0] for item in page["items"]}
        assert kinds == {"question", "approval", "knowledge", "notice"}

        for change in (
            {"text": "Disk full on two hosts."},
            {"severity": "error"},
            {"role": "analyst"},
            {"link": "https://example.com/runs/2"},
            {"fields": {"hosts": 2}},
            {"title": "The nightly scan failed twice"},
        ):
            values |= change
            raise_notice(**values)
            read(2, changed=True)
        # Raised again with the same values: nothing to report.
        raise_notice(**values)
        read(2, changed=False)

        # Time passes and nothing is written: the approval can only be denied from now on.
        class Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(hours=2)

        def decisions(pages: list[dict]) -> list[str]:
            [found] = [
                item["decisions"]
                for page in pages
                for item in page["items"]
                if item["session_id"] == "timed-session"
            ]
            return found

        monkeypatch.setattr("cayu.deadlines.datetime", Later)
        read(2, changed=True)
        assert "approve" in decisions(reads[0]) and decisions(reads[-1]) == ["deny"]

        def notices(pages: list[dict]) -> dict[str, str]:
            shown = [i for page in pages for i in page["items"] if i["kind"] == "notice"]
            return {item["notice"]["key"]: item["id"] for item in shown}

        # And the question's time is up, so nobody can answer it any more.
        monkeypatch.setattr("cayu.notices._now", lambda: answer_by)
        read(2, changed=True)
        assert set(notices(reads[-3])) == {"go-on", "nightly-scan"}
        assert set(notices(reads[-1])) == {"nightly-scan"}
        assert len({notices(pages)["nightly-scan"] for pages in reads}) == 1

    module_path = tmp_path / "client.mjs"
    module_path.write_bytes((_CLIENT_DIR / "client.js").read_bytes())
    recorded = tmp_path / "recorded.json"
    recorded.write_text(json.dumps({"contract": contract, "reads": reads}))
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "--input-type=module", "-e", _WATCH_RECORDED_INBOX, module_path, recorded],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == expected


def test_app_ui_guide_serving_route_serves_client_js_without_mounting_cayu() -> None:
    guide = (
        Path(__file__).resolve().parents[2] / "src" / "cayu" / "guides" / "app-ui.md"
    ).read_text(encoding="utf-8")
    section = guide.split("## Follow live sessions with client.js", 1)[1].split("\n## ", 1)[0]
    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert match is not None
    namespace: dict[str, object] = {}
    exec(compile(match.group(1), "app-ui.md", "exec"), namespace)
    app = namespace["app"]
    assert isinstance(app, FastAPI)

    client = TestClient(app)
    response = client.get("/client.js")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")
    assert response.content == (_CLIENT_DIR / "client.js").read_bytes()
    assert "export function watchJson" in response.text
    assert client.get("/api/contract").status_code == 404
    assert client.get("/cayu/api/contract").status_code == 404
