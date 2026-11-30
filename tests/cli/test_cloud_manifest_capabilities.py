from __future__ import annotations

import pytest

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_project import CloudProjectManifest

_BEFORE = """
schema_version = 2
application = "example-agent"
name = "Example Agent"
version = "1.0.0"
entrypoint = "python -m agent"
"""
_AFTER = """
cpu_millis = 1000
memory_mb = 2048
timeout_seconds = 900
environment = "python"
compatibility = "cayu>=0.1"
policy_version = "v1"

[worker]
command = "python -m agent"
"""


def _manifest(capabilities: str | None) -> str:
    line = "" if capabilities is None else f"capabilities = {capabilities}\n"
    return _BEFORE + line + _AFTER


def test_an_agent_that_declares_no_capability_deploys_with_an_empty_list():
    manifest = CloudProjectManifest.loads(_manifest("[]"))

    assert manifest.capabilities == ()
    payload = manifest.deployment_payload(
        repository="https://github.com/example/app.git", revision="a" * 40
    )
    assert payload["manifest"]["capabilities"] == []


def test_declared_capabilities_reach_the_deployment_payload_unchanged():
    manifest = CloudProjectManifest.loads(_manifest('["model.generate", "domains.resolve"]'))

    payload = manifest.deployment_payload(
        repository="https://github.com/example/app.git", revision="a" * 40
    )
    assert payload["manifest"]["capabilities"] == ["model.generate", "domains.resolve"]


def test_a_manifest_without_the_capabilities_field_is_refused():
    with pytest.raises(CloudApiError) as raised:
        CloudProjectManifest.loads(_manifest(None))

    assert raised.value.category == "manifest_invalid"
    assert "missing a required field" in str(raised.value)


@pytest.mark.parametrize("value", ['""', '"model.generate"', "{}", "1"])
def test_capabilities_that_are_not_an_array_are_refused(value: str):
    with pytest.raises(CloudApiError) as raised:
        CloudProjectManifest.loads(_manifest(value))

    assert raised.value.category == "manifest_invalid"


@pytest.mark.parametrize(
    "value",
    ['["model.generate", "model.generate"]', '["Model"]', '[""]', "[1]"],
)
def test_invalid_capability_entries_are_still_refused(value: str):
    with pytest.raises(CloudApiError) as raised:
        CloudProjectManifest.loads(_manifest(value))

    assert raised.value.category == "manifest_invalid"
    assert str(raised.value) == "Manifest capabilities are invalid."
