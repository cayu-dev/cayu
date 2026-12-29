"""Connector restarts preserve tool and approval behavior, including write tools."""

import pytest

from cayu.connectors import email, github, sap, slack, snowflake
from cayu.runtime._execution_profile_admission import _cayu_policy_material


@pytest.mark.parametrize("kit", [email, github, sap, slack, snowflake])
def test_toolkit_identities_survive_reconstruction(kit):
    def identities():
        tools = kit.tools() if kit is sap else kit.tools(include_writes=True)
        result = {tool.name: tool.spec.execution_profile_identity for tool in tools}
        assert result and all(result.values())
        assert len({item.name for item in result.values()}) == len(tools)
        return result

    assert identities() == identities()
    if kit is not sap:
        material = _cayu_policy_material(kit.approval_policy())
        assert material is not None and material == _cayu_policy_material(kit.approval_policy())


def test_toolkit_configuration_changes_its_identity():
    def identity(tools, name):
        return next(tool.execution_profile_identity for tool in tools if tool.name == name)

    comment = identity(github.tools(include_writes=True), "github_comment")
    assert comment != identity(
        github.tools(include_writes=True, plain_comments=False), "github_comment"
    )
    assert comment != identity(
        github.tools(include_writes=True, write_slot="second"), "github_comment"
    )
    query = identity(snowflake.tools(), "snowflake_query")
    assert query != identity(snowflake.tools(role="reader"), "snowflake_query")
    assert query != identity(snowflake.tools(max_rows=12), "snowflake_query")
