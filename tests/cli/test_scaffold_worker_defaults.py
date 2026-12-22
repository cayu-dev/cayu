"""Generated services leave room for agent work, and say where to change it."""

from __future__ import annotations

import ast

from cayu.cli.scaffold import project_files


def _keyword(source: str, function: str, keyword: str) -> ast.expr:
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == function
        ):
            for item in node.keywords:
                if item.arg == keyword:
                    return item.value
    raise AssertionError(f"{function}({keyword}=...) not found")


def test_the_generated_service_gives_an_operation_an_hour() -> None:
    service = project_files("svc", preset="service")["service.py"]
    value = _keyword(service, "create_agent_service", "execution_timeout_s")
    assert isinstance(value, ast.Constant) and value.value == 3600
    # The author sees why the figure is what it is, and how to change it.
    assert "Raise it for longer jobs" in service
