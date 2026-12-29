"""Adapt typed Python functions to the native tool contract."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from typing import Any, Literal, get_type_hints

from pydantic import ConfigDict, TypeAdapter, create_model

from cayu._task_wait import run_thread_to_completion
from cayu._validation import canonical_durable_json_bytes
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec


def tool(
    *,
    effect: ToolEffect | Literal["none", "idempotent", "external"],
    name: str | None = None,
    parallel_safe: bool = False,
) -> Callable[[Callable[..., Any]], Tool]:
    """Register a typed sync or async function as a native tool.

    A ToolContext parameter receives the call context. Other parameters must
    be named and annotated. The return annotation describes the single value
    from which the model text and structured result are derived.
    """

    def build(function: Callable[..., Any]) -> Tool:
        if not inspect.isfunction(function):
            raise TypeError("A typed tool requires a Python function.")
        return _FunctionTool(
            function,
            name=name or function.__name__,
            effect=ToolEffect(effect),
            parallel_safe=parallel_safe,
        )

    return build


def _require_eager_validation(schema: Any) -> None:
    # Iterable fields, even inside nested models or unions, can defer
    # validation until after a tool has already performed external work.
    if isinstance(schema, dict):
        if schema.get("type") == "generator":
            raise TypeError("Tool arguments must validate eagerly. Use a list for an iterable.")
        for key, child in schema.items():
            if not isinstance(schema.get("type"), str) or key not in {
                "metadata",
                "default",
                "serialization",
            }:
                _require_eager_validation(child)
    elif isinstance(schema, (list, tuple)):
        for child in schema:
            _require_eager_validation(child)


class _FunctionTool(Tool):
    def __init__(
        self, function: Callable[..., Any], *, name: str, effect: ToolEffect, parallel_safe: bool
    ) -> None:
        if inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function):
            raise TypeError("A typed tool must return one value.")
        hints = get_type_hints(function, include_extras=True)
        fields: dict[str, Any] = {}
        context: str | None = None
        for parameter in inspect.signature(function).parameters.values():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise TypeError("Tool parameters must accept named arguments.")
            if parameter.name not in hints or parameter.name.startswith("_"):
                raise TypeError("Tool parameters must be public and annotated.")
            annotation = hints[parameter.name]
            if annotation is ToolContext:
                if context is not None:
                    raise TypeError("Only one ToolContext parameter is allowed.")
                context = parameter.name
                continue
            default = ... if parameter.default is parameter.empty else parameter.default
            fields[parameter.name] = (annotation, default)
        if "return" not in hints or hints["return"] in (Any, ToolResult):
            raise TypeError("Declare a return type for the tool value.")
        self._arguments = create_model(
            "Arguments",
            __config__=ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False),
            **fields,
        )
        _require_eager_validation(TypeAdapter(self._arguments).core_schema)
        self._result: TypeAdapter[Any] = TypeAdapter(hints["return"])
        self._context = context
        self._function = function
        self._async = inspect.iscoroutinefunction(function)
        super().__init__(
            ToolSpec(
                name=name,
                description=inspect.getdoc(function) or "",
                effect=effect,
                parallel_safe=parallel_safe,
                input_schema=self._arguments.model_json_schema(),
            )
        )

    def _values(self, args: dict[str, Any]) -> dict[str, Any]:
        raw = canonical_durable_json_bytes(args, "tool arguments")
        values = self._arguments.model_validate_json(raw, strict=True)
        return {key: getattr(values, key) for key in self._arguments.model_fields}

    def _argument_error(self, arguments: dict[str, Any]) -> str | None:
        try:
            self._values(arguments)
        except Exception:
            return "Arguments do not match the tool's declared types."
        return None

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            kwargs = self._values(args)
        except Exception:
            raise ValueError("Invalid typed tool arguments.") from None
        if self._context is not None:
            kwargs[self._context] = ctx
        if self._async:
            value = await self._function(**kwargs)
        else:
            value = await run_thread_to_completion(self._function, **kwargs)
        try:
            if inspect.iscoroutine(value):
                value.close()
                raise TypeError("Unexpected coroutine result.")
            result = self._result.validate_python(value, strict=True)
            data = self._result.dump_python(result, mode="json", warnings="error")
            text = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
            # Existing model instances may have been mutated without validation.
            # Check the exact JSON that will cross the tool boundary as well.
            self._result.validate_json(text, strict=True, by_name=True)
            return ToolResult(
                content=data if isinstance(data, str) else text,
                structured=data if isinstance(data, dict) else {"value": data},
            )
        except Exception:
            # Validation and serialization errors can quote the private result.
            raise ValueError("Could not validate or render the typed tool result.") from None
