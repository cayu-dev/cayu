"""Checks an application adds to the structured-output repair loop.

A JSON Schema can't say everything an answer must satisfy, such as "every number in the
prose appears in the cited table". An application registers a check under a name
(``CayuApp.register_structured_output_check``) and a ``StructuredOutputSpec`` names it.
The spec is stored with the session, so it holds the name, not the function: a session
that resumes in another process finds the same check there, or is refused before it runs.
"""

from __future__ import annotations

import inspect
import logging
import traceback
from collections.abc import Awaitable, Callable
from typing import Any

from cayu._validation import (
    copy_durable_json_value,
    require_durable_clean_nonblank,
    require_durable_text,
)
from cayu.context.structured_output import (
    StructuredOutputError,
    StructuredOutputSpec,
    StructuredOutputValidation,
)
from cayu.vaults.redaction import SecretRedactor

logger = logging.getLogger(__name__)

StructuredOutputCheck = Callable[[Any], "str | None | Awaitable[str | None]"]
"""Takes the schema-valid output; returns why it is refused, or ``None`` to accept it."""


class StructuredOutputCheckError(RuntimeError):
    """A run ended because its check raised, or returned something other than text or None."""


class StructuredOutputChecks:
    """One application's registered checks, by name."""

    def __init__(self, redactor: SecretRedactor) -> None:
        self._checks: dict[str, StructuredOutputCheck] = {}
        self._redactor = redactor

    def register(self, name: str, check: StructuredOutputCheck) -> None:
        name = require_durable_clean_nonblank(name, "name")
        if not callable(check):
            raise TypeError("A structured output check must be callable.")
        if name in self._checks:
            raise ValueError(f"Structured output check already registered: {name}")
        self._checks[name] = check

    def require(self, spec: StructuredOutputSpec | None) -> None:
        """Refuse a spec whose check this process doesn't have, before its run starts."""

        if spec is not None and spec.check is not None and spec.check not in self._checks:
            raise ValueError(
                f"Structured output check is not registered: {spec.check}. Register it with "
                "CayuApp.register_structured_output_check in every process that runs or "
                "resumes this session."
            )

    async def apply(
        self, spec: StructuredOutputSpec, validation: StructuredOutputValidation
    ) -> StructuredOutputValidation:
        """``validation``, or the check's verdict on an output the schema accepts.

        A check that breaks is a verdict too, one the model can't repair. It is never
        raised: the answer is already paid for, and recording the verdict with it lets
        the live run, recovery and interruption settle it as they settle any refusal.
        """

        if spec.check is None or not validation.valid:
            return validation
        check = self._checks.get(spec.check)
        if check is None:
            # Runs and resumes are refused earlier (`require`). An interruption gets here.
            return _refused(
                f"Structured output check {spec.check} is not registered in this process.",
                repairable=False,
            )
        try:
            # A copy: the check judges the output and can't change what is recorded.
            refusal = check(copy_durable_json_value(validation.output, "output"))
            if inspect.isawaitable(refusal):
                refusal = await refusal
            if refusal is None:
                return validation
            if type(refusal) is not str or not refusal.strip():
                raise TypeError("A structured output check returns refusal text or None.")
            return _refused(require_durable_text(refusal, "refusal"), repairable=True)
        except Exception as exc:
            logger.error(
                "Structured output check %s failed:\n%s",
                spec.check,
                self._redactor.diagnostic_mask()("".join(traceback.format_exception(exc))),
            )
            return _refused(
                f"Structured output check {spec.check} failed ({type(exc).__name__}).",
                repairable=False,
            )


def _refused(message: str, *, repairable: bool) -> StructuredOutputValidation:
    return StructuredOutputValidation(
        valid=False,
        errors=[StructuredOutputError(path="$", message=message, schema_path="$")],
        repairable=repairable,
    )
