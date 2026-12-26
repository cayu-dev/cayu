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
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class StructuredOutputCheckContext:
    """The run a check judges for, given to a check registered ``with_context=True``.

    ``labels`` and ``argument`` are copies made for one call: changing them changes nothing.
    """

    session_id: str
    labels: dict[str, str]
    argument: Any
    """The spec's ``check_argument``, or ``None``. Whoever sent the request wrote it."""


StructuredOutputContextCheck = Callable[
    [Any, StructuredOutputCheckContext], "str | None | Awaitable[str | None]"
]
"""A check registered ``with_context=True``: takes the output and the run's context."""


class StructuredOutputCheckError(RuntimeError):
    """A run ended because its check raised, or returned something other than text or None."""


class StructuredOutputChecks:
    """One application's registered checks, by name."""

    def __init__(self, redactor: SecretRedactor) -> None:
        # Each check, and whether it was registered to take the context.
        self._checks: dict[str, tuple[Callable[..., Any], bool]] = {}
        self._redactor = redactor

    def register(
        self,
        name: str,
        check: StructuredOutputCheck | StructuredOutputContextCheck,
        *,
        with_context: bool = False,
    ) -> None:
        name = require_durable_clean_nonblank(name, "name")
        if not callable(check):
            raise TypeError("A structured output check must be callable.")
        if type(with_context) is not bool:
            raise TypeError("with_context must be a bool.")
        if name in self._checks:
            raise ValueError(f"Structured output check already registered: {name}")
        self._checks[name] = (check, with_context)

    def require(self, spec: StructuredOutputSpec | None) -> None:
        """Refuse a spec whose check this process can't apply, before its run starts."""

        if spec is None or spec.check is None:
            return
        if spec.check not in self._checks:
            raise ValueError(
                f"Structured output check is not registered: {spec.check}. Register it with "
                "CayuApp.register_structured_output_check in every process that runs or "
                "resumes this session."
            )
        if spec.check_argument is not None and not self._checks[spec.check][1]:
            raise ValueError(
                f"Structured output check {spec.check} takes only the output, so it would "
                "ignore this spec's check_argument. Register it with with_context=True."
            )

    async def apply(
        self,
        spec: StructuredOutputSpec,
        validation: StructuredOutputValidation,
        *,
        session_id: str,
        labels: Mapping[str, str],
    ) -> StructuredOutputValidation:
        """``validation``, or the check's verdict on an output the schema accepts.

        A check that breaks is a verdict too, one the model can't repair. It is never
        raised: the answer is already paid for, and recording the verdict with it lets
        the live run, recovery and interruption settle it as they settle any refusal.
        """

        if spec.check is None or not validation.valid:
            return validation
        registered = self._checks.get(spec.check)
        if registered is None:
            # Runs and resumes are refused earlier (`require`). An interruption gets here.
            return _refused(
                f"Structured output check {spec.check} is not registered in this process.",
                repairable=False,
            )
        check, with_context = registered
        if spec.check_argument is not None and not with_context:
            return _refused(
                f"Structured output check {spec.check} is registered without with_context=True "
                "in this process, so it can't read the spec's check_argument.",
                repairable=False,
            )
        try:
            # A copy: the check judges the output and can't change what is recorded.
            arguments = [copy_durable_json_value(validation.output, "output")]
            if with_context:
                arguments.append(
                    StructuredOutputCheckContext(
                        session_id=session_id,
                        labels=dict(labels),
                        argument=copy_durable_json_value(spec.check_argument, "check_argument"),
                    )
                )
            refusal = check(*arguments)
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
