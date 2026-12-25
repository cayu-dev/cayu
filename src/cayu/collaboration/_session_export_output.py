"""Exported output: its one size limit, canonical bytes and secret check.

Output may exceed a contract envelope, so it is checked here as itself. A record then
carries it inline when it fits the record, or names it by digest and length.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from cayu._validation import DurableValueError
from cayu.collaboration._contracts import (
    MAX_EXCHANGED_TEXT_BYTES,
    CollaborationContractError,
    admit_input,
    admitted_canonical_bytes,
)
from cayu.vaults.redaction import SecretRedactor

#: What 128 KiB of text can take as JSON: escaping turns one control byte into six.
MAX_ENCODED_OUTPUT_BYTES = 6 * MAX_EXCHANGED_TEXT_BYTES + 1024


class OutputTooLarge(ValueError):
    def __init__(self) -> None:
        super().__init__("Exported output exceeds its size limit.")


def output_bytes(value: object) -> bytes:
    """Canonical bytes, bounded; the output commitment is their SHA-256."""
    return admitted_canonical_bytes(
        admit_input(value, max_bytes=MAX_ENCODED_OUTPUT_BYTES),
        "session export",
        max_bytes=MAX_ENCODED_OUTPUT_BYTES,
    )


def output_commitment(canonical: bytes) -> str:
    return sha256(canonical).hexdigest()


def prepare_output(value: object, *, redactor: SecretRedactor) -> dict[str, Any] | None:
    """Return detached output within the limit; None when it is not an object.

    A plain ``{"text": ...}`` is measured by its text, as a reader receives it. Any
    other output is measured by its canonical JSON.
    """
    try:
        admitted = admit_input(value, max_bytes=MAX_ENCODED_OUTPUT_BYTES)
        canonical = admitted_canonical_bytes(
            admitted, "session export", max_bytes=MAX_ENCODED_OUTPUT_BYTES
        )
    except DurableValueError as error:
        # Keep positive size evidence distinct from malformed values.
        if error.code != "json_value_too_large":
            raise
        raise OutputTooLarge() from None
    plain = admitted.plain
    if type(plain) is not dict:
        return None
    text = plain.get("text") if plain.keys() == {"text"} else None
    size = len(text.encode("utf-8")) if type(text) is str else len(canonical)
    if size > MAX_EXCHANGED_TEXT_BYTES:
        raise OutputTooLarge()
    # Escaping can hide a secret that a reader of the string would see, and only the
    # whole document shows one that spans two strings.
    for item in (*admitted.strings, canonical.decode()):
        if redactor.redact_text(item) != item:
            raise CollaborationContractError("Exported output contains a workload secret.")
    # Canonical JSON writes 1.0 as 1. Return what readers will decode, so a validator
    # approves exactly that.
    return json.loads(canonical)
