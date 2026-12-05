"""Schema-compatibility errors that schema validators raise without loading migrations."""

from __future__ import annotations

import platform
import re
import unicodedata

_TOKENIZER_UNICODE = re.compile(
    r"cayu\.transcript\.tokenizer\.v1\+unicode-([0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})"
)


class SchemaError(RuntimeError):
    """Base class for schema-compatibility failures."""

    __module__ = "cayu.storage.migrations"


def _tokenizer_unicode(identity: object) -> str | None:
    if not isinstance(identity, str):
        return None
    match = _TOKENIZER_UNICODE.fullmatch(identity)
    return None if match is None else match.group(1)


def transcript_tokenizer_mismatch(
    backend: str,
    stored: object,
    *,
    location: str | None = None,
) -> SchemaError:
    """Describe a stored transcript-search tokenizer identity that differs from this runtime's.

    The identity follows the Unicode database of the Python that built the index,
    so the error names both Unicode versions and the running Python. The stored value
    comes from the database and is shown only in Cayu's own form.
    """

    where = "" if location is None else f" in {location}"
    running = (
        f"this process runs Python {platform.python_version()}, whose Unicode database "
        f"is {unicodedata.unidata_version}"
    )
    stored_unicode = _tokenizer_unicode(stored)
    if stored_unicode is None:
        detail = (
            f"The database records an unrecognized tokenizer identity, and {running}. "
            "Use a new database with this runtime"
        )
    else:
        detail = (
            "The database's transcript search index was built by a Python whose Unicode "
            f"database is {stored_unicode}, and {running}. Run Cayu with the Python that "
            "created the database, or use a new database with this one"
        )
    return SchemaError(
        f"{backend} transcript search tokenizer identity conflicts with this runtime{where}. "
        f"{detail}; Cayu does not rebuild the transcript search index in place."
    )
