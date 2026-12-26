"""Read one stored record once per transaction.

A collaboration transaction holds its owner's lock, so a row it has read can only
change through its own ``put`` or ``delete``, and both forget the row here. The
kept records belong to one repository object and end with its transaction: every
transaction reads and checks its records from storage itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar, cast

from cayu.collaboration._contracts import ContractValue
from cayu.collaboration._preparation import (
    _prepare_contract,
    checked_contract_bytes,
    prepare_contract,
)

if TYPE_CHECKING:
    from cayu.collaboration.base import Key, Table, _Repository
    from cayu.vaults.redaction import SecretRedactor

ValueT = TypeVar("ValueT", bound=ContractValue)


class TransactionReads:
    """The checked records of one open transaction, each with its canonical bytes."""

    def __init__(self) -> None:
        self._rows: dict[tuple[Table, Key], dict[tuple[Any, int], tuple[Any, Any, bytes]]] = {}

    def forget(self, table: Table, key: Key) -> None:
        self._rows.pop((table, key), None)

    def keep(
        self,
        table: Table,
        key: Key,
        value: ContractValue,
        encoded: bytes,
        redactor: SecretRedactor,
    ) -> None:
        """Keep a value that the caller just prepared from this transaction's row."""
        kept = self._rows.setdefault((table, key), {})
        kept[type(value), id(redactor)] = (redactor, value, encoded)

    def find(
        self, schema: type[ValueT], table: Table, key: Key, redactor: SecretRedactor
    ) -> ValueT | None:
        """Return the row checked for exactly this schema and redactor, if unchanged.

        Frozen contracts can still be changed through ``object.__setattr__``. The
        content must therefore still encode to the bytes that were checked.
        """
        found = self._rows.get((table, key), {}).get((schema, id(redactor)))
        if found is None:
            return None
        _redactor, value, encoded = found
        try:
            if checked_contract_bytes(value) == encoded:
                return cast("ValueT", value)
        except (ValueError, TypeError, AttributeError):
            pass
        self.forget(table, key)
        return None


async def find_record(
    tx: _Repository,
    schema: type[ValueT],
    table: Table,
    key: Key,
    *,
    redactor: SecretRedactor,
) -> ValueT | None:
    """Read and check one row, or return the row this transaction already checked."""
    kept = tx.reads.find(schema, table, key, redactor)
    if kept is not None:
        return kept
    raw = await tx.get(table, key)
    if raw is None:
        return None
    value, encoded = _prepare_contract(schema, raw, redactor=redactor)
    tx.reads.keep(table, key, value, encoded, redactor)
    return value


async def read_record(
    tx: _Repository,
    schema: type[ValueT],
    table: Table,
    key: Key,
    *,
    redactor: SecretRedactor,
) -> ValueT:
    """``find_record`` for a row that must exist; a missing one is refused as invalid."""
    value = await find_record(tx, schema, table, key, redactor=redactor)
    return prepare_contract(schema, None, redactor=redactor) if value is None else value
