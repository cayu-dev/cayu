"""Doctor worker entries whose module is slow to import in a spawned child.

A spawned child imports the module that defines its entry before the entry
runs. Importing this module sleeps for `DOCTOR_TEST_IMPORT_SECONDS`, which a
test sets before it starts the worker, so the child stands in for a worker
whose interpreter start and import are slow. The variable is unset when the
test module imports this one, so the test process does not sleep.
"""

from __future__ import annotations

import os
import time

IMPORT_SECONDS_VARIABLE = "DOCTOR_TEST_IMPORT_SECONDS"
CHECK_SECONDS_VARIABLE = "DOCTOR_TEST_CHECK_SECONDS"

time.sleep(float(os.environ.get(IMPORT_SECONDS_VARIABLE, "0")))


def _send_payload_after_checks(
    connection,
    payload: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    """Run checks for `DOCTOR_TEST_CHECK_SECONDS`, then send the report.

    The test passes the serialized report in the target's place, so this
    module needs no report models.
    """

    time.sleep(float(os.environ[CHECK_SECONDS_VARIABLE]))
    assert payload is not None
    connection.send_bytes(payload.encode("utf-8"))
    connection.close()


def _hang_in_checks(
    _connection,
    _target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    time.sleep(3600)
