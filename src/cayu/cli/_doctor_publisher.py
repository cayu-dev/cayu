"""Entry point of the process `cayu doctor` spawns to write its bundle.

The writer validates the archive before publishing it, so this module imports
the support-bundle report models. It is kept apart from
`cayu.cli._doctor_processes` so the other children do not import them.
"""

from __future__ import annotations

from cayu.cli._doctor_processes import _silence_worker_side_channels
from cayu.cli._output import refuse_database_output
from cayu.support_bundles import write_support_bundle_atomic


def _doctor_publisher_entry(path: str, payload: bytes, temporary_name: str) -> None:
    _silence_worker_side_channels()
    try:
        refuse_database_output(path)
        write_support_bundle_atomic(path, payload, _temporary_name=temporary_name)
    except BaseException:
        raise SystemExit(1) from None
