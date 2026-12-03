"""Process logging for the long-running commands, `cayu serve` and `cayu worker`."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

LOG_LEVEL_ENV = "LOG_LEVEL"
# Python's own default is WARNING, which drops the progress an application logs at INFO.
DEFAULT_LOG_LEVEL = logging.INFO
# httpx logs every request at INFO with its whole URL, query string included. Those lines
# stay out unless the level asked for is below INFO.
_PER_REQUEST_LOGGERS = ("httpx",)


def configure_process_logging(environment: Mapping[str, str] | None = None) -> None:
    """Send the process's log records to stderr at the level `LOG_LEVEL` names (INFO if unset).

    An application logs through `logging.getLogger(__name__)` and leaves setup to the command
    that runs it. This is `logging.basicConfig`, so a process whose root logger already has
    handlers is left as it is. `LOG_LEVEL` takes a level name in any case (`debug`,
    `info`, `warning`, `error`, `critical`, or `trace` for Cayu's streaming events); a value
    that isn't one is reported and INFO is used.
    """

    # Importing it registers the TRACE level name.
    import cayu.observability.logging  # noqa: F401

    raw = (os.environ if environment is None else environment).get(LOG_LEVEL_ENV, "").strip()
    level = logging.getLevelNamesMapping().get(raw.upper()) if raw else DEFAULT_LOG_LEVEL
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(level=DEFAULT_LOG_LEVEL if level is None else level)
    if level is None:
        logging.getLogger(__name__).warning(
            "%s=%r isn't a log level (debug, info, warning, error or critical); using info.",
            LOG_LEVEL_ENV,
            raw,
        )
        level = DEFAULT_LOG_LEVEL
    if level >= logging.INFO:
        for name in _PER_REQUEST_LOGGERS:
            logger = logging.getLogger(name)
            if logger.level == logging.NOTSET:
                logger.setLevel(logging.WARNING)
