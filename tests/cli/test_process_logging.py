from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from cayu.cli._process_logging import configure_process_logging


@contextmanager
def _unconfigured_logging() -> Iterator[logging.Logger]:
    """The root logger as a fresh process has it, put back afterwards.

    Used inside a test, not as a fixture: pytest adds its capture handlers to the root
    logger again when the test's call begins.
    """

    root = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    handlers, level, httpx_level = root.handlers[:], root.level, httpx_logger.level
    root.handlers[:] = []
    root.setLevel(logging.WARNING)
    httpx_logger.setLevel(logging.NOTSET)
    try:
        yield root
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)
        httpx_logger.setLevel(httpx_level)


def test_application_info_logs_are_written_by_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _unconfigured_logging():
        configure_process_logging({})
        logging.getLogger("finance.reset").info("erased %d of %d", 3, 9)
        logging.getLogger("finance.reset").debug("not shown")

    assert capsys.readouterr().err == "INFO:finance.reset:erased 3 of 9\n"


@pytest.mark.parametrize(
    ("value", "level"),
    [
        ("debug", logging.DEBUG),
        ("INFO", logging.INFO),
        (" Warning ", logging.WARNING),
        ("error", logging.ERROR),
        ("critical", logging.CRITICAL),
        ("trace", 5),
        ("", logging.INFO),
    ],
)
def test_log_level_names_the_level(value: str, level: int) -> None:
    with _unconfigured_logging() as root:
        configure_process_logging({"LOG_LEVEL": value})

        assert root.level == level


def test_a_log_level_that_is_not_one_is_reported_and_info_is_used(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _unconfigured_logging() as root:
        configure_process_logging({"LOG_LEVEL": "verbose"})

        assert root.level == logging.INFO
    assert capsys.readouterr().err == (
        "WARNING:cayu.cli._process_logging:LOG_LEVEL='verbose' isn't a log level "
        "(debug, info, warning, error or critical); using info.\n"
    )


@pytest.mark.parametrize(
    ("value", "httpx_level"),
    [("info", logging.WARNING), ("error", logging.WARNING), ("debug", logging.NOTSET)],
)
def test_per_request_http_lines_stay_out_unless_the_level_is_below_info(
    value: str, httpx_level: int
) -> None:
    with _unconfigured_logging():
        configure_process_logging({"LOG_LEVEL": value})

        assert logging.getLogger("httpx").level == httpx_level


def test_logging_that_is_already_set_up_is_left_alone() -> None:
    with _unconfigured_logging() as root:
        handler = logging.NullHandler()
        root.addHandler(handler)

        configure_process_logging({"LOG_LEVEL": "debug"})

        assert root.handlers == [handler]
        assert root.level == logging.WARNING
        assert logging.getLogger("httpx").level == logging.NOTSET


def _worker_project(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'logs'\nversion = '0'\n"
        "[tool.cayu]\nfactory = 'logs_app:build_app'\n"
        "[tool.cayu.workers]\nonce = 'logs_app:once'\n"
    )
    (root / "logs_app.py").write_text(
        "import logging\n"
        "from cayu import CayuApp\n"
        "logger = logging.getLogger('logs_app.progress')\n"
        "def build_app():\n"
        "    return CayuApp(enable_logging=False)\n"
        "async def once(app, stop):\n"
        "    logger.debug('step detail')\n"
        "    logger.info('step 1 of 2')\n"
    )


@pytest.mark.parametrize(
    ("log_level", "expected"),
    [
        (None, ["INFO:logs_app.progress:step 1 of 2"]),
        ("warning", []),
        (
            "debug",
            ["DEBUG:logs_app.progress:step detail", "INFO:logs_app.progress:step 1 of 2"],
        ),
    ],
)
def test_worker_writes_the_applications_logs_at_the_set_level(
    tmp_path: Path, log_level: str | None, expected: list[str]
) -> None:
    _worker_project(tmp_path)
    environment = {key: value for key, value in os.environ.items() if key != "LOG_LEVEL"}
    if log_level is not None:
        environment["LOG_LEVEL"] = log_level

    finished = subprocess.run(
        [sys.executable, "-m", "cayu", "worker", "once", "--processes", "1"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert finished.returncode == 0, finished.stderr
    assert [
        line for line in finished.stderr.splitlines() if ":logs_app.progress:" in line
    ] == expected
