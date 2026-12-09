"""The `cayu doctor` options, without the support-bundle code `run_doctor` imports."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def add_doctor_parser(subparsers: Any) -> None:
    from cayu.cli.diagnostics import DEFAULT_AUTHORIZATION_ENV, duration_seconds
    from cayu.cli.providers import application_argument, model_argument, provider_argument
    from cayu.runtime.request_costs import DEFAULT_REQUEST_COST_WINDOW_SECONDS

    parser = subparsers.add_parser(
        "doctor",
        help="Write a bounded, redacted diagnostic support bundle.",
        description=(
            "Boot the selected Cayu project without running agent work and atomically "
            "write a bounded, redacted diagnostic support bundle."
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Override project discovery with a module:factory target.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--bundle",
        metavar="OUTPUT",
        help="Output ZIP path. The file is written atomically with restrictive permissions.",
    )
    mode.add_argument(
        "--model",
        metavar="MODEL",
        type=model_argument,
        help=(
            "Instead of writing a bundle, check that MODEL answers through the project's "
            "provider and is priced, as `cayu providers check MODEL` does."
        ),
    )
    parser.add_argument(
        "--provider",
        metavar="NAME",
        type=provider_argument,
        help="With --model, the registered provider to check, as for `cayu providers check`.",
    )
    parser.add_argument(
        "--application",
        metavar="NAME",
        type=application_argument,
        help=(
            "With --model, run the check on this Cayu Cloud Agent instead, as for "
            "`cayu providers check --application`."
        ),
    )
    parser.add_argument(
        "--context",
        type=Path,
        metavar="PATH",
        help="With --application: the private Cayu Cloud context JSON (`cayu cloud --context`).",
    )
    parser.add_argument(
        "--session",
        action="append",
        default=[],
        metavar="SESSION_ID",
        help=(
            "Include a bounded envelope-only durable event tail for this session "
            "(repeatable; no history is read by default)."
        ),
    )
    parser.add_argument(
        "--requests-from",
        metavar="SERVER_URL",
        type=_request_cost_endpoint_argument,
        help=(
            "Also read the request-cost summary from this running Cayu server "
            "(root URL including any mount prefix, excluding /api). The bundle keeps "
            "the summary but not the URL or credential."
        ),
    )
    parser.add_argument(
        "--requests-since",
        metavar="DURATION",
        type=duration_seconds,
        default=float(DEFAULT_REQUEST_COST_WINDOW_SECONDS),
        help="Request-cost window for --requests-from, such as 5m or 1h (default: 5m).",
    )
    parser.add_argument(
        "--authorization-env",
        default=DEFAULT_AUTHORIZATION_ENV,
        metavar="NAME",
        help=(
            "Environment variable containing the complete Authorization header for --requests-from."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the stable command outcome as JSON.",
    )


def _request_cost_endpoint_argument(value: str) -> str:
    from cayu.cli.diagnostics import request_cost_endpoint

    try:
        return request_cost_endpoint(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def run_doctor(args: argparse.Namespace) -> int:
    from cayu.cli.doctor import run_doctor

    return run_doctor(args)
