"""The `cayu eval run` reporting options and `cayu eval publish`, without the report models.

Building the `cayu` parser imports this module; publishing a report imports
:mod:`cayu.cli._eval_reporting`.
"""

from __future__ import annotations

TOKEN_VARIABLE = "CAYU_EVAL_REPORT_TOKEN"


def add_report_arguments(run, inner):
    from cayu.cli._eval_report_metadata import add_metadata_arguments

    run.add_argument(
        "--report-to", metavar="API_URL", help="Publish completed evidence to a dashboard HTTP API."
    )
    run.add_argument(
        "--report-target",
        metavar="TARGET_KEY",
        help="Authorized dashboard target key; never inferred from a Python name.",
    )
    run.add_argument(
        "--report-file",
        metavar="NEW_FILE",
        help="Save a new immutable sanitized report envelope before publication.",
    )
    run.add_argument("--report-program", metavar="PROGRAM_KEY")
    run.add_argument("--report-suite-revision", metavar="SHA256_REVISION")
    run.add_argument(
        "--report-associate-corpus",
        action="store_true",
        help="Require exact association to an already stored corpus contract.",
    )
    run.add_argument("--report-allow-loopback-http", action="store_true")
    run.add_argument(
        "--report-token-file",
        metavar="FILE",
        help=f"Credential file; otherwise use {TOKEN_VARIABLE}.",
    )
    add_metadata_arguments(run)
    publish = inner.add_parser(
        "publish",
        help="Publish a saved report exactly, without rerunning evaluation.",
        description=(
            "Publish immutable saved evidence without rerunning evaluation. "
            "Pass --report-to with the independently trusted dashboard API URL, "
            "then inspect the returned run in the dashboard Evals history."
        ),
    )
    publish.add_argument("input", metavar="REPORT_FILE")
    publish.add_argument("--report-token-file", metavar="FILE")
    publish.add_argument(
        "--report-to",
        metavar="API_URL",
        help="Trusted API destination; must match the saved envelope before credential access.",
    )
    publish.add_argument(
        "--report-allow-loopback-http",
        action="store_true",
        help="Independently authorize a saved loopback HTTP destination.",
    )
    # A published report prints its receipt as JSON.
    publish.set_defaults(_output_kind="json")
