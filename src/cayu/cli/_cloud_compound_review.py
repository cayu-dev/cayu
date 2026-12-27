"""Display Cloud's review rendering. Only the approval command can collect consent."""

from __future__ import annotations

import re
import sys
from typing import Any

from cayu.cli._cloud_api import CHANGE_REVIEW_REFUSALS, CloudApiClient, CloudApiError
from cayu.cli._cloud_compound_pull import review_rule_note
from cayu.cli._output import terminal_safe

_WARNING = (
    "We couldn't verify who must review this Agent's actions. "
    "The code could change who reviews answers or let an action bypass review. "
    "Approving this version does not approve any action."
)
_UNAVAILABLE = "The complete review is unavailable. Reload the change in the portal or reject it."
_REFUSALS = {
    **CHANGE_REVIEW_REFUSALS,
    "change_stale": "The Agent's Release changed. Start a new mission against its current Release.",
    "change_base_mismatch": "The source changed. Start a new mission against the current Release.",
    "change_rejected": "This change was rejected. Review a new change instead.",
    "change_approved": "This change was approved. Check the recorded decision in the portal.",
}


def _line(value: str, *, diff: bool = False) -> str:
    # Keep source text on its own line, including when it contains bidi formatting.
    # Distinguish a literal escape from an actual control. In Cloud's rendered
    # diff a non-breaking space pads a tab marker. Source NBSPs are already escaped.
    text = terminal_safe(value.replace("\\", "\\\\"))
    return "".join(c if c.isprintable() or (diff and c == "\xa0") else repr(c)[1:-1] for c in text)


def _review(client: CloudApiClient, path: str, mission: str, change: str) -> dict[str, Any]:
    page = client.request("GET", f"{path}/review")
    if page.get("mission_id") != mission or page.get("change_id") != change:
        raise CloudApiError("change_review_unavailable", _UNAVAILABLE)
    return page


def _has_gate(row: dict[str, Any], key: str) -> bool:
    return key in row and (row[key] is None or isinstance(row[key], str))


def _check_controls(current: dict[str, Any]) -> None:
    controls, warnings, changes = (current.get(k) for k in ("controls", "warnings", "changes"))
    if not (
        isinstance(controls, list)
        and controls
        and all(
            isinstance(c, dict)
            and isinstance(c.get("tool_name"), str)
            and c["tool_name"]
            and _has_gate(c, "approval_gate")
            for c in controls
        )
        and isinstance(warnings, list)
        and warnings
        and all(
            isinstance(w, dict)
            and isinstance(w.get("candidate_id"), str)
            and w["candidate_id"]
            and w.get("reason") in ("opaque_approval", "unverified_parent")
            for w in warnings
        )
        and isinstance(changes, list)
        and all(
            isinstance(c, dict)
            and _has_gate(c, "gate")
            and all(
                isinstance(c.get(k), str) and c[k] for k in ("tool", "before", "after", "reason")
            )
            for c in changes
        )
    ):
        raise CloudApiError("invalid_control_evidence", _UNAVAILABLE)


def _files(page: dict[str, Any]) -> list[dict[str, Any]]:
    diff = page.get("diff")
    if not isinstance(diff, dict):
        raise CloudApiError("change_diff_unavailable", _UNAVAILABLE)
    files = diff.get("files")
    if not (
        isinstance(files, list)
        and files
        and diff.get("error") is None
        and not diff.get("base_mismatch")
        and not page.get("diff_problem")
        and all(
            isinstance(f, dict)
            and f.get("status") in ("added", "modified", "deleted")
            and isinstance(f.get("path"), str)
            and f["path"]
            and isinstance(f.get("diff"), str)
            and (f["diff"].strip() or (f["diff"] == "" and f["status"] in ("added", "deleted")))
            for f in files
        )
    ):
        raise CloudApiError("change_diff_unavailable", _UNAVAILABLE)
    return files


def _display(page: dict[str, Any], *, expected: object = None) -> str:
    # A prior signer's recorded_unverified_controls never authorizes a new decision.
    current = page.get("unverified_controls")
    if not isinstance(current, dict) or current.get("status") != "unverified":
        raise CloudApiError(
            "invalid_control_evidence",
            "No current unverified review. Run changes show again and follow its guidance.",
        )
    fingerprint = current.get("fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        raise CloudApiError("invalid_control_evidence", _UNAVAILABLE)
    if expected is not None and expected != fingerprint:
        raise CloudApiError("control_approval_stale", "The review changed. Run changes show again.")

    _check_controls(current)
    files = _files(page)
    print(_line(f"Change {page['change_id']} in mission {page['mission_id']}"), file=sys.stderr)
    for file in files:
        heading = f"{file['status']} {_line(file['path'])}"
        if file["diff"] == "":
            print(f"{heading} (empty file)", file=sys.stderr)
            continue
        print(heading, file=sys.stderr)
        for line in file["diff"].split("\n"):
            print("| " + _line(line, diff=True), file=sys.stderr)
    for control in current["controls"]:
        gate = control.get("approval_gate") or "every gate"
        print(_line(f"Mandatory review: {control['tool_name']} ({gate})"), file=sys.stderr)
    for warning in current["warnings"]:
        reason = (
            "an earlier change was unverified"
            if warning["reason"] == "unverified_parent"
            else "the approval rule could not be verified"
        )
        print(_line(f"Candidate {warning['candidate_id']}: {reason}."), file=sys.stderr)
    for item in current["changes"]:
        print(_line(f"Tool: {item['tool']} ({item.get('gate') or 'every gate'})"), file=sys.stderr)
        for key in ("before", "after", "reason"):
            print(f"  {key.title()}: {_line(item[key])}", file=sys.stderr)
    print(_WARNING + review_rule_note(current), file=sys.stderr)
    return fingerprint


def _refusal(page: dict[str, Any]) -> CloudApiError | None:
    code = page.get("stage_refusal")
    if isinstance(code, str) and code in _REFUSALS:
        return CloudApiError(code, _REFUSALS[code])
    if (
        code is not None
        or page.get("stageable") is not True
        or page.get("state") not in ("pending", "approving")
    ):
        return CloudApiError("change_review_unavailable", _UNAVAILABLE)
    return None


def show_review(
    client: CloudApiClient, path: str, mission: str, change: str, evidence: dict[str, Any]
) -> None:
    # Preserve the ordinary JSON result and keep the page rendering out of changes pull.
    print("Showing this change is not consent. This command records no decision.", file=sys.stderr)
    refusal = None
    try:
        page = _review(client, path, mission, change)
        refusal = _refusal(page)
        _display(page, expected=evidence.get("fingerprint") or "")
    except CloudApiError as exc:
        print(_WARNING + review_rule_note(evidence), file=sys.stderr)
        # Cloud may have withheld the diff for the very reason the owner needs.
        if refusal is None or refusal.category == "change_review_unavailable":
            refusal = exc
    if refusal is not None:
        print(terminal_safe(str(refusal)), file=sys.stderr)
        return
    print(
        "To accept this risk, use changes approve --acknowledge-unverified at a terminal.",
        file=sys.stderr,
    )


def acknowledge_review(client: CloudApiClient, path: str, mission: str, change: str) -> str:
    if not client.signed_in_person:
        raise CloudApiError(
            "person_required",
            "An API key cannot accept this risk. A person must sign in with cayu cloud login "
            "or approve the change in the portal.",
        )
    if not (sys.stdin and sys.stdin.isatty() and sys.stderr and sys.stderr.isatty()):
        raise CloudApiError(
            "confirmation_required",
            "Review and approve this change in an interactive terminal or in the portal.",
        )
    page = _review(client, path, mission, change)
    if refusal := _refusal(page):
        raise refusal
    fingerprint = _display(page)
    print(
        "I reviewed this diff and accept that mandatory review may change or be bypassed.\n"
        "Type approve to confirm, or press Enter to cancel: ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    try:
        answer = sys.stdin.readline()
    except KeyboardInterrupt:
        answer = ""
    if answer != "approve\n":
        raise CloudApiError(
            "approval_cancelled",
            "Nothing was sent. Run changes approve again to review and confirm.",
        )
    return fingerprint
