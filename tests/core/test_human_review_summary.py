"""The one line a review policy chooses to stand for an approval in a list."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.core.test_human_review_long_fields import KEY, _source, _view

from cayu.approvals import ToolArgumentReview
from cayu.approvals.review import (
    HumanReviewCall,
    HumanReviewDisclosure,
    HumanReviewField,
)
from cayu.vaults import SecretRedactor


def _policy(*names: str, **options) -> ToolArgumentReview:
    return ToolArgumentReview({"file_issue": names}, binding_key=KEY, **options)


@pytest.mark.parametrize(
    ("arguments", "line"),
    [
        ({"repository": "app", "title": "Lost <job>"}, ("title", "Lost &lt;job&gt;")),
        ({"repository": "\n  app \nmore"}, ("repository", "app")),
        ({"repository": " ", "title": None}, None),
        (
            {"repository": {"owner": "acme"}},
            ("repository", "{&quot;owner&quot;: &quot;acme&quot;}"),
        ),
        ({"token": "unselected"}, None),
    ],
)
def test_an_approval_is_named_by_its_title_or_its_first_listed_argument(arguments, line) -> None:
    summary = _view(_policy("repository", "title"), _source(arguments)).summary
    assert (None if summary is None else (summary.label, summary.text)) == line


def test_a_tool_the_policy_does_not_list_has_no_line() -> None:
    assert _view(_policy("title"), _source({"title": "x"}, tool="other")).summary is None


def test_the_line_of_a_round_can_come_from_any_of_its_calls() -> None:
    source = _source({"note": "unselected"}, tool="other")
    call = HumanReviewCall(tool_call_id="call-2", tool_name="file_issue", on_grant="eligible")
    source = replace(
        source,
        calls=(*source.calls, call),
        arguments_by_call={**source.arguments_by_call, "call-2": {"title": "Second"}},
    )
    view = _view(_policy("title"), source)
    assert view.summary is not None and view.summary.text == "Second"
    assert len(view.calls) == 2


@pytest.mark.parametrize("on_grant", ["denied", "withheld"])
def test_a_call_approving_would_not_run_is_never_the_line(on_grant) -> None:
    source = _source({"title": "Not run"})
    kept = HumanReviewCall(tool_call_id="call-2", tool_name="file_issue", on_grant="eligible")
    source = replace(
        source,
        calls=(source.calls[0].model_copy(update={"on_grant": on_grant}), kept),
        arguments_by_call={**source.arguments_by_call, "call-2": {"repository": "app"}},
    )
    summary = _view(_policy("repository", "title"), source).summary
    assert summary is not None and summary.text == "app"


def test_a_withheld_review_has_no_line() -> None:
    source = replace(_source({"title": "Lost job"}), secret_resolution_scope="dynamic")
    view = _view(_policy("title"), source)
    assert (view.status, view.summary) == ("redacted", None)
    assert _view(_policy("title", attest_listed_arguments=True), source).summary is not None


class _Chosen(ToolArgumentReview):
    """Shows the title and chooses a line of its own."""

    line = "a line"

    def project(self, context, source):
        shown = super().project(context, source)
        return shown.model_copy(update={"summary": HumanReviewField(label="About", text=self.line)})


def test_a_secret_only_in_the_line_withholds_the_review() -> None:
    policy = _Chosen({"file_issue": ("title",)}, binding_key=KEY)
    policy.line = "uses a-known-secret-value"
    view = _view(policy, _source({"title": "ok"}), SecretRedactor(["a-known-secret-value"]))
    assert (view.status, view.fields, view.summary) == ("redacted", (), None)


def test_the_line_is_bound_into_the_reference() -> None:
    policy = _Chosen({"file_issue": ("title",)}, binding_key=KEY)
    source = _source({"title": "ok"})
    before = _view(policy, source)
    policy.line = "another line"
    after = _view(policy, source)
    assert before.reference is not None and after.reference is not None
    assert before.fields == after.fields
    assert before.reference.content_tag != after.reference.content_tag


def test_a_line_is_one_line() -> None:
    with pytest.raises(ValueError, match="one line"):
        HumanReviewDisclosure(
            status="permitted", summary=HumanReviewField(label="About", text="two\nlines")
        )
