# Policy-controlled human review

`CayuApp.inspect_human_review(session_id, context=HumanReviewContext(...))` reads
one authoritative pending input or approval. Configure `human_review_policy` on
`CayuApp` to enable it. Without a policy, access is denied. Inspection does not
claim the pause, invoke a provider or tool, or change the checkpoint.

The policy is trusted application code. Its `authorize` method must independently
check the recipient, purpose, exact session and tenant for `inspect` and `decide`.
Authentication alone does not authorize disclosure. Session metadata is an input
to application authorization, not an automatically trusted tenant partition.
An inspection grant cannot answer, approve or recover an interaction. Direct SDK
callers are inside the trusted application boundary: they supply verified context
and own access to the app and stores. Do not expose those objects to clients.

`project` receives a detached typed `HumanReviewSource`, including every pending
call, its private arguments, and the dynamic question/options when applicable.
It returns `HumanReviewDisclosure` with a narrow selection of display fields.
Unknown and dynamic secret scopes withhold those fields by default. To disclose
in such a scope, the projector must explicitly return
`sensitive_content="application_attested"` after independently validating its
selected output against an application-owned disclosure rule. An argument dump
or a scan against currently known secrets cannot establish that attestation:
a vault, proxy, tool, or later sibling may discover a secret after the pause.
Known secrets are additionally rejected in selected labels and values.

Use `permitted`, `redacted`, and `unavailable` as distinct outcomes. Withheld
content is never an empty valid proposal. The view supplies bounded guidance and
whole-round scope: `eligible`, `denied`, or `withheld` for each call. Eligibility
is conditional on the existing execution admission checks. Ambiguous recovery
gates are unavailable for execution and explicitly identify blocked recovery.
No view promises that a gating call is the only call that can proceed.

Display fields are untrusted text, limited to 32 fields, 128 characters per
label after HTML escaping, and 1 MiB of UTF-8 for all of them before escaping.
One field may take all of that. A disclosure whose label or summary outgrows its
limit when escaped is rejected when constructed. The response declares `html_escaped_text`:
render these fields as escaped text, never as Markdown, a template, a command,
or trusted operator instructions. Escape application-added labels and other UI
content too. Oversized or invalid projections yield typed unavailable outcomes;
policy errors do not echo their private inputs.

Pass `view.reference` as `review_reference` on `UserInputResponse` or
`ToolApprovalRequest`, using the view's exact session/action/round/call identities.
With a configured policy, normal resolution requires a reference. A due
`sleep_until` wake is not a person's answer: its wake task continues the session
without one, and no person can answer a sleep (see
[task scheduling](task-scheduling.md)). The runtime
checks separate decision permission before continuation, then compares the view
inside the existing atomic claim. The opaque HMAC binds the complete pending
execution content, session incarnation, policy version, recipient/purpose and
selected display material. Changed content, expiry, supersession, another winner,
and policy/key changes cannot authorize an action using an old view. Unavailable
or redacted approval views can support denial, not approval. Existing exact
resolution receipts implement retries, including lost acknowledgements; the
reference participates in the request digest, not a second decision ledger.

After a decision has been accepted, publication progress can change the pending
checkpoint. Inspection then returns an `unavailable` recovery view with a fresh
reference and fixed recovery guidance. This reference binds the current pending
content and resolution intent; it cannot replace the accepted answer or approval
to authorize more execution. Pass it as `review_reference` to
`ToolApprovalRecoveryRequest` when supplying an externally verified tool outcome.
Recovery cannot run unstarted approval siblings: retry the exact original
`ToolApprovalRequest` to continue them under its already accepted authority.

For `UserInputRecoveryRequest`, pass the fresh recovery view as `review_reference`
and preserve the accepted answer's original reference as `answer_review_reference`.
The latter participates only in the original answer identity, along with its
answer, metadata and other existing fields; it grants no recovery permission.
Existing answer metadata and `resolved_by` must still match the accepted answer.
For a `sleep_until` wake, leave `answer_review_reference` unset: the durable
wake identifies an original timer answer with no human reference. Supply the
fresh `review_reference` to authorize recovery of the sibling tool outcome.
The current recovery recipient must independently have `decide` permission.
Accepted answer/approval retries match their durable request digests inside the
atomic claim and recheck decision permission instead of reapproving changed
publication progress. The accepted approval intent also binds the immutable
approved content, so changed tool arguments still fail closed. Accepted recovery
retries similarly retain their exact request identity. Keep the original requests
for these retries.

A decision can start a subagent that itself waits for a person. When that subagent
finishes, the parent goes on under the decision that was accepted for it. A reviewed
decision isn't reviewed again and the policy isn't asked, also when the policy was
changed in between: every call of the round belonged to the review. A question or
approval that comes later gets a review of its own. A decision that was accepted
without a review, before the application had a policy, doesn't go on: the parent stays
interrupted, and `close_session` ends it.

Use a private random `binding_key` of at least 32 bytes, shared by authorized
workers. Keep it in application configuration, never session metadata. A policy
can derive one with `derive_human_review_binding_key(keyring, purpose=...)` from
the app's public authority alias keyring, the key material a durable app already
shares across its workers (`CAYU_PUBLIC_AUTHORITY_ALIAS_KEYS`). The derived key
is HMAC-SHA256 of a fixed Cayu label and the purpose under the keyring's active
key, so it is distinct per purpose and never equals an alias. Rotating the active
key changes it, which invalidates outstanding views. An app without a keyring
gives a policy such as `ToolArgumentReview` a key derived from
`CAYU_HUMAN_REVIEW_KEY` instead (HMAC-SHA256 of a separate Cayu label and the
purpose), read once when the app is built. Keep the policy deterministic and side-effect free and change `version` for every change
to authorization, projection or sensitive-content rules. A new process with the
same configuration reconstructs the same view from SQLite or PostgreSQL. Lost
keys invalidate outstanding views; re-inspect rather than trying to recover a
key from stored arguments. Inconsistent or completed pauses return unavailable
without a reference. An outstanding resolution claim yields only the recovery
view described above; it does not bypass an active owner's run fence.
Inspection is a snapshot; its atomic decision binding handles races
after the response has been returned.

The protected server path is `GET /api/sessions/{session_id}/human-review?purpose=...`.
It always requires authentication, including on a local-development server. It
constructs recipient/tenant from the verified `AuthContext` and then applies the
application policy. It sets `Cache-Control: no-store`. Resolution and recovery
routes require matching authenticated provenance and independent decision
permission when the policy is configured. Existing deployment authentication and
store isolation still apply. A tenant string is not a substitute for scoped
storage or application authorization.

Review responses have **no ordinary publication contract**. Do not place them in
logs, events, hooks, transcripts, provider requests, exports, generic caches or
analytics. `HumanReviewPolicy.audit` receives only bounded action/status strings;
use it for access auditing without questions, arguments or private fingerprints.
It must be fast and safe inside an atomic claim. Ordinary runtime projections
continue to quarantine pre-execution arguments.

## After the decision

`CayuApp.inspect_decided_approval(session_id, approval_id=..., context=...)` reads back what
a tool approval was about once it is no longer open: approved, denied, expired, one of
several calls, or settled with `recover_tool_approval`. Cayu keeps the proposed arguments
privately with the session, so an application needs no copy to show them later.

The policy the app has **now** decides. It must authorize `inspect`, and its `project` gets the
same `HumanReviewSource` with `decided=True`; a field it no longer selects isn't shown. The
rules for secrets are those of an open review: a dynamic or unknown secret scope withholds
the fields unless the projection attests them.

`decision` is what was decided, from the moment it is stored: `approved`, `denied`, or
`expired` when the answer came too late or was the expiry itself. It doesn't say what became of
the call. An approved call may never have run, for example because the session was closed or
stopped first; the session's events say whether it did. `decision` is empty when the session
has no record of one, because it ended before there was a decision, or before a stored one
was carried out.

`DecidedApprovalView` shows the arguments as they were proposed. `changed_by_approver` says
that a person approved the call with other ones. A tool hook can change them too; `effective_arguments` of the call's outcome is what ran, where it is readable.
The view has no reference, so nothing can be decided from it, and it follows the
publication rules above.

The runs a tool planned are listed with their call, by tool and place. Their arguments are kept
only while the approval waits, so `planned_arguments_by_call` is empty here and
`ToolArgumentReview` says that they are gone. When the view isn't `permitted`, the runs are left
out as well.

What can't be shown is an answer, not an error. `reason` is `session_not_found` (deleted, or it
never existed), `approval_not_found`, `still_open` (use `inspect_human_review`),
`arguments_not_stored`, or `withheld_by_policy`. Without a policy or its permission the call
raises `HumanReviewDenied`, and says the same whether the session or the approval exists, was
deleted, or never did. The policy is asked about a missing session too, with empty
`session_metadata`. One that lets a person see only some sessions has to refuse that, or the
person learns which ids exist.

## Long fields

A value that doesn't fit the display limits above can be shown in part in the view and read whole
on its own. The policy lists it in `HumanReviewDisclosure.long_fields` as a
`HumanReviewLongField` with a `key`, a `label` and its length in `characters`,
and returns its complete text from `project_long_field(context, source, key)`.
The view repeats the list in `long_fields`. To read one, call
`app.read_human_review_long_field(session_id, reference=view.reference, key=...)`
or `POST /api/sessions/{session_id}/human-review/long-field` with
`{"review_reference": ..., "key": ...}`. It returns `HumanReviewLongFieldView`
with the HTML-escaped text, under the same no-publication rules as the view.

Cayu reads a long field only when the reference names a recipient with both
`inspect` and `decide` permission, the view it was issued for is still current
and `permitted`, and that view lists the key. The long field takes the view's
secret scope and sensitive-content result, and its complete value is checked
for known secrets: a match returns `redacted` with no text. A value over 1 MiB
of UTF-8 returns `unavailable`. Changed content answers 409 (inspect again), and
a reference that names another recipient answers 403. The view's own limits are
unchanged, and listing a long field binds it into the view's reference.

## One line for a list

A list of approvals needs a word on each without its whole review. Set
`HumanReviewDisclosure.summary` to a `HumanReviewField` of one line, chosen for that
recipient as narrowly as the fields. It passes the checks the fields pass: it is
withheld unless the view is `permitted`, scanned for known secrets, limited in length,
and bound into the view's reference. The view returns it as `summary`, and the
[inbox](inbox.md) carries it on each approval when the list is read with
`review_purpose`. A policy that sets none lists its approvals as before.

## Ready-made policy: show named tool arguments

Most approvals only need the approver to read a few arguments of one tool.
`ToolArgumentReview` does that:

```python
from cayu import CayuApp
from cayu.approvals import ToolArgumentReview

app = CayuApp(
    session_store=store,  # with an alias keyring, or CAYU_HUMAN_REVIEW_KEY set
    human_review_policy=ToolArgumentReview({"file_issue": ("title", "body")}),
)
```

- Without `binding_key`, the app derives the key from its public authority alias
  keyring, set on `CayuApp(public_authority_alias_keyring=...)` or on the session
  store. Every worker and restart with the same keyring derives the same key. An
  in-memory store has a random keyring of its own, which is enough for its one
  process. A durable store without a keyring derives the key from
  `CAYU_HUMAN_REVIEW_KEY`, the unpadded base64url encoding of 32 or more random
  bytes (`cayu keys generate --review-key` makes one), which Cayu Cloud sets for
  a deployed Agent. Unlike a keyring, it binds no database: a new key only makes
  open reviews stale. A malformed or short value stops `CayuApp` from building.
  With neither, `CayuApp` refuses the policy until you configure one or pass
  `binding_key` (32+ random bytes). The precedence is `binding_key`, then the
  keyring, then `CAYU_HUMAN_REVIEW_KEY`. One derived policy object can't serve
  apps with different keys.
- Calls to tools it doesn't name stay approvable, as they are without a policy.
  The view names the tool and says its arguments are not shown.
- A local run usually has no keyring, so an app that builds the policy only when
  it has one (the common pattern) runs without a review there. The approver then
  sees an approval's title, tool name and any question but none of its
  arguments: inbox items report `arguments_unavailable_reason:
  "no_review_policy"`, and the decision needs no `review_reference`. With a
  policy, the inbox item reports `"quarantined"` instead and the arguments are
  read through the review. `cayu check` reports a project that imports
  `ToolArgumentReview` in such a run as `HUMAN_REVIEW_KEYRING_MISSING` (info).
  To see the review locally, first make such an app build the policy when
  either the keyring or `CAYU_HUMAN_REVIEW_KEY` is set. Then run
  `cayu keys generate --review-key --env-file .env` and start the app with
  `uv run --env-file .env ...`.
- A question from `ask_user` shows its question and options in static secret
  scope. Dynamic or unknown scope requires a separate `attest_questions=True`
  assertion that the question and options are safe for the recipient.
- In a list, an approval's line is the listed argument called `title`, else the first
  listed one that has text (its first line). Only calls approving would run count.
- Complete selected values are checked for known secrets before formatting or splitting.
- An argument is one field, however long. The view stays within the limits
  above, and what doesn't fit is replaced by a note saying how many characters
  are not shown. Each listed argument the view doesn't show whole is also a long
  field, so the approver can read it on its own (see Long fields above). The decision still binds the complete arguments.
- Any authenticated recipient may inspect and decide with its `purpose`
  (`"approvals"` by default). Pass `authorize_recipient` to narrow that.
- The server points the dashboard at that purpose unless the dashboard's
  runtime config sets `humanReviewPurpose`.
- Listed arguments are shown when the paused round is in the static secret
  scope. Rounds from a factory-backed environment are dynamic unless the
  factory declares static scope. For those, pass `attest_listed_arguments=True`
  once you have decided the listed arguments are safe to show your operators;
  without it such a round can only be denied.
- `version` changes on its own with these settings. Pass a new `revision` when
  `authorize_recipient` changes what it allows.

Configuring any policy still makes a `review_reference` necessary for every
approval and answer, as described above.

## Small application policy

```python
from cayu.approvals import HumanReviewDisclosure, HumanReviewField, HumanReviewPolicy

class DeliveryReview(HumanReviewPolicy):
    version = "delivery-v1"

    def __init__(self, binding_key, session_owner):
        self._binding_key = binding_key
        self.session_owner = session_owner  # trusted application-owned mapping

    @property
    def binding_key(self):
        return self._binding_key

    def authorize(self, context, *, session_id, session_metadata, action):
        owner = self.session_owner.get(session_id)
        return (
            owner == (context.tenant, context.recipient)
            and context.purpose == "delivery"
            and action in {"inspect", "decide"}
        )

    def project(self, context, source):
        if source.kind == "user_input":
            permitted = {
                "Which delivery window should I use: morning or afternoon?",
                "Should the delivery arrive on Monday or Tuesday?",
            }
            if source.question not in permitted:
                return HumanReviewDisclosure(status="redacted")
            text = source.question
        else:
            # Validate every call; no sibling disappears from the review scope.
            if any(
                args != {"window": "morning"}
                for args in source.arguments_by_call.values()
            ):
                return HumanReviewDisclosure(status="redacted")
            text = "Schedule the listed deliveries in the morning."
        return HumanReviewDisclosure(
            status="permitted",
            sensitive_content="application_attested",
            fields=(HumanReviewField(label="Delivery", text=text),),
        )
```

`source.calls` and `source.arguments_by_call` have the same calls: those that this decision
settles. A call that the tool policy
[held](../src/cayu/guides/outside-text.md#hold-the-call-and-let-the-conversation-go-on) isn't
among them. It waits in a session of its own, with a review of its own.

For an input view, show the permitted field and call
`app.resolve_user_input(UserInputResponse(session_id=view.session_id,
input_id=view.interaction_id, answer="morning", review_reference=view.reference))`.
For approval, call `app.resolve_tool_approval(ToolApprovalRequest(
session_id=view.session_id, approval_id=view.interaction_id,
tool_round_id=view.tool_round_id, tool_call_id=view.tool_call_id,
decision=ToolApprovalDecision.APPROVE, review_reference=view.reference))`.
Consume these async event streams. If content is redacted, show the fixed guidance
and either contact the application owner or explicitly deny the approval using
`ToolApprovalDecision.DENY`; never manufacture an empty executable proposal.

## Bundled dashboard

Set `DashboardConfig(runtime_config={"humanReviewPurpose": "delivery"})` on
`ServerConfig.protected(...)`, using the purpose your application policy accepts.
Embedded mounts accept the same key in `dashboard_config`. Cayu supplies no
default purpose. Both API and dashboard must authenticate the operator.

For normal input and approval pauses, click **Refresh review**, inspect the
permitted fields and the scope of every call, then answer, approve, or deny.
A value shown only in part has a **Show all N characters** button that reads the
long field whole for the review on screen.
The dashboard sends the displayed reference and its protected identities;
ordinary pending-action IDs are only projection aliases. Reviews stay in
component memory and are fetched with `no-store`, outside shared query caches.
A failed or stale decision clears the review and requires explicit inspection
again. Redacted/unavailable approval content permits only denial when a bound
reference is present; missing references disable all decisions. Recovery gates
still require the explicit SDK/server recovery contract described above.

## In an Agent's own app

An app's pages decide under the same review. `GET /api/app` (client.js
`getAppInfo()`) reports `human_review_required`, true when a policy is configured,
and `human_review_purpose`, the policy's `dashboard_purpose`. With a purpose, the
app inspects the review as the signed-in person (`getHumanReview(sessionId,
{ purpose })`), shows it, and settles the inbox item with the view's `reference`
as `review_reference`. Settling without it is refused with 403, and so is anyone
else's reference: the recipient must be the authenticated person.

`ProtectedReviewPart` from `@cayu-tech/dashboard-parts` does this. It reads through
a `ReviewApi` (`reviewApiFromCayuClient(client)` for client.js) and keeps the review
in component memory, and its `onDecision` gives `{ decision, review_reference,
answer?, reason? }` for the app's own settle. Pass it as the Inbox host's
`ProtectedReview`, or render it in an Agent's own approval pages:

```tsx
const info = await client.getAppInfo()
const reviewApi = reviewApiFromCayuClient(client)
const ProtectedReview = info.human_review_required
  ? (props) => (
      <ProtectedReviewPart {...props} api={reviewApi} purpose={info.human_review_purpose} />
    )
  : undefined
```

When a review is required and the policy names no purpose, `human_review_purpose`
is null, the part shows the item read-only, and `cayu check` warns
(`HUMAN_REVIEW_PURPOSE_MISSING`). A review needs a person: under `cayu serve --dev`
there is no recipient, so sign in through the identity proxy to try it.
