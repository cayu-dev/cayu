/**
 * One inbox item with its decision buttons, used inline in a session and on the Inbox
 * page. Deciding settles the same record everywhere (Cayu Cloud and the app included).
 * Recovery is the exception: the server only takes it on the session page, with the
 * evidence of what happened, so on the Inbox page a recovery item links to its session.
 */

import {
  BulbIcon,
  HelpCircleIcon,
  Icon,
  type KitIcon,
  RotateLeft01Icon,
  SecurityCheckIcon,
} from "@kit/icons"
import { cn } from "@kit/lib"
import { Button } from "@kit/ui"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Fragment, type ReactNode, useEffect, useRef, useState } from "react"
import { relativeTime } from "../format"
import { type PartChange, useDraft, useInboxHost } from "../host"
import { partKeys } from "../keys"
import { confidenceText } from "../knowledge/evidence"
import { EntryName, KnowledgeEvidenceList } from "../knowledge/evidence-list"
import { ErrorState } from "../states"
import type {
  ApiChangedKnowledge,
  InboxItem,
  InboxItemState,
  InboxKnowledgeReliance,
  InboxSettleRequest,
  MergedKnowledgeNote,
  PendingKnowledgeDetailResponse,
  RecoveryRequest,
} from "../types"
import { isProfileChangedConflict, withProfileAdoption } from "./inbox-adoption"
import {
  activeDetailForCalls,
  approvalMarks,
  decidedCalls,
  hasUncheckedCalls,
  withDetailCalls,
} from "./inbox-approval"
import { mergedNoteState, mergeOutOfDate, mergeSummary, notesFor } from "./inbox-merge"
import { noticeFields, noticeLines, noticeLink } from "./inbox-notice"
import { noLongerWaits, proposalQuery } from "./inbox-proposal"
import { isKnowledgeChangedConflict, relianceNotes, withKnowledgeSeen } from "./inbox-reliance"
import { inboxKeys, refreshAfterChange } from "./keys"

const KIND: Record<InboxItem["kind"], { icon: KitIcon; label: string }> = {
  approval: { icon: SecurityCheckIcon, label: "Needs your approval" },
  question: { icon: HelpCircleIcon, label: "Needs your answer" },
  recovery: { icon: RotateLeft01Icon, label: "Needs recovery" },
  knowledge: { icon: BulbIcon, label: "Knowledge to review" },
  notice: { icon: BulbIcon, label: "For your information" },
}

// Shown when an Agent keeps a call's arguments out of the inbox.
const QUARANTINED_NOTE =
  "Arguments are not listed in the inbox. The app's review policy decides what protected human review shows."

/** A listed item as the change a recovery reports; it stays pending until the next read. */
const listedState = (item: InboxItem): InboxItemState => ({
  id: item.id,
  kind: item.kind,
  agent_name: item.agent_name,
  session_id: item.session_id,
  status: "pending",
  item,
})

/** Every call of the step that settling the item decides, when it is more than the one named. */
function DecidedCalls({ item }: { item: InboxItem }) {
  const question = item.kind === "question"
  const calls = decidedCalls(item)
  if (calls === "unknown")
    return question ? (
      <p>Which other calls go on isn't known. Answering may run some.</p>
    ) : (
      <p>Which other calls this decides isn't known. Approving may run more than this one.</p>
    )
  if (!calls) return null
  const only = question ? "What answering does:" : "What approving does:"
  const all = question
    ? `Your answer lets this step go on, with ${calls.length} calls:`
    : `One decision covers all ${calls.length} calls of this step:`
  return (
    <div className="space-y-1">
      <p>{calls.length === 1 ? only : all}</p>
      <ol aria-label="Calls this decides" className="list-decimal space-y-0.5 pl-5">
        {calls.map((call) => (
          <li key={call.position} className="[overflow-wrap:anywhere]">
            <bdi className="font-mono text-[13px]">{call.name}</bdi>: {call.outcome}
            {call.reason && (
              <span className="text-muted-foreground">
                {" "}
                (<bdi>{call.reason}</bdi>)
              </span>
            )}
            {call.runs.length > 0 && (
              <ul aria-label="Runs it will make" className="list-disc pl-5">
                {call.runs.map((run, index) => (
                  // oxlint-disable-next-line react/no-array-index-key -- a plan's order is fixed, and two runs can read the same
                  <li key={index}>
                    runs <bdi className="font-mono text-[13px]">{run.name}</bdi> in{" "}
                    <bdi>{run.place}</bdi>
                    {run.reason && (
                      <span className="text-muted-foreground">
                        {" "}
                        (<bdi>{run.reason}</bdi>)
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ol>
      {!question && (
        <p className="text-xs text-muted-foreground">
          Effects and labels are shown only for the call that asked.
        </p>
      )}
    </div>
  )
}

export function InboxCard({
  item,
  context,
  onRecover,
  mutationBlocked = false,
  recoveryEnabled = false,
  showKnowledgeEvidence = false,
}: {
  item: InboxItem
  /** On the Inbox page, the session the item belongs to. */
  context?: { title: string; sessionId: string }
  onRecover?: (body: RecoveryRequest) => Promise<"observed" | "unknown">
  mutationBlocked?: boolean
  recoveryEnabled?: boolean
  showKnowledgeEvidence?: boolean
}) {
  const host = useInboxHost()
  const { now, Link } = host
  const { api, decide: decisionsEnabled, reviewKnowledge, fullAccess, ProtectedReview } = host.inbox
  const { sitePage } = host.inbox
  const available = item.kind === "knowledge" ? reviewKnowledge : decisionsEnabled
  // Without the full text, the card shows the listed summary and decides from that.
  const readsKnowledge = !!api.knowledgeEntry
  const keepable = item.decisions.includes("keep")
  // The host settles recoveries itself, with the evidence the person gives.
  const recoversInPlace = !!api.recover
  const recoveryEvidence = useQuery({
    queryKey: partKeys.sessionRecovery(item.session_id, item.attention_id),
    queryFn: ({ signal }) =>
      api.sessionRecovery!(item.session_id!, item.attention_id ?? null, signal),
    enabled:
      !recoversInPlace &&
      !!api.sessionRecovery &&
      !context &&
      item.kind === "recovery" &&
      !!item.session_id &&
      recoveryEnabled &&
      !mutationBlocked,
    retry: false,
  })
  // What a waiting approval rests on is read only when the person opens that section.
  const [reliedOpen, setReliedOpen] = useState(false)
  const [reliedBaseUpdatedAt, setReliedBaseUpdatedAt] = useState<number | null>(null)
  // While open it is read again on the Inbox's own cadence, and on each reopening: the
  // list never carries it, so a doubt raised meanwhile reaches the card only this way.
  const { pollMs = 10_000 } = host.inbox
  const reliedOn = useQuery({
    queryKey: inboxKeys.item(item.id),
    queryFn: ({ signal }) => api.item!(item.id, signal),
    enabled: reliedOpen && !!api.item && item.kind === "approval",
    staleTime: 0,
    refetchInterval: pollMs,
    retry: false,
  })
  const toggleRelied = (open: boolean) => {
    if (open && !reliedOpen) {
      setReliedBaseUpdatedAt(reliedOn.dataUpdatedAt)
      setCheckedCalls(null)
    }
    if (!open) setReliedBaseUpdatedAt(null)
    setReliedOpen(open)
  }
  // What the open section last showed. A read that ends after it was closed isn't seen.
  const shown = reliedOpen ? reliedOn.data?.knowledge_relied_on?.digest : undefined
  const seen = useRef<string | undefined>(undefined)
  useEffect(() => {
    if (shown) seen.current = shown
  }, [shown])
  const queryClient = useQueryClient()
  // Explicit single-item read for profile-changed items whose listed outcomes are unchecked.
  const [checkedCalls, setCheckedCalls] = useState<{
    forItem: InboxItem
    state: InboxItemState
    updatedAt: number
  } | null>(null)
  const [checkingCalls, setCheckingCalls] = useState(false)
  const [checkCallsError, setCheckCallsError] = useState(false)
  const callCheckRequest = useRef<AbortController | null>(null)
  useEffect(() => () => callCheckRequest.current?.abort(), [])
  const checkCalls = async () => {
    if (!api.item || checkingCalls) return
    callCheckRequest.current?.abort()
    const controller = new AbortController()
    callCheckRequest.current = controller
    const target = item
    setCheckingCalls(true)
    setCheckCallsError(false)
    try {
      const state = await api.item(target.id, controller.signal)
      if (!controller.signal.aborted) {
        setCheckedCalls({ forItem: target, state, updatedAt: Date.now() })
      }
    } catch {
      if (!controller.signal.aborted) setCheckCallsError(true)
    } finally {
      if (!controller.signal.aborted) setCheckingCalls(false)
    }
  }
  // Kept by the host until sent, so a sign-in reload or gate can't drop what was typed.
  const [answer, setAnswer] = useDraft(`inbox:${item.id}:answer`, "")
  const [reason, setReason] = useDraft(`inbox:${item.id}:reason`, "")
  // The choices that give the text its meaning are kept with it, so a restored draft can't go
  // out under a different decision.
  const [claimTaskDraft, setClaimTaskDraft] = useDraft(`inbox:${item.id}:claim-task`, "")
  const [overrideDraft, setOverrideDraft] = useDraft(`inbox:${item.id}:override`, "")
  const claimTask = claimTaskDraft === "1"
  const override = overrideDraft === "1"
  const setClaimTask = (value: boolean) => setClaimTaskDraft(value ? "1" : "")
  const setOverride = (value: boolean) => setOverrideDraft(value ? "1" : "")
  const [argumentsText, setArgumentsText] = useDraft(`inbox:${item.id}:arguments`, "{}")
  const [argumentError, setArgumentError] = useState<string | null>(null)
  const canOverride = fullAccess
  const overrideSuspended = override && !canOverride
  // The Inbox's own queries, then the host's, by contract.
  const refresh = (change: PartChange) => refreshAfterChange(queryClient, host, change)
  const settleItem = useMutation({
    // Every way to approve on this card ends here, a protected review's and a retry too.
    mutationFn: (body: InboxSettleRequest) =>
      api.settle(item.id, withKnowledgeSeen(body, seen.current)),
    onSuccess: (state, body) => {
      // Sent: nothing of it is a draft any more.
      setAnswer("")
      setReason("")
      setArgumentsText("{}")
      setClaimTask(false)
      setOverride(false)
      return refresh({ part: "inbox", item: state, decision: body.decision })
    },
    onError: (error) => {
      if (!isKnowledgeChangedConflict(error)) return
      // Show what it rests on now, before the next approval can name it as seen.
      toggleRelied(true)
      void reliedOn.refetch()
    },
  })
  const recover = useMutation({
    mutationFn: async (body: RecoveryRequest) => {
      if (!item.session_id) throw new Error("This recovery item names no session.")
      if (onRecover) return await onRecover(body)
      else if (api.recover) await api.recover(item.session_id, body)
      else throw new Error("Open the session to observe this recovery safely.")
    },
    onSuccess: () => refresh({ part: "inbox", item: listedState(item), decision: "recover" }),
  })
  // Whichever action this card took: settling, or recovering on the session page.
  const settle = item.kind === "recovery" ? recover : settleItem
  // A real pending recovery remains unresolved until the authoritative Inbox read removes it.
  const decided =
    item.kind === "recovery" ? recoversInPlace && recover.isSuccess : settleItem.isSuccess
  const knowledgeSource = useQuery(
    proposalQuery(item, api.knowledgeEntry, settleItem.isPending || settleItem.isSuccess),
  )
  // Decided elsewhere, expired or closed since the Inbox was read.
  const goneSince = !decided && item.kind === "knowledge" && noLongerWaits(knowledgeSource.error)
  const ended = decided || goneSince
  const activeDetail = activeDetailForCalls({
    item,
    reliedOpen,
    reliedData: reliedOn.data,
    reliedDataUpdatedAt: reliedOn.dataUpdatedAt,
    reliedBaseUpdatedAt,
    checked: checkedCalls,
  })
  const displayItem = withDetailCalls(item, activeDetail)
  const listedUnchecked = hasUncheckedCalls(item)
  const stillUnchecked = hasUncheckedCalls(displayItem)
  const needsCallCheck =
    (item.kind === "approval" || item.kind === "question") &&
    !ended &&
    !!api.item &&
    listedUnchecked
  const callCheckAction = needsCallCheck ? (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <Button
        size="sm"
        variant="outline"
        disabled={checkingCalls || (reliedOpen && reliedOn.isFetching)}
        onClick={() => void checkCalls()}
      >
        {checkingCalls || (reliedOpen && reliedOn.isFetching)
          ? "Checking…"
          : stillUnchecked
            ? "Check calls"
            : "Recheck calls"}
      </Button>
      {checkCallsError && (
        <span role="alert" className="text-destructive">
          Calls couldn't be checked.
        </span>
      )}
    </div>
  ) : null
  const knowledgeReady =
    !readsKnowledge ||
    (!!knowledgeSource.data &&
      !knowledgeSource.error &&
      knowledgeSource.data.revision === item.knowledge?.revision)
  // The notes a proposed merge was made from, once its full text is read.
  const merges = notesFor(knowledgeReady ? knowledgeSource.data?.merges : null, keepable)
  // The server's own words when they say more than the text: who dropped it before.
  const knowledgeQuote =
    merges && !item.knowledge?.dropped_before
      ? knowledgeSource.data!.text
      : (item.detail ?? item.title)
  const decide = (
    decision: InboxSettleRequest["decision"],
    extra: Partial<InboxSettleRequest> = {},
  ) => {
    if (!available || !item.decisions.includes(decision)) return
    let argumentsValue: Record<string, unknown> | undefined
    if (decision === "approve" && override) {
      if (!canOverride) return
      try {
        const parsed: unknown = JSON.parse(argumentsText)
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
          throw new Error("Expected an object")
        argumentsValue = parsed as Record<string, unknown>
        setArgumentError(null)
      } catch {
        setArgumentError("Changed arguments must be a JSON object.")
        return
      }
    }
    settleItem.mutate({
      decision,
      ...(argumentsValue ? { arguments: argumentsValue } : {}),
      reason: reason.trim() || null,
      ...(claimTask ? { task_continuation: "claim" as const } : {}),
      ...extra,
    })
  }
  // The application changed while this approval waited: offer the same decision again,
  // asking the server to adopt the update.
  const adoptAfterUpdate =
    item.kind === "approval" && settleItem.variables && isProfileChangedConflict(settleItem.error)
      ? settleItem.variables
      : null
  // A notice that asks a question is answered like one, with its choices when it has any.
  const asks = item.kind === "notice" && item.decisions.includes("answer")
  const { icon: kindIcon, label } = KIND[asks ? "question" : item.kind]
  const busy =
    mutationBlocked ||
    !available ||
    settle.isPending ||
    decided ||
    (item.kind === "knowledge" && !knowledgeReady)

  let body: ReactNode
  let actions: ReactNode
  const marks = item.kind === "approval" ? approvalMarks(item) : null
  const options = item.options ?? []
  const answering = (
    <div className="w-full space-y-2">
      {options.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {options.map((o) => (
            <Button
              key={o}
              size="sm"
              variant="outline"
              disabled={busy}
              onClick={() => decide("answer", { answer: o })}
            >
              {o}
            </Button>
          ))}
        </div>
      )}
      {!(asks && options.length > 0) && (
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            if (answer.trim()) decide("answer", { answer: answer.trim() })
          }}
        >
          <label htmlFor={`answer-${item.id}`} className="sr-only">
            Your answer
          </label>
          <input
            id={`answer-${item.id}`}
            value={answer}
            onChange={(e) => setAnswer(e.target.value)}
            placeholder={options.length ? "Or type an answer" : "Type an answer"}
            className="h-7 min-w-0 flex-1 rounded-lg border border-input bg-background px-2.5 text-sm outline-none focus:border-ring"
          />
          <Button size="sm" variant="secondary" type="submit" disabled={busy || !answer.trim()}>
            Send
          </Button>
        </form>
      )}
    </div>
  )
  if (item.kind === "approval") {
    body = (
      <>
        <p>
          {item.agent_name ?? "The specialist"} wants to run{" "}
          <code className="font-mono text-[13px]">{item.tool_name}</code>.
        </p>
        {marks && (marks.external || marks.labels.length > 0) && (
          // An external effect and each taint label that asked are marked on the card itself.
          <ul aria-label="About this call" className="flex flex-wrap gap-1.5">
            {marks.external && (
              <li className="rounded-full bg-warning/15 px-2 py-0.5 text-xs font-medium text-warning">
                External effect
              </li>
            )}
            {marks.labels.map((label) => (
              <li
                key={label}
                className="rounded-full bg-warning/15 px-2 py-0.5 text-xs font-medium text-warning [overflow-wrap:anywhere]"
              >
                Untrusted: {label}
              </li>
            ))}
          </ul>
        )}
        <DecidedCalls item={displayItem} />
        {callCheckAction}
      </>
    )
    actions = (
      <>
        <Button
          size="sm"
          disabled={busy || overrideSuspended || !item.decisions.includes("approve")}
          onClick={() => decide("approve")}
        >
          Approve
        </Button>
        <Button
          size="sm"
          variant="outline"
          disabled={busy || !item.decisions.includes("deny")}
          onClick={() => decide("deny")}
        >
          Deny
        </Button>
      </>
    )
  } else if (item.kind === "question") {
    body = (
      <>
        <p className="leading-relaxed">{item.question}</p>
        <DecidedCalls item={displayItem} />
        {callCheckAction}
      </>
    )
    actions = answering
  } else if (item.kind === "notice") {
    const [heading, text] = noticeLines(item)
    const link = item.notice?.link
    const href = noticeLink(link, sitePage)
    // A field may be named "For" too, so each row's key says which kind it is.
    const values = [
      ...(item.notice?.role ? [["role", "For", item.notice.role]] : []),
      ...(item.notice?.agent ? [["agent", "About", item.notice.agent]] : []),
      ...noticeFields(item.notice?.fields).map(([name, value]) => [`field:${name}`, name, value]),
    ]
    body = (
      <>
        <p className="whitespace-pre-wrap break-words font-medium">{heading}</p>
        {text && <p className="whitespace-pre-wrap break-words">{text}</p>}
        {values.length > 0 && (
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5 text-xs">
            {values.map(([key, name, value]) => (
              <Fragment key={key}>
                <dt className="text-muted-foreground [overflow-wrap:anywhere]">{name}</dt>
                <dd className="whitespace-pre-wrap [overflow-wrap:anywhere]">{value}</dd>
              </Fragment>
            ))}
          </dl>
        )}
        {link && href && (
          // Its text is its address, so it can't claim to lead somewhere else.
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs underline [overflow-wrap:anywhere]"
          >
            {link}
          </a>
        )}
        {link && !href && (
          <p className="text-xs text-muted-foreground">
            {link.startsWith("/") && "On the application's site: "}
            <span className="[overflow-wrap:anywhere]">{link}</span>
          </p>
        )}
      </>
    )
    actions = asks ? (
      answering
    ) : (
      <Button
        size="sm"
        disabled={busy || !item.decisions.includes("acknowledge")}
        onClick={() => decide("acknowledge")}
      >
        Acknowledge
      </Button>
    )
  } else if (item.kind === "recovery") {
    body = (
      <>
        <p>
          <code className="font-mono text-[13px]">{item.tool_name ?? "A tool call"}</code> started
          but never reported a result. The worker probably stopped while it was running, so it may
          or may not have taken effect. Check what really happened, then record it.
        </p>
        {item.question && (
          <p className="text-xs text-muted-foreground">Question: {item.question}</p>
        )}
        {item.detail && (
          <p className="text-xs text-muted-foreground">Server detail: {item.detail}</p>
        )}
      </>
    )
    actions =
      context || !item.session_id ? (
        item.session_id ? (
          <Link
            to={{ session: item.session_id }}
            className="inline-flex h-7 items-center rounded-lg border border-border px-2.5 text-[13px] font-medium hover:bg-muted"
          >
            Recover in the session
          </Link>
        ) : (
          <p className="text-xs text-muted-foreground">
            This item names no session, so it can't be recovered here.
          </p>
        )
      ) : !recoversInPlace && (!fullAccess || !recoveryEnabled) ? (
        <p className="text-xs text-muted-foreground">
          Manual recovery requires full access and recovery capability.
        </p>
      ) : !recoversInPlace &&
        (recoveryEvidence.isPending ||
          recoveryEvidence.error ||
          !recoveryEvidence.data?.tool_call_id ||
          (!recoveryEvidence.data.approval_id &&
            !recoveryEvidence.data.input_id &&
            !recoveryEvidence.data.round_id)) ? (
        <p className="text-xs text-muted-foreground">
          {recoveryEvidence.isPending
            ? "Checking recovery evidence…"
            : "Recovery is unavailable because its exact tool-call authority is not exposed. Inspect the recovery evidence before proceeding."}
        </p>
      ) : (
        <RecoveryForm
          id={item.id}
          question={
            recoversInPlace
              ? (item.question ?? null)
              : recoveryEvidence.data?.input_id
                ? (recoveryEvidence.data.question ?? "The person's answer")
                : null
          }
          busy={busy}
          onRecover={(body) => recover.mutate({ ...body, attention_id: item.attention_id })}
        />
      )
  } else {
    body = (
      <>
        <p>
          {merges
            ? `A proposed merge of ${merges.length === 1 ? "1 note" : `${merges.length} notes`} into this one:`
            : `${item.agent_name ?? "The specialist"} wants to remember:`}
        </p>
        <blockquote className="whitespace-pre-wrap break-words rounded-lg bg-muted px-3 py-2">
          {knowledgeQuote}
        </blockquote>
      </>
    )
    actions = (
      <>
        <Button
          size="sm"
          disabled={busy || !keepable || (!!merges && mergeOutOfDate(merges))}
          onClick={() => decide("keep")}
        >
          Keep
        </Button>
        <Button
          size="sm"
          variant="outline"
          disabled={busy || !item.decisions.includes("drop")}
          onClick={() => decide("drop")}
        >
          Drop
        </Button>
      </>
    )
  }

  const protectedDecision =
    !!ProtectedReview && !!item.session_id && (item.kind === "approval" || item.kind === "question")
  if (protectedDecision) {
    actions = (
      <ProtectedReview
        sessionId={item.session_id!}
        kind={item.kind === "approval" ? "tool_approval" : "user_input"}
        disabled={busy || item.decisions.length === 0}
        onDecision={async (decision) => {
          // An answer carries the card's own reason; approve and deny carry the review's.
          const body: InboxSettleRequest =
            decision.decision === "answer"
              ? {
                  decision: "answer",
                  answer: decision.answer,
                  reason: reason.trim() || null,
                  review_reference: decision.review_reference,
                }
              : {
                  decision: decision.decision,
                  reason: decision.reason,
                  review_reference: decision.review_reference,
                }
          if (!item.decisions.includes(body.decision))
            throw new Error("This decision is no longer available.")
          await settleItem.mutateAsync({
            ...body,
            ...(claimTask ? { task_continuation: "claim" as const } : {}),
          })
        }}
      />
    )
  }

  return (
    <div
      data-inbox-item={item.id}
      className={cn(
        "min-w-0 break-words rounded-xl border bg-card",
        ended ? "border-border opacity-70" : "border-warning/50 shadow-xs",
      )}
    >
      <div className="flex items-center gap-2 border-b border-border px-3.5 py-2 text-xs">
        <Icon icon={kindIcon} className="size-3.5 text-warning" aria-hidden="true" />
        <span className="font-medium text-warning">
          {decided ? "Decided" : goneSince ? "No longer waiting" : label}
        </span>
        {context && (
          <>
            <span className="text-muted-foreground">·</span>
            <Link
              to={{ session: context.sessionId }}
              className="min-w-0 truncate text-muted-foreground hover:text-foreground hover:underline"
            >
              {context.title}
            </Link>
          </>
        )}
        <span className="ml-auto shrink-0 text-muted-foreground">
          {relativeTime(Date.parse(item.created_at), now())}
        </span>
      </div>
      <div className="space-y-2 px-3.5 py-3 text-sm">
        {body}
        {item.kind === "approval" && overrideSuspended && !decided && (
          <div role="status" className="space-y-2 text-xs">
            <p>
              Your current role cannot change arguments. Your draft is retained. Choose the original
              arguments to approve without changes.
            </p>
            <Button
              size="sm"
              variant="outline"
              disabled={busy}
              onClick={() => {
                setOverride(false)
                setArgumentError(null)
              }}
            >
              Use original arguments
            </Button>
          </div>
        )}
        {!available && item.kind !== "recovery" && (
          <p role="status">Decisions are unavailable for this deployment.</p>
        )}
        {item.kind === "knowledge" && item.knowledge && (
          <KnowledgeSource
            quoted={knowledgeQuote}
            entry={knowledgeSource.data}
            merges={merges}
            error={knowledgeSource.error}
            revision={item.knowledge.revision}
            shown={readsKnowledge}
            showEvidence={showKnowledgeEvidence}
          />
        )}
        {item.kind === "approval" && (item.detail || item.arguments_unavailable_reason) && (
          // Why the call waits, and why its arguments aren't on the card: the same on every
          // card of a tool, so it stays folded.
          <details className="text-xs text-muted-foreground">
            <summary className="cursor-pointer">Why this needs approval</summary>
            <div className="mt-2 space-y-1">
              {item.detail && <p>{item.detail}</p>}
              {marks?.policy && <p>{marks.policy}</p>}
              {marks && <p>Tool effect: {marks.effect}.</p>}
              {marks?.sources.map((source) => (
                <p key={source} className="[overflow-wrap:anywhere]">
                  {source}
                </p>
              ))}
              {item.arguments_unavailable_reason === "no_review_policy" && (
                <p>
                  This agent shows no arguments for approvals. To show selected ones, the agent can
                  configure a human review policy such as{" "}
                  <code className="font-mono">ToolArgumentReview</code>.
                </p>
              )}
              {item.arguments_unavailable_reason === "quarantined" && <p>{QUARANTINED_NOTE}</p>}
            </div>
          </details>
        )}
        {item.kind === "approval" && !!api.item && (
          <details
            className="text-xs text-muted-foreground"
            open={reliedOpen}
            onToggle={(event) => toggleRelied(event.currentTarget.open)}
          >
            <summary className="cursor-pointer">Knowledge it rests on</summary>
            <div className="mt-2 space-y-1">
              {reliedOn.isPending && <p>Reading…</p>}
              {reliedOn.error && <p>What it rests on couldn't be read.</p>}
              {reliedOn.data && (
                <ReliedOnKnowledge relied={reliedOn.data.knowledge_relied_on ?? null} />
              )}
            </div>
          </details>
        )}
        {item.kind !== "approval" && item.arguments_unavailable_reason === "quarantined" && (
          <p className="text-xs text-muted-foreground">{QUARANTINED_NOTE}</p>
        )}
        {asks && item.notice?.answer_by && !decided && (
          <p className="text-xs text-muted-foreground">
            Answer by {new Date(item.notice.answer_by).toLocaleString()}
          </p>
        )}
        {!ended && item.kind !== "recovery" && !asks && (
          <details className="text-xs" open={override || !!argumentError}>
            <summary className="cursor-pointer text-muted-foreground">Decision options</summary>
            <div className="mt-3 space-y-3">
              {(item.kind === "approval" || item.kind === "question") && !decided && (
                <label className="flex items-start gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={claimTask}
                    onChange={(event) => setClaimTask(event.target.checked)}
                    disabled={busy}
                  />
                  Continue an interrupted task with this decision. Active workers remain protected.
                </label>
              )}
              {item.kind === "approval" && !protectedDecision && canOverride && !decided && (
                <div className="space-y-2">
                  <label className="flex items-center gap-2 text-xs">
                    <input
                      type="checkbox"
                      checked={override}
                      onChange={(event) => setOverride(event.target.checked)}
                      disabled={busy}
                    />
                    Approve with changed arguments
                  </label>
                  {override && (
                    <label className="block text-xs">
                      Changed arguments
                      <textarea
                        aria-label="Changed arguments"
                        value={argumentsText}
                        onChange={(event) => setArgumentsText(event.target.value)}
                        disabled={busy}
                        rows={4}
                        className="mt-1 block w-full rounded border border-input bg-background px-2 py-1 font-mono"
                      />
                      <span>
                        The proposed arguments remain withheld. This object replaces them.
                      </span>
                    </label>
                  )}
                  {argumentError && <p role="alert">{argumentError}</p>}
                </div>
              )}
              {(!protectedDecision || item.kind === "question") && !decided && (
                <label className="block text-xs">
                  Reason (optional)
                  <input
                    value={reason}
                    onChange={(event) => setReason(event.target.value)}
                    maxLength={4096}
                    disabled={busy}
                    className="mt-1 block w-full rounded border border-input bg-background px-2 py-1"
                  />
                </label>
              )}
            </div>
          </details>
        )}
      </div>
      {!ended && (
        <div className="flex flex-wrap gap-2 border-t border-border px-3.5 py-2.5">{actions}</div>
      )}
      {settle.error && (
        <div className="px-3.5 pb-3">
          <ErrorState error={settle.error} />
        </div>
      )}
      {adoptAfterUpdate && (
        <div className="space-y-2 px-3.5 pb-3 text-xs">
          <p className="text-muted-foreground">
            The application was updated while this approval was waiting. Settling it under the
            update checks the call against the current tool and policy first, and the application's
            execution-profile policy decides.
          </p>
          <Button
            size="sm"
            variant="outline"
            disabled={busy}
            onClick={() =>
              settleItem.mutate(withProfileAdoption(adoptAfterUpdate, crypto.randomUUID()))
            }
          >
            {adoptAfterUpdate.decision === "approve"
              ? "Approve under the update"
              : "Deny under the update"}
          </Button>
        </div>
      )}
    </div>
  )
}

/**
 * The shared manual recovery form: the outcome, the externally verified
 * result or failure reason, and the person's answer again when the call was a question.
 */
function RecoveryForm({
  id,
  question,
  busy,
  onRecover,
}: {
  id: string
  question: string | null
  busy: boolean
  onRecover: (body: Omit<RecoveryRequest, "attention_id">) => void
}) {
  // Kept with the text: a restored explanation must not go out under the other outcome.
  const [outcomeDraft, setOutcomeDraft] = useDraft(`inbox:${id}:recovery-outcome`, "completed")
  const outcome: RecoveryRequest["outcome"] = outcomeDraft === "failed" ? "failed" : "completed"
  const setOutcome = (value: RecoveryRequest["outcome"]) => setOutcomeDraft(value)
  const [message, setMessage] = useDraft(`inbox:${id}:recovery-message`, "")
  const [answer, setAnswer] = useDraft(`inbox:${id}:recovery-answer`, "")
  const needsAnswer = question !== null
  const ready = !!message.trim() && (!needsAnswer || !!answer.trim())
  const field =
    "h-7 min-w-0 rounded-lg border border-input bg-background px-2.5 text-sm outline-none focus:border-ring disabled:opacity-50"
  return (
    <form
      className="w-full space-y-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (!ready || busy) return
        onRecover({
          outcome,
          message: message.trim(),
          answer: needsAnswer ? answer.trim() : null,
        })
      }}
    >
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={`recovery-outcome-${id}`} className="text-xs text-muted-foreground">
          What happened
        </label>
        <select
          id={`recovery-outcome-${id}`}
          value={outcome}
          disabled={busy}
          onChange={(e) => setOutcome(e.target.value as RecoveryRequest["outcome"])}
          className={field}
        >
          <option value="completed">It completed</option>
          <option value="failed">It failed</option>
        </select>
      </div>
      {needsAnswer && (
        <>
          <label htmlFor={`recovery-answer-${id}`} className="sr-only">
            The person's answer
          </label>
          <input
            id={`recovery-answer-${id}`}
            value={answer}
            disabled={busy}
            onChange={(e) => setAnswer(e.target.value)}
            placeholder="The person's answer to the question, again"
            className={cn(field, "w-full")}
          />
        </>
      )}
      <div className="flex gap-2">
        <label htmlFor={`recovery-message-${id}`} className="sr-only">
          Verified result or failure reason
        </label>
        <input
          id={`recovery-message-${id}`}
          value={message}
          disabled={busy}
          onChange={(e) => setMessage(e.target.value)}
          placeholder={
            outcome === "completed"
              ? "The externally verified result"
              : "Why it failed, as verified outside Cayu"
          }
          className={cn(field, "flex-1")}
        />
        <Button size="sm" type="submit" disabled={busy || !ready}>
          Recover
        </Button>
      </div>
    </form>
  )
}

const SESSION_SOURCE = "cayu://sessions/"

function KnowledgeSource({
  quoted,
  entry,
  merges,
  error,
  revision,
  shown,
  showEvidence,
}: {
  /** The text the card already quotes; not repeated. */
  quoted: string
  entry: PendingKnowledgeDetailResponse | undefined
  /** The notes of a merge, unless they are older than what the item offers. */
  merges: MergedKnowledgeNote[] | null
  error: unknown
  revision: number
  /** Whether the host reads proposals' full text. */
  shown: boolean
  showEvidence: boolean
}) {
  const { Link, inbox } = useInboxHost()
  if (!shown) return null
  if (noLongerWaits(error))
    return (
      <p role="status">This proposal no longer waits. It was decided elsewhere, or it is gone.</p>
    )
  if (error) return <p className="text-xs text-muted-foreground">Source details are unavailable.</p>
  if (!entry) return <p role="status">Loading source details…</p>
  if (entry.revision !== revision)
    return <p role="status">This proposal changed. Refresh the Inbox before deciding.</p>
  const labels = Object.entries(entry.labels)
    .map(([key, value]) => `${key}=${value}`)
    .join(", ")
  const createdBy = `${entry.created_by_type}${entry.created_by ? `: ${entry.created_by}` : ""}`
  const confidence = confidenceText(entry)
  // A proposal recorded from a session names it in its source URI.
  const sessionId = entry.source_uri?.startsWith(SESSION_SOURCE)
    ? entry.source_uri.slice(SESSION_SOURCE.length) || null
    : null
  // Only the rows that say something; the rest stay out of the way.
  const details: [string, string][] = [
    ["Namespace", entry.namespace],
    ["Labels", labels],
    ["Aspects", entry.aspects.join(", ")],
    ["Impact targets", entry.impact_targets.join(", ")],
    ["Source type", entry.source_type ?? ""],
    ["Source ID", entry.source_id ?? ""],
    ["Source URI", entry.source_uri ?? ""],
  ].filter((row): row is [string, string] => !!row[1])
  return (
    <>
      {entry.title && <p className="font-medium [overflow-wrap:anywhere]">{entry.title}</p>}
      {entry.text.trim() !== quoted.trim() && (
        <p className="whitespace-pre-wrap break-words rounded-lg bg-muted px-3 py-2">
          {entry.text}
        </p>
      )}
      {merges && <MergedNotes notes={merges} />}
      <p className="text-xs text-muted-foreground [overflow-wrap:anywhere]">
        {sessionId ? (
          <>
            From{" "}
            <Link
              to={{ session: sessionId }}
              className="font-mono hover:text-foreground hover:underline"
            >
              {sessionId}
            </Link>{" "}
            ·{" "}
          </>
        ) : null}
        Proposed by {createdBy}
        {confidence && ` · Confidence ${confidence}`}
      </p>
      {!!entry.evidence?.length && (
        <div className="text-xs">
          <KnowledgeEvidenceList evidence={entry.evidence} Link={inbox.KnowledgeLink} />
        </div>
      )}
      {entry.changes && <ChangedKnowledge changed={entry.changes} />}
      <details className="text-xs text-muted-foreground">
        <summary className="cursor-pointer">Details</summary>
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 break-words">
          {details.map(([label, value]) => (
            <Fragment key={label}>
              <dt>{label}</dt>
              <dd className="[overflow-wrap:anywhere]">{value}</dd>
            </Fragment>
          ))}
        </dl>
      </details>
      {showEvidence && (
        <details className="min-w-0 text-xs">
          <summary className="cursor-pointer">Proposal evidence</summary>
          <p className="mt-2">
            Visibility: {entry.visibility}. Created {entry.created_at}.
          </p>
          <h4 className="mt-2 font-medium">Chunks</h4>
          <p>
            {entry.chunks.length} loaded / limit {entry.chunk_limit}
          </p>
          {entry.chunks.map((chunk) => (
            <div key={chunk.chunk_id} className="mt-2 min-w-0 rounded-lg border p-2">
              <p className="break-all">
                Chunk {chunk.chunk_index}: {chunk.chunk_id}
              </p>
              <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
                {chunk.text}
              </pre>
            </div>
          ))}
          <h4 className="mt-2 font-medium">Metadata</h4>
          <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
            {JSON.stringify(entry.metadata, null, 2)}
          </pre>
        </details>
      )}
    </>
  )
}

/** What the entry that a proposal would change rests on now, to compare with the new text. */
function ChangedKnowledge({ changed }: { changed: ApiChangedKnowledge }) {
  const { KnowledgeLink } = useInboxHost().inbox
  const confidence = confidenceText(changed)
  return (
    <section
      aria-label="The entry it changes"
      className="min-w-0 space-y-1 rounded-lg border border-border px-3 py-2 text-xs"
    >
      <p className="[overflow-wrap:anywhere]">
        The entry it changes:{" "}
        <EntryName entryId={changed.entry_id} kept={changed.kept} Link={KnowledgeLink}>
          {changed.entry_id}
        </EntryName>
        , revision {changed.revision}
        {!changed.kept && " (no longer kept)"}
        {confidence && ` · Confidence ${confidence}`}
      </p>
      <KnowledgeEvidenceList evidence={changed.evidence} Link={KnowledgeLink} />
    </section>
  )
}

/** The whole notes a merge was made from, so the person can compare them with its text. */
function MergedNotes({ notes }: { notes: MergedKnowledgeNote[] }) {
  return (
    <section className="space-y-2">
      <p>{mergeSummary(notes)}</p>
      {notes.map((note) => (
        <div
          key={`${note.entry_id}@${note.revision}`}
          className="min-w-0 space-y-1 rounded-lg border border-border px-3 py-2"
        >
          {note.title && <p className="font-medium [overflow-wrap:anywhere]">{note.title}</p>}
          {note.text !== null && (
            <p className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">{note.text}</p>
          )}
          <p
            className={cn(
              "text-xs [overflow-wrap:anywhere]",
              note.changed ? "text-destructive" : "text-muted-foreground",
            )}
          >
            <code className="font-mono">
              {note.entry_id}@{note.revision}
            </code>{" "}
            · {mergedNoteState(note, notes)}
          </p>
        </div>
      ))}
    </section>
  )
}

const REVISION_STATES: Record<string, string> = {
  retired: "retired",
  not_found: "not found",
  store_unavailable: "its store can't be read here",
}

/** What a waiting approval rests on, one revision a line, and whether that may be all. */
function ReliedOnKnowledge({ relied }: { relied: InboxKnowledgeReliance | null }) {
  if (!relied) return <p>No kept knowledge is recorded for this call.</p>
  return (
    <>
      {relied.revisions.map((revision) => {
        const doubts = [
          revision.state === "replaced"
            ? `replaced by revision ${revision.current_revision}`
            : revision.state !== "current"
              ? REVISION_STATES[revision.state]
              : null,
          revision.flags?.length ? `flagged: ${revision.flags.join(", ")}` : null,
        ].filter(Boolean)
        return (
          <p
            key={`${revision.store_id}:${revision.entry_id}@${revision.revision}`}
            className={`[overflow-wrap:anywhere] ${revision.in_doubt ? "text-destructive" : ""}`}
          >
            <code className="font-mono">
              {revision.entry_id}@{revision.revision}
            </code>
            {doubts.length > 0 && ` (${doubts.join("; ")})`}
          </p>
        )
      })}
      {relianceNotes(relied).map((note) => (
        <p key={note}>{note}</p>
      ))}
    </>
  )
}
