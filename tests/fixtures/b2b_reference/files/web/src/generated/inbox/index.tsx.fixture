import * as React from "react";
import { Link } from "react-router";
import { useInfiniteQuery, useQuery, useQueryClient, type InfiniteData } from "@tanstack/react-query";
import { AppPageHeader, AppPageSection, AppPageTitle } from "@kit/layouts/app";
import { AgentDecision, type ActionResult, AsyncContent } from "@kit/patterns";
import {
  Alert,
  AlertDescription,
  AlertTitle,
  Button,
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
  Field,
  FieldLabel,
  Input,
  Skeleton,
  Textarea,
  ToggleGroup,
  ToggleGroupItem,
} from "@kit/ui";
import { formatRelative } from "@kit/lib";
import { isApiError, queryContentProps, watchInterval } from "@kit/data";
import { SecurityCheckIcon } from "@kit/icons";
import { type AppArea, areaPath } from "../../app/area";
import { useAreaApi, useWhoami } from "../../app/services";
import { type Decision, inboxApi, type InboxItem, type InboxItemState, type InboxPage, type Review, type ReviewNeeds } from "../../api/inbox";

/**
 * GENERATED. The Inbox area: the approvals and questions waiting in the person's own
 * conversations, which only they decide. Notices, knowledge proposals and interrupted sessions
 * stay with the Agent's operators, on the Developer dashboard.
 */
export const inboxArea: AppArea = {
  id: "inbox",
  label: "Inbox",
  icon: SecurityCheckIcon,
  path: "/inbox",
  routes: ({ areas }) => [{ path: "inbox", element: <InboxOfPerson conversations={areaPath(areas, "conversations")} /> }],
};

/** One page per person: what one of them decided isn't shown to the next who signs in here. */
function InboxOfPerson(props: { conversations: string | null }) {
  const { me } = useWhoami();
  return <InboxPageView key={me?.person.subject} {...props} />;
}

/** What the page was told of an item. Unless it is `final`, the item may still wait. */
type Told = { item: InboxItem; outcome: string; final: boolean };

/** What a refresh can change. The cursors differ on every read, so they don't count. */
const pagesKey = ({ pages }: InfiniteData<InboxPage, string | null>) =>
  JSON.stringify(pages.map(({ items, issues, next_cursor }) => [items, issues, next_cursor !== null]));

function InboxPageView({ conversations }: { conversations: string | null }) {
  const api = useAreaApi(inboxApi);
  const needs = useQuery({ queryKey: ["inbox", "review"], queryFn: ({ signal }) => api.reviewNeeds(signal) });
  // Read again as Cayu's watches read, and not at all while the tab is hidden.
  const waiting = useInfiniteQuery({
    queryKey: ["inbox", "items"],
    queryFn: ({ pageParam, signal }) => api.list(pageParam, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor,
    refetchInterval: React.useMemo(() => watchInterval({ key: pagesKey }), []),
  });
  // What this page was told stays below, so an outcome doesn't vanish with its card.
  const [told, setTold] = React.useState<Told[]>([]);
  const pages = waiting.data?.pages ?? [];
  const items = pages.flatMap((page) => page.items).filter((item) => !told.some((done) => done.final && done.item.id === item.id));
  // An item that is back in the list speaks for itself.
  const past = told.filter((done) => done.final || !items.some((item) => item.id === done.item.id));
  const issues = new Set(pages.flatMap((page) => page.issues.map((issue) => issue.detail)));
  // An empty list proves that nothing waits only when all of it was read and every outcome is known.
  const complete = issues.size === 0 && !waiting.hasNextPage && past.every((done) => done.final);
  return (
    <div className="flex flex-col gap-page-section" data-origin="generated">
      <AppPageHeader description="Approvals and questions waiting in your own conversations. Only you decide them.">
        <AppPageTitle>Inbox</AppPageTitle>
      </AppPageHeader>
      {[...issues].map((detail) => (
        <Alert key={detail} variant="warning">
          <AlertTitle>Something couldn't be listed</AlertTitle>
          <AlertDescription>{detail}</AlertDescription>
        </Alert>
      ))}
      <AsyncContent {...queryContentProps(needs.data ? waiting : needs, "Couldn't load the inbox.")} skeleton={<Skeleton className="h-64 w-full" />}>
        {items.length === 0 ? (
          <Empty>
            <EmptyHeader>
              <EmptyTitle>{complete ? "Nothing is waiting for you" : "Nothing to show right now"}</EmptyTitle>
              <EmptyDescription>When the Agent needs your approval or an answer, it shows here.</EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <div className="flex flex-col gap-4">
            {needs.data
              ? items.map((item) => (
                  <ItemCard
                    // One card per exact pause: a refresh never puts another item under this one's buttons.
                    key={item.id}
                    item={item}
                    needs={needs.data}
                    conversations={conversations}
                    onTold={(outcome, final) => setTold((current) => [{ item, outcome, final }, ...current.filter((done) => done.item.id !== item.id)])}
                  />
                ))
              : null}
          </div>
        )}
      </AsyncContent>
      {waiting.hasNextPage ? (
        <Button variant="outline" className="self-center" disabled={waiting.isFetchingNextPage} onClick={() => waiting.fetchNextPage()}>
          {waiting.isFetchingNextPage ? "Loading…" : "Show more"}
        </Button>
      ) : null}
      {past.length > 0 ? (
        <AppPageSection title="While you were here">
          <ul role="status" className="flex flex-col gap-2 text-sm">
            {past.map(({ item, outcome }) => (
              <li key={item.id} className="break-words">
                <span className="font-medium">{item.question ?? item.tool_name ?? item.title}</span>: {outcome}
              </li>
            ))}
          </ul>
        </AppPageSection>
      ) : null}
    </div>
  );
}

const VERBS: Record<string, string> = { approve: "approved", deny: "denied", answer: "answered", expire: "expired", dismiss: "dismissed" };

const UNCONFIRMED = "Cayu can't say right now what became of this. If it still waits, it may show here again.";

/** What came of an item that no longer waits, from Cayu's own record; null while it may wait. */
function outcomeOf(state: InboxItemState): string | null {
  if (state.status === "pending" || state.status === "unavailable") return null;
  if (!state.settlement) return "It no longer waits for a decision.";
  const { decision, decided_by } = state.settlement;
  return `Recorded as ${VERBS[decision] ?? decision}${decided_by ? ` by ${decided_by.subject}` : ""}.`;
}

function ItemCard({
  item,
  needs,
  conversations,
  onTold,
}: {
  item: InboxItem;
  needs: ReviewNeeds;
  conversations: string | null;
  onTold: (outcome: string, final: boolean) => void;
}) {
  const api = useAreaApi(inboxApi);
  const queryClient = useQueryClient();
  const [text, setText] = React.useState("");
  const [review, setReview] = React.useState<Review | null>(null);
  // What Cayu refused because the Agent was updated while this waited. Only an operator can
  // carry the wait over to the updated Agent. A denial may still be taken: it runs nothing.
  const [updated, setUpdated] = React.useState<string[]>([]);
  const question = item.kind === "question";
  const typed = text.trim();

  const settle = async (decision: string): Promise<ActionResult> => {
    const body: Decision = {
      decision: decision as Decision["decision"],
      ...(typed ? (question ? { answer: text } : { reason: text }) : {}),
      ...(review ? { review_reference: review.reference } : {}),
    };
    const finish = (outcome: string): ActionResult => {
      onTold(outcome, true);
      return { status: "success", message: outcome };
    };
    try {
      const outcome = outcomeOf((await api.settle(item.id, body)).item);
      if (outcome) return finish(outcome);
      onTold(UNCONFIRMED, false);
      return { status: "error", retryable: true, message: UNCONFIRMED };
    } catch (error) {
      // What was read may no longer be what waits: read it again before another decision.
      setReview(null);
      if (isApiError(error, "conflict") && error.code === "profile_changed") {
        setUpdated(decision === "approve" ? ["approve"] : ["approve", "deny", "answer"]);
        return { status: "error", retryable: true, message: "" };
      }
      const lost = !isApiError(error) || error.kind === "unknown-outcome";
      if (lost || isApiError(error, "conflict") || isApiError(error, "not-found")) {
        // Cayu's record says what is the case, whatever became of the answer.
        const state = await api.item(item.id).catch(() => null);
        const outcome = state && outcomeOf(state);
        if (outcome) return finish(outcome);
        if (state?.status === "unavailable") {
          onTold(UNCONFIRMED, false);
          return { status: "error", retryable: true, message: UNCONFIRMED };
        }
        if (lost && !state)
          return { status: "error", retryable: false, message: "Nobody could confirm whether your decision arrived. Check again before deciding." };
        if (lost) return { status: "error", retryable: true, message: "No decision is recorded so far. You can decide again." };
      }
      return { status: "error", retryable: true, message: (error as Error).message };
    } finally {
      // The list, the Overview's counts and the conversation all follow a decision.
      void queryClient.invalidateQueries();
    }
  };

  // With a review policy Cayu takes a decision only with the reference of what was read.
  const unread = needs.required && !review?.reference ? "Read what waits first." : undefined;
  const withheld = needs.required && review && review.status !== "permitted" ? "What it would do is withheld from you." : undefined;
  const name = item.tool_name ?? item.title;
  // One decision settles every call of the Agent's step: what is approved is named in full.
  const calls = decidedCalls(item, review);
  const released = calls?.filter((call) => call.on_grant === "eligible" || call.on_grant === "unchecked").length;
  const more = released === undefined ? " and any other call of this step" : released > 1 ? ` and ${released - 1} more` : "";
  const actions = question
    ? [{ id: "answer", label: "Send answer", disabledReason: unread ?? withheld ?? (typed ? undefined : "Choose or type an answer.") }]
    : [
        {
          id: "approve",
          label: "Approve",
          disabledReason: unread ?? withheld,
          // Asked again by name, so a click that lands on a card that just moved decides nothing.
          confirmation: {
            title: `Approve ${name}${more}?`,
            description:
              released === 0
                ? "No call can run. The Agent may carry on without it."
                : more
                  ? "This lets the Agent make all these calls."
                  : "This lets the Agent make this call.",
          },
        },
        {
          id: "deny",
          label: "Deny",
          disabledReason: unread,
          confirmation: {
            title: `Deny ${name}${more}?`,
            // Cayu ends some conversations that can't go on, such as after an update of the Agent.
            description: "Nothing runs. The Agent may carry on without it, or this conversation may end.",
            destructive: true,
          },
        },
      ];
  return (
    <AgentDecision
      requestId={item.id}
      title={item.title}
      description={`${question ? "Question" : "Approval"}, asked ${formatRelative(item.created_at)}`}
      actions={actions.filter((action) => item.decisions.includes(action.id) && !updated.includes(action.id))}
      onAction={settle}
    >
      {conversations && item.session_id ? (
        <Link to={`${conversations}/${encodeURIComponent(item.session_id)}`} className="self-start text-sm underline underline-offset-4">
          {item.session_title ?? "Open the conversation"}
        </Link>
      ) : null}
      {item.question && item.question !== item.title ? <p className="text-sm break-words whitespace-pre-wrap">{item.question}</p> : null}
      {item.detail && item.detail !== item.question ? <p className="text-sm break-words whitespace-pre-wrap">{item.detail}</p> : null}
      {item.approval?.tool_effect === "external" ? <p className="text-sm font-medium">This call may change something outside the Agent.</p> : null}
      <CallsDecided calls={calls} question={question} />
      {needs.required ? (
        <ReviewBlock item={item} purpose={needs.purpose} review={review} onReview={setReview} />
      ) : question ? null : (
        <Alert variant="warning">
          <AlertTitle>The call's arguments aren't shown</AlertTitle>
          <AlertDescription>This Agent doesn't publish what it would call {name} with. Approving allows it as it is.</AlertDescription>
        </Alert>
      )}
      {question && item.options.length > 0 ? (
        <ToggleGroup
          aria-label="Choices"
          variant="outline"
          spacing={1}
          value={[text]}
          onValueChange={(next: string[]) => setText(next.at(-1) ?? "")}
          className="flex-wrap"
        >
          {item.options.map((option) => (
            <ToggleGroupItem key={option} value={option}>
              {option}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      ) : null}
      <Field>
        <FieldLabel>{question ? "Your answer" : "Reason (optional)"}</FieldLabel>
        {question ? (
          <Textarea value={text} onChange={(event) => setText(event.target.value)} />
        ) : (
          <Input value={text} onChange={(event) => setText(event.target.value)} />
        )}
      </Field>
      {updated.length ? (
        <Alert variant="warning">
          <AlertTitle>The Agent was updated while this waited</AlertTitle>
          <AlertDescription>
            {updated.includes("deny")
              ? "Nothing was decided. An operator of this Agent has to decide this one, on its Developer dashboard."
              : "Nothing was decided. Only an operator of this Agent can approve this now, on its Developer dashboard. You can still try to deny it."}
          </AlertDescription>
        </Alert>
      ) : null}
    </AgentDecision>
  );
}

const ON_GRANT = {
  eligible: "may run if you approve",
  denied: "refused by the Agent's policy, doesn't run",
  withheld: "can't run",
  refused: "approval would be refused; deny so the agent can ask again",
  unchecked: "checked when opened",
};
const ON_ANSWER = {
  ...ON_GRANT,
  eligible: "may run when you answer",
  refused: "would be refused under current policy",
};

type Calls = NonNullable<InboxItem["approval"]>["calls"];

/**
 * Every call an approval or an answer decides, or undefined when that isn't known: a source that lists none
 * couldn't be read, and two that disagree prove nothing, so neither is taken for a single call.
 */
function decidedCalls(item: InboxItem, review: Review | null): Calls {
  const listed = (item.kind === "question" ? item.question_calls : item.approval?.calls) ?? [];
  const reviewed = (review?.calls ?? []).map(({ tool_name, on_grant, planned_runs }) => ({
    // A review names a call nothing answers to, which the model may have made up. The list doesn't.
    tool_name: on_grant === "withheld" ? null : plain(tool_name),
    on_grant,
    reason: null,
    planned_runs: planned_runs?.map((run) => ({ tool_name: plain(run.tool_name), place: plain(run.place), reason: null })),
  }));
  if (listed.length && reviewed.length && listed.length !== reviewed.length) return undefined;
  if (listed.length) {
    if (reviewed.length && listed.some((call) => call.on_grant === "unchecked")) {
      return listed.map((call, index) => {
        const checked = reviewed[index]!;
        if (call.on_grant !== "unchecked") return call;
        return {
          ...call,
          on_grant: checked.on_grant,
          ...(checked.on_grant === "refused" ? { planned_runs: undefined } : {}),
        };
      });
    }
    return listed;
  }
  return reviewed.length ? reviewed : undefined;
}

/** Every call a decision covers, when it is more than the one the card names, or that one won't run or plans runs. */
function CallsDecided({ calls, question }: { calls: Calls; question: boolean }) {
  if (calls?.length === 1 && calls[0]?.on_grant === "eligible" && !calls[0].planned_runs?.length) return null;
  if (!calls)
    return (
      <Alert variant="warning">
        <AlertDescription>Which other calls this decides isn't known. {question ? "Answering" : "Approving"} may run more than this one.</AlertDescription>
      </Alert>
    );
  return (
    <div className="flex flex-col gap-1 text-sm">
      <p className="font-medium">
        {calls.length === 1 ? "What approving does:" : `One ${question ? "answer" : "decision"} covers all ${calls.length} calls of this step:`}
      </p>
      <ol aria-label="Calls this decides" className="list-decimal pl-5">
        {calls.map((call, index) => (
          // oxlint-disable-next-line react/no-array-index-key -- a fixed list, and names repeat
          <li key={index} className="break-words">
            {call.tool_name ?? "An unnamed call"}: {(question ? ON_ANSWER : ON_GRANT)[call.on_grant]}
            {call.reason ? ` (${call.reason})` : ""}
            {call.planned_runs?.length ? (
              <ul aria-label="Runs it will make" className="list-disc pl-5">
                {call.planned_runs.map((run, at) => (
                  // oxlint-disable-next-line react/no-array-index-key -- a fixed plan, and runs repeat
                  <li key={at}>
                    runs {run.tool_name} in {run.place}
                    {run.reason ? ` (${run.reason})` : ""}
                  </li>
                ))}
              </ul>
            ) : null}
          </li>
        ))}
      </ol>
    </div>
  );
}

// Cayu escapes a review's text as HTML. Undo that once; React then shows it as text.
const ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#x27;": "'" };
const plain = (value: string) => value.replace(/&(?:amp|lt|gt|quot|#x27);/g, (entity) => ENTITIES[entity] ?? entity);

/** What the Agent's review policy shows of the item. It stays in this card, outside the query cache. */
function ReviewBlock({
  item,
  purpose,
  review,
  onReview,
}: {
  item: InboxItem;
  purpose: string | null;
  review: Review | null;
  onReview: (review: Review | null) => void;
}) {
  const api = useAreaApi(inboxApi);
  const [error, setError] = React.useState<string | null>(null);
  const [whole, setWhole] = React.useState<{ of: Review; text: Record<string, string> } | null>(null);
  const session = item.session_id;
  if (purpose === null || session === null)
    return (
      <Alert variant="warning">
        <AlertDescription>This Agent's review policy doesn't open this to its own app. Ask its operator to decide it.</AlertDescription>
      </Alert>
    );
  const attempt = async (read: () => Promise<void>) => {
    setError(null);
    await read().catch((caught: Error) => setError(caught.message));
  };
  const readWhole = async (shown: Review, key: string) => {
    const { text } = await api.longField(session, shown.reference, key);
    if (text === null) throw new Error("The whole value is withheld from you.");
    setWhole((current) => ({ of: shown, text: { ...(current?.of === shown ? current.text : {}), [key]: plain(text) } }));
  };
  return (
    <div className="flex flex-col gap-3 text-sm">
      <Button variant="outline" className="self-start" onClick={() => void attempt(async () => onReview(await api.review(session, purpose)))}>
        {review ? "Read it again" : "Show what waits"}
      </Button>
      {review ? (
        <>
          {review.status === "permitted" ? null : <p>{review.guidance}</p>}
          <dl className="flex flex-col gap-2">
            {review.fields.map((field, index) => (
              // oxlint-disable-next-line react/no-array-index-key -- a fixed list, and labels repeat
              <div key={index}>
                <dt className="font-medium">{plain(field.label)}</dt>
                <dd className="break-words whitespace-pre-wrap">{plain(field.text)}</dd>
              </div>
            ))}
          </dl>
          {review.long_fields.map((field) => {
            const text = whole?.of === review && Object.hasOwn(whole.text, field.key) ? whole.text[field.key] : null;
            return text === null ? (
              <div key={field.key} className="flex flex-wrap items-center gap-2">
                <span>{plain(field.label)} is cut above.</span>
                <Button size="sm" variant="outline" onClick={() => void attempt(() => readWhole(review, field.key))}>
                  Show all {field.characters.toLocaleString()} characters
                </Button>
              </div>
            ) : (
              <pre key={field.key} className="max-h-96 overflow-auto rounded-lg bg-muted p-3 break-words whitespace-pre-wrap">
                {text}
              </pre>
            );
          })}
        </>
      ) : null}
      {error ? <p role="alert">{error}</p> : null}
    </div>
  );
}
