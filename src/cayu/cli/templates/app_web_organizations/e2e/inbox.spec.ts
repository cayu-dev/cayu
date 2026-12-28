import { type APIRequestContext, expect, type Page, type Route, test } from "@playwright/test";
import answers from "./inbox-answers.json" with { type: "json" };

/**
 * THE AGENT'S OWN. The Inbox: a person decides the item they read, once, and is told what
 * Cayu recorded. Cayu's inbox routes are stood in for here, so the test needs no agent run.
 * They answer what Cayu's own routes answered (`inbox-answers.json`); ids and times are made up.
 */
const { items: ITEMS, settled: SETTLED, states: STATES, refused: REFUSED, review: REVIEW } = answers;

/** A recorded item under another id, and another tool's name. */
const approval = (id: string, tool_name: string) => ({
  ...ITEMS.approval,
  id,
  tool_name,
  approval: { ...ITEMS.approval.approval, calls: ITEMS.approval.approval.calls.map((call) => ({ ...call, tool_name })) },
});

/** Cayu's inbox with ``items``: what was sent to settle them, and how it answers. */
async function inbox(page: Page, items: object[], needs: object = answers.needs) {
  const cayu = {
    items,
    sent: [] as { id: string; body: Record<string, unknown> }[],
    state: STATES.pending as object,
    reads: 0,
    settle: (route: Route, _attempt: number) => route.fulfill({ json: SETTLED.approve }),
  };
  await page.route(/\/app\/inbox-review$/, (route) => route.fulfill({ json: needs }));
  await page.route(/\/app\/resources\/inbox(\?.*)?$/, (route) => {
    cayu.reads += 1;
    return route.fulfill({ json: { ...answers.empty, items: cayu.items } });
  });
  await page.route(/\/app\/resources\/inbox\/[^/]+$/, (route) => route.fulfill({ json: cayu.state }));
  await page.route(/\/app\/resources\/inbox\/[^/]+\/settle$/, (route) => {
    const id = decodeURIComponent(new URL(route.request().url()).pathname.split("/").at(-2) ?? "");
    cayu.sent.push({ id, body: route.request().postDataJSON() as Record<string, unknown> });
    return cayu.settle(route, cayu.sent.length);
  });
  return cayu;
}

async function open(page: Page, request: APIRequestContext) {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const people = (await (await request.get("/app/dev/people")).json()) as string[];
  await page.getByRole("button", { name: people[0], exact: true }).click();
  await page.getByLabel("Primary").getByRole("link", { name: "Inbox" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Inbox" })).toBeVisible();
}

const confirm = (page: Page) => page.getByRole("alertdialog");
/** A list that Cayu couldn't read in full proves nothing about what waits. */
test("an empty list that is incomplete doesn't say that nothing waits", async ({ page, request }) => {
  await inbox(page, []);
  await page.route(/\/app\/resources\/inbox(\?.*)?$/, (route) =>
    route.fulfill({ json: { ...answers.empty, issues: [{ detail: "One conversation couldn't be read." }] } }),
  );
  await open(page, request);
  await expect(page.getByText("One conversation couldn't be read.")).toBeVisible();
  await expect(page.getByText("Nothing to show right now")).toBeVisible();
  await expect(page.getByText("Nothing is waiting for you")).toHaveCount(0);
});

const recorded = (page: Page) => page.getByText(/Recorded as/);

test("a person decides the item they confirmed, whatever a refresh does to the list", async ({ page, request }) => {
  test.setTimeout(60_000);
  const cayu = await inbox(page, [approval("one", "send_letter")]);
  await open(page, request);
  await expect(page.getByText("The call's arguments aren't shown")).toBeVisible();
  // A click only asks, by name.
  await page.getByRole("button", { name: "Approve" }).click();
  await expect(confirm(page).getByText("Approve send_letter?")).toBeVisible();
  expect(cayu.sent).toEqual([]);

  // Another item takes the first one's place while the question is open.
  cayu.items = [approval("two", "delete_account"), approval("one", "send_letter")];
  await expect(page.getByText("delete_account").first()).toBeAttached({ timeout: 30_000 });
  await expect(confirm(page).getByText("Approve send_letter?")).toBeVisible();
  cayu.items = [approval("two", "delete_account")];
  cayu.settle = async (route) => {
    await new Promise((done) => setTimeout(done, 500));
    await route.fulfill({ json: SETTLED.approve });
  };
  await confirm(page).getByRole("button", { name: "Approve" }).dblclick();
  await expect(recorded(page)).toHaveText(/send_letter: Recorded as approved by carol/);
  expect(cayu.sent).toEqual([{ id: "one", body: { decision: "approve" } }]);
});

test("an item that is gone takes its open question with it", async ({ page, request }) => {
  test.setTimeout(60_000);
  const cayu = await inbox(page, [approval("one", "send_letter")]);
  await open(page, request);
  await page.getByRole("button", { name: "Approve" }).click();
  cayu.items = [approval("two", "delete_account")];
  await expect(confirm(page)).toHaveCount(0, { timeout: 30_000 });
  await expect(page.getByText("delete_account").first()).toBeVisible();
  expect(cayu.sent).toEqual([]);
});

test("after a lost answer the page says what Cayu recorded", async ({ page, request }) => {
  const cayu = await inbox(page, [approval("one", "send_letter")]);
  cayu.settle = (route) => route.abort("connectionreset");
  await open(page, request);
  const approve = async () => {
    await page.getByRole("button", { name: "Approve" }).click();
    await confirm(page).getByRole("button", { name: "Approve" }).click();
  };
  await approve();
  await expect(page.getByText("No decision is recorded so far.")).toBeVisible();
  // This time it arrived, and only the answer was lost.
  cayu.state = SETTLED.approve.item;
  cayu.items = [];
  await approve();
  await expect(recorded(page)).toHaveText(/Recorded as approved by carol/);
  await expect(page.getByText("Nothing is waiting for you")).toBeVisible();
});

test("one approval names every call it releases, and the ones it doesn't", async ({ page, request }) => {
  const { calls: _unread, ...unknown } = ITEMS.several.approval;
  const cayu = await inbox(page, [ITEMS.several]);
  await open(page, request);
  await expect(page.getByRole("list", { name: "Calls this decides" }).getByRole("listitem")).toHaveText([
    "look_up: may run if you approve",
    "send: may run if you approve (Approve it.)",
    "publish: may run if you approve (Approve it.)",
    "remove: refused by the Agent's policy, doesn't run (Never removed here.)",
  ]);
  await page.getByRole("button", { name: "Approve" }).click();
  await expect(confirm(page).getByText("Approve send and 2 more?")).toBeVisible();
  await confirm(page).getByRole("button", { name: "Cancel" }).click();

  // Calls no tool answers to are counted, not named; calls Cayu couldn't read are said to be unknown.
  cayu.items = [ITEMS.unknown_tool];
  await page.reload();
  await expect(page.getByText("An unnamed call: can't run")).toBeVisible();
  // One that can't run is said too, though it is the only one.
  const [first] = ITEMS.unknown_tool.approval.calls;
  cayu.items = [{ ...ITEMS.several, approval: { ...unknown, calls: [{ ...first, on_grant: "withheld" }] } }];
  await page.reload();
  await expect(page.getByText("What approving does:")).toBeVisible();
  // An empty list is no list, and never one call.
  cayu.items = [{ ...ITEMS.several, approval: { ...unknown, calls: [] } }];
  await page.reload();
  await expect(page.getByText("Which other calls this decides isn't known.")).toBeVisible();
  cayu.items = [{ ...ITEMS.several, approval: unknown }];
  await page.reload();
  await expect(page.getByText("Which other calls this decides isn't known.")).toBeVisible();
  await page.getByRole("button", { name: "Approve" }).click();
  await expect(confirm(page).getByText("Approve send and any other call of this step?")).toBeVisible();
  expect(cayu.sent).toEqual([]);
});

test("a refusal says why, and an updated Agent leaves only what can still be decided", async ({ page, request }) => {
  // It waits for the page's own refreshes.
  test.setTimeout(90_000);
  const cayu = await inbox(page, [ITEMS.approval]);
  const { already_settled, profile_changed, superseded, unavailable } = REFUSED;
  await open(page, request);
  const deny = async (refused: { status: number; json: object }, state: object, listed: object[] = [ITEMS.approval]) => {
    cayu.settle = (route) => {
      cayu.items = listed;
      return route.fulfill(refused);
    };
    cayu.state = state;
    await page.getByRole("button", { name: "Deny" }).click();
    // Said on a first denial too: the page can't know yet that the Agent was updated.
    await expect(confirm(page).getByText("or this conversation may end")).toBeVisible();
    await confirm(page).getByRole("button", { name: "Deny" }).click();
  };
  // Nothing says what became of it: it isn't called decided, and it is back with the next read.
  await deny(unavailable, STATES.unavailable, []);
  await expect(page.getByText("Cayu can't say right now what became of this.")).toBeVisible();
  cayu.items = [ITEMS.approval];
  await page.evaluate(() => window.dispatchEvent(new Event("visibilitychange")));
  await expect(page.getByRole("button", { name: "Deny" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("While you were here")).toHaveCount(0);

  await deny(profile_changed, STATES.pending);
  await expect(page.getByText("An operator of this Agent has to decide this one")).toBeVisible();
  await expect(page.getByRole("button", { name: "Approve" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Deny" })).toHaveCount(0);
  expect(cayu.sent.map(({ body }) => body)).toEqual([{ decision: "deny" }, { decision: "deny" }]);

  // Approving needs an operator now. A denial may still be taken, and the page says what it does.
  await page.reload();
  cayu.settle = (route) => route.fulfill(profile_changed);
  await page.getByRole("button", { name: "Approve" }).click();
  await confirm(page).getByRole("button", { name: "Approve" }).click();
  await expect(page.getByText("Only an operator of this Agent can approve this now")).toBeVisible();
  await expect(page.getByRole("button", { name: "Approve" })).toHaveCount(0);
  await page.getByRole("button", { name: "Deny" }).click();
  await expect(confirm(page).getByText("or this conversation may end")).toBeVisible();
  cayu.settle = (route) => {
    cayu.items = [];
    return route.fulfill({ json: SETTLED.deny });
  };
  await confirm(page).getByRole("button", { name: "Deny" }).click();
  await expect(recorded(page)).toHaveText(/send: Recorded as denied by carol/);
  expect(cayu.sent.slice(-2).map(({ body }) => body)).toEqual([{ decision: "approve" }, { decision: "deny" }]);

  cayu.items = [ITEMS.approval];
  await page.reload();
  await deny(superseded, STATES.superseded);
  await expect(page.getByText("send: It no longer waits for a decision.")).toBeVisible();
  await page.reload();
  await deny(already_settled, SETTLED.approve.item);
  await expect(recorded(page)).toHaveText(/send: Recorded as approved by carol/);
});

test("the next person to sign in isn't shown what the last one decided", async ({ page, request }) => {
  const cayu = await inbox(page, [ITEMS.approval]);
  await open(page, request);
  await page.getByRole("button", { name: "Approve" }).click();
  cayu.items = [];
  await confirm(page).getByRole("button", { name: "Approve" }).click();
  await expect(recorded(page)).toBeVisible();
  const people = (await (await request.get("/app/dev/people")).json()) as string[];
  // The profile menu, on the same page: nothing else takes the last person's state away.
  await page.getByRole("button", { name: people[0] }).click();
  await page.getByRole("menuitemradio", { name: people[1] }).click();
  await expect(recorded(page)).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 1, name: "Inbox" })).toBeVisible();
});

test("a reviewed call is shown as text, says what is cut, and is decided as read", async ({ page, request }) => {
  const cayu = await inbox(page, [REVIEW.item], REVIEW.needs);
  await page.route(/\/human-review\?purpose=approvals$/, (route) => route.fulfill({ json: REVIEW.view }));
  await page.route(/\/human-review\/long-field$/, (route) => route.fulfill({ json: REVIEW.long_field }));
  await open(page, request);
  await expect(page.getByRole("button", { name: "Approve" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Deny" })).toBeDisabled();
  await page.getByRole("button", { name: "Show what waits" }).click();
  await expect(page.getByRole("list", { name: "Calls this decides" }).getByRole("listitem")).toHaveText([/^send: may run/, /^publish: may run/]);
  await expect(page.getByText('<a href="https://example.com">Click [here](https://example.com)</a> & more.').first()).toBeVisible();
  await expect(page.locator('a[href*="example.com"]')).toHaveCount(0);
  await expect(page.getByText("is cut above.")).toBeVisible();
  await page.getByRole("button", { name: /^Show all/ }).click();
  // The whole value, as text: Cayu's answer escapes it as HTML.
  const whole = REVIEW.long_field.text.replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&quot;", '"').replaceAll("&amp;", "&");
  await expect(page.locator("pre")).toHaveText(whole.trim(), { useInnerText: false });
  await page.getByRole("button", { name: "Approve" }).click();
  await confirm(page).getByRole("button", { name: "Approve" }).click();
  await expect(recorded(page)).toBeVisible();
  expect(cayu.sent).toEqual([{ id: REVIEW.item.id, body: { decision: "approve", review_reference: REVIEW.view.reference } }]);
});

test("a call that plans runs in other places names them, even when it is the only one", async ({ page, request }) => {
  const [call] = ITEMS.approval.approval.calls;
  const planned_runs = [
    { tool_name: "run_command", place: "copy", needs_approval: true, reason: "Runs a command." },
    { tool_name: "look_up", place: "copy", needs_approval: false, reason: null },
  ];
  const cayu = await inbox(page, [{ ...ITEMS.approval, approval: { ...ITEMS.approval.approval, calls: [{ ...call, planned_runs }] } }]);
  await open(page, request);
  await expect(page.getByText("What approving does:")).toBeVisible();
  const runs = page.getByRole("list", { name: "Runs it will make" }).getByRole("listitem");
  await expect(runs).toHaveText(["runs run_command in copy (Runs a command.)", "runs look_up in copy"]);

  // A call that waits with a question can plan some too.
  const asking = { tool_name: "ask_user", on_grant: "eligible", reason: null };
  cayu.items = [{ ...ITEMS.question, question_calls: [asking, { ...call, planned_runs: [planned_runs[1]] }] }];
  await page.reload();
  await expect(runs).toHaveText(["runs look_up in copy"]);
});

test("a review that lists no call, or other calls than the approval, leaves them unknown", async ({ page, request }) => {
  const cayu = await inbox(page, [REVIEW.item], REVIEW.needs);
  let view: object = REVIEW.view;
  await page.route(/\/human-review\?purpose=approvals$/, (route) => route.fulfill({ json: view }));
  await open(page, request);
  const unlisted = { ...REVIEW.item, approval: null };
  const [call] = REVIEW.view.calls;
  for (const [item, calls, known] of [
    [unlisted, [], false],
    [unlisted, REVIEW.view.calls, true],
    [unlisted, [call, { ...call, tool_name: "made_up", on_grant: "withheld" }], true],
    [REVIEW.item, [], true],
    [REVIEW.item, [call], false],
  ] as const) {
    cayu.items = [item];
    view = { ...REVIEW.view, calls };
    await page.reload();
    await page.getByRole("button", { name: "Show what waits" }).click();
    await expect(page.getByRole("button", { name: "Approve" })).toBeEnabled();
    await expect(page.getByRole("list", { name: "Calls this decides" })).toHaveCount(known ? 1 : 0);
    await expect(page.getByText("Which other calls this decides isn't known.")).toHaveCount(known ? 0 : 1);
    await expect(page.getByText("made_up")).toHaveCount(0);
  }
});

test("a question names the calls that answering lets go on, with a review or without", async ({ page, request }) => {
  const cayu = await inbox(page, [REVIEW.question]);
  const listed = page.getByRole("list", { name: "Calls this decides" }).getByRole("listitem");
  const calls = ["ask_user: may run when you answer", "look_up: may run when you answer", "remove: refused by the Agent's policy, doesn't run"];
  await open(page, request);
  await expect(listed).toHaveText(calls);
  await expect(page.getByText("One answer covers all 3 calls of this step:")).toBeVisible();
  // One alone in its step says nothing more, and one whose calls Cayu couldn't read says so.
  cayu.items = [ITEMS.question];
  await page.reload();
  await expect(page.getByRole("button", { name: "Rome" })).toBeVisible();
  await expect(listed).toHaveCount(0);
  cayu.items = [{ ...ITEMS.question, question_calls: undefined }];
  await page.reload();
  await expect(page.getByText("Answering may run more than this one.")).toBeVisible();

  cayu.items = [REVIEW.question];
  await page.route(/\/app\/inbox-review$/, (route) => route.fulfill({ json: REVIEW.needs }));
  await page.route(/\/human-review\?purpose=approvals$/, (route) => route.fulfill({ json: REVIEW.question_view }));
  await page.reload();
  await expect(page.getByRole("button", { name: "Send answer" })).toBeDisabled();
  await page.getByRole("button", { name: "Show what waits" }).click();
  await expect(page.getByRole("button", { name: "Read it again" })).toBeVisible();
  await expect(listed).toHaveText(calls);
});

test("a question's choices are text, and a hidden page reads nothing", async ({ page, request }) => {
  test.setTimeout(90_000);
  const cayu = await inbox(page, [ITEMS.question]);
  cayu.settle = (route) => route.fulfill({ json: SETTLED.answer });
  await open(page, request);
  // Cayu sends a question's text as its detail too: it is shown once.
  await expect(page.getByText("<b>Which</b> [city](https://example.com)?")).toHaveCount(1);
  await expect(page.locator('a[href*="example.com"]')).toHaveCount(0);

  await page.evaluate(() => {
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" });
    window.dispatchEvent(new Event("visibilitychange"));
  });
  const reads = cayu.reads;
  // Longer than the first interval between two reads.
  await page.waitForTimeout(20_000);
  expect(cayu.reads).toBe(reads);
  await page.evaluate(() => {
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "visible" });
    window.dispatchEvent(new Event("visibilitychange"));
  });

  await expect(page.getByRole("button", { name: "Send answer" })).toBeDisabled();
  await page.getByRole("button", { name: "Rome" }).click();
  cayu.items = [];
  await page.getByRole("button", { name: "Send answer" }).dblclick();
  await expect(recorded(page)).toHaveText(/answered by carol/);
  expect(cayu.sent).toEqual([{ id: ITEMS.question.id, body: { decision: "answer", answer: "Rome" } }]);
});
