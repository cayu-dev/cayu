import * as React from "react";
import { queryOptions, type UseQueryResult } from "@tanstack/react-query";
import { z } from "zod";
import { DataTable } from "@kit/patterns";
import { Button, defineStatuses, StatusBadge } from "@kit/ui";
import { formatDateTime, formatDuration, formatRelative, plural } from "@kit/lib";
import { queryTableProps, type Requester, watchInterval } from "@kit/data";

/**
 * BUILDING BLOCK. The task series the Agent's task store keeps (`TaskStore.save_task_series`,
 * `reconcile_task_series`): one row per series, with its timetable, whether it is paused, its
 * next occurrence and the task queued for it, and its last run and how it ended. A series
 * spans every task it queues, so an app whose people are the Agent's operators shows it.
 */
const occurrence = z.object({
  task_id: z.string(),
  at: z.string(),
  status: z.string(),
  attempts: z.number(),
  started_at: z.string().nullable(),
  ended_at: z.string().nullable(),
  outcome: z.string().nullable(),
});
export type SeriesOccurrence = z.infer<typeof occurrence>;

export const taskSeries = z.object({
  id: z.string(),
  title: z.string(),
  task_type: z.string(),
  cron: z.string().nullable(),
  every_seconds: z.number().nullable(),
  timezone: z.string(),
  paused: z.boolean(),
  missed_occurrences: z.number(),
  last_missed_at: z.string().nullable(),
  updated_at: z.string(),
  next: occurrence.nullable(),
  last: occurrence.nullable(),
});
export type TaskSeries = z.infer<typeof taskSeries>;

const seriesPath = (id: string, action: "pause" | "resume") => `task-series/${encodeURIComponent(id)}/${action}`;

/** `GET /app/task-series` and its pause and resume (integrations/http/generated/task_series.py). */
export function taskSeriesApi(request: Requester) {
  return {
    list: (signal?: AbortSignal) => request("task-series", { signal, schema: z.array(taskSeries) }),
    pause: (id: string) => request(seriesPath(id, "pause"), { method: "POST", schema: taskSeries }),
    resume: (id: string) => request(seriesPath(id, "resume"), { method: "POST", schema: taskSeries }),
  };
}
export type TaskSeriesApi = ReturnType<typeof taskSeriesApi>;

export const taskSeriesKey = ["task-series"] as const;

/**
 * The series, followed as Cayu's watches read its API (`watchInterval`): an occurrence can
 * start or end at any time, so the list is read every 15 seconds while it changes and less
 * often while it doesn't, and an unchanged read costs a 304.
 */
export const taskSeriesQuery = (api: TaskSeriesApi) =>
  queryOptions({
    queryKey: taskSeriesKey,
    queryFn: ({ signal }) => api.list(signal),
    refetchInterval: watchInterval<TaskSeries[]>(),
  });

/** A task's status, for the occurrence queued now. */
const occurrenceStatus = defineStatuses<string>({
  pending: { label: "Queued", tone: "waiting" },
  waiting_dependencies: { label: "Waiting", tone: "waiting" },
  waiting_group: { label: "Waiting", tone: "waiting" },
  claimed: { label: "Starting", tone: "progress" },
  running: { label: "Running", tone: "progress" },
  paused: { label: "Paused", tone: "neutral" },
  blocked: { label: "Blocked", tone: "warning" },
  needs_attention: { label: "Needs attention", tone: "warning" },
});

/** How an occurrence ended (`Outcome` in task_series.py). */
export const seriesOutcome = defineStatuses<string>({
  completed: { label: "Completed", tone: "success" },
  failed: { label: "Failed", tone: "danger" },
  cancelled: { label: "Cancelled", tone: "neutral" },
  skipped: { label: "Skipped", tone: "warning" },
  not_run: { label: "Not run", tone: "neutral" },
});

/** "Every 1h 0m", or the cron expression and its time zone. */
export function timetable(row: Pick<TaskSeries, "cron" | "every_seconds" | "timezone">): string {
  if (row.every_seconds !== null) {
    // formatDuration drops the seconds of an hour or more; a timetable keeps them.
    const seconds = row.every_seconds >= 3_600 ? row.every_seconds % 60 : 0;
    return `Every ${formatDuration(row.every_seconds)}${seconds ? ` ${seconds}s` : ""}`;
  }
  return `${row.cron ?? "—"} (${row.timezone})`;
}

function When({ value }: { value: string | null }) {
  if (!value) return <span>—</span>;
  return (
    <time dateTime={value} title={formatDateTime(value)}>
      {formatRelative(value)}
    </time>
  );
}

function Run({ run, empty }: { run: SeriesOccurrence | null; empty: string }) {
  if (!run) return <span className="text-text-secondary">{empty}</span>;
  return (
    <span className="flex min-w-40 flex-col gap-1">
      <span className="flex flex-wrap items-center gap-2">
        {run.outcome ? <seriesOutcome.Badge status={run.outcome} /> : <occurrenceStatus.Badge status={run.status} />}
        <When value={run.ended_at ?? run.at} />
      </span>
      <code className="text-footnote text-text-secondary">
        {run.task_id}
        {run.attempts > 1 ? ` · ${plural(run.attempts, "attempt")}` : ""}
      </code>
    </span>
  );
}

/** Pause or resume one series; `onChanged` refreshes what shows it. */
export function SeriesPauseButton({ api, row, onChanged }: { api: TaskSeriesApi; row: TaskSeries; onChanged: () => Promise<unknown> }) {
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const change = async () => {
    setBusy(true);
    setError(null);
    try {
      await (row.paused ? api.resume(row.id) : api.pause(row.id));
      await onChanged();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  };
  return (
    <span className="flex flex-col items-end gap-1">
      <Button variant="outline" size="sm" disabled={busy} onClick={change} aria-label={`${row.paused ? "Resume" : "Pause"} ${row.title}`}>
        {row.paused ? "Resume" : "Pause"}
      </Button>
      {error ? (
        <span role="alert" className="max-w-56 text-right text-footnote text-danger-foreground">
          {error}
        </span>
      ) : null}
    </span>
  );
}

export function TaskSeriesList({
  label,
  query,
  actions,
  emptyDescription,
}: {
  label: string;
  query: UseQueryResult<TaskSeries[]>;
  /** The controls for one series, such as `SeriesPauseButton` for a role that may change things. */
  actions?: (row: TaskSeries) => React.ReactNode;
  emptyDescription: React.ReactNode;
}) {
  return (
    <div data-origin="block">
      <DataTable
        {...queryTableProps(query, "Couldn't load the task series.")}
        label={label}
        showHeading={false}
        rows={query.data ?? []}
        rowId={(row) => row.id}
        searchText={(row) => `${row.title} ${row.id} ${row.task_type}`}
        itemLabel={{ singular: "series", plural: "series" }}
        emptyTitle="No task series"
        emptyDescription={emptyDescription}
        columns={[
          {
            key: "series",
            label: "Series",
            sortValue: (row) => row.id,
            cell: (row) => (
              <span className="flex min-w-48 flex-col gap-0.5">
                <span className="font-medium">{row.title}</span>
                <code className="text-footnote text-text-secondary">{row.id}</code>
              </span>
            ),
          },
          {
            key: "timetable",
            label: "Timetable",
            cell: (row) => (
              <span className="flex flex-col gap-0.5">
                <code className="text-body-sm">{timetable(row)}</code>
                {row.missed_occurrences > 0 ? (
                  <span className="text-footnote text-text-secondary">
                    {plural(row.missed_occurrences, "occurrence")} missed, the latest <When value={row.last_missed_at} />
                  </span>
                ) : null}
              </span>
            ),
          },
          {
            key: "state",
            label: "State",
            sortValue: (row) => (row.paused ? 1 : 0),
            cell: (row) => <StatusBadge tone={row.paused ? "neutral" : "success"}>{row.paused ? "Paused" : "Active"}</StatusBadge>,
          },
          { key: "next", label: "Next run", sortValue: (row) => row.next?.at ?? "", cell: (row) => <Run run={row.next} empty="Nothing queued" /> },
          {
            key: "last",
            label: "Last run",
            sortValue: (row) => row.last?.ended_at ?? row.last?.at ?? "",
            cell: (row) => <Run run={row.last} empty="Not run yet" />,
          },
          ...(actions ? [{ key: "actions", label: "", cell: (row: TaskSeries) => actions(row) }] : []),
        ]}
      />
    </div>
  );
}
