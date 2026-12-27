/**
 * The steps a task's handler saved: read when the section is opened, and a step's result
 * when that step is. A claim is what the handler saved before an outside effect; one
 * without a result says nobody knows whether the effect happened.
 */
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ChevronRight } from "lucide-react"
import { useEffect, useState } from "react"
import { Button } from "@/components/ui/button"
import { ApiClientError } from "@/lib/api"
import { downloadBlob } from "@/lib/download-blob"
import type { TaskStepSummary } from "@/lib/generated/server-api"
import { fetchTaskStep, fetchTaskStepFile, fetchTaskSteps } from "../api/tasks"
import { TASK_POLL_MS } from "../app/task-polling"
import { ErrorState } from "./common"
import { ValueView } from "./session/value-view"

const SUMMARY =
  "flex min-w-0 cursor-pointer list-none items-center gap-3 px-3 py-2 text-sm hover:bg-muted/60 [&::-webkit-details-marker]:hidden"
const CHEVRON = "size-4 shrink-0 text-muted-foreground transition-transform"

const size = (bytes: number) =>
  bytes < 1024 ? `${bytes} bytes` : `${Math.round(bytes / 1024).toLocaleString("en-US")} KB`

/**
 * The view draws every value as elements of its own, so a larger result, which can be
 * hundreds of megabytes, is downloaded instead. This is the size of Cayu's other JSON
 * records that the view shows whole.
 */
const SHOWN_BYTES = 256 * 1024

const stepsKey = (taskId: string) => ["tasks", taskId, "steps"]

/** An app without a step store, or a server from before this read, answers 404. */
const unavailable = (error: unknown) => error instanceof ApiClientError && error.status === 404

function StepResult({ taskId, step, savedAt }: { taskId: string; step: string; savedAt: string }) {
  const read = useQuery({
    // A saved result is never replaced; a step forgotten and done again is saved anew.
    queryKey: ["tasks", taskId, "steps", "one", step, savedAt],
    staleTime: Number.POSITIVE_INFINITY,
    queryFn: ({ signal }) => fetchTaskStep(taskId, step, signal),
  })
  if (read.error) return <ErrorState error={read.error} />
  if (!read.data) return <p role="status">Loading the result…</p>
  return <ValueView label={null} value={read.data.result} />
}

function Step({
  taskId,
  item,
  at,
}: {
  taskId: string
  item: TaskStepSummary
  at: (iso: string) => string
}) {
  const [open, setOpen] = useState(false)
  const { claim } = item
  return (
    <details
      className="group border-b border-border last:border-0"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary className={SUMMARY}>
        <ChevronRight className={`${CHEVRON} ${open ? "rotate-90" : ""}`} aria-hidden="true" />
        <span className="min-w-0 flex-1 truncate font-mono text-xs">{item.step}</span>
        <span className="shrink-0 text-xs text-muted-foreground">
          {claim
            ? claim.result_saved
              ? "Claimed, then finished"
              : "Claimed, no result"
            : size(item.result_bytes ?? 0)}
        </span>
        <span className="shrink-0 text-xs text-muted-foreground tabular-nums">
          {at(item.saved_at)}
        </span>
      </summary>
      {open && (
        <div className="border-t border-border px-3 py-3">
          {claim ? (
            <ValueView label={null} value={{ token: claim.token, data: claim.data }} />
          ) : (item.result_bytes ?? 0) > SHOWN_BYTES ? (
            <LargeResult taskId={taskId} step={item.step} bytes={item.result_bytes ?? 0} />
          ) : (
            <StepResult taskId={taskId} step={item.step} savedAt={item.saved_at} />
          )}
        </div>
      )}
    </details>
  )
}

function LargeResult({ taskId, step, bytes }: { taskId: string; step: string; bytes: number }) {
  const download = useMutation({
    mutationFn: async () => {
      const file = await fetchTaskStepFile(taskId, step)
      downloadBlob(file, `${step.replaceAll(/[^\w.-]+/g, "-")}.json`)
    },
  })
  return (
    <div className="space-y-2 text-sm">
      <p>This result is {size(bytes)}, too large to show here.</p>
      <Button variant="outline" disabled={download.isPending} onClick={() => download.mutate()}>
        {download.isPending ? "Downloading…" : "Download JSON"}
      </Button>
      {download.error && <ErrorState error={download.error} />}
    </div>
  )
}

export function TaskSteps({
  taskId,
  live,
  at,
}: {
  taskId: string
  live: boolean
  at: (iso: string) => string
}) {
  const [open, setOpen] = useState(false)
  const read = useInfiniteQuery({
    queryKey: stepsKey(taskId),
    enabled: open,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) => fetchTaskSteps(taskId, pageParam, signal),
    getNextPageParam: (page) => page.next_after ?? undefined,
    retry: (count, error) => !unavailable(error) && count < 3,
    refetchInterval: (query) => (live && !query.state.error ? TASK_POLL_MS : false),
  })
  const queryClient = useQueryClient()
  // The task can end between two reads of its steps, which then stop: read them once more.
  useEffect(() => {
    if (!live) void queryClient.invalidateQueries({ queryKey: stepsKey(taskId), exact: true })
  }, [live, queryClient, taskId])
  const steps = read.data?.pages.flatMap((page) => page.steps) ?? []
  return (
    <details
      className="mt-8 overflow-hidden rounded-xl border border-border"
      onToggle={(event) => {
        // A step's own toggle doesn't bubble, but its element can be inside this one.
        if (event.target === event.currentTarget) setOpen(event.currentTarget.open)
      }}
    >
      <summary className={SUMMARY}>
        <ChevronRight className={`${CHEVRON} ${open ? "rotate-90" : ""}`} aria-hidden="true" />
        <span className="font-medium">Steps</span>
        <span className="min-w-0 truncate text-xs text-muted-foreground">
          What the task's handler saved as it went
        </span>
      </summary>
      {open && (
        <div className="border-t border-border">
          {read.error && unavailable(read.error) ? (
            <p className="px-3 py-2 text-sm text-muted-foreground">
              This agent keeps no saved steps.
            </p>
          ) : (
            read.error && <ErrorState error={read.error} />
          )}
          {read.isPending && (
            <p role="status" className="px-3 py-2 text-sm">
              Loading steps…
            </p>
          )}
          {read.data && steps.length === 0 && (
            <p className="px-3 py-2 text-sm text-muted-foreground">No steps saved.</p>
          )}
          {steps.map((item) => (
            <Step
              key={`${item.claim ? "claim" : "result"}:${item.step}`}
              taskId={taskId}
              item={item}
              at={at}
            />
          ))}
          {read.hasNextPage && (
            <Button
              variant="outline"
              disabled={read.isFetching}
              onClick={() => void read.fetchNextPage()}
            >
              Load more steps
            </Button>
          )}
        </div>
      )}
    </details>
  )
}
