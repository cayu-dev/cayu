import { useQuery } from "@tanstack/react-query"
import { ChevronRight, CornerDownRight, LoaderCircle } from "lucide-react"
import { createContext, useContext, useEffect, useRef, useState } from "react"
import { TranscriptPart } from "@/components/dashboard/transcript-part"
import { cn } from "@/lib/utils"
import type { SessionRow } from "../../app/queries"
import { useApi } from "../../app/services"
import {
  type Block,
  type CallOutcome,
  type PartCut,
  resultText,
  stepLabel,
  type ToolDisplays,
  type ToolUse,
  workSummary,
} from "../../app/session-model"
import { NavLink, StateBadge, sessionRoute } from "../common"
import { ValueView } from "./value-view"

const LONG_MESSAGE = 1200

export type Pending = "running" | "approval" | "recovery" | "stopped" | "unknown"
const PENDING: Record<Pending, { row: string; tone: string; block: (tool: string) => string }> = {
  unknown: {
    row: "result not loaded",
    tone: "text-muted-foreground",
    block: (tool) => `${tool} — result not loaded`,
  },
  running: { row: "running", tone: "text-info", block: (t) => `Running ${t}…` },
  approval: {
    row: "waiting for approval",
    tone: "text-warning",
    block: (t) => `Waiting for your approval to run ${t}`,
  },
  recovery: {
    row: "no result",
    tone: "text-warning",
    block: (t) => `${t} never reported a result`,
  },
  stopped: {
    row: "stopped",
    tone: "text-muted-foreground",
    block: (t) => `Stopped while running ${t}`,
  },
}

const OUTCOMES: Record<CallOutcome, string> = {
  // Whether it still waits isn't known here: its own session says so.
  held: "held for approval",
  denied: "denied",
  not_run: "not run",
}

/** The session whose transcript the conversation shows, to load parts a page cut short. */
const ConversationSession = createContext<string | undefined>(undefined)

/** A part the transcript page cut short, read whole once `enabled`. */
function useWholePart(cut: PartCut | undefined, enabled: boolean) {
  const api = useApi()
  const sessionId = useContext(ConversationSession)
  return useQuery({
    queryKey: ["transcript-message", sessionId, cut?.messageIndex],
    enabled: enabled && !!cut && !!sessionId && !!api.transcriptMessage,
    staleTime: Number.POSITIVE_INFINITY,
    queryFn: ({ signal }) => api.transcriptMessage!(sessionId!, cut!.messageIndex, signal),
    select: (message) => message.content[cut!.partIndex] as Record<string, unknown> | undefined,
  })
}

const kilobytes = (bytes: number) => `${Math.max(1, Math.round(bytes / 1024))} KB`

function UserMessage({ text, cut }: { text: string; cut?: PartCut }) {
  const [open, setOpen] = useState(false)
  const whole = useWholePart(cut, open)
  const shown = open && typeof whole.data?.text === "string" ? whole.data.text : text
  const long = text.length > LONG_MESSAGE || !!cut
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] min-w-0 rounded-2xl bg-muted px-4 py-2.5 text-[15px] leading-relaxed">
        <p className="whitespace-pre-wrap break-words">
          {long && !open ? `${text.slice(0, 400).trimEnd()}…` : shown}
        </p>
        {long && (
          <button
            type="button"
            className="mt-1.5 text-xs text-muted-foreground hover:text-foreground"
            onClick={() => setOpen(!open)}
          >
            {open
              ? whole.isFetching
                ? "Loading…"
                : "Show less"
              : `Show all (${kilobytes(cut?.fullBytes ?? text.length)})`}
          </button>
        )}
      </div>
    </div>
  )
}

/** One step inside an expanded line: "Read src/app.py", with its arguments and result on click. */
function ToolRow({
  tool,
  pending,
  displays,
  onTrace,
  position,
}: {
  tool: ToolUse
  pending: Pending
  displays: ToolDisplays
  onTrace?: (tool: ToolUse) => void
  position?: { messageIndex: number; partIndex: number }
}) {
  const [open, setOpen] = useState(false)
  const [wholeResult, setWholeResult] = useState(false)
  const whole = useWholePart(tool.resultCut, open && wholeResult)
  const result = whole.data ? resultText(whole.data) : tool.result
  const structured = whole.data ? (whole.data.structured ?? null) : tool.structured
  const node = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (position?.messageIndex === tool.messageIndex && position.partIndex === tool.partIndex) {
      setOpen(true)
      node.current?.scrollIntoView({ block: "center" })
    }
  }, [position, tool.messageIndex, tool.partIndex])
  const { verb, target } = stepLabel(tool, displays)
  const named = verb !== tool.name
  return (
    <div ref={node} id={`transcript-tool-${tool.messageIndex}-${tool.partIndex}`}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="group flex w-full items-center gap-1.5 rounded-md py-0.5 text-left text-sm text-muted-foreground hover:text-foreground"
      >
        <span
          className={cn(
            "min-w-0 break-words [overflow-wrap:anywhere]",
            target && "max-w-[60%] shrink-0",
            !named && "font-mono text-[13px]",
          )}
        >
          {verb}
        </span>
        {target && <span className="min-w-0 truncate font-mono text-[13px]">{target}</span>}
        {tool.running && (
          <span className={cn("shrink-0 text-xs", PENDING[pending].tone)}>
            {PENDING[pending].row}
          </span>
        )}
        {tool.error && (
          <span className="shrink-0 rounded bg-destructive/10 px-1 text-xs text-destructive">
            failed
          </span>
        )}
        {tool.outcome && (
          <span className="shrink-0 rounded bg-muted px-1 text-xs text-muted-foreground">
            {OUTCOMES[tool.outcome]}
          </span>
        )}
        <ChevronRight
          className={cn(
            "size-3.5 shrink-0 opacity-0 group-hover:opacity-100",
            open && "rotate-90 opacity-100",
          )}
          aria-hidden="true"
        />
      </button>
      {open && (
        <div className="mt-1 mb-2 space-y-1.5">
          {onTrace && (
            <button
              type="button"
              onClick={() => onTrace(tool)}
              className="text-xs text-muted-foreground hover:text-foreground hover:underline"
            >
              View in trace
            </button>
          )}
          {tool.heldIn && (
            <NavLink
              {...sessionRoute(tool.heldIn)}
              className="block text-xs text-muted-foreground hover:text-foreground hover:underline"
            >
              Open the held call
            </NavLink>
          )}
          {tool.argumentsUnavailable ? (
            <p className="text-xs text-muted-foreground">
              Original tool arguments are unavailable. Read the result for recovery guidance.
            </p>
          ) : (
            <pre className="overflow-x-auto rounded-md bg-muted p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-words">
              {JSON.stringify(tool.args, null, 2)}
            </pre>
          )}
          {structured != null && <ValueView value={structured} label="Tool output" />}
          {result != null && (
            <pre
              className={cn(
                "max-h-64 overflow-auto rounded-md p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-words",
                tool.error
                  ? "bg-destructive/10 text-destructive"
                  : "bg-muted text-muted-foreground",
              )}
            >
              {result}
            </pre>
          )}
          {tool.resultCut && !whole.data && (
            <button
              type="button"
              disabled={whole.isFetching}
              onClick={() => setWholeResult(true)}
              className="text-xs text-muted-foreground hover:text-foreground hover:underline"
            >
              {whole.isFetching
                ? "Loading the whole result…"
                : `Show the whole result (${kilobytes(tool.resultCut.fullBytes)})`}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

function AssistantText({ text, cut }: { text: string; cut?: PartCut }) {
  const [open, setOpen] = useState(false)
  const whole = useWholePart(cut, open)
  return (
    <div>
      <p className="text-[15px] leading-relaxed whitespace-pre-wrap break-words">
        {open && typeof whole.data?.text === "string" ? whole.data.text : text}
      </p>
      {cut && (
        <button
          type="button"
          className="mt-1.5 text-xs text-muted-foreground hover:text-foreground"
          onClick={() => setOpen(!open)}
        >
          {open
            ? whole.isFetching
              ? "Loading…"
              : "Show less"
            : `Show all (${kilobytes(cut.fullBytes)})`}
        </button>
      )}
    </div>
  )
}

/** A part shown on its own, with the whole part loaded on request when the page cut it. */
function WholePart({ part, cut }: { part: Record<string, unknown>; cut?: PartCut }) {
  const [wanted, setWanted] = useState(false)
  const whole = useWholePart(cut, wanted)
  return (
    <>
      <TranscriptPart part={whole.data ?? part} />
      {cut && !whole.data && (
        <button
          type="button"
          disabled={whole.isFetching}
          onClick={() => setWanted(true)}
          className="mt-1.5 text-xs text-muted-foreground hover:text-foreground hover:underline"
        >
          {whole.isFetching ? "Loading…" : `Show all (${kilobytes(cut.fullBytes)})`}
        </button>
      )}
    </>
  )
}

/**
 * A run of tool calls as one muted line, the way Claude shows "Ran 2 commands, read 8
 * files". The phrasing comes from each tool's display label, so it fits any app.
 */
function WorkBlock({
  block,
  pending,
  displays,
  onTrace,
  position,
}: {
  block: Extract<Block, { kind: "work" }>
  pending: Pending
  displays: ToolDisplays
  onTrace?: (tool: ToolUse) => void
  position?: { messageIndex: number; partIndex: number }
}) {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (
      position &&
      block.tools.some(
        (tool) =>
          tool.messageIndex === position.messageIndex && tool.partIndex === position.partIndex,
      )
    )
      setOpen(true)
  }, [position, block.tools])
  const failed = block.tools.filter((t) => t.error).length
  const running = block.tools.find((t) => t.running)
  const label = running
    ? PENDING[pending].block(running.name)
    : // A block of only Cayu's internal tools reads like one with no tools.
      workSummary(block.tools, displays) || "Thought it through"
  return (
    <div>
      <div className="flex max-w-full items-center gap-2">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="group flex min-w-0 items-center gap-2 text-left text-[15px] text-muted-foreground hover:text-foreground"
        >
          {running && pending === "running" && (
            <LoaderCircle
              className="size-3.5 shrink-0 animate-spin motion-reduce:animate-none"
              aria-hidden="true"
            />
          )}
          <span className="truncate">{label}</span>
          <ChevronRight
            className={cn("size-4 shrink-0 transition-transform", open && "rotate-90")}
            aria-hidden="true"
          />
        </button>
        {failed > 0 && (
          <button
            type="button"
            title="Show the failed call in the trace"
            onClick={() => {
              const first = block.tools.find((t) => t.error)
              if (first && onTrace) onTrace(first)
              else setOpen(true)
            }}
            className="shrink-0 rounded bg-destructive/10 px-1.5 text-xs font-medium tabular-nums text-destructive hover:bg-destructive/20"
          >
            {failed} failed
          </button>
        )}
      </div>
      {open && (
        <div className="mt-2 space-y-0.5 border-l border-border pl-4">
          {block.thoughts.length > 0 && (
            <p className="pb-1 text-sm text-muted-foreground italic">
              {block.thoughts.join(" · ")}
            </p>
          )}
          {block.tools.map((t) => (
            <ToolRow
              key={t.key}
              tool={t}
              pending={pending}
              displays={displays}
              onTrace={onTrace}
              position={position}
            />
          ))}
        </div>
      )}
    </div>
  )
}

export function Conversation({
  blocks,
  pending = "unknown",
  displays = {},
  onTrace,
  position,
  sessionId,
  children,
}: {
  blocks: Block[]
  /** The transcript's session, to load parts its pages cut short. */
  sessionId?: string
  /** Display labels for the specialist's tools. */
  displays?: ToolDisplays
  /** Opens the trace at a tool call's span. */
  onTrace?: (tool: ToolUse) => void
  position?: { messageIndex: number; partIndex: number }
  /** Use a stronger label only when the caller has evidence for this call. */
  pending?: Pending
  children?: React.ReactNode
}) {
  return (
    <ConversationSession.Provider value={sessionId}>
      <div className="space-y-4">
        {blocks.map((b) => {
          if (b.kind === "user") return <UserMessage key={b.key} text={b.text} cut={b.cut} />
          if (b.kind === "text") return <AssistantText key={b.key} text={b.text} cut={b.cut} />
          if (b.kind === "work")
            return (
              <WorkBlock
                key={b.key}
                block={b}
                pending={pending}
                displays={displays}
                onTrace={onTrace}
                position={position}
              />
            )
          if (b.kind === "part")
            return (
              <div
                key={b.key}
                data-transcript-part={b.key}
                data-transcript-role={b.user ? "user" : undefined}
                className={b.user ? "flex justify-end" : undefined}
              >
                <div
                  className={
                    b.user ? "max-w-[85%] min-w-0 rounded-2xl bg-muted px-4 py-2.5" : undefined
                  }
                >
                  <WholePart part={b.part} cut={b.cut} />
                </div>
              </div>
            )
          return <ValueView key={b.key} value={b.value} />
        })}
        {children}
      </div>
    </ConversationSession.Provider>
  )
}

/** Sessions this one started as subagents, shown where the conversation ends. */
export function SubagentRows({ rows }: { rows: SessionRow[] }) {
  if (!rows.length) return null
  return (
    <div className="space-y-1">
      {rows.map(({ session, overview, title }) => (
        <NavLink
          key={session.id}
          {...sessionRoute(session.id)}
          className="flex items-center gap-2 rounded-lg border border-border px-3 py-2 text-sm hover:bg-muted"
        >
          <CornerDownRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="shrink-0 text-muted-foreground">Subagent {session.agent_name}</span>
          <span className="min-w-0 flex-1 truncate">{title ?? overview?.title ?? session.id}</span>
          <StateBadge overview={overview} />
        </NavLink>
      ))}
    </div>
  )
}
