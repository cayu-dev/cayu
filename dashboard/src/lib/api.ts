import { conditionalGets } from "./conditional-get.ts"
import { apiUrl } from "./config.ts"
import { parseDashboardIdentity, roleForbiddenMessage } from "./dashboard-access.ts"
import { renewSignIn, signedIn, signInRequired } from "./sign-in-renewal.ts"
import type {
  AgentsResponse,
  ApiAgentSummary,
  ApiArtifactSummary,
  ApiEnvironmentSummary,
  ApiKnowledgeChunk,
  ApiKnowledgeListItem,
  ApiPendingAction,
  ApiPendingActionIssue,
  ApiReviewedKnowledgeEntry,
  ApiSession,
  ApiSessionBase,
  ApiTaskDetail,
  ApiTaskListItem,
  ApiToolSummary,
  ApiTranscriptMessage,
  ApproveKnowledgeApiKnowledgeEntryIdApprovePostResponse,
  ArtifactReadResponse,
  ArtifactsResponse,
  CapturedEvaluationDraft,
  CapturedEvaluationExportRequest,
  CapturedEvaluationLaunchRequest,
  CapturedEvaluationLaunchResponse,
  CapturedEvaluationPreviewResponse,
  CapturedEvaluationSaveRequest,
  CapturedEvaluationSaveResponse,
  CompareCatalogEvalResultsApiEvalsResultComparisonsPostData,
  CreateEvalRunApiEvalsRunsPostData,
  EnvironmentsResponse,
  EvalAuthoredSuiteCatalogPage,
  EvalAuthoredSuiteRunLaunchRequest,
  EvalAuthoredSuiteRunLaunchResponse,
  EvalAuthoredSuiteRunPreviewResponse,
  EvalAuthoredSuiteRunSelectionRequest,
  EvalBaselineSelectionRequest,
  EvalBaselineSelectionResponse,
  EvalCaseCatalogPage,
  EvalComparisonResponse,
  EvalCorpusCatalogEntry,
  EvalCorpusCatalogPage,
  EvalCorpusDocument,
  EvalJudgeCalibrationPreviewRequest,
  EvalJudgeCalibrationPreviewResponse,
  EvalJudgeCalibrationReportV1,
  EvalJudgeCalibrationRunRequest,
  EvalJudgeCalibrationRunResponse,
  EvalResultComparisonResponse,
  EvalResultDetailResponse,
  EvalResultPage,
  EvalResultRecord,
  EvalResultResponse,
  EvalRunPage,
  EvalRunRecord,
  EvalRunStatus,
  EvalScenarioApprovalRequest,
  EvalScenarioArtifactMaterializationRequest,
  EvalScenarioArtifactMaterializationResponse,
  EvalScenarioCatalogEntry,
  EvalScenarioCatalogPage,
  EvalScenarioDocumentV2,
  EvalScenarioDraftV2,
  EvalScenarioPreviewRequest,
  EvalScenarioPreviewResponse,
  EvalScenarioRunCreateRequest,
  EvalScenarioSaveRequest,
  EvalScenarioSaveResponse,
  EvalSuiteCatalogPage,
  EvalSuiteDocumentV1,
  EvalSuiteDocumentV2,
  EvalSuiteDocumentV3,
  EvalSuiteDraftV3,
  EvalSuitePreviewRequest,
  EvalSuitePreviewResponse,
  EvalSuiteSaveRequest,
  EvalSuiteSaveResponse,
  EvalTargetCatalogEntry,
  EvalTargetCatalogResponse,
  EvaluationPromotionDraft,
  EvaluationPromotionExportRequest,
  EvaluationPromotionPreviewResponse,
  GetArtifactApiArtifactsArtifactIdGetData,
  GetArtifactContentApiArtifactsArtifactIdContentGetData,
  GetContractApiContractGetResponse,
  GetOperationalSnapshotApiOperationsSnapshotPostResponse,
  GetSessionApiSessionsSessionIdGetResponse,
  GetSessionStateApiSessionsSessionIdStateGetResponse,
  GetSessionSummaryApiSessionsSessionIdSummaryGetResponse,
  GetSessionsSummaryApiSessionsSummaryPostData,
  GetSessionsSummaryApiSessionsSummaryPostResponse,
  GetSessionTopologyApiSessionsSessionIdTopologyPostResponse,
  GetSessionTraceApiSessionsSessionIdTraceGetData,
  GetSessionTraceSpanEventsApiSessionsSessionIdTraceSpansSpanIdEventsGetData,
  GetSessionTraceSpanEventsApiSessionsSessionIdTraceSpansSpanIdEventsGetResponse,
  GetSessionTranscriptApiSessionsSessionIdTranscriptGetData,
  GetSessionTranscriptApiSessionsSessionIdTranscriptGetResponse,
  GetSessionTranscriptMessageApiSessionsSessionIdTranscriptMessageIndexGetResponse,
  GetSystemDiagnosticsApiSystemDiagnosticsGetResponse,
  GetTaskApiTasksTaskIdGetResponse,
  GetUsageRollupApiUsageRollupPostResponse,
  InterruptSessionBody,
  ListArtifactsApiArtifactsGetData,
  ListEvalAuthoredSuitesApiEvalsSuitesGetData,
  ListEvalCasesApiEvalsCorporaCorpusRevisionSuitesSuiteIdCasesGetData,
  ListEvalCorporaApiEvalsCorporaGetData,
  ListEvalResultsApiEvalsResultsGetData,
  ListEvalRunsApiEvalsRunsGetData,
  ListEvalScenariosApiEvalsScenariosGetData,
  ListEvalSuitesApiEvalsCorporaCorpusRevisionSuitesGetData,
  ListPendingActionsApiPendingActionsGetData,
  ListPendingActionsApiPendingActionsGetResponse,
  ListPendingKnowledgeApiKnowledgePendingGetData,
  ListSessionEventHeadsApiSessionsSessionIdEventHeadsGetData,
  ListSessionEventHeadsApiSessionsSessionIdEventHeadsGetResponse,
  ListSessionEventsApiSessionsSessionIdEventsGetData,
  ListSessionEventsApiSessionsSessionIdEventsGetResponse,
  ListSessionsApiSessionsGetData,
  ListSessionsApiSessionsGetResponse,
  ListTasksApiTasksGetData,
  MemoryExperimentReport,
  MemoryExperimentReportRequest,
  OperationalSnapshotRequest,
  PendingKnowledgeDetailResponse,
  PendingKnowledgeListResponse,
  RejectKnowledgeApiKnowledgeEntryIdRejectPostResponse,
  ResumeTaskApiTasksTaskIdResumePostResponse,
  SessionMessageActionBody,
  SessionMessageActionResult,
  SessionMessageCursor,
  SessionMessageInspection,
  SessionsSummaryBody,
  SessionTopologyRequest,
  SessionTraceResponse,
  SseEventEnvelope,
  TaskCreationResponse,
  TaskHoldBody,
  TaskReplayAvailability,
  TaskReplayBody,
  ToolApprovalDecision,
  ToolApprovalRecoveryBody,
  ToolApprovalRecoveryOutcome,
  ToolRoundRecoveryBody,
  UpdateSessionLabelsApiSessionsSessionIdLabelsPatchResponse,
  UpdateSessionLabelsBody,
  UpdateSessionMetadataApiSessionsSessionIdMetadataPatchResponse,
  UpdateSessionMetadataBody,
  UsageRollupRequest,
  UserInputRecoveryBody,
} from "./generated/server-api"
import { SUPPORTED_SERVER_CONTRACT_VERSION } from "./release-metadata.ts"

export { SUPPORTED_SERVER_CONTRACT_VERSION } from "./release-metadata.ts"

export class ApiClientError extends Error {
  readonly status: number
  readonly detail: unknown
  /** The server's machine-readable `detail.code`, such as `profile_changed`, when it sent one. */
  readonly code: string | undefined

  constructor(message: string, status: number, detail: unknown = null) {
    super(message)
    this.name = "ApiClientError"
    this.status = status
    this.detail = detail
    const code =
      detail && typeof detail === "object" ? (detail as { code?: unknown }).code : undefined
    this.code = typeof code === "string" ? code : undefined
  }
}

export function isApiPayloadTooLarge(error: unknown): error is ApiClientError {
  return error instanceof ApiClientError && error.status === 413
}

export type ServerContract = GetContractApiContractGetResponse
export type EvalMemoryExperimentReport = MemoryExperimentReport
export type EvalMemoryExperimentReportRequest = MemoryExperimentReportRequest
export type AgentSummary = ApiAgentSummary
export type ToolSummary = ApiToolSummary
export type AgentsPage = AgentsResponse
export type EnvironmentSummary = ApiEnvironmentSummary
export type EnvironmentsPage = EnvironmentsResponse
export type ArtifactSummary = ApiArtifactSummary
export type ArtifactsPage = ArtifactsResponse
export type ArtifactRead = ArtifactReadResponse
export type ArtifactsQuery = NonNullable<ListArtifactsApiArtifactsGetData["query"]>
export type ArtifactReadQuery = NonNullable<GetArtifactApiArtifactsArtifactIdGetData["query"]>
export type ArtifactContentQuery = NonNullable<
  GetArtifactContentApiArtifactsArtifactIdContentGetData["query"]
>
export type Session = ApiSessionBase
export type SessionEvent = SseEventEnvelope
export type TranscriptMessage = ApiTranscriptMessage
export type SessionDetail = GetSessionApiSessionsSessionIdGetResponse
export type SessionUpdate = ApiSession
export type SessionState = GetSessionStateApiSessionsSessionIdStateGetResponse
export type SessionSummary = GetSessionSummaryApiSessionsSessionIdSummaryGetResponse
export type SessionTopology = GetSessionTopologyApiSessionsSessionIdTopologyPostResponse
export type SessionTopologyBody = SessionTopologyRequest
export type SessionEventsPage = ListSessionEventsApiSessionsSessionIdEventsGetResponse
export type SessionEventsQuery = NonNullable<
  ListSessionEventsApiSessionsSessionIdEventsGetData["query"]
>
/** Events without payloads, as `GET /sessions/{id}/event-heads` gives them. */
export type SessionEventHeadsPage = ListSessionEventHeadsApiSessionsSessionIdEventHeadsGetResponse
export type SessionEventHead = SessionEventHeadsPage["events"][number]
export type SessionEventHeadsQuery = NonNullable<
  ListSessionEventHeadsApiSessionsSessionIdEventHeadsGetData["query"]
>
export type SessionTranscriptPage = GetSessionTranscriptApiSessionsSessionIdTranscriptGetResponse
export type SessionTranscriptQuery = NonNullable<
  GetSessionTranscriptApiSessionsSessionIdTranscriptGetData["query"]
>
export type SessionLabelsUpdate = UpdateSessionLabelsBody
export type SessionMetadataUpdate = UpdateSessionMetadataBody
export type SessionsSummary = GetSessionsSummaryApiSessionsSummaryPostResponse
export type SessionListQuery = NonNullable<ListSessionsApiSessionsGetData["query"]>
export type SessionsSummaryQuery = NonNullable<
  GetSessionsSummaryApiSessionsSummaryPostData["query"]
>
export type SessionsPage = ListSessionsApiSessionsGetResponse
export type OperationalSnapshot = GetOperationalSnapshotApiOperationsSnapshotPostResponse
export type OperationalSnapshotBody = OperationalSnapshotRequest
export type UsageRollup = GetUsageRollupApiUsageRollupPostResponse
export type UsageRollupBody = UsageRollupRequest
export type SystemDiagnostics = GetSystemDiagnosticsApiSystemDiagnosticsGetResponse
export type Task = ApiTaskListItem
export type TaskDetail = ApiTaskDetail
export type TaskHold = TaskHoldBody
export type TaskListQuery = NonNullable<ListTasksApiTasksGetData["query"]>
export type PendingAction = ApiPendingAction
export type PendingActionIssue = ApiPendingActionIssue
export type PendingActionsPage = ListPendingActionsApiPendingActionsGetResponse
export type PendingActionsQuery = NonNullable<ListPendingActionsApiPendingActionsGetData["query"]>
export type ApprovalDecision = ToolApprovalDecision
export type RecoveryOutcome = ToolApprovalRecoveryOutcome
export type ToolApprovalRecovery = ToolApprovalRecoveryBody
export type ToolRoundRecovery = ToolRoundRecoveryBody
export type UserInputRecovery = UserInputRecoveryBody
export type KnowledgeEntry = ApiKnowledgeListItem | ApiReviewedKnowledgeEntry
export type KnowledgeEntryDetail = PendingKnowledgeDetailResponse
export type KnowledgeChunk = ApiKnowledgeChunk
export type KnowledgePendingPage = PendingKnowledgeListResponse
export type KnowledgePendingQuery = NonNullable<
  ListPendingKnowledgeApiKnowledgePendingGetData["query"]
>
export type SSEEvent = SseEventEnvelope
export type SessionInterrupt = InterruptSessionBody
export type EvaluationPromotionPreview = EvaluationPromotionPreviewResponse
export type EvaluationPromotionCandidateDraft = EvaluationPromotionDraft
export type EvaluationPromotionExport = EvaluationPromotionExportRequest
export type CapturedEvaluationPreview = CapturedEvaluationPreviewResponse
export type CapturedEvaluationCandidateDraft = CapturedEvaluationDraft
export type CapturedEvaluationExport = CapturedEvaluationExportRequest
export type CapturedEvaluationSave = CapturedEvaluationSaveRequest
export type CapturedEvaluationSaved = CapturedEvaluationSaveResponse
export type CapturedEvaluationLaunch = CapturedEvaluationLaunchRequest
export type CapturedEvaluationLaunched = CapturedEvaluationLaunchResponse
export type EvalBaselineSelection = EvalBaselineSelectionRequest
export type EvalBaselineSelected = EvalBaselineSelectionResponse
export type EvalResultDetail = EvalResultDetailResponse
export type EvalResultSummary = EvalResultRecord
export type EvalResultsPage = EvalResultPage
export type EvalCorpus = EvalCorpusDocument
export type EvalCorpusEntry = EvalCorpusCatalogEntry
export type EvalCorporaPage = EvalCorpusCatalogPage
export type EvalSuitesPage = EvalSuiteCatalogPage
export type EvalCasesPage = EvalCaseCatalogPage
export type EvalRun = EvalRunRecord
export type EvalRunsPage = EvalRunPage
export type EvalStatus = EvalRunStatus
export type EvalResult = EvalResultResponse
export type EvalComparison = EvalComparisonResponse
export type EvalResultComparison = EvalResultComparisonResponse
export type EvalTarget = EvalTargetCatalogEntry
export type EvalTargets = EvalTargetCatalogResponse
export type EvalScenario = EvalScenarioDocumentV2
export type EvalScenarioDraft = EvalScenarioDraftV2
export type EvalScenarioPreviewRequestBody = EvalScenarioPreviewRequest
export type EvalScenarioPreview = EvalScenarioPreviewResponse
export type EvalScenarioSave = EvalScenarioSaveRequest
export type EvalScenarioSaved = EvalScenarioSaveResponse
export type EvalScenarioArtifactPreparation = EvalScenarioArtifactMaterializationRequest
export type EvalScenarioArtifactPrepared = EvalScenarioArtifactMaterializationResponse
export type EvalScenarioRunLaunch = EvalScenarioRunCreateRequest
export type EvalScenarioApproval = EvalScenarioApprovalRequest
export type EvalScenarioEntry = EvalScenarioCatalogEntry
export type EvalScenariosPage = EvalScenarioCatalogPage
export type EvalAuthoredSuite = EvalSuiteDocumentV1 | EvalSuiteDocumentV2 | EvalSuiteDocumentV3
export type EvalAuthoredSuiteDraft = EvalSuiteDraftV3
export type EvalAuthoredSuitePreviewRequestBody = EvalSuitePreviewRequest
export type EvalAuthoredSuitePreview = EvalSuitePreviewResponse
export type EvalAuthoredSuiteSave = EvalSuiteSaveRequest
export type EvalAuthoredSuiteSaved = EvalSuiteSaveResponse
export type EvalAuthoredSuitesPage = EvalAuthoredSuiteCatalogPage
export type EvalAuthoredSuiteRunSelection = EvalAuthoredSuiteRunSelectionRequest
export type EvalAuthoredSuiteRunLaunch = EvalAuthoredSuiteRunLaunchRequest
export type EvalAuthoredSuiteRunPreview = EvalAuthoredSuiteRunPreviewResponse
export type EvalAuthoredSuiteRunLaunched = EvalAuthoredSuiteRunLaunchResponse
export type EvalJudgeCalibrationPreviewBody = EvalJudgeCalibrationPreviewRequest
export type EvalJudgeCalibrationPreview = EvalJudgeCalibrationPreviewResponse
export type EvalJudgeCalibrationRun = EvalJudgeCalibrationRunRequest
export type EvalJudgeCalibrationRunResult = EvalJudgeCalibrationRunResponse
export type EvalJudgeCalibrationReport = EvalJudgeCalibrationReportV1
export type EvalCorporaQuery = NonNullable<ListEvalCorporaApiEvalsCorporaGetData["query"]>
export type EvalSuitesQuery = NonNullable<
  ListEvalSuitesApiEvalsCorporaCorpusRevisionSuitesGetData["query"]
>
export type EvalCasesQuery = NonNullable<
  ListEvalCasesApiEvalsCorporaCorpusRevisionSuitesSuiteIdCasesGetData["query"]
>
export type EvalRunsQuery = NonNullable<ListEvalRunsApiEvalsRunsGetData["query"]>
export type EvalResultsQuery = NonNullable<ListEvalResultsApiEvalsResultsGetData["query"]>
export type EvalScenariosQuery = NonNullable<ListEvalScenariosApiEvalsScenariosGetData["query"]>
export type EvalAuthoredSuitesQuery = NonNullable<
  ListEvalAuthoredSuitesApiEvalsSuitesGetData["query"]
>

export type DownloadedFile = {
  blob: Blob
  filename: string
}

type ErrorEnvelope = {
  detail?: unknown
  error?: unknown
  message?: unknown
}

function objectRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

export function queryString(query: Record<string, unknown> = {}): string {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item !== undefined && item !== null && item !== "") {
          params.append(key, String(item))
        }
      }
      continue
    }
    params.set(key, String(value))
  }
  const encoded = params.toString()
  return encoded ? `?${encoded}` : ""
}

export async function requestResponse(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json")
  }
  if (init.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json")
  }
  const res = await conditionalGets.fetch(apiUrl(path), {
    ...init,
    headers,
    credentials: init.credentials ?? "same-origin",
  })
  if (!res.ok) {
    await throwResponseError(res)
  }
  signedIn()
  return res
}

export async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await requestResponse(path, init)
  return res.json() as Promise<T>
}

function postJson<T>(path: string, body?: unknown): Promise<T> {
  return requestJson<T>(path, {
    method: "POST",
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  })
}

function patchJson<T>(path: string, body: unknown): Promise<T> {
  return requestJson<T>(path, {
    method: "PATCH",
    body: JSON.stringify(body),
  })
}

/** Every failed dashboard request ends here; a 401 a sign-in proxy in front of the server marks
 * loads the page again to sign in (`renewSignIn`), and the error is thrown either way. */
export async function throwResponseError(response: Response): Promise<never> {
  if (signInRequired(response)) renewSignIn()
  const prefix = `Request failed with HTTP ${response.status}`
  const contentType = response.headers.get("content-type") || ""
  if (contentType.includes("application/json")) {
    const body = (await response.json().catch(() => null)) as ErrorEnvelope | null
    const detail = body?.detail ?? body?.error ?? body?.message
    const roleReason = roleForbiddenMessage(response.status, detail)
    if (roleReason) throw new ApiClientError(roleReason, response.status, detail)
    if (typeof detail === "string" && detail.trim()) {
      throw new ApiClientError(detail, response.status, detail)
    }
    if (detail !== undefined) {
      throw new ApiClientError(`${prefix}: ${JSON.stringify(detail)}`, response.status, detail)
    }
  }
  throw new ApiClientError(prefix, response.status)
}

export function isSupportedServerContract(contract: ServerContract): boolean {
  return contract.contract_version === SUPPORTED_SERVER_CONTRACT_VERSION
}

export async function fetchDashboardIdentity(signal?: AbortSignal) {
  return parseDashboardIdentity(await requestJson<unknown>("/app", { signal }))
}

export async function fetchServerContract(signal?: AbortSignal): Promise<ServerContract> {
  return requestJson<ServerContract>("/contract", { signal })
}

export async function fetchSystemDiagnostics(signal?: AbortSignal): Promise<SystemDiagnostics> {
  return requestJson<SystemDiagnostics>("/system/diagnostics", { signal })
}

export async function fetchAgents(signal?: AbortSignal): Promise<AgentsPage> {
  const page = await requestJson<unknown>("/agents", { signal })
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.agents)) {
    throw new Error("Unexpected /agents response.")
  }
  return pageObject as AgentsPage
}

export async function fetchEnvironments(signal?: AbortSignal): Promise<EnvironmentsPage> {
  const page = await requestJson<unknown>("/environments", { signal })
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.environments)) {
    throw new Error("Unexpected /environments response.")
  }
  return pageObject as EnvironmentsPage
}

export async function fetchArtifacts(
  query: ArtifactsQuery = {},
  signal?: AbortSignal,
): Promise<ArtifactsPage> {
  const page = await requestJson<unknown>(`/artifacts${queryString(query)}`, { signal })
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.artifacts)) {
    throw new Error("Unexpected /artifacts response.")
  }
  return pageObject as ArtifactsPage
}

export async function fetchArtifact(
  artifactId: string,
  query: ArtifactReadQuery = {},
  signal?: AbortSignal,
): Promise<ArtifactRead> {
  return requestJson<ArtifactRead>(
    `/artifacts/${encodeURIComponent(artifactId)}${queryString(query)}`,
    { signal },
  )
}

export function artifactContentUrl(artifactId: string, query: ArtifactContentQuery): string {
  return apiUrl(`/artifacts/${encodeURIComponent(artifactId)}/content${queryString(query)}`)
}

export async function fetchSessions(query: SessionListQuery = {}): Promise<Session[]> {
  // GET /api/sessions returns a paginated envelope; the dashboard shows the first page.
  const page = await fetchSessionsPage(query)
  return page.sessions
}

export async function fetchSessionsPage(
  query: SessionListQuery = {},
  signal?: AbortSignal,
): Promise<SessionsPage> {
  const page = await requestJson<unknown>(`/sessions${queryString(query)}`, { signal })
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.sessions)) {
    throw new Error("Unexpected /sessions response.")
  }
  return pageObject as ListSessionsApiSessionsGetResponse
}

export async function fetchSessionsSummary(
  query: SessionsSummaryQuery = {},
  body: SessionsSummaryBody = {},
  signal?: AbortSignal,
): Promise<SessionsSummary> {
  return requestJson<SessionsSummary>(`/sessions/summary${queryString(query)}`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchOperationalSnapshot(
  body: OperationalSnapshotBody = {},
  signal?: AbortSignal,
): Promise<OperationalSnapshot> {
  return requestJson<OperationalSnapshot>("/operations/snapshot", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchUsageRollup(
  body: UsageRollupBody,
  signal?: AbortSignal,
): Promise<UsageRollup> {
  return requestJson<UsageRollup>("/usage/rollup", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchSessionTopology(
  id: string,
  body: SessionTopologyBody = {},
  signal?: AbortSignal,
): Promise<SessionTopology> {
  return requestJson<SessionTopology>(`/sessions/${encodeURIComponent(id)}/topology`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchSession(id: string, signal?: AbortSignal): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/sessions/${encodeURIComponent(id)}`, { signal })
}

export async function previewEvaluationPromotion(
  sessionId: string,
  draft?: EvaluationPromotionCandidateDraft,
  signal?: AbortSignal,
): Promise<EvaluationPromotionPreview> {
  return requestJson<EvaluationPromotionPreview>(
    `/evals/promotion/sessions/${encodeURIComponent(sessionId)}/preview`,
    {
      method: "POST",
      body: JSON.stringify({ draft: draft ?? null }),
      signal,
    },
  )
}

export async function exportEvaluationPromotion(
  sessionId: string,
  body: EvaluationPromotionExport,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  const response = await requestResponse(
    `/evals/promotion/sessions/${encodeURIComponent(sessionId)}/export`,
    {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    },
  )
  return {
    blob: await response.blob(),
    filename: evaluationPromotionFilename(response.headers.get("content-disposition")),
  }
}

export async function previewCapturedEvaluation(
  sessionId: string,
  draft?: CapturedEvaluationCandidateDraft,
  signal?: AbortSignal,
): Promise<CapturedEvaluationPreview> {
  return requestJson<CapturedEvaluationPreview>(
    `/evals/sessions/${encodeURIComponent(sessionId)}/evaluation/preview`,
    {
      method: "POST",
      body: JSON.stringify({ draft: draft ?? null }),
      signal,
    },
  )
}

export async function saveCapturedEvaluation(
  sessionId: string,
  body: CapturedEvaluationSave,
  signal?: AbortSignal,
): Promise<CapturedEvaluationSaved> {
  return requestJson<CapturedEvaluationSaved>(
    `/evals/sessions/${encodeURIComponent(sessionId)}/evaluation/save`,
    { method: "POST", body: JSON.stringify(body), signal },
  )
}

export async function launchCapturedEvaluation(
  sessionId: string,
  body: CapturedEvaluationLaunch,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<CapturedEvaluationLaunched> {
  return requestJson<CapturedEvaluationLaunched>(
    `/evals/sessions/${encodeURIComponent(sessionId)}/evaluation/launch`,
    {
      method: "POST",
      headers: { "Idempotency-Key": idempotencyKey },
      body: JSON.stringify(body),
      signal,
    },
  )
}

export async function exportCapturedEvaluation(
  sessionId: string,
  body: CapturedEvaluationExport,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  const response = await requestResponse(
    `/evals/sessions/${encodeURIComponent(sessionId)}/evaluation/export`,
    { method: "POST", body: JSON.stringify(body), signal },
  )
  return {
    blob: await response.blob(),
    filename: evaluationPromotionFilename(response.headers.get("content-disposition")),
  }
}

export async function fetchEvalResults(
  query: EvalResultsQuery,
  signal?: AbortSignal,
): Promise<EvalResultsPage> {
  return requestJson<EvalResultsPage>(`/evals/results${queryString(query)}`, { signal })
}

export async function fetchEvalResultDetail(
  resultRevision: string,
  signal?: AbortSignal,
): Promise<EvalResultDetail> {
  return requestJson<EvalResultDetail>(`/evals/results/${encodeURIComponent(resultRevision)}`, {
    signal,
  })
}

export async function selectEvalBaseline(
  resultRevision: string,
  body: EvalBaselineSelection,
  signal?: AbortSignal,
): Promise<EvalBaselineSelected> {
  return requestJson<EvalBaselineSelected>(
    `/evals/results/${encodeURIComponent(resultRevision)}/baseline`,
    { method: "POST", body: JSON.stringify(body), signal },
  )
}

export async function fetchEvalCorpora(
  query: EvalCorporaQuery = {},
  signal?: AbortSignal,
): Promise<EvalCorporaPage> {
  return requestJson<EvalCorporaPage>(`/evals/corpora${queryString(query)}`, { signal })
}

export async function fetchEvalTargets(signal?: AbortSignal): Promise<EvalTargets> {
  return requestJson<EvalTargets>("/evals/targets", { signal })
}

export async function importEvalCorpus(
  corpus: Blob,
  signal?: AbortSignal,
): Promise<EvalCorpusEntry> {
  return requestJson<EvalCorpusEntry>("/evals/corpora", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: corpus,
    signal,
  })
}

export async function downloadEvalCorpus(
  corpusRevision: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/corpora/${encodeURIComponent(corpusRevision)}/download`,
    "cayu-eval-corpus.json",
    signal,
  )
}

export async function previewEvalAuthoredSuite(
  body: EvalAuthoredSuitePreviewRequestBody,
  signal?: AbortSignal,
): Promise<EvalAuthoredSuitePreview> {
  return requestJson<EvalAuthoredSuitePreview>("/evals/suites/preview", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function previewEvalJudgeCalibration(
  body: EvalJudgeCalibrationPreviewBody,
  signal?: AbortSignal,
): Promise<EvalJudgeCalibrationPreview> {
  return requestJson<EvalJudgeCalibrationPreview>("/evals/judge-calibrations/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  })
}

export async function runEvalJudgeCalibration(
  body: EvalJudgeCalibrationRun,
  signal?: AbortSignal,
): Promise<EvalJudgeCalibrationRunResult> {
  return requestJson<EvalJudgeCalibrationRunResult>("/evals/judge-calibrations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  })
}

export async function saveEvalAuthoredSuite(
  body: EvalAuthoredSuiteSave,
  signal?: AbortSignal,
): Promise<EvalAuthoredSuiteSaved> {
  return requestJson<EvalAuthoredSuiteSaved>("/evals/suites", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchEvalAuthoredSuites(
  query: EvalAuthoredSuitesQuery = {},
  signal?: AbortSignal,
): Promise<EvalAuthoredSuitesPage> {
  return requestJson<EvalAuthoredSuitesPage>(`/evals/suites${queryString(query)}`, { signal })
}

export async function fetchEvalAuthoredSuite(
  suiteRevision: string,
  signal?: AbortSignal,
): Promise<EvalAuthoredSuite> {
  return requestJson<EvalAuthoredSuite>(`/evals/suites/${encodeURIComponent(suiteRevision)}`, {
    signal,
  })
}

export async function downloadEvalAuthoredSuite(
  suiteRevision: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/suites/${encodeURIComponent(suiteRevision)}/download`,
    "cayu-eval-suite.json",
    signal,
  )
}

export async function previewEvalAuthoredSuiteRun(
  suiteRevision: string,
  body: EvalAuthoredSuiteRunSelection,
  signal?: AbortSignal,
): Promise<EvalAuthoredSuiteRunPreview> {
  return requestJson<EvalAuthoredSuiteRunPreview>(
    `/evals/suites/${encodeURIComponent(suiteRevision)}/runs/preview`,
    { method: "POST", body: JSON.stringify(body), signal },
  )
}

export async function launchEvalAuthoredSuiteRun(
  suiteRevision: string,
  body: EvalAuthoredSuiteRunLaunch,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<EvalAuthoredSuiteRunLaunched> {
  return requestJson<EvalAuthoredSuiteRunLaunched>(
    `/evals/suites/${encodeURIComponent(suiteRevision)}/runs`,
    {
      method: "POST",
      headers: { "Idempotency-Key": idempotencyKey },
      body: JSON.stringify(body),
      signal,
    },
  )
}

export async function previewEvalScenario(
  body: EvalScenarioPreviewRequestBody,
  signal?: AbortSignal,
): Promise<EvalScenarioPreview> {
  return requestJson<EvalScenarioPreview>("/evals/scenarios/preview", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function saveEvalScenario(
  body: EvalScenarioSave,
  signal?: AbortSignal,
): Promise<EvalScenarioSaved> {
  return requestJson<EvalScenarioSaved>("/evals/scenarios", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function materializeEvalScenarioArtifact(
  requirementId: string,
  body: EvalScenarioArtifactPreparation,
  signal?: AbortSignal,
): Promise<EvalScenarioArtifactPrepared> {
  return requestJson<EvalScenarioArtifactPrepared>(
    `/evals/scenarios/artifacts/${encodeURIComponent(requirementId)}/materialize`,
    { method: "POST", body: JSON.stringify(body), signal },
  )
}

export async function fetchEvalScenarios(
  query: EvalScenariosQuery = {},
  signal?: AbortSignal,
): Promise<EvalScenariosPage> {
  return requestJson<EvalScenariosPage>(`/evals/scenarios${queryString(query)}`, { signal })
}

export async function fetchEvalScenario(
  scenarioRevision: string,
  signal?: AbortSignal,
): Promise<EvalScenario> {
  return requestJson<EvalScenario>(`/evals/scenarios/${encodeURIComponent(scenarioRevision)}`, {
    signal,
  })
}

export async function downloadEvalScenario(
  scenarioRevision: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/scenarios/${encodeURIComponent(scenarioRevision)}/download`,
    "cayu-eval-scenario.json",
    signal,
  )
}

export async function launchEvalScenario(
  scenarioRevision: string,
  body: EvalScenarioRunLaunch,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<EvalRun> {
  return requestJson<EvalRun>(`/evals/scenarios/${encodeURIComponent(scenarioRevision)}/runs`, {
    method: "POST",
    headers: { "Idempotency-Key": idempotencyKey },
    body: JSON.stringify(body),
    signal,
  })
}

export async function submitEvalScenarioApproval(
  runId: string,
  body: EvalScenarioApproval,
  signal?: AbortSignal,
): Promise<EvalRun> {
  return requestJson<EvalRun>(`/evals/runs/${encodeURIComponent(runId)}/scenario-approval`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchEvalSuites(
  corpusRevision: string,
  query: EvalSuitesQuery = {},
  signal?: AbortSignal,
): Promise<EvalSuitesPage> {
  return requestJson<EvalSuitesPage>(
    `/evals/corpora/${encodeURIComponent(corpusRevision)}/suites${queryString(query)}`,
    { signal },
  )
}

export async function fetchEvalCases(
  corpusRevision: string,
  suiteId: string,
  query: EvalCasesQuery = {},
  signal?: AbortSignal,
): Promise<EvalCasesPage> {
  return requestJson<EvalCasesPage>(
    `/evals/corpora/${encodeURIComponent(corpusRevision)}/suites/${encodeURIComponent(suiteId)}/cases${queryString(query)}`,
    { signal },
  )
}

export async function fetchEvalRuns(
  query: EvalRunsQuery = {},
  signal?: AbortSignal,
): Promise<EvalRunsPage> {
  return requestJson<EvalRunsPage>(`/evals/runs${queryString(query)}`, { signal })
}

export async function createEvalRun(
  request: CreateEvalRunApiEvalsRunsPostData["body"],
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<EvalRun> {
  return requestJson<EvalRun>("/evals/runs", {
    method: "POST",
    headers: { "Idempotency-Key": idempotencyKey },
    body: JSON.stringify(request),
    signal,
  })
}

export async function fetchEvalRun(runId: string, signal?: AbortSignal): Promise<EvalRun> {
  return requestJson<EvalRun>(`/evals/runs/${encodeURIComponent(runId)}`, { signal })
}

export async function cancelEvalRun(runId: string, signal?: AbortSignal): Promise<EvalRun> {
  return requestJson<EvalRun>(`/evals/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    signal,
  })
}

export async function fetchEvalResult(runId: string, signal?: AbortSignal): Promise<EvalResult> {
  return requestJson<EvalResult>(`/evals/runs/${encodeURIComponent(runId)}/result`, { signal })
}

export async function compareEvalRuns(
  baselineRunId: string,
  currentRunId: string,
  signal?: AbortSignal,
): Promise<EvalComparison> {
  return requestJson<EvalComparison>("/evals/comparisons", {
    method: "POST",
    body: JSON.stringify({ baseline_run_id: baselineRunId, current_run_id: currentRunId }),
    signal,
  })
}

export async function compareEvalResults(
  baselineResultRevision: string,
  currentResultRevision: string,
  scoreTolerance = 0,
  signal?: AbortSignal,
): Promise<EvalResultComparison> {
  const body: CompareCatalogEvalResultsApiEvalsResultComparisonsPostData["body"] = {
    baseline_result_revision: baselineResultRevision,
    current_result_revision: currentResultRevision,
    score_tolerance: scoreTolerance,
  }
  return requestJson<EvalResultComparison>("/evals/result-comparisons", {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function buildMemoryExperimentReport(
  request: EvalMemoryExperimentReportRequest,
  signal?: AbortSignal,
): Promise<EvalMemoryExperimentReport> {
  return requestJson<EvalMemoryExperimentReport>("/evals/memory-reports", {
    method: "POST",
    body: JSON.stringify(request),
    signal,
  })
}

export async function downloadMemoryExperimentReportHtml(
  request: EvalMemoryExperimentReportRequest,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  const response = await requestResponse("/evals/memory-reports/report.html", {
    method: "POST",
    body: JSON.stringify(request),
    signal,
  })
  return {
    blob: await response.blob(),
    filename: responseDownloadFilename(
      response.headers.get("content-disposition"),
      "cayu-memory-experiment-report.html",
    ),
  }
}

export async function downloadEvalResultJson(
  runId: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/runs/${encodeURIComponent(runId)}/report.json`,
    `${safeDownloadStem(runId)}.eval-result.json`,
    signal,
  )
}

export async function downloadEvalResultHtml(
  runId: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/runs/${encodeURIComponent(runId)}/report.html`,
    `${safeDownloadStem(runId)}.eval-report.html`,
    signal,
  )
}

export async function downloadCatalogEvalResultJson(
  resultRevision: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/results/${encodeURIComponent(resultRevision)}/report.json`,
    `${safeDownloadStem(resultRevision)}.eval-result.json`,
    signal,
  )
}

export async function downloadCatalogEvalResultHtml(
  resultRevision: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  return downloadFile(
    `/evals/results/${encodeURIComponent(resultRevision)}/report.html`,
    `${safeDownloadStem(resultRevision)}.eval-report.html`,
    signal,
  )
}

export function downloadEvalReport(runKey: string, signal?: AbortSignal) {
  return downloadFile(
    `/evals/reports/${encodeURIComponent(runKey)}/download`,
    "eval-report.json",
    signal,
  )
}

async function downloadFile(
  path: string,
  fallbackFilename: string,
  signal?: AbortSignal,
): Promise<DownloadedFile> {
  const response = await requestResponse(path, { signal })
  return {
    blob: await response.blob(),
    filename: responseDownloadFilename(
      response.headers.get("content-disposition"),
      fallbackFilename,
    ),
  }
}

function responseDownloadFilename(contentDisposition: string | null, fallback: string): string {
  const match = /^attachment; filename="([A-Za-z0-9][A-Za-z0-9._-]{0,191})"$/.exec(
    contentDisposition ?? "",
  )
  return match?.[1] ?? fallback
}

function safeDownloadStem(value: string): string {
  const stem = value.replace(/[^A-Za-z0-9._-]/g, "-").slice(0, 128)
  return stem || "cayu-eval"
}

function evaluationPromotionFilename(contentDisposition: string | null): string {
  const match = /^attachment; filename="([a-z][a-z0-9._-]{0,127}\.eval\.json)"$/.exec(
    contentDisposition ?? "",
  )
  return match?.[1] ?? "cayu-eval-corpus.json"
}

export async function updateSessionLabels(
  id: string,
  body: SessionLabelsUpdate,
): Promise<SessionUpdate> {
  return patchJson<UpdateSessionLabelsApiSessionsSessionIdLabelsPatchResponse>(
    `/sessions/${encodeURIComponent(id)}/labels`,
    body,
  )
}

export async function updateSessionMetadata(
  id: string,
  body: SessionMetadataUpdate,
): Promise<SessionUpdate> {
  return patchJson<UpdateSessionMetadataApiSessionsSessionIdMetadataPatchResponse>(
    `/sessions/${encodeURIComponent(id)}/metadata`,
    body,
  )
}

export async function fetchSessionState(id: string, signal?: AbortSignal): Promise<SessionState> {
  return requestJson<SessionState>(`/sessions/${encodeURIComponent(id)}/state`, { signal })
}

export async function fetchSessionEvents(
  id: string,
  query: SessionEventsQuery = {},
  signal?: AbortSignal,
): Promise<SessionEventsPage> {
  return requestJson<SessionEventsPage>(
    `/sessions/${encodeURIComponent(id)}/events${queryString(query)}`,
    { signal },
  )
}

export async function fetchSessionEventHeads(
  id: string,
  query: SessionEventHeadsQuery = {},
  signal?: AbortSignal,
): Promise<SessionEventHeadsPage> {
  return requestJson<SessionEventHeadsPage>(
    `/sessions/${encodeURIComponent(id)}/event-heads${queryString(query)}`,
    { signal },
  )
}

/** One transcript message whole, including parts a transcript page cut short. */
export async function fetchSessionTranscriptMessage(
  id: string,
  index: number,
  signal?: AbortSignal,
): Promise<GetSessionTranscriptMessageApiSessionsSessionIdTranscriptMessageIndexGetResponse> {
  return requestJson(`/sessions/${encodeURIComponent(id)}/transcript/${index}`, { signal })
}

export async function fetchSessionTranscript(
  id: string,
  query: SessionTranscriptQuery = {},
  signal?: AbortSignal,
): Promise<SessionTranscriptPage> {
  return requestJson<SessionTranscriptPage>(
    `/sessions/${encodeURIComponent(id)}/transcript${queryString(query)}`,
    { signal },
  )
}

export async function fetchSessionSummary(
  id: string,
  signal?: AbortSignal,
): Promise<SessionSummary> {
  return requestJson<SessionSummary>(`/sessions/${encodeURIComponent(id)}/summary`, { signal })
}

export async function fetchSessionTaskReplay(
  id: string,
  signal?: AbortSignal,
): Promise<TaskReplayAvailability> {
  return requestJson(`/sessions/${encodeURIComponent(id)}/task-replay`, { signal })
}

export async function replayTask(
  body: TaskReplayBody,
  signal?: AbortSignal,
): Promise<TaskCreationResponse> {
  return requestJson(`/tasks/${encodeURIComponent(body.source.task_id)}/replay`, {
    method: "POST",
    body: JSON.stringify(body),
    signal,
  })
}

export async function fetchTasks(query: TaskListQuery = {}, signal?: AbortSignal): Promise<Task[]> {
  const tasks = await requestJson<unknown>(`/tasks${queryString(query)}`, { signal })
  if (!Array.isArray(tasks)) {
    throw new Error("Unexpected /tasks response.")
  }
  return tasks as Task[]
}

export async function fetchTask(taskId: string, signal?: AbortSignal): Promise<TaskDetail> {
  return requestJson<GetTaskApiTasksTaskIdGetResponse>(`/tasks/${encodeURIComponent(taskId)}`, {
    signal,
  })
}

export async function fetchPendingActions(
  query: PendingActionsQuery = {},
  signal?: AbortSignal,
): Promise<PendingActionsPage> {
  const page = await requestJson<unknown>(`/pending-actions${queryString(query)}`, { signal })
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.actions)) {
    throw new Error("Unexpected /pending-actions response.")
  }
  return pageObject as PendingActionsPage
}

export async function pauseTask(taskId: string, body: TaskHold = {}): Promise<TaskDetail> {
  return postJson(`/tasks/${encodeURIComponent(taskId)}/pause`, body)
}

export async function blockTask(taskId: string, body: TaskHold = {}): Promise<TaskDetail> {
  return postJson(`/tasks/${encodeURIComponent(taskId)}/block`, body)
}

export async function markTaskNeedsAttention(
  taskId: string,
  body: TaskHold = {},
): Promise<TaskDetail> {
  return postJson(`/tasks/${encodeURIComponent(taskId)}/needs-attention`, body)
}

export async function resumeTask(taskId: string): Promise<TaskDetail> {
  return postJson<ResumeTaskApiTasksTaskIdResumePostResponse>(
    `/tasks/${encodeURIComponent(taskId)}/resume`,
  )
}

export async function fetchPendingKnowledge(
  query: KnowledgePendingQuery = {},
): Promise<KnowledgePendingPage> {
  const page = await requestJson<unknown>(`/knowledge/pending${queryString(query)}`)
  const pageObject = objectRecord(page)
  if (pageObject === null || !Array.isArray(pageObject.entries)) {
    throw new Error("Unexpected /knowledge/pending response.")
  }
  return pageObject as KnowledgePendingPage
}

export async function fetchPendingKnowledgeEntry(
  entryId: string,
  signal?: AbortSignal,
): Promise<KnowledgeEntryDetail> {
  return requestJson<KnowledgeEntryDetail>(`/knowledge/pending/${encodeURIComponent(entryId)}`, {
    signal,
  })
}

export async function approveKnowledge(entryId: string): Promise<KnowledgeEntry> {
  return postJson<ApproveKnowledgeApiKnowledgeEntryIdApprovePostResponse>(
    `/knowledge/${encodeURIComponent(entryId)}/approve`,
  )
}

export async function rejectKnowledge(entryId: string): Promise<KnowledgeEntry> {
  return postJson<RejectKnowledgeApiKnowledgeEntryIdRejectPostResponse>(
    `/knowledge/${encodeURIComponent(entryId)}/reject`,
  )
}

export type SessionTracePage = SessionTraceResponse
export type SessionTraceQuery = NonNullable<
  GetSessionTraceApiSessionsSessionIdTraceGetData["query"]
>
export async function fetchSessionTrace(
  id: string,
  query: SessionTraceQuery = {},
  signal?: AbortSignal,
): Promise<SessionTracePage> {
  return requestJson<SessionTracePage>(
    `/sessions/${encodeURIComponent(id)}/trace${queryString(query)}`,
    { signal },
  )
}

export type SessionTraceSpanEvents =
  GetSessionTraceSpanEventsApiSessionsSessionIdTraceSpansSpanIdEventsGetResponse
export type SessionTraceSpanEventsQuery = NonNullable<
  GetSessionTraceSpanEventsApiSessionsSessionIdTraceSpansSpanIdEventsGetData["query"]
>

/** One trace span's events, for its detail panel over a trace read without events. */
export async function fetchSessionTraceSpanEvents(
  id: string,
  spanId: string,
  query: SessionTraceSpanEventsQuery = {},
  signal?: AbortSignal,
): Promise<SessionTraceSpanEvents> {
  return requestJson<SessionTraceSpanEvents>(
    `/sessions/${encodeURIComponent(id)}/trace/spans/${encodeURIComponent(spanId)}/events${queryString(query)}`,
    { signal },
  )
}

export function inspectSessionMessages(
  sessionId: string,
  cursor?: SessionMessageCursor,
  signal?: AbortSignal,
): Promise<SessionMessageInspection> {
  const query = new URLSearchParams({ limit: "100" })
  if (cursor) {
    query.set("cursor_session_instance_id", cursor.session_instance_id)
    query.set("cursor_through_ordering_key", String(cursor.through_ordering_key))
    query.set("cursor_after_priority", String(cursor.after_priority))
    query.set("cursor_after_ordering_key", String(cursor.after_ordering_key))
  }
  return requestJson(`/sessions/${encodeURIComponent(sessionId)}/messages?${query}`, { signal })
}

export function withdrawSessionMessage(
  sessionId: string,
  queueId: string,
  body: SessionMessageActionBody,
  signal?: AbortSignal,
): Promise<SessionMessageActionResult> {
  return requestJson(
    `/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(queueId)}/withdraw`,
    {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    },
  )
}
