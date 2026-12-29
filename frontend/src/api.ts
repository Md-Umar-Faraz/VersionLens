export const LIVENESS_TIMEOUT_MS = 5_000
export const CATALOG_TIMEOUT_MS = 90_000
export const ANSWER_TIMEOUT_MS = 120_000

export interface LivenessResponse {
  status: 'ok'
  service: 'versionlens-api'
  version: string
}

function isLivenessResponse(value: unknown): value is LivenessResponse {
  return (
    typeof value === 'object' &&
    value !== null &&
    'status' in value && value.status === 'ok' &&
    'service' in value && value.service === 'versionlens-api' &&
    'version' in value && typeof value.version === 'string'
  )
}

export async function getLiveness(signal: AbortSignal): Promise<LivenessResponse> {
  const timeoutSignal = AbortSignal.timeout(LIVENESS_TIMEOUT_MS)
  let response: Response
  try {
    response = await fetch('/api/v1/health/live', {
      headers: { Accept: 'application/json' },
      signal: AbortSignal.any([signal, timeoutSignal]),
      cache: 'no-store',
    })
  } catch (error) {
    if (signal.aborted) throw error
    if (timeoutSignal.aborted) {
      throw new ApiError('Health check timed out while waiting for the API.', null, 'request_timeout')
    }
    throw error
  }
  if (!response.ok) throw new Error(`API returned HTTP ${response.status}.`)

  let payload: unknown
  try {
    payload = await response.json()
  } catch (error) {
    if (signal.aborted) throw error
    if (timeoutSignal.aborted) {
      throw new ApiError('Health check timed out while reading the response.', null, 'request_timeout')
    }
    throw error
  }
  if (!isLivenessResponse(payload)) throw new Error('API returned an unexpected response.')
  return payload
}

export interface CorpusScope {
  library_name: string
  version: string
  corpus_id: string
  profile_id: string
}

export interface CorpusRevision {
  scope: CorpusScope
  revision: string
  document_count: number
  chunk_count: number
  clean_parser: boolean
  preferred: boolean
}

export interface AnswerRequest {
  question: string
  scope: CorpusScope
}

export interface Claim {
  text: string
  supports: { evidence_id: string; quote: string }[]
}

export interface ChunkPart {
  kind: 'heading' | 'text' | 'code'
  text: string
  source_url: string
  block_index: number
  start_char: number
  end_char: number
  language: string | null
  is_overlap: boolean
}

export interface DocumentChunk {
  chunk_id: string
  document_id: string
  library_name: string
  version: string
  heading_path: string[]
  source_url: string
  content_hash: string
  chunk_index: number
  content: string
  parts: ChunkPart[]
  chunker_revision: string
}

export interface Citation {
  evidence_id: string
  scope: CorpusScope
  chunk: DocumentChunk
  retrieval_rank: number
  rrf_score: number
}

export interface AnswerResult {
  status: 'answered' | 'insufficient_evidence'
  scope: CorpusScope
  answer: string
  claims: Claim[]
  citations: Citation[]
  unanswered: string[]
  reason: 'supported_claims' | 'no_matches' | 'context_budget' | 'model_abstained'
  selected_chunk_ids: string[]
  omitted: { chunk_id: string; reason: string }[]
  generation: {
    model: string
    model_digest: string
    prompt_tokens: number
    output_tokens: number
  } | null
  prompt_budget_units: number
  prompt_revision: string
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number | null, public readonly code: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export function scopeKey(scope: CorpusScope): string {
  return JSON.stringify([scope.library_name, scope.version, scope.corpus_id, scope.profile_id])
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isText(value: unknown): value is string {
  return typeof value === 'string'
}

function isNonemptyText(value: unknown): value is string {
  return isText(value) && value.trim().length > 0
}

function isList<T>(value: unknown, guard: (item: unknown) => item is T): value is T[] {
  return Array.isArray(value) && value.every(guard)
}

function isCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function isSourceUrl(value: unknown): value is string {
  if (!isText(value)) return false
  try {
    const url = new URL(value)
    return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password
  } catch {
    return false
  }
}

function isScope(value: unknown): value is CorpusScope {
  return isRecord(value) &&
    isNonemptyText(value.library_name) && value.library_name.length <= 200 &&
    isNonemptyText(value.version) && value.version.length <= 100 &&
    [value.library_name, value.version].every((label) =>
      label === label.trim() && !/[\u0000-\u001f\u007f]/u.test(label)) &&
    !['latest', 'stable', 'main', 'master', 'head', 'nightly'].includes(value.version.toLowerCase()) &&
    isText(value.corpus_id) && /^corpus_[0-9a-f]{64}$/.test(value.corpus_id) &&
    isText(value.profile_id) && /^profile_[0-9a-f]{64}$/.test(value.profile_id)
}

function isEvidenceId(value: unknown): value is string {
  return isText(value) && /^E[1-9][0-9]?$/.test(value)
}

function isClaim(value: unknown): value is Claim {
  return isRecord(value) && isNonemptyText(value.text) &&
    isList(value.supports, (support): support is Claim['supports'][number] =>
      isRecord(support) && isEvidenceId(support.evidence_id) && isNonemptyText(support.quote)) &&
    value.supports.length > 0
}

function isChunkPart(value: unknown): value is ChunkPart {
  return isRecord(value) &&
    (value.kind === 'heading' || value.kind === 'text' || value.kind === 'code') &&
    isText(value.text) && isSourceUrl(value.source_url) && isCount(value.block_index) &&
    isCount(value.start_char) && isCount(value.end_char) && value.end_char >= value.start_char &&
    (value.language === null || isText(value.language)) && typeof value.is_overlap === 'boolean'
}

function isChunk(value: unknown): value is DocumentChunk {
  return isRecord(value) && isNonemptyText(value.chunk_id) && isNonemptyText(value.document_id) &&
    isNonemptyText(value.library_name) && isNonemptyText(value.version) &&
    isList(value.heading_path, isText) && isSourceUrl(value.source_url) &&
    isText(value.content_hash) && /^[0-9a-f]{64}$/.test(value.content_hash) &&
    isCount(value.chunk_index) && isNonemptyText(value.content) &&
    isList(value.parts, isChunkPart) && isNonemptyText(value.chunker_revision)
}

function isCitation(value: unknown): value is Citation {
  return isRecord(value) && isEvidenceId(value.evidence_id) && isScope(value.scope) &&
    isChunk(value.chunk) && isCount(value.retrieval_rank) && value.retrieval_rank > 0 &&
    typeof value.rrf_score === 'number' && Number.isFinite(value.rrf_score) && value.rrf_score > 0
}

function isGeneration(value: unknown): value is AnswerResult['generation'] {
  return value === null || (isRecord(value) && isNonemptyText(value.model) &&
    isNonemptyText(value.model_digest) && isCount(value.prompt_tokens) && isCount(value.output_tokens))
}

function isAnswerResult(value: unknown): value is AnswerResult {
  if (!(isRecord(value) && (value.status === 'answered' || value.status === 'insufficient_evidence') &&
    isScope(value.scope) && isNonemptyText(value.answer) && isList(value.claims, isClaim) &&
    isList(value.citations, isCitation) && isList(value.unanswered, isNonemptyText) &&
    (value.reason === 'supported_claims' || value.reason === 'no_matches' ||
      value.reason === 'context_budget' || value.reason === 'model_abstained') &&
    isList(value.selected_chunk_ids, isNonemptyText) &&
    isList(value.omitted, (item): item is AnswerResult['omitted'][number] =>
      isRecord(item) && isNonemptyText(item.chunk_id) && isNonemptyText(item.reason)) &&
    isGeneration(value.generation) && isCount(value.prompt_budget_units) &&
    isNonemptyText(value.prompt_revision))) return false

  const scope = value.scope
  const selected = value.selected_chunk_ids
  const citations = new Map(value.citations.map((citation) => [citation.evidence_id, citation]))
  if (citations.size !== value.citations.length || new Set(selected).size !== selected.length) return false
  if (value.status === 'insufficient_evidence') {
    if (value.claims.length || value.citations.length || !value.unanswered.length ||
      value.reason === 'supported_claims') return false
  } else if (!value.claims.length || value.reason !== 'supported_claims' || value.generation === null) {
    return false
  }
  if (!value.citations.every((citation) => scopeKey(citation.scope) === scopeKey(scope) &&
    citation.chunk.library_name === scope.library_name && citation.chunk.version === scope.version &&
    selected.includes(citation.chunk.chunk_id))) return false
  const used = new Set<string>()
  for (const claim of value.claims) {
    for (const support of claim.supports) {
      const citation = citations.get(support.evidence_id)
      if (!citation || !citation.chunk.content.includes(support.quote)) return false
      used.add(support.evidence_id)
    }
  }
  return used.size === citations.size
}

function httpError(status: number, payload: unknown): ApiError {
  if (isRecord(payload) && isRecord(payload.detail) &&
    isNonemptyText(payload.detail.code) && isNonemptyText(payload.detail.message)) {
    return new ApiError(payload.detail.message.slice(0, 1000), status, payload.detail.code)
  }
  if (isRecord(payload) && Array.isArray(payload.detail)) {
    const messages = payload.detail.filter(isRecord)
      .filter((item) => isNonemptyText(item.msg))
      .slice(0, 5).map((item) => String(item.msg).slice(0, 200))
    if (messages.length) return new ApiError(messages.join(' '), status, 'validation_error')
  }
  return new ApiError(`API returned HTTP ${status}.`, status, 'http_error')
}

async function requestJson(
  path: string,
  signal: AbortSignal,
  timeoutMs: number,
  body?: AnswerRequest,
): Promise<unknown> {
  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  const combinedSignal = AbortSignal.any([signal, timeoutSignal])
  let response: Response
  try {
    response = await fetch(path, {
      method: body ? 'POST' : 'GET',
      headers: body
        ? { Accept: 'application/json', 'Content-Type': 'application/json' }
        : { Accept: 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
      signal: combinedSignal,
      cache: 'no-store',
    })
  } catch (error) {
    if (signal.aborted) throw error
    if (timeoutSignal.aborted) {
      throw new ApiError('Request timed out while waiting for the server. Please try again.', null, 'request_timeout')
    }
    throw new ApiError('Could not reach the API. Check the backend connection.', null, 'network_error')
  }
  let payload: unknown
  try {
    payload = await response.json()
  } catch (error) {
    if (signal.aborted) throw error
    if (timeoutSignal.aborted) {
      throw new ApiError('Request timed out while reading the server response. Please try again.', null, 'request_timeout')
    }
    throw new ApiError(`API returned unreadable JSON (HTTP ${response.status}).`, response.status, 'invalid_response')
  }
  if (!response.ok) throw httpError(response.status, payload)
  if (response.status !== 200) {
    throw new ApiError(`Unexpected API status ${response.status}.`, response.status, 'invalid_response')
  }
  return payload
}

export async function getCorpora(signal: AbortSignal): Promise<CorpusScope[]> {
  const payload = await requestJson('/api/v1/corpora', signal, CATALOG_TIMEOUT_MS)
  if (!isList(payload, isScope) || new Set(payload.map(scopeKey)).size !== payload.length) {
    throw new ApiError('API returned an invalid corpus catalog.', 200, 'invalid_response')
  }
  return payload
}

function isRevision(value: unknown): value is CorpusRevision {
  return isRecord(value) &&
    isScope(value.scope) &&
    isNonemptyText(value.revision) && value.revision.length <= 200 &&
    isCount(value.document_count) && value.document_count >= 1 &&
    isCount(value.chunk_count) && value.chunk_count >= 1 &&
    typeof value.clean_parser === 'boolean' &&
    typeof value.preferred === 'boolean'
}

export async function getCorpusRevisions(signal: AbortSignal): Promise<CorpusRevision[]> {
  try {
    const payload = await requestJson('/api/v1/corpora/revisions', signal, CATALOG_TIMEOUT_MS)
    if (
      !isList(payload, isRevision) ||
      new Set(payload.map((entry) => scopeKey(entry.scope))).size !== payload.length
    ) {
      throw new ApiError('API returned an invalid corpus revision catalog.', 200, 'invalid_response')
    }
    return payload
  } catch (error) {
    if (error instanceof ApiError && (error.status === 404 || error.status === 405)) {
      const scopes = await getCorpora(signal)
      return scopes.map((scope, index) => ({
        scope,
        revision: scope.corpus_id.slice(0, 14),
        document_count: 0,
        chunk_count: 0,
        clean_parser: false,
        preferred: scopes.findIndex(
          (candidate) => candidate.library_name === scope.library_name && candidate.version === scope.version,
        ) === index,
      }))
    }
    throw error
  }
}

export async function postAnswer(request: AnswerRequest, signal: AbortSignal): Promise<AnswerResult> {
  const payload = await requestJson('/api/v1/answers', signal, ANSWER_TIMEOUT_MS, request)
  if (!isAnswerResult(payload) || scopeKey(payload.scope) !== scopeKey(request.scope)) {
    throw new ApiError('API returned an invalid answer or mismatched evidence scope.', 200, 'invalid_response')
  }
  return payload
}
