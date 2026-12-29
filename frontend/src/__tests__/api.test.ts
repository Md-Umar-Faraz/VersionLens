import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ANSWER_TIMEOUT_MS,
  ApiError,
  CATALOG_TIMEOUT_MS,
  getCorpora,
  getCorpusRevisions,
  getLiveness,
  postAnswer,
  scopeKey,
  type AnswerResult,
  type CorpusRevision,
  type CorpusScope,
} from '../api'

const SCOPE_312: CorpusScope = {
  library_name: 'python',
  version: '3.12.16',
  corpus_id: `corpus_${'a'.repeat(64)}`,
  profile_id: `profile_${'b'.repeat(64)}`,
}

const VALID_RESULT: AnswerResult = {
  status: 'answered',
  scope: SCOPE_312,
  answer: 'Use asyncio.create_task() to schedule a coroutine. [E1]',
  claims: [
    {
      text: 'Use asyncio.create_task() to schedule a coroutine.',
      supports: [
        {
          evidence_id: 'E1',
          quote: 'Use asyncio.create_task() to schedule a coroutine.',
        },
      ],
    },
  ],
  citations: [
    {
      evidence_id: 'E1',
      scope: SCOPE_312,
      chunk: {
        chunk_id: `chunk_${'c'.repeat(64)}`,
        document_id: `doc_${'d'.repeat(64)}`,
        library_name: 'python',
        version: '3.12.16',
        heading_path: ['Coroutines and Tasks'],
        source_url: 'https://docs.python.org/3.12/library/asyncio-task.html#creating-tasks',
        content_hash: 'e'.repeat(64),
        chunk_index: 0,
        content: 'Use asyncio.create_task() to schedule a coroutine.',
        parts: [
          {
            kind: 'text',
            text: 'Use asyncio.create_task() to schedule a coroutine.',
            source_url: 'https://docs.python.org/3.12/library/asyncio-task.html#creating-tasks',
            block_index: 0,
            start_char: 0,
            end_char: 50,
            language: null,
            is_overlap: false,
          },
        ],
        chunker_revision: 'chunker-v1',
      },
      retrieval_rank: 1,
      rrf_score: 0.032,
    },
  ],
  unanswered: [],
  reason: 'supported_claims',
  selected_chunk_ids: [`chunk_${'c'.repeat(64)}`],
  omitted: [],
  generation: {
    model: 'qwen3:4b',
    model_digest: 'f'.repeat(64),
    prompt_tokens: 400,
    output_tokens: 60,
  },
  prompt_budget_units: 1200,
  prompt_revision: 'quote-first-v3',
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('api client', () => {
  it('verifies liveness payload contract', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse({ status: 'ok', service: 'versionlens-api', version: '0.1.0' }),
    )
    const live = await getLiveness(new AbortController().signal)
    expect(live).toEqual({ status: 'ok', service: 'versionlens-api', version: '0.1.0' })
  })

  it('rejects malformed liveness payloads', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(jsonResponse({ status: 'bad' }))
    await expect(getLiveness(new AbortController().signal)).rejects.toThrow(
      'API returned an unexpected response.',
    )
  })

  it('validates corpus catalog entries and rejects moving version aliases', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(jsonResponse([SCOPE_312]))
    const scopes = await getCorpora(new AbortController().signal)
    expect(scopes).toEqual([SCOPE_312])
    expect(scopeKey(SCOPE_312)).toContain('3.12.16')

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse([{ ...SCOPE_312, version: 'latest' }]),
    )
    await expect(getCorpora(new AbortController().signal)).rejects.toMatchObject({
      code: 'invalid_response',
    })
  })

  it('posts answer requests and validates returned scope and citations', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(jsonResponse(VALID_RESULT))
    const result = await postAnswer(
      { question: 'How do I schedule a coroutine?', scope: SCOPE_312 },
      new AbortController().signal,
    )
    expect(result.status).toBe('answered')
    expect(result.citations[0]?.chunk.version).toBe('3.12.16')
  })

  it('rejects mismatched scopes or unsupported quote citations', async () => {
    const mismatched: AnswerResult = {
      ...VALID_RESULT,
      scope: { ...SCOPE_312, version: '3.13.18' },
    }
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(jsonResponse(mismatched))
    await expect(
      postAnswer({ question: 'How?', scope: SCOPE_312 }, new AbortController().signal),
    ).rejects.toBeInstanceOf(ApiError)
  })

  it('maps structured backend HTTP errors and network failures into ApiError', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse(
        { detail: { code: 'generation_unavailable', message: 'Ollama is offline' } },
        503,
      ),
    )
    await expect(
      postAnswer({ question: 'How?', scope: SCOPE_312 }, new AbortController().signal),
    ).rejects.toMatchObject({
      status: 503,
      code: 'generation_unavailable',
      message: 'Ollama is offline',
    })

    vi.spyOn(globalThis, 'fetch').mockRejectedValueOnce(new TypeError('Failed to fetch'))
    await expect(getCorpora(new AbortController().signal)).rejects.toMatchObject({
      status: null,
      code: 'network_error',
    })
  })

  it('loads corpus revisions cleanly and falls back to /corpora on 404', async () => {
    const rev: CorpusRevision = {
      scope: SCOPE_312,
      revision: 'python-3.12.16-clean-v2',
      document_count: 2,
      chunk_count: 91,
      clean_parser: true,
      preferred: true,
    }
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(jsonResponse([rev]))
    await expect(getCorpusRevisions(new AbortController().signal)).resolves.toEqual([rev])

    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({}, 404))
      .mockResolvedValueOnce(jsonResponse([SCOPE_312]))
    const fallback = await getCorpusRevisions(new AbortController().signal)
    expect(fallback[0]?.scope).toEqual(SCOPE_312)
    expect(fallback[0]?.preferred).toBe(true)
  })

  it('uses bounded 120s answer and 90s catalog timeouts and distinguishes timeout from cancellation', async () => {
    expect(ANSWER_TIMEOUT_MS).toBe(120_000)
    expect(CATALOG_TIMEOUT_MS).toBe(90_000)

    const timeoutSpy = vi.spyOn(AbortSignal, 'timeout')
    vi.spyOn(globalThis, 'fetch').mockImplementation((_input, init) => {
      const sig = init?.signal
      return new Promise((_resolve, reject) => {
        if (sig?.aborted) {
          reject(sig.reason ?? new DOMException('Aborted', 'AbortError'))
          return
        }
        sig?.addEventListener('abort', () => {
          reject(sig.reason ?? new DOMException('Aborted', 'AbortError'))
        })
      })
    })

    // 1. Timeout when caller has NOT cancelled -> ApiError with code 'request_timeout'.
    const fakeTimeoutController = new AbortController()
    timeoutSpy.mockReturnValueOnce(fakeTimeoutController.signal)
    const caller = new AbortController()
    const pendingCatalog = getCorpusRevisions(caller.signal)
    expect(timeoutSpy).toHaveBeenCalledWith(90_000)
    fakeTimeoutController.abort(new DOMException('Signal timed out', 'TimeoutError'))
    await expect(pendingCatalog).rejects.toMatchObject({
      status: null,
      code: 'request_timeout',
    })

    // 2. postAnswer timeout at 120s when caller has NOT cancelled -> ApiError with code 'request_timeout'.
    const fakeAnswerTimeout = new AbortController()
    timeoutSpy.mockReturnValueOnce(fakeAnswerTimeout.signal)
    const answerTimeoutCaller = new AbortController()
    const timedOutAnswer = postAnswer({ question: 'How?', scope: SCOPE_312 }, answerTimeoutCaller.signal)
    expect(timeoutSpy).toHaveBeenCalledWith(120_000)
    fakeAnswerTimeout.abort(new DOMException('Signal timed out', 'TimeoutError'))
    await expect(timedOutAnswer).rejects.toMatchObject({
      status: null,
      code: 'request_timeout',
    })
    expect(answerTimeoutCaller.signal.aborted).toBe(false)

    // 3. getLiveness timeout at 5s -> ApiError with code 'request_timeout'.
    const fakeLiveTimeout = new AbortController()
    timeoutSpy.mockReturnValueOnce(fakeLiveTimeout.signal)
    const liveCaller = new AbortController()
    const timedOutLive = getLiveness(liveCaller.signal)
    expect(timeoutSpy).toHaveBeenCalledWith(5_000)
    fakeLiveTimeout.abort(new DOMException('Signal timed out', 'TimeoutError'))
    await expect(timedOutLive).rejects.toMatchObject({
      status: null,
      code: 'request_timeout',
    })
    expect(liveCaller.signal.aborted).toBe(false)

    // 4. Caller abort on postAnswer and getLiveness preserves abort cancellation cleanly.
    const unusedTimeout = new AbortController()
    timeoutSpy.mockReturnValueOnce(unusedTimeout.signal)
    const answerCaller = new AbortController()
    const pendingAnswer = postAnswer({ question: 'How?', scope: SCOPE_312 }, answerCaller.signal)
    expect(timeoutSpy).toHaveBeenCalledWith(120_000)
    answerCaller.abort()
    await expect(pendingAnswer).rejects.toThrow()
    expect(answerCaller.signal.aborted).toBe(true)

    const unusedLiveTimeout = new AbortController()
    timeoutSpy.mockReturnValueOnce(unusedLiveTimeout.signal)
    const abortedLiveCaller = new AbortController()
    const cancelledLive = getLiveness(abortedLiveCaller.signal)
    abortedLiveCaller.abort()
    await expect(cancelledLive).rejects.not.toBeInstanceOf(ApiError)
    expect(abortedLiveCaller.signal.aborted).toBe(true)
  })
})
