import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { scopeKey, type AnswerResult, type CorpusRevision, type CorpusScope } from '../api'
import AnswerPanel from '../components/AnswerPanel'
import CorpusSelector from '../components/CorpusSelector'
import QuestionForm from '../components/QuestionForm'

const SCOPE_312: CorpusScope = {
  library_name: 'python',
  version: '3.12.16',
  corpus_id: `corpus_${'1'.repeat(64)}`,
  profile_id: `profile_${'a'.repeat(64)}`,
}

const SCOPE_313: CorpusScope = {
  library_name: 'python',
  version: '3.13.18',
  corpus_id: `corpus_${'2'.repeat(64)}`,
  profile_id: `profile_${'a'.repeat(64)}`,
}

function makeAnswer(scope: CorpusScope): AnswerResult {
  const quote = `Documentation excerpt for ${scope.version}.`
  return {
    status: 'answered',
    scope,
    answer: `${quote} [E1]`,
    claims: [
      {
        text: quote,
        supports: [{ evidence_id: 'E1', quote }],
      },
    ],
    citations: [
      {
        evidence_id: 'E1',
        scope,
        chunk: {
          chunk_id: `chunk_${'3'.repeat(64)}`,
          document_id: `doc_${'4'.repeat(64)}`,
          library_name: scope.library_name,
          version: scope.version,
          heading_path: ['Asynchronous I/O', 'Tasks'],
          source_url: `https://docs.python.org/${scope.version.slice(0, 4)}/library/asyncio.html#tasks`,
          content_hash: '5'.repeat(64),
          chunk_index: 0,
          content: quote,
          parts: [
            {
              kind: 'text',
              text: quote,
              source_url: `https://docs.python.org/${scope.version.slice(0, 4)}/library/asyncio.html#tasks`,
              block_index: 0,
              start_char: 0,
              end_char: quote.length,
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
    selected_chunk_ids: [`chunk_${'3'.repeat(64)}`],
    omitted: [],
    generation: {
      model: 'qwen3:4b',
      model_digest: '6'.repeat(64),
      prompt_tokens: 300,
      output_tokens: 45,
    },
    prompt_budget_units: 1100,
    prompt_revision: 'quote-first-v3',
  }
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

describe('CorpusSelector', () => {
  it('filters versions by library and emits selected CorpusScope', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<CorpusSelector catalog={[SCOPE_312, SCOPE_313]} value={null} onChange={onChange} />)

    const librarySelect = screen.getByLabelText('Library')
    const versionSelect = screen.getByLabelText('Version')
    const corpusSelect = screen.getByLabelText('Corpus')

    expect(versionSelect).toBeDisabled()
    expect(corpusSelect).toBeDisabled()

    await user.selectOptions(librarySelect, 'python')
    expect(versionSelect).toBeEnabled()
    expect(corpusSelect).toBeDisabled()

    await user.selectOptions(versionSelect, '3.13.18')
    expect(corpusSelect).toBeEnabled()
    expect(onChange).toHaveBeenLastCalledWith(SCOPE_313)

    await user.selectOptions(corpusSelect, scopeKey(SCOPE_313))
    expect(onChange).toHaveBeenLastCalledWith(SCOPE_313)

    await user.selectOptions(versionSelect, '3.12.16')
    expect(onChange).toHaveBeenLastCalledWith(SCOPE_312)
  })

  it('distinguishes clean-parser and legacy revisions and defaults to preferred', async () => {
    const user = userEvent.setup()
    const legacyScope: CorpusScope = {
      ...SCOPE_313,
      corpus_id: `corpus_${'9'.repeat(64)}`,
    }
    const cleanRev: CorpusRevision = {
      scope: SCOPE_313,
      revision: 'python-3.13.18-asyncio-overview800-80-task700-70-clean-v2',
      document_count: 2,
      chunk_count: 100,
      clean_parser: true,
      preferred: true,
    }
    const legacyRev: CorpusRevision = {
      scope: legacyScope,
      revision: 'python-3.13.18-asyncio-overview800-80-task700-70-v1',
      document_count: 2,
      chunk_count: 101,
      clean_parser: false,
      preferred: false,
    }
    const onChange = vi.fn()
    render(
      <CorpusSelector
        catalog={[cleanRev.scope, legacyRev.scope]}
        revisions={[cleanRev, legacyRev]}
        value={null}
        onChange={onChange}
      />,
    )

    await user.selectOptions(screen.getByLabelText('Library'), 'python')
    await user.selectOptions(screen.getByLabelText('Version'), '3.13.18')
    expect(onChange).toHaveBeenLastCalledWith(SCOPE_313)
    expect(
      screen.getByRole('option', {
        name: /Recommended · Clean-parser · 2 docs · 100 chunks/,
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('option', {
        name: /Legacy pre-fix · 2 docs · 101 chunks/,
      }),
    ).toBeInTheDocument()

    await user.selectOptions(screen.getByLabelText('Corpus'), scopeKey(legacyScope))
    expect(onChange).toHaveBeenLastCalledWith(legacyScope)
  })

  it('displays selected corpus and profile identifiers when value is provided', () => {
    render(<CorpusSelector catalog={[SCOPE_312]} value={SCOPE_312} onChange={() => {}} />)
    expect(screen.getByText('Selected corpus')).toBeInTheDocument()
    expect(screen.getByText(SCOPE_312.corpus_id)).toBeInTheDocument()
    expect(screen.getByText(SCOPE_312.profile_id)).toBeInTheDocument()
  })
})

describe('QuestionForm', () => {
  it('validates empty/whitespace input, handles disabled state, and shows loading indicator', async () => {
    const user = userEvent.setup()
    const onSubmit = vi.fn()
    const { rerender } = render(
      <QuestionForm question="   " onChange={() => {}} onSubmit={onSubmit} enabled={false} pending={false} />,
    )

    expect(screen.getByText('Select a ready corpus before submitting.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Ask VersionLens' })).toBeDisabled()

    rerender(
      <QuestionForm
        question="How does TaskGroup work?"
        onChange={() => {}}
        onSubmit={onSubmit}
        enabled={true}
        pending={false}
      />,
    )
    const button = screen.getByRole('button', { name: 'Ask VersionLens' })
    expect(button).toBeEnabled()
    await user.click(button)
    expect(onSubmit).toHaveBeenCalledTimes(1)

    rerender(
      <QuestionForm
        question="How does TaskGroup work?"
        onChange={() => {}}
        onSubmit={onSubmit}
        enabled={true}
        pending={true}
      />,
    )
    expect(screen.getByRole('button', { name: 'Generating answer…' })).toBeDisabled()
    expect(screen.getByLabelText('Ask a question')).toBeDisabled()
    expect(screen.getByRole('status')).toHaveTextContent('Retrieving evidence and generating an answer.')
  })
})

describe('AnswerPanel', () => {
  it('renders claims, quotes, and source citations for answered results', () => {
    const result = makeAnswer(SCOPE_313)
    render(<AnswerPanel result={result} question="How do tasks work?" />)

    expect(screen.getByRole('heading', { name: 'Answer' })).toBeInTheDocument()
    expect(screen.getAllByText('python · 3.13.18').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('Supported claims')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '[E1] View source' })).toHaveAttribute('href', '#citation-E1')
    expect(screen.getAllByText('Documentation excerpt for 3.13.18.').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByRole('heading', { name: '[E1] Asynchronous I/O › Tasks' })).toBeInTheDocument()
    expect(
      screen.getByRole('link', { name: 'https://docs.python.org/3.13/library/asyncio.html#tasks' }),
    ).toBeInTheDocument()
  })

  it('renders abstention status and unanswered aspects when evidence is insufficient', () => {
    const abstention: AnswerResult = {
      status: 'insufficient_evidence',
      scope: SCOPE_312,
      answer: 'Insufficient documentation evidence.',
      claims: [],
      citations: [],
      unanswered: ['No documentation found for Kubernetes Ingress.'],
      reason: 'no_matches',
      selected_chunk_ids: [],
      omitted: [],
      generation: null,
      prompt_budget_units: 900,
      prompt_revision: 'quote-first-v3',
    }
    render(<AnswerPanel result={abstention} question="How do I configure Kubernetes?" />)

    expect(screen.getByRole('heading', { name: 'Insufficient evidence' })).toBeInTheDocument()
    expect(screen.getByText('Unanswered aspects')).toBeInTheDocument()
    expect(screen.getByText('No documentation found for Kubernetes Ingress.')).toBeInTheDocument()
    expect(screen.queryByText('Sources')).not.toBeInTheDocument()
  })
})

describe('App integration states', () => {
  it('renders loading, empty corpus state, and catalog error state', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch')
    fetchSpy.mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/health/live')) {
        return jsonResponse({ status: 'ok', service: 'versionlens-api', version: '0.1.0' })
      }
      return jsonResponse([])
    })

    render(<App />)
    expect(screen.getByText('Loading published documentation…')).toBeInTheDocument()
    expect(await screen.findByText('API connected · v0.1.0')).toBeInTheDocument()
    expect(
      await screen.findByText(/No ready documentation corpora are available\./),
    ).toBeInTheDocument()

    fetchSpy.mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/health/live')) {
        return jsonResponse({ status: 'ok', service: 'versionlens-api', version: '0.1.0' })
      }
      return jsonResponse(
        { detail: { code: 'catalog_unavailable', message: 'Ready corpus catalog is unavailable' } },
        503,
      )
    })

    await userEvent.setup().click(screen.getByRole('button', { name: 'Reload catalog' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Ready corpus catalog is unavailable (HTTP 503 · catalog_unavailable)',
    )
  })

  it('supports version selection, loading state, answer rendering, and answer error state', async () => {
    const user = userEvent.setup()
    let resolveAnswer: ((response: Response) => void) | undefined
    vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = String(input)
      if (url.endsWith('/health/live')) {
        return Promise.resolve(jsonResponse({ status: 'ok', service: 'versionlens-api', version: '0.1.0' }))
      }
      if (url.endsWith('/corpora/revisions')) {
        return Promise.resolve(
          jsonResponse([
            {
              scope: SCOPE_312,
              revision: 'python-3.12.16-clean-v2',
              document_count: 2,
              chunk_count: 91,
              clean_parser: true,
              preferred: true,
            },
            {
              scope: SCOPE_313,
              revision: 'python-3.13.18-clean-v2',
              document_count: 2,
              chunk_count: 100,
              clean_parser: true,
              preferred: true,
            },
          ]),
        )
      }
      if (url.endsWith('/corpora')) {
        return Promise.resolve(jsonResponse([SCOPE_312, SCOPE_313]))
      }
      return new Promise<Response>((resolve) => {
        resolveAnswer = resolve
      })
    })

    render(<App />)
    await screen.findByLabelText('Library')
    await user.selectOptions(screen.getByLabelText('Library'), 'python')
    await user.selectOptions(screen.getByLabelText('Version'), '3.12.16')
    await user.selectOptions(screen.getByLabelText('Corpus'), scopeKey(SCOPE_312))
    await user.type(screen.getByLabelText('Ask a question'), 'How do tasks work?')
    await user.click(screen.getByRole('button', { name: 'Ask VersionLens' }))

    expect(screen.getByRole('button', { name: 'Generating answer…' })).toBeDisabled()
    expect(resolveAnswer).toBeDefined()
    resolveAnswer!(jsonResponse(makeAnswer(SCOPE_312)))

    expect(await screen.findByRole('heading', { name: 'Answer' })).toBeInTheDocument()
    expect(screen.getAllByText('python · 3.12.16').length).toBeGreaterThanOrEqual(1)

    // Now simulate an unavailable Ollama error on the next question
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      jsonResponse(
        { detail: { code: 'generation_unavailable', message: 'Configured local Ollama model or service unavailable' } },
        503,
      ),
    )
    await user.click(screen.getByRole('button', { name: 'Ask VersionLens' }))
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('HTTP 503 · generation_unavailable')
    })
  })

  it('releases pending UI state and renders request_timeout when postAnswer times out at 120s', async () => {
    const user = userEvent.setup()
    const timeoutController = new AbortController()
    const realTimeout = AbortSignal.timeout.bind(AbortSignal)
    vi.spyOn(AbortSignal, 'timeout').mockImplementation((ms) => {
      if (ms === 120_000) return timeoutController.signal
      return realTimeout(ms)
    })

    vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = String(input)
      if (url.endsWith('/health/live')) {
        return Promise.resolve(jsonResponse({ status: 'ok', service: 'versionlens-api', version: '0.1.0' }))
      }
      if (url.endsWith('/corpora/revisions')) {
        return Promise.resolve(
          jsonResponse([
            {
              scope: SCOPE_312,
              revision: 'python-3.12.16-clean-v2',
              document_count: 2,
              chunk_count: 91,
              clean_parser: true,
              preferred: true,
            },
          ]),
        )
      }
      const sig = init?.signal
      return new Promise<Response>((_resolve, reject) => {
        sig?.addEventListener('abort', () => {
          reject(sig.reason ?? new DOMException('Timed out', 'TimeoutError'))
        })
      })
    })

    render(<App />)
    await screen.findByLabelText('Library')
    await user.selectOptions(screen.getByLabelText('Library'), 'python')
    await user.selectOptions(screen.getByLabelText('Version'), '3.12.16')
    await user.type(screen.getByLabelText('Ask a question'), 'What is TaskGroup?')
    await user.click(screen.getByRole('button', { name: 'Ask VersionLens' }))

    expect(screen.getByRole('button', { name: 'Generating answer…' })).toBeDisabled()
    expect(screen.getByLabelText('Ask a question')).toBeDisabled()

    timeoutController.abort(new DOMException('Signal timed out', 'TimeoutError'))

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('request_timeout')
    })
    expect(screen.getByRole('button', { name: 'Ask VersionLens' })).toBeEnabled()
    expect(screen.getByLabelText('Ask a question')).toBeEnabled()
  })
})
