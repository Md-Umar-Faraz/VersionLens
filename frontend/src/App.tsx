import { useEffect, useRef, useState } from 'react'
import { ApiError, getCorpusRevisions, getLiveness, postAnswer, scopeKey } from './api'
import type { AnswerResult, CorpusRevision, CorpusScope } from './api'
import AnswerPanel from './components/AnswerPanel'
import CorpusSelector from './components/CorpusSelector'
import QuestionForm from './components/QuestionForm'

type Connection =
  | { status: 'checking' }
  | { status: 'connected'; version: string }
  | { status: 'unavailable' }

type CatalogState =
  | { status: 'loading' }
  | { status: 'ready'; scopes: CorpusScope[]; revisions: CorpusRevision[] }
  | { status: 'error'; message: string }

type AnswerState =
  | { status: 'idle' }
  | { status: 'pending' }
  | { status: 'success'; result: AnswerResult; question: string }
  | { status: 'error'; message: string }

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    const status = error.status === null ? '' : `HTTP ${error.status} · `
    return `${error.message} (${status}${error.code})`
  }
  return 'The request could not be completed. Please try again when ready.'
}

export default function App() {
  const [connection, setConnection] = useState<Connection>({ status: 'checking' })
  const [attempt, setAttempt] = useState(0)
  const [catalogAttempt, setCatalogAttempt] = useState(0)
  const [catalog, setCatalog] = useState<CatalogState>({ status: 'loading' })
  const [scope, setScope] = useState<CorpusScope | null>(null)
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState<AnswerState>({ status: 'idle' })
  const catalogController = useRef<AbortController | null>(null)
  const answerController = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    getLiveness(controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) {
          setConnection({ status: 'connected', version: response.version })
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setConnection({ status: 'unavailable' })
      })
    return () => controller.abort()
  }, [attempt])

  useEffect(() => {
    const controller = new AbortController()
    catalogController.current = controller
    getCorpusRevisions(controller.signal)
      .then((revisions) => {
        if (!controller.signal.aborted && catalogController.current === controller) {
          setCatalog({ status: 'ready', scopes: revisions.map((entry) => entry.scope), revisions })
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted && catalogController.current === controller) {
          setCatalog({ status: 'error', message: errorMessage(error) })
        }
      })
    return () => controller.abort()
  }, [catalogAttempt])

  useEffect(() => () => answerController.current?.abort(), [])

  function clearAnswer() {
    answerController.current?.abort()
    answerController.current = null
    setAnswer({ status: 'idle' })
  }

  function selectScope(selected: CorpusScope | null) {
    clearAnswer()
    setScope(selected)
  }

  function reloadCatalog() {
    catalogController.current?.abort()
    clearAnswer()
    setScope(null)
    setCatalog({ status: 'loading' })
    setCatalogAttempt((value) => value + 1)
  }

  async function submitQuestion() {
    if (answerController.current || !scope || !question.trim() || catalog.status !== 'ready' ||
      !catalog.scopes.some((entry) => scopeKey(entry) === scopeKey(scope))) return
    const controller = new AbortController()
    answerController.current = controller
    const submittedQuestion = question.trim()
    setAnswer({ status: 'pending' })
    try {
      const result = await postAnswer({ question: submittedQuestion, scope }, controller.signal)
      if (!controller.signal.aborted && answerController.current === controller) {
        setAnswer({ status: 'success', result, question: submittedQuestion })
      }
    } catch (error) {
      if (!controller.signal.aborted && answerController.current === controller) {
        setAnswer({ status: 'error', message: errorMessage(error) })
      }
    } finally {
      if (answerController.current === controller) answerController.current = null
    }
  }

  function retry() {
    setConnection({ status: 'checking' })
    setAttempt((value) => value + 1)
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-6 py-6">
          <a className="flex items-center gap-3 font-semibold tracking-tight" href="/" aria-label="VersionLens home">
            <span aria-hidden="true" className="grid h-9 w-9 place-items-center rounded-lg bg-teal-300 font-mono text-sm text-slate-950">VL</span>
            VersionLens
          </a>
          <span className="rounded-full border border-slate-700 px-3 py-1 text-xs text-slate-300">Workspace · v0.1</span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-16 sm:py-24">
        <p className="mb-5 text-xs font-semibold uppercase tracking-[0.22em] text-teal-300">Version-aware documentation intelligence</p>
        <h1 className="max-w-3xl text-4xl leading-tight font-semibold tracking-tight sm:text-6xl">The right answer starts with the right version.</h1>
        <p className="mt-6 max-w-2xl text-lg leading-relaxed text-slate-400">A workspace for understanding technical documentation, with answers grounded in the software version you use.</p>

        <section aria-labelledby="status-heading" className="mt-12 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-6">
            <div>
              <h2 id="status-heading" className="text-lg font-semibold">Backend connection</h2>
              <p className="mt-2 max-w-xl text-sm leading-6 text-slate-400">Select published documentation below, then ask a question grounded in that version.</p>
            </div>
            <button type="button" onClick={retry} disabled={connection.status === 'checking'} className="rounded-lg border border-slate-600 px-4 py-2 text-sm font-medium transition hover:border-teal-300 hover:text-teal-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-teal-300 disabled:cursor-wait disabled:opacity-50">Check connection</button>
          </div>
          <div role="status" aria-live="polite" className="mt-6 border-t border-slate-800 pt-5 text-sm">
            {connection.status === 'checking' && <p className="text-slate-400">Checking API connection…</p>}
            {connection.status === 'connected' && <p className="text-teal-300">API connected · v{connection.version}<span className="mt-1 block text-slate-400">This connection check does not verify database or model readiness.</span></p>}
            {connection.status === 'unavailable' && <p className="text-amber-300">API unavailable<span className="mt-1 block text-slate-400">Start the backend using the README instructions, then check the connection again.</span></p>}
          </div>
        </section>

        <section aria-labelledby="catalog-heading" className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 sm:p-8">
          <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
            <h2 id="catalog-heading" className="text-xl font-semibold">Documentation workspace</h2>
            <button type="button" onClick={reloadCatalog} disabled={catalog.status === 'loading'}
              className="rounded-lg border border-slate-600 px-4 py-2 text-sm font-medium hover:border-teal-300 hover:text-teal-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-teal-300 disabled:opacity-50">Reload catalog</button>
          </div>
          {catalog.status === 'loading' && <p role="status" className="text-slate-400">Loading published documentation…</p>}
          {catalog.status === 'error' && <p role="alert" className="text-amber-300">{catalog.message} Use Reload catalog to try again.</p>}
          {catalog.status === 'ready' && catalog.scopes.length === 0 && <p role="status" className="text-slate-400">No ready documentation corpora are available. Publish a corpus through the existing backend workflow, then reload the catalog.</p>}
          {catalog.status === 'ready' && catalog.scopes.length > 0 &&
            <CorpusSelector key={catalogAttempt} catalog={catalog.scopes} revisions={catalog.revisions} value={scope} onChange={selectScope} />}
          <QuestionForm question={question} onChange={setQuestion} onSubmit={() => { void submitQuestion() }}
            enabled={catalog.status === 'ready' && scope !== null} pending={answer.status === 'pending'} />
          {answer.status === 'error' && <p role="alert" className="mt-5 text-amber-300">{answer.message}</p>}
        </section>
        <div aria-live="polite">
          {answer.status === 'success' && <AnswerPanel result={answer.result} question={answer.question} />}
        </div>
      </main>
      <footer className="mx-auto max-w-6xl px-6 pb-8 text-xs text-slate-500">VersionLens · Local-first. Source-grounded. Version-aware.</footer>
    </div>
  )
}
