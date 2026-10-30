import { useEffect, useState } from 'react'
import { getLiveness } from './api'

type Connection =
  | { status: 'checking' }
  | { status: 'connected'; version: string }
  | { status: 'unavailable' }

const milestones = [
  ['01', 'Project foundation', 'Application structure, local setup, and API connectivity.', 'Current'],
  ['02', 'Versioned documentation', 'Ingest a library and preserve the source for each version.', 'Planned'],
  ['03', 'Grounded answers', 'Retrieve within a selected version and cite the evidence.', 'Planned'],
] as const

export default function App() {
  const [connection, setConnection] = useState<Connection>({ status: 'checking' })
  const [attempt, setAttempt] = useState(0)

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
          <span className="rounded-full border border-slate-700 px-3 py-1 text-xs text-slate-300">Foundation · v0.1</span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-16 sm:py-24">
        <p className="mb-5 text-xs font-semibold uppercase tracking-[0.22em] text-teal-300">Version-aware documentation intelligence</p>
        <h1 className="max-w-3xl text-4xl leading-tight font-semibold tracking-tight sm:text-6xl">The right answer starts with the right version.</h1>
        <p className="mt-6 max-w-2xl text-lg leading-relaxed text-slate-400">A workspace for understanding technical documentation, with answers grounded in the software version you use.</p>

        <section aria-labelledby="status-heading" className="mt-12 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-6">
            <div>
              <h2 id="status-heading" className="text-lg font-semibold">Your workspace is taking shape</h2>
              <p className="mt-2 max-w-xl text-sm leading-6 text-slate-400">The application foundation is ready. Documentation ingestion, version selection, and AI answers will arrive in the next milestones.</p>
            </div>
            <button type="button" onClick={retry} disabled={connection.status === 'checking'} className="rounded-lg border border-slate-600 px-4 py-2 text-sm font-medium transition hover:border-teal-300 hover:text-teal-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-teal-300 disabled:cursor-wait disabled:opacity-50">Check connection</button>
          </div>
          <div role="status" aria-live="polite" className="mt-6 border-t border-slate-800 pt-5 text-sm">
            {connection.status === 'checking' && <p className="text-slate-400">Checking API connection…</p>}
            {connection.status === 'connected' && <p className="text-teal-300">API connected · v{connection.version}<span className="mt-1 block text-slate-400">Database and model readiness are not checked yet.</span></p>}
            {connection.status === 'unavailable' && <p className="text-amber-300">API unavailable<span className="mt-1 block text-slate-400">Start the backend using the README instructions, then check the connection again.</span></p>}
          </div>
        </section>

        <section aria-labelledby="milestones-heading" className="mt-14">
          <h2 id="milestones-heading" className="text-sm font-medium text-slate-300">Built one milestone at a time</h2>
          <ol className="mt-5 grid gap-4 md:grid-cols-3">
            {milestones.map(([number, title, description, status]) => (
              <li key={number} className="rounded-xl border border-slate-800 p-6">
                <div className="flex items-center justify-between text-xs"><span className="font-mono text-slate-500">{number}</span><span className={status === 'Current' ? 'text-teal-300' : 'text-slate-500'}>{status}</span></div>
                <h3 className="mt-6 font-medium">{title}</h3>
                <p className="mt-2 text-sm leading-6 text-slate-400">{description}</p>
              </li>
            ))}
          </ol>
        </section>
      </main>
      <footer className="mx-auto max-w-6xl px-6 pb-8 text-xs text-slate-500">VersionLens · Local-first. Source-grounded. Version-aware.</footer>
    </div>
  )
}
