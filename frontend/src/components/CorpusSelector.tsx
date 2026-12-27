import { useState } from 'react'
import { scopeKey } from '../api'
import type { CorpusRevision, CorpusScope } from '../api'

interface Props {
  catalog: CorpusScope[]
  revisions?: CorpusRevision[]
  value: CorpusScope | null
  onChange: (scope: CorpusScope | null) => void
}

const selectStyle = 'mt-2 w-full rounded-lg border border-slate-600 bg-slate-950 p-3 text-sm text-slate-100 focus-visible:outline-2 focus-visible:outline-teal-300 disabled:opacity-50'

function revisionLabel(entry: CorpusRevision): string {
  const prefix = entry.preferred ? 'Recommended · ' : ''
  const parser = entry.clean_parser ? 'Clean-parser' : 'Legacy pre-fix'
  const stats = entry.document_count > 0 ? ` · ${entry.document_count} docs · ${entry.chunk_count} chunks` : ''
  return `${prefix}${parser}${stats} · ${entry.revision}`
}

export default function CorpusSelector({ catalog, revisions, value, onChange }: Props) {
  const [library, setLibrary] = useState('')
  const [version, setVersion] = useState('')
  const entries: CorpusRevision[] = revisions ?? catalog.map((scope, index) => ({
    scope,
    revision: scope.corpus_id.slice(0, 14),
    document_count: 0,
    chunk_count: 0,
    clean_parser: false,
    preferred: catalog.findIndex(
      (candidate) => candidate.library_name === scope.library_name && candidate.version === scope.version,
    ) === index,
  }))
  const libraries = [...new Set(entries.map((entry) => entry.scope.library_name))]
  const versions = [...new Set(entries.filter((entry) => entry.scope.library_name === library).map((entry) => entry.scope.version))]
  const choices = entries.filter((entry) => entry.scope.library_name === library && entry.scope.version === version)
  const selectedRevision = value ? entries.find((entry) => scopeKey(entry.scope) === scopeKey(value)) ?? null : null

  return (
    <fieldset>
      <legend className="text-lg font-semibold">Choose your documentation</legend>
      <p className="mt-2 text-sm text-slate-400">Choose a library version. The latest validated clean-parser revision is selected automatically when available.</p>
      <div className="mt-5 grid gap-5 sm:grid-cols-2">
        <label className="text-sm font-medium">Library
          <select className={selectStyle} value={library} onChange={(event) => {
            setLibrary(event.target.value)
            setVersion('')
            onChange(null)
          }}>
            <option value="">Select a library</option>
            {libraries.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="text-sm font-medium">Version
          <select className={selectStyle} value={version} disabled={!library} onChange={(event) => {
            const nextVersion = event.target.value
            setVersion(nextVersion)
            if (!nextVersion) {
              onChange(null)
              return
            }
            const candidates = entries.filter(
              (entry) => entry.scope.library_name === library && entry.scope.version === nextVersion,
            )
            const preferred = candidates.find((entry) => entry.preferred) ?? candidates[0] ?? null
            onChange(preferred ? preferred.scope : null)
          }}>
            <option value="">Select a version</option>
            {versions.map((release) => <option key={release} value={release}>{release}</option>)}
          </select>
        </label>
        <label className="min-w-0 text-sm font-medium sm:col-span-2">Corpus
          <select className={selectStyle} value={value ? scopeKey(value) : ''} disabled={!version} onChange={(event) => {
            onChange(choices.find((entry) => scopeKey(entry.scope) === event.target.value)?.scope ?? null)
          }}>
            <option value="">Select a corpus</option>
            {choices.map((entry) => (
              <option key={scopeKey(entry.scope)} value={scopeKey(entry.scope)}>
                {revisionLabel(entry)}
              </option>
            ))}
          </select>
        </label>
      </div>
      {value && <dl className="mt-4 space-y-2 break-all text-xs text-slate-400">
        {selectedRevision && <>
          <div><dt className="font-medium text-slate-300">Revision</dt><dd>{selectedRevision.revision}</dd></div>
          <div><dt className="font-medium text-slate-300">Parser profile</dt><dd>{selectedRevision.clean_parser ? 'Clean-parser revision' : 'Legacy pre-fix revision'}{selectedRevision.preferred ? ' · Recommended default' : ''}{selectedRevision.document_count > 0 ? ` · ${selectedRevision.document_count} docs · ${selectedRevision.chunk_count} chunks` : ''}</dd></div>
        </>}
        <div><dt className="font-medium text-slate-300">Selected corpus</dt><dd>{value.corpus_id}</dd></div>
        <div><dt className="font-medium text-slate-300">Embedding profile</dt><dd>{value.profile_id}</dd></div>
      </dl>}
    </fieldset>
  )
}
