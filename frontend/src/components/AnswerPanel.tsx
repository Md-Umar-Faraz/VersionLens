import type { AnswerResult } from '../api'

export default function AnswerPanel({ result, question }: { result: AnswerResult; question: string }) {
  const answered = result.status === 'answered'
  return (
    <section aria-labelledby="answer-heading" className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 sm:p-8">
      <h2 id="answer-heading" className={`text-xl font-semibold ${answered ? 'text-teal-300' : 'text-amber-300'}`}>
        {answered ? 'Answer' : 'Insufficient evidence'}
      </h2>
      <p className="mt-2 text-sm text-slate-400">{result.scope.library_name} · {result.scope.version}</p>
      <p className="mt-4 whitespace-pre-wrap break-words text-sm text-slate-300">Question: {question}</p>
      <p className="mt-5 whitespace-pre-wrap break-words leading-7">{result.answer}</p>
      {result.claims.length > 0 && <div className="mt-7">
        <h3 className="font-semibold">Supported claims</h3>
        <ol className="mt-4 space-y-6">
          {result.claims.map((claim, index) => <li key={index} className="border-l-2 border-teal-300/40 pl-4">
            <p className="whitespace-pre-wrap break-words leading-7">{claim.text}</p>
            {claim.supports.map((support, supportIndex) => <div key={supportIndex} className="mt-3">
              <a href={`#citation-${support.evidence_id}`} className="text-sm text-teal-300 underline underline-offset-4">[{support.evidence_id}] View source</a>
              <blockquote className="mt-2 whitespace-pre-wrap break-words text-sm leading-6 text-slate-400">{support.quote}</blockquote>
            </div>)}
          </li>)}
        </ol>
      </div>}
      {result.unanswered.length > 0 && <div className="mt-7">
        <h3 className="font-semibold text-amber-300">Unanswered aspects</h3>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-slate-300">
          {result.unanswered.map((aspect, index) => <li key={index} className="whitespace-pre-wrap break-words">{aspect}</li>)}
        </ul>
      </div>}
      {result.citations.length > 0 && <div className="mt-8 border-t border-slate-800 pt-6">
        <h3 className="font-semibold">Sources</h3>
        <ol className="mt-4 space-y-5">
          {result.citations.map((citation) => <li key={citation.evidence_id} id={`citation-${citation.evidence_id}`} className="scroll-mt-6 rounded-lg border border-slate-700 p-4">
            <h4 className="font-medium">[{citation.evidence_id}] {citation.chunk.heading_path.join(' › ') || 'Documentation'}</h4>
            <p className="mt-2 text-sm text-slate-400">{citation.chunk.library_name} · {citation.chunk.version}</p>
            <a href={citation.chunk.source_url} target="_blank" rel="noopener noreferrer" className="mt-2 block break-all text-sm text-teal-300 underline underline-offset-4">{citation.chunk.source_url}</a>
            <dl className="mt-3 space-y-2 break-all text-xs text-slate-400">
              <div><dt>Document</dt><dd>{citation.chunk.document_id}</dd></div>
              <div><dt>Chunk</dt><dd>{citation.chunk.chunk_id}</dd></div>
            </dl>
          </li>)}
        </ol>
      </div>}
    </section>
  )
}
