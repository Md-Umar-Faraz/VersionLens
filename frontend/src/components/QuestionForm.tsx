interface Props {
  question: string
  onChange: (question: string) => void
  onSubmit: () => void
  enabled: boolean
  pending: boolean
}

export default function QuestionForm({ question, onChange, onSubmit, enabled, pending }: Props) {
  return (
    <form className="mt-8 border-t border-slate-800 pt-6" aria-busy={pending} onSubmit={(event) => {
      event.preventDefault()
      if (enabled && !pending && question.trim()) onSubmit()
    }}>
      <label htmlFor="question" className="text-lg font-semibold">Ask a question</label>
      <textarea id="question" value={question} onChange={(event) => onChange(event.target.value)}
        rows={5} maxLength={4000} required disabled={pending} aria-describedby="question-help"
        className="mt-3 w-full resize-y rounded-lg border border-slate-600 bg-slate-950 p-4 text-sm leading-6 focus-visible:outline-2 focus-visible:outline-teal-300 disabled:opacity-60" />
      <p id="question-help" className="mt-2 text-sm text-slate-400">
        {enabled ? 'Answers use only the selected documentation scope.' : 'Select a ready corpus before submitting.'}
      </p>
      <button type="submit" disabled={!enabled || pending || !question.trim()}
        className="mt-5 rounded-lg bg-teal-300 px-5 py-3 text-sm font-semibold text-slate-950 hover:bg-teal-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-teal-300 disabled:cursor-not-allowed disabled:opacity-50">
        {pending ? 'Generating answer…' : 'Ask VersionLens'}
      </button>
      {pending && <p role="status" className="mt-3 text-sm text-slate-400">Retrieving evidence and generating an answer. This may take up to a minute on cold starts.</p>}
    </form>
  )
}
