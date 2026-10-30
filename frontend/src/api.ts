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
  const response = await fetch('/api/v1/health/live', {
    headers: { Accept: 'application/json' },
    signal: AbortSignal.any([signal, AbortSignal.timeout(5000)]),
    cache: 'no-store',
  })
  if (!response.ok) throw new Error(`API returned HTTP ${response.status}.`)

  const payload: unknown = await response.json()
  if (!isLivenessResponse(payload)) throw new Error('API returned an unexpected response.')
  return payload
}
