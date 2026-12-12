import { useEffect, useState } from 'react'

const URL = '/api/v1/models/ace_music_v1_flash/terms'
const LICENSE_URL = 'https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE'

interface Terms {
  accepted: boolean
  version: string
  url: string
}

export function AceMusicTerms() {
  const [terms, setTerms] = useState<Terms | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    void (async () => {
      try {
        const response = await fetch(URL, { signal: controller.signal })
        if (!response.ok) throw new Error('Could not check ACE Music terms.')
        setTerms(await response.json() as Terms)
      } catch {
        if (!controller.signal.aborted) setError('Could not check ACE Music terms.')
      }
    })()
    return () => controller.abort()
  }, [])

  const accept = async () => {
    if (!terms || saving) return
    setSaving(true)
    setError(null)
    try {
      const response = await fetch(URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, version: terms.version }),
      })
      if (!response.ok) {
        const result = await response.json().catch(() => null)
        throw new Error(result?.detail || 'Could not accept ACE Music terms.')
      }
      setTerms(await response.json() as Terms)
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not accept ACE Music terms.')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-1.5 text-xs leading-relaxed text-text-secondary">
      <p>
        Powered by <a href="https://acemusic.ai" target="_blank" rel="noreferrer" className="underline underline-offset-2">ACE Music</a>
        {' · '}
        <a href={terms?.url || LICENSE_URL} target="_blank" rel="noreferrer" className="underline underline-offset-2">Model terms</a>
      </p>
      {terms && !terms.accepted && (
        <div className="rounded-lg border border-border bg-bg-tertiary px-3 py-2">
          <p>Accept the Community License and its Acceptable Use Policy to enable ACE Music on this workstation.</p>
          <button type="button" disabled={saving} onClick={() => { void accept() }}
            className="mt-2 rounded-md border border-border px-2.5 py-1.5 font-medium text-text-primary hover:bg-bg-hover disabled:opacity-60">
            {saving ? 'Enabling…' : 'Accept terms and enable'}
          </button>
        </div>
      )}
      {error && <p role="status" className="text-indicator-warning">{error}</p>}
    </div>
  )
}
