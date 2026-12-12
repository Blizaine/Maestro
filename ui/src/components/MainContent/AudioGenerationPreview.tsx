import { useEffect, useRef, useState } from 'react'
import { AudioLines, Loader2, Pause, Play } from 'lucide-react'
import { keepLiveAudioTake } from '../../api/client'
import type { LiveAudioPreview } from '../../types'

const SAMPLE_RATE = 48_000
const CHUNK_FRAMES = SAMPLE_RATE * 4

interface Player {
  context: AudioContext
  cursor: number
  nextStart: number
}

export function AudioGenerationPreview({ preview, jobId }: { preview: LiveAudioPreview; jobId?: string }) {
  return <LivePlayer key={preview.url + preview.revision} preview={preview} jobId={jobId} />
}

function LivePlayer({ preview, jobId }: { preview: LiveAudioPreview; jobId?: string }) {
  const player = useRef<Player | null>(null)
  const available = useRef(preview.frames)
  const [playing, setPlaying] = useState(false)
  const [bufferedFrames, setBufferedFrames] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const { url, revision } = preview

  useEffect(() => { available.current = preview.frames }, [preview.frames])
  useEffect(() => () => {
    const current = player.current
    player.current = null
    if (current) void current.context.close().catch(() => {})
  }, [])

  useEffect(() => {
    const current = player.current
    if (!playing || !current) return
    const controller = new AbortController()
    let fetching = false
    const pump = async () => {
      if (fetching || current.cursor >= available.current || current.nextStart - current.context.currentTime > 6) return
      const start = current.cursor
      const end = Math.min(start + CHUNK_FRAMES, available.current)
      fetching = true
      try {
        const query = new URLSearchParams({ revision: String(revision), start: String(start), end: String(end) })
        const response = await fetch(`${url}?${query}`, { signal: controller.signal })
        if (!response.ok) throw new Error('The live preview is temporarily unavailable.')
        const pcm = new Float32Array(await response.arrayBuffer())
        if (controller.signal.aborted) return
        if (pcm.length !== (end - start) * 2) throw new Error('Unable to read this audio preview.')
        const audio = current.context.createBuffer(2, end - start, SAMPLE_RATE)
        const left = audio.getChannelData(0)
        const right = audio.getChannelData(1)
        for (let i = 0; i < audio.length; i++) {
          left[i] = pcm[2 * i]
          right[i] = pcm[2 * i + 1]
        }
        const source = current.context.createBufferSource()
        source.buffer = audio
        source.connect(current.context.destination)
        const time = Math.max(current.nextStart, current.context.currentTime + 0.06)
        source.start(time)
        current.nextStart = time + audio.duration
        current.cursor = end
        setBufferedFrames(end)
        setError(null)
      } catch (error) {
        if (!controller.signal.aborted) setError(error instanceof Error ? error.message : 'Unable to play the live preview.')
      } finally {
        fetching = false
      }
    }
    void pump()
    const timer = window.setInterval(() => { void pump() }, 200)
    return () => {
      window.clearInterval(timer)
      controller.abort()
    }
  }, [playing, revision, url])

  const togglePlayback = async () => {
    try {
      if (playing && player.current) {
        await player.current.context.suspend()
        setPlaying(false)
        return
      }
      const AudioContextType = window.AudioContext
        || (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      if (!AudioContextType) throw new Error('Live playback is unavailable in this browser.')
      if (!player.current) player.current = { context: new AudioContextType(), cursor: 0, nextStart: 0 }
      await player.current.context.resume()
      setError(null)
      setPlaying(true)
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Unable to start live playback.')
    }
  }

  const keep = async () => {
    if (!jobId || saving) return
    setSaving(true)
    try {
      await keepLiveAudioTake(jobId)
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Could not save the unfinished take.')
      setSaving(false)
    }
  }

  return (
    <div data-audio-generation-preview="true" data-buffered-frames={bufferedFrames}
      className="rounded-lg border border-border bg-bg-secondary px-3 py-2 text-sm">
      <div className="flex flex-wrap items-center gap-2.5">
        <AudioLines size={15} className="text-accent-blue" />
        <div className="min-w-0 flex-1">
          <p className="font-medium text-text-primary">Live audio</p>
          <p className="text-xs text-text-secondary tabular-nums">
            {(preview.frames / SAMPLE_RATE).toFixed(1)}s available
            {' · '}
            <a className="underline underline-offset-2" href="https://acemusic.ai" target="_blank" rel="noreferrer">ACE Music</a>
          </p>
        </div>
        <button type="button" onClick={() => { void togglePlayback() }}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-tertiary px-2.5 py-1.5 text-xs text-text-primary hover:bg-bg-hover">
          {playing ? <Pause size={13} /> : <Play size={13} />}
          {playing ? 'Pause preview' : 'Play preview'}
        </button>
        {jobId && (
          <button type="button" disabled={saving} onClick={() => { void keep() }}
            title="Finish this job and save the audio generated so far"
            className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover disabled:opacity-60">
            {saving && <Loader2 size={13} className="animate-spin" />}
            {saving ? 'Saving take…' : 'Keep take'}
          </button>
        )}
      </div>
      {error && <p role="status" className="mt-1 text-xs text-indicator-warning">{error}</p>}
    </div>
  )
}
