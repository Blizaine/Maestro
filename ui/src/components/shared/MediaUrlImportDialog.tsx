import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, ExternalLink, Film, Link2, Loader2, Music2, Pause, Play, Upload, X } from 'lucide-react'
import {
  importWebMedia, inspectUploadedWebMedia, inspectWebMedia, releaseWebMediaInspection, saveWebMediaCharacter,
  type WebMediaAsset, type WebMediaImportMode, type WebMediaInspection, type WebMediaKind, type WebMediaResolution,
  type WebMediaTikTokPreview,
} from '../../api/webMedia'
import { useStore } from '../../stores/useStore'
import { useEditorDialog } from '../../editor/useEditorDialog'
import type { SavedOmniCharacter } from '../../types'
import { VideoTrimFilmstrip } from './VideoTrimFilmstrip'

export type WebMediaAction = {
  label: string
  apply: (asset: WebMediaAsset) => void | boolean | Promise<void | boolean>
  applyCharacter?: (character: SavedOmniCharacter) => void | boolean | Promise<void | boolean>
}

const DEFAULT_RANGE = 5
const MIN_CHARACTER_RANGE = 2
const rangeButtonClass = 'min-h-9 rounded-lg border border-border bg-bg-secondary px-2.5 text-[10px] font-medium text-text-secondary hover:bg-bg-hover disabled:opacity-40'

function formatSeconds(value: number): string {
  return Number.isFinite(value) ? `${Math.max(0, value).toFixed(3)} s` : '0.000 s'
}

const PROVIDERS: Record<WebMediaInspection['provider'], string> = {
  direct: 'Direct link',
  youtube: 'YouTube',
  x: 'X',
  tiktok: 'TikTok',
  vimeo: 'Vimeo',
  instagram: 'Instagram Reels',
  upload: 'Uploaded file',
}

function supportedModes(media: WebMediaInspection, kind: WebMediaKind) {
  const modes: Array<{ value: WebMediaImportMode; label: string; detail: string }> = []
  if (kind !== 'audio' && media.has_video) {
    if (media.has_audio) modes.push({ value: 'video_audio', label: 'Video + audio', detail: 'Keep both tracks' })
    modes.push({ value: 'video_only', label: 'Video only', detail: 'Leave out source audio' })
  }
  if (kind !== 'video' && media.has_audio) modes.push({ value: 'audio_only', label: 'Audio only', detail: 'Import the source sound' })
  return modes
}

export function MediaUrlImportDialog({ onClose, workspace, kind, destination, action, secondaryAction }: {
  onClose: () => void
  workspace: string
  kind: WebMediaKind
  destination?: string
  action: WebMediaAction
  secondaryAction?: WebMediaAction
}) {
  const dialogRef = useEditorDialog(true, closeDialog)
  const id = useId()
  const mediaElement = useRef<HTMLMediaElement | null>(null)
  const videoElement = useRef<HTMLVideoElement | null>(null)
  const splitAudioElement = useRef<HTMLAudioElement | null>(null)
  const rangeTrack = useRef<HTMLDivElement | null>(null)
  const fileInput = useRef<HTMLInputElement | null>(null)
  const inspectAbort = useRef<AbortController | null>(null)
  const inspectSequence = useRef(0)
  const sessionId = useRef<string | null>(null)
  const mounted = useRef(false)
  const previewSelection = useRef(false)
  const [url, setUrl] = useState('')
  const [inspection, setInspection] = useState<WebMediaInspection | null>(null)
  const [tiktokPreview, setTikTokPreview] = useState<WebMediaTikTokPreview | null>(null)
  const [sourceIn, setSourceIn] = useState(0)
  const [sourceOut, setSourceOut] = useState(0)
  const [playhead, setPlayhead] = useState(0)
  const [filmstripView, setFilmstripView] = useState<readonly [number, number]>()
  const [mode, setMode] = useState<WebMediaImportMode>('video_audio')
  const [resolution, setResolution] = useState<WebMediaResolution>('source')
  const [saveCharacter, setSaveCharacter] = useState(false)
  const [characterName, setCharacterName] = useState('')
  const [useClipVoice, setUseClipVoice] = useState(false)
  const [inspecting, setInspecting] = useState<'link' | 'file' | null>(null)
  const [importing, setImporting] = useState(false)
  const [error, setError] = useState('')
  const [previewError, setPreviewError] = useState('')
  const [previewMessage, setPreviewMessage] = useState('')
  const [playingSelection, setPlayingSelection] = useState(false)
  const availableModes = useMemo(() => inspection ? supportedModes(inspection, kind) : [], [inspection, kind])
  const duration = inspection?.duration || 0
  const minimumRange = Math.min(0.05, duration)
  const inPercent = duration > 0 ? Math.min(100, Math.max(0, sourceIn / duration * 100)) : 0
  const outPercent = duration > 0 ? Math.min(100, Math.max(0, sourceOut / duration * 100)) : 0
  const selectedMode = availableModes.some(option => option.value === mode)
    ? mode
    : availableModes[0]?.value
  const isVideoPreview = Boolean(inspection?.has_video && selectedMode !== 'audio_only')
  const saveAsCharacter = isVideoPreview && saveCharacter
  const characterDurationValid = sourceOut - sourceIn + 1e-9 >= MIN_CHARACTER_RANGE
  const characterReady = !saveAsCharacter || (characterName.trim() && characterDurationValid)
  const resolutionOptions = inspection?.video_resolutions || []
  const splitAudioPreview = Boolean(
    inspection?.has_audio
    && inspection.audio_preview_url
    && inspection.preview_has_audio === false
    && selectedMode === 'video_audio',
  )
  const previewSource = selectedMode === 'audio_only'
    ? inspection?.audio_preview_url || inspection?.preview_url
    : inspection?.preview_url
  const rangeValid = Boolean(inspection
    && Number.isFinite(sourceIn)
    && Number.isFinite(sourceOut)
    && sourceIn >= 0
    && sourceOut - sourceIn + 1e-9 >= minimumRange
    && sourceOut <= duration)

  const releaseSession = useCallback(() => {
    const activeSession = sessionId.current
    sessionId.current = null
    if (activeSession) void releaseWebMediaInspection(activeSession).catch(() => undefined)
  }, [])

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      inspectSequence.current += 1
      inspectAbort.current?.abort()
      inspectAbort.current = null
      releaseSession()
    }
  }, [releaseSession])

  useEffect(() => {
    const viewport = window.visualViewport
    const overlay = dialogRef.current
    if (!viewport || !overlay) return
    const fitViewport = () => {
      overlay.style.top = viewport.offsetTop + 'px'
      overlay.style.height = viewport.height + 'px'
    }
    fitViewport()
    viewport.addEventListener('resize', fitViewport)
    viewport.addEventListener('scroll', fitViewport)
    return () => {
      viewport.removeEventListener('resize', fitViewport)
      viewport.removeEventListener('scroll', fitViewport)
    }
  }, [dialogRef])

  function cancelInspection() {
    inspectSequence.current += 1
    inspectAbort.current?.abort()
    inspectAbort.current = null
    setInspecting(null)
    setError(inspecting === 'file' ? 'File upload cancelled.' : 'Inspection cancelled. You can change the link and try again.')
  }

  function closeDialog() {
    if (importing) return
    inspectSequence.current += 1
    inspectAbort.current?.abort()
    inspectAbort.current = null
    setInspecting(null)
    releaseSession()
    pausePreview()
    setInspection(null)
    setTikTokPreview(null)
    setSourceIn(0)
    setSourceOut(0)
    setPlayhead(0)
    setFilmstripView(undefined)
    setError('')
    setPreviewError('')
    setPreviewMessage('')
    onClose()
  }

  function updateUrl(value: string) {
    inspectSequence.current += 1
    inspectAbort.current?.abort()
    inspectAbort.current = null
    releaseSession()
    pausePreview()
    setInspecting(null)
    setInspection(null)
    setTikTokPreview(null)
    setSourceIn(0)
    setSourceOut(0)
    setPlayhead(0)
    setFilmstripView(undefined)
    setError('')
    setPreviewError('')
    setPreviewMessage('')
    setResolution('source')
    setSaveCharacter(false)
    setCharacterName('')
    setUseClipVoice(false)
    setUrl(value)
  }

  function inspect() {
    const submittedUrl = url.trim()
    if (!submittedUrl) {
      setError('Paste a media link to inspect it.')
      return
    }
    try {
      const parsed = new URL(submittedUrl)
      if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error()
    } catch {
      setError('Enter a valid http or https link.')
      return
    }
    void prepareInspection(submittedUrl)
  }

  async function prepareInspection(source: string | File) {
    inspectAbort.current?.abort()
    releaseSession()
    pausePreview()
    const sequence = ++inspectSequence.current
    const controller = new AbortController()
    inspectAbort.current = controller
    const isLink = typeof source === 'string'
    setInspecting(isLink ? 'link' : 'file')
    setInspection(null)
    setFilmstripView(undefined)
    if (isLink) setTikTokPreview(null)
    setError('')
    setPreviewError('')
    setPreviewMessage('')
    try {
      const result = isLink
        ? await inspectWebMedia(source, controller.signal)
        : await inspectUploadedWebMedia(source, controller.signal)
      if (controller.signal.aborted || sequence !== inspectSequence.current) {
        if ('id' in result) void releaseWebMediaInspection(result.id).catch(() => undefined)
        return
      }
      if ('code' in result) {
        setTikTokPreview(result)
        return
      }
      if (!Number.isFinite(result.duration) || result.duration <= 0) {
        void releaseWebMediaInspection(result.id).catch(() => undefined)
        throw new Error('This source did not provide a usable media duration.')
      }
      const defaultMode = supportedModes(result, kind)[0]
      if (!defaultMode) {
        void releaseWebMediaInspection(result.id).catch(() => undefined)
        throw new Error(kind === 'audio' ? 'This source has no audio track.' : 'This source has no video track.')
      }
      sessionId.current = result.id
      setTikTokPreview(null)
      setInspection(result)
      const requestedStart = Number.isFinite(result.start_time) ? result.start_time : 0
      const nextIn = Math.max(0, Math.min(requestedStart, Math.max(0, result.duration - Math.min(0.05, result.duration))))
      setSourceIn(nextIn)
      setSourceOut(Math.min(result.duration, nextIn + DEFAULT_RANGE))
      setPlayhead(nextIn)
      setMode(defaultMode.value)
      setResolution('source')
      setPreviewMessage(`${PROVIDERS[result.provider]} · ${result.title}`)
    } catch (reason) {
      if (!controller.signal.aborted && sequence === inspectSequence.current) {
        setError(reason instanceof Error ? reason.message : 'Could not prepare this media preview.')
      }
    } finally {
      if (sequence === inspectSequence.current) {
        inspectAbort.current = null
        setInspecting(null)
      }
    }
  }

  function seekPreview(time: number) {
    const safeTime = Math.max(0, Math.min(time, duration))
    setPlayhead(safeTime)
    for (const element of [mediaElement.current, splitAudioElement.current]) {
      if (element && Number.isFinite(element.duration)) element.currentTime = Math.min(safeTime, element.duration)
    }
  }

  function loadPreviewPosition(element: HTMLMediaElement) {
    if (Number.isFinite(element.duration)) element.currentTime = Math.min(playhead, element.duration)
  }

  function pausePreview() {
    previewSelection.current = false
    setPlayingSelection(false)
    mediaElement.current?.pause()
    splitAudioElement.current?.pause()
  }

  function jumpToLinkTimestamp() {
    const requested = inspection?.start_time ?? 0
    if (filmstripView && (requested < filmstripView[0] || requested > filmstripView[1])) setFilmstripView(undefined)
    seekPreview(requested)
    setPreviewMessage(`Preview position · ${formatSeconds(requested)}`)
  }

  function makeQuickRange(seconds: number) {
    if (!duration) return
    const element = mediaElement.current
    const fallbackPosition = isVideoPreview ? playhead : sourceIn
    const position = element && element.readyState > 0 ? element.currentTime : fallbackPosition
    const length = Math.min(seconds, duration)
    const nextIn = Math.max(0, Math.min(position, duration - length))
    pausePreview()
    setSourceIn(nextIn)
    setSourceOut(Math.min(duration, nextIn + length))
    if (filmstripView && (nextIn < filmstripView[0] || nextIn + length > filmstripView[1])) setFilmstripView(undefined)
    seekPreview(nextIn)
  }

  function selectFullClip() {
    pausePreview()
    setSourceIn(0)
    setSourceOut(duration)
    setFilmstripView(undefined)
    seekPreview(0)
  }

  function changeTrimEdge(edge: 'in' | 'out', time: number) {
    if (edge === 'in') setSourceIn(time)
    else setSourceOut(time)
    if (isVideoPreview && Number.isFinite(time)) {
      pausePreview()
      seekPreview(time)
    }
  }

  function changeExactTime(edge: 'in' | 'out', time: number) {
    setFilmstripView(undefined)
    changeTrimEdge(edge, time)
  }

  async function previewSelectedRange() {
    if (!rangeValid || !mediaElement.current) return
    if (previewSelection.current) {
      pausePreview()
      setPreviewMessage('Selection preview paused.')
      return
    }
    previewSelection.current = true
    setPlayingSelection(true)
    setPreviewError('')
    seekPreview(sourceIn)
    try {
      await Promise.all([
        mediaElement.current.play(),
        ...(splitAudioPreview && splitAudioElement.current ? [splitAudioElement.current.play()] : []),
      ])
      if (previewSelection.current) setPreviewMessage(`Playing selection · ${formatSeconds(sourceIn)} to ${formatSeconds(sourceOut)}`)
    } catch {
      if (!previewSelection.current) return
      pausePreview()
      setPreviewError('The preview could not start. Check that the preview link is still available.')
    }
  }

  function updatePlayhead(event: React.SyntheticEvent<HTMLMediaElement>) {
    const time = event.currentTarget.currentTime
    if (!previewSelection.current || time < sourceOut) {
      setPlayhead(Math.min(time, duration))
      return
    }
    pausePreview()
    seekPreview(sourceOut)
    setPreviewMessage('Selection preview finished.')
  }

  function setRangeFromPointer(event: React.PointerEvent<HTMLButtonElement>, edge: 'in' | 'out') {
    const track = rangeTrack.current
    if (!track || !duration) return
    const bounds = track.getBoundingClientRect()
    const ratio = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width))
    const time = ratio * duration
    if (edge === 'in') setSourceIn(Math.max(0, Math.min(time, sourceOut - minimumRange)))
    else setSourceOut(Math.min(duration, Math.max(time, sourceIn + minimumRange)))
  }

  function moveRangeByKeyboard(event: React.KeyboardEvent<HTMLButtonElement>, edge: 'in' | 'out') {
    const amount = event.shiftKey ? 1 : 0.1
    let next: number | null = null
    if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') next = (edge === 'in' ? sourceIn : sourceOut) - amount
    if (event.key === 'ArrowRight' || event.key === 'ArrowUp') next = (edge === 'in' ? sourceIn : sourceOut) + amount
    if (event.key === 'Home') next = edge === 'in' ? 0 : sourceIn + minimumRange
    if (event.key === 'End') next = edge === 'in' ? sourceOut - minimumRange : duration
    if (next == null) return
    event.preventDefault()
    if (edge === 'in') setSourceIn(Math.max(0, Math.min(next, sourceOut - minimumRange)))
    else setSourceOut(Math.min(duration, Math.max(next, sourceIn + minimumRange)))
  }

  async function saveSelection(selectedAction: WebMediaAction) {
    if (!inspection || !rangeValid || !selectedMode || !workspace || !characterReady || importing) return
    setImporting(true)
    setError('')
    try {
      const asset = await importWebMedia(inspection.id, {
        workspace,
        start_time: sourceIn,
        end_time: sourceOut,
        mode: selectedMode,
        ...(selectedMode !== 'audio_only' && resolution !== 'source' ? { resolution } : {}),
      })
      if (!mounted.current) return
      void useStore.getState().refreshOutputs()
      let character: SavedOmniCharacter | undefined
      if (saveAsCharacter) {
        try {
          character = await saveWebMediaCharacter(inspection.id, {
            clip_id: asset.id,
            name: characterName.trim(),
            use_video_voice: selectedMode === 'video_audio' && useClipVoice,
          })
          window.dispatchEvent(new Event('maestro-characters-changed'))
        } catch (reason) {
          const message = reason instanceof Error ? reason.message : 'Try saving the character again.'
          throw new Error(`The clip was imported. Character save failed. ${message}`)
        }
      }
      if (!mounted.current) return
      if (character && selectedAction.applyCharacter) {
        if (await selectedAction.applyCharacter(character) === false) {
          throw new Error(`${character.name} was saved to Characters. Check the available reference slots, then add it from Characters.`)
        }
      } else if (await selectedAction.apply(asset) === false) {
        throw new Error(`The clip was saved to ${workspace}, but could not be added to ${destination || 'the selected input'}.`)
      }
      releaseSession()
      pausePreview()
      onClose()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not import this media selection.')
    } finally {
      setImporting(false)
    }
  }

  const canImport = Boolean(inspection && rangeValid && selectedMode && workspace && characterReady && !importing)
  const zoomPadding = Math.max(0.5, (sourceOut - sourceIn) * 0.25)
  const zoomedSelection = [Math.max(0, sourceIn - zoomPadding), Math.min(duration, sourceOut + zoomPadding)] as const
  const canZoom = rangeValid && (zoomedSelection[0] > 0 || zoomedSelection[1] < duration)
  function toggleFilmstripZoom() {
    if (filmstripView) {
      setFilmstripView(undefined)
    } else if (canZoom) {
      setFilmstripView(zoomedSelection)
      if (playhead < zoomedSelection[0] || playhead > zoomedSelection[1]) {
        pausePreview()
        seekPreview(sourceIn)
      }
    }
  }
  const quickRanges = (
    <div className="flex flex-wrap gap-1.5">
      <button type="button" onClick={() => makeQuickRange(3)} disabled={!duration || importing}
        className={rangeButtonClass}>3s from playhead</button>
      <button type="button" onClick={() => makeQuickRange(5)} disabled={!duration || importing}
        className={rangeButtonClass}>5s from playhead</button>
      <button type="button" onClick={selectFullClip} disabled={!duration || importing}
        className={rangeButtonClass}>Full clip</button>
    </div>
  )
  const exactTimes = (
    <div className="grid gap-2 sm:grid-cols-2">
      <label className="space-y-1 text-[10px] font-medium text-text-secondary">In · seconds
        <input aria-label="Selection in seconds" type="number" min="0" max={sourceOut - minimumRange} step="0.001" value={sourceIn}
          onChange={event => changeExactTime('in', Number(event.target.value))} disabled={importing}
          className="h-10 w-full rounded-lg border border-border bg-bg-secondary px-3 text-base text-text-primary outline-none focus:border-accent-blue/60 disabled:opacity-50 sm:text-[13px]" />
      </label>
      <label className="space-y-1 text-[10px] font-medium text-text-secondary">Out · seconds
        <input aria-label="Selection out seconds" type="number" min={sourceIn + minimumRange} max={duration} step="0.001" value={sourceOut}
          onChange={event => changeExactTime('out', Number(event.target.value))} disabled={importing}
          className="h-10 w-full rounded-lg border border-border bg-bg-secondary px-3 text-base text-text-primary outline-none focus:border-accent-blue/60 disabled:opacity-50 sm:text-[13px]" />
      </label>
    </div>
  )
  return createPortal(
    <div
      ref={dialogRef}
      className="fixed inset-0 z-[260] flex h-[100dvh] items-center justify-center overflow-y-auto bg-black/70 p-2 backdrop-blur-sm sm:p-4"
      style={{ paddingTop: 'max(0.5rem, env(safe-area-inset-top))', paddingBottom: 'max(0.5rem, env(safe-area-inset-bottom))' }}
      onMouseDown={event => { if (event.target === event.currentTarget && !importing) closeDialog() }}
      onPointerDown={event => event.stopPropagation()}
      onClick={event => event.stopPropagation()}
      onKeyDown={event => event.stopPropagation()}
    >
      <section
        role="dialog"
        aria-modal="true"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-description`}
        className="flex max-h-full w-full max-w-[860px] flex-col overflow-hidden rounded-2xl border border-border bg-bg-secondary shadow-2xl"
      >
        <header className="flex shrink-0 items-center justify-between gap-3 border-b border-border px-4 py-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-3">
            <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-accent-blue/10 text-accent-blue"><Link2 size={17} /></span>
            <div className="min-w-0">
              <h2 id={`${id}-title`} className="text-sm font-semibold text-text-primary">Import from URL</h2>
              <p id={`${id}-description`} className="text-[10px] text-text-muted">{destination ? `Choose the clip to use for ${destination}.` : 'Preview a media link and trim the portion to import.'}</p>
            </div>
          </div>
          <button type="button" onClick={closeDialog} disabled={importing} aria-label="Close URL import"
            className="grid h-10 w-10 shrink-0 place-items-center rounded-lg text-text-muted hover:bg-bg-hover hover:text-text-primary disabled:opacity-40"><X size={17} /></button>
        </header>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain p-3 sm:p-5">
          <form className="flex flex-col gap-2 sm:flex-row" onSubmit={event => { event.preventDefault(); inspect() }}>
            <label htmlFor={`${id}-url`} className="sr-only">Media URL</label>
            <input
              id={`${id}-url`}
              type="url"
              value={url}
              onChange={event => updateUrl(event.target.value)}
              disabled={importing}
              autoComplete="url"
              placeholder="Paste a media link"
              className="min-h-11 w-full min-w-0 rounded-xl border border-border bg-bg-tertiary px-3 text-base text-text-primary outline-none placeholder:text-text-muted focus:border-accent-blue/60 disabled:opacity-50 sm:w-auto sm:flex-1 sm:text-[13px]"
            />
            {inspecting ? (
              <button type="button" onClick={cancelInspection}
                className="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-xl border border-border px-4 text-xs font-semibold text-text-secondary hover:bg-bg-hover">
                <X size={14} /> {inspecting === 'file' ? 'Cancel upload' : 'Cancel inspection'}
              </button>
            ) : (
              <button type="submit" disabled={importing || !url.trim()}
                className="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-xl bg-cta px-5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40">
                <Link2 size={14} /> Inspect
              </button>
            )}
          </form>

          {!inspection && !tiktokPreview && !inspecting && <p className="text-[10px] text-text-muted">Direct audio and video, YouTube, X, Vimeo, and Instagram Reels.</p>}

          {inspecting && <p role="status" className="flex items-center gap-2 text-[11px] text-text-muted">
            <Loader2 size={13} className="animate-spin text-accent-blue" />
            {inspecting === 'file' ? 'Preparing the uploaded file…' : 'Inspecting the link… You can cancel while this runs.'}
          </p>}

          {tiktokPreview && (
            <section aria-label="TikTok preview" className="space-y-3 rounded-xl border border-border bg-bg-tertiary p-3 sm:p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <h3 className="text-[13px] font-semibold text-text-primary">TikTok preview</h3>
                  <p className="mt-1 truncate text-[11px] text-text-secondary" title={tiktokPreview.title}>{tiktokPreview.title}</p>
                </div>
                <a href={tiktokPreview.post_url} target="_blank" rel="noopener noreferrer"
                  className="inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-lg px-2.5 text-[11px] font-semibold text-text-secondary hover:bg-bg-hover hover:text-text-primary">
                  Open on TikTok <ExternalLink size={12} aria-hidden="true" />
                </a>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="min-w-[12rem] flex-1 text-[11px] text-text-secondary">
                  If TikTok offers Save video, choose the saved file to trim and import it here.
                </p>
                <button type="button" onClick={() => fileInput.current?.click()} disabled={Boolean(inspecting)}
                  className="inline-flex min-h-10 shrink-0 items-center gap-2 rounded-lg bg-cta px-3 text-xs font-semibold text-white hover:brightness-105 disabled:opacity-50">
                  <Upload size={14} aria-hidden="true" /> Upload saved file
                </button>
                <input ref={fileInput} type="file" hidden accept={kind === 'video' ? 'video/*' : 'video/*,audio/*'}
                  aria-label="Upload saved media file" onChange={event => {
                    const file = event.currentTarget.files?.[0]
                    event.currentTarget.value = ''
                    if (file && !inspecting) void prepareInspection(file)
                  }} />
              </div>
              {inspecting !== 'file' && <div className="overflow-hidden rounded-lg border border-border bg-black">
                <iframe
                  title="TikTok video preview"
                  src={'https://www.tiktok.com/player/v1/' + tiktokPreview.post_id + '?autoplay=0&rel=0'}
                  allow="autoplay; encrypted-media; fullscreen; picture-in-picture"
                  allowFullScreen
                  sandbox="allow-scripts allow-same-origin allow-popups allow-popups-to-escape-sandbox"
                  referrerPolicy="strict-origin-when-cross-origin"
                  tabIndex={0}
                  className="mx-auto block h-[clamp(14rem,44dvh,26rem)] w-full max-w-sm border-0"
                />
              </div>}
            </section>
          )}

          {inspection && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-border bg-bg-tertiary p-3">
                <div className="min-w-0 flex-1">
                  <h3 className="truncate text-[13px] font-semibold text-text-primary" title={inspection.title}>{inspection.title}</h3>
                  <p className="mt-1 text-[10px] text-text-muted">
                    {PROVIDERS[inspection.provider] || inspection.provider} · {formatSeconds(duration)} · {inspection.has_video ? 'Video' : 'Audio'}{inspection.has_video && inspection.has_audio ? ' + audio' : ''}
                  </p>
                </div>
                {inspection.provider !== 'upload' && <div className="flex shrink-0 gap-1.5">
                  <button type="button" onClick={jumpToLinkTimestamp} title="Jump to the timestamp in the pasted URL"
                  className="min-h-9 rounded-lg border border-border bg-bg-secondary px-2.5 text-[10px] font-medium text-text-secondary hover:bg-bg-hover">Jump to link time · {formatSeconds(inspection.start_time)}</button>
                </div>}
              </div>

              <div className="overflow-hidden rounded-xl border border-border bg-black">
                <div className="flex min-h-[150px] max-h-[44dvh] items-center justify-center p-2 sm:min-h-[240px] sm:p-3">
                  {isVideoPreview && inspection.preview_url ? (
                    <video
                      ref={element => { videoElement.current = element; mediaElement.current = element }}
                      src={inspection.preview_url}
                      controls
                      playsInline
                      preload="metadata"
                      muted={selectedMode === 'video_only'}
                      aria-label="Source video preview"
                      onLoadedMetadata={event => loadPreviewPosition(event.currentTarget)}
                      onTimeUpdate={updatePlayhead}
                      onPlay={() => {
                        if (!splitAudioPreview || !splitAudioElement.current) return
                        splitAudioElement.current.currentTime = videoElement.current?.currentTime || 0
                        void splitAudioElement.current.play().catch(() => setPreviewError('The separate audio preview could not start.'))
                      }}
                      onPause={pausePreview}
                      onSeeking={() => { if (splitAudioElement.current && videoElement.current) splitAudioElement.current.currentTime = videoElement.current.currentTime }}
                      onError={() => setPreviewError('The supplied video preview could not be loaded.')}
                      className="max-h-[42dvh] w-full object-contain"
                    />
                  ) : inspection.has_audio && previewSource ? (
                    <audio
                      ref={element => { mediaElement.current = element }}
                      src={previewSource}
                      controls
                      preload="metadata"
                      onLoadedMetadata={event => loadPreviewPosition(event.currentTarget)}
                      onTimeUpdate={updatePlayhead}
                      onPause={pausePreview}
                      onError={() => setPreviewError('The supplied audio preview could not be loaded.')}
                      className="my-10 w-full max-w-xl"
                    />
                  ) : (
                    <div className="flex flex-col items-center gap-2 py-12 text-center text-text-muted">
                      {inspection.has_video ? <Film size={26} /> : <Music2 size={26} />}
                      <p className="text-[11px]">No preview is available for this link.</p>
                    </div>
                  )}
                  {splitAudioPreview && <audio ref={element => { splitAudioElement.current = element }} src={inspection.audio_preview_url || undefined} preload="metadata" onLoadedMetadata={event => loadPreviewPosition(event.currentTarget)} className="sr-only" />}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 px-3 py-2">
                  <p aria-live="polite" className="min-w-0 flex-1 truncate text-[10px] text-white/65">{previewError || previewMessage}</p>
                  <button type="button" onClick={() => void previewSelectedRange()} disabled={!rangeValid || importing}
                    className="inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-lg bg-white/10 px-3 text-[10px] font-semibold text-white hover:bg-white/20 disabled:cursor-not-allowed disabled:opacity-40">
                    {playingSelection ? <><Pause size={12} /> Pause selection</> : <><Play size={12} /> Preview selection</>}
                  </button>
                </div>
              </div>

              <div className="rounded-xl border border-border bg-bg-tertiary p-3 sm:p-4">
                <div className="flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <h3 className="text-[12px] font-semibold text-text-primary">Selection</h3>
                    {isVideoPreview && <p className="mt-0.5 text-[10px] text-text-muted">3–5 seconds is preferred for character references.</p>}
                  </div>
                  {!isVideoPreview && quickRanges}
                </div>

                <div className="mt-4 space-y-3">
                  {isVideoPreview ? (
                    <VideoTrimFilmstrip videoUrl={inspection.preview_url ?? undefined} duration={duration}
                      startTime={sourceIn} endTime={sourceOut} minimumRange={minimumRange} disabled={importing}
                      visibleRange={filmstripView} playhead={playhead}
                      onStartChange={time => changeTrimEdge('in', time)} onEndChange={time => changeTrimEdge('out', time)}
                      onPlayheadChange={time => { pausePreview(); seekPreview(time) }} />
                  ) : <div ref={rangeTrack} className="relative mx-2 h-11 touch-none" aria-label="Selection range">
                    <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-border" />
                    <div className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-accent-blue" style={{ left: `${inPercent}%`, width: `${Math.max(0, outPercent - inPercent)}%` }} />
                    {([
                      { edge: 'in' as const, value: sourceIn, maximum: Math.max(0, sourceOut - minimumRange), label: 'Selection in point' },
                      { edge: 'out' as const, value: sourceOut, maximum: duration, label: 'Selection out point' },
                    ]).map(handle => (
                      <button
                        key={handle.edge}
                        type="button"
                        role="slider"
                        aria-label={handle.label}
                        aria-orientation="horizontal"
                        aria-valuemin={handle.edge === 'in' ? 0 : Math.min(duration, sourceIn + minimumRange)}
                        aria-valuemax={handle.edge === 'in' ? handle.maximum : duration}
                        aria-valuenow={handle.value}
                        aria-valuetext={formatSeconds(handle.value)}
                        disabled={!duration || importing}
                        onPointerDown={event => {
                          event.preventDefault()
                          event.currentTarget.setPointerCapture(event.pointerId)
                          setRangeFromPointer(event, handle.edge)
                        }}
                        onPointerMove={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) setRangeFromPointer(event, handle.edge) }}
                        onPointerUp={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId) }}
                        onPointerCancel={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId) }}
                        onKeyDown={event => moveRangeByKeyboard(event, handle.edge)}
                        style={{ left: `${duration > 0 ? handle.value / duration * 100 : 0}%` }}
                        className="absolute top-1/2 grid h-8 w-8 -translate-x-1/2 -translate-y-1/2 touch-none place-items-center rounded-full border-2 border-bg-primary bg-text-primary shadow-md outline-none focus-visible:ring-2 focus-visible:ring-accent-blue disabled:opacity-40"
                      ><span className="h-2 w-2 rounded-full bg-accent-blue" /></button>
                    ))}
                  </div>}

                  {isVideoPreview ? (
                    <div className="space-y-1">
                      {quickRanges}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-[10px] text-text-muted">Scrub the filmstrip. Drag the handles to trim.</p>
                        <button type="button" className={rangeButtonClass}
                          disabled={importing || (!filmstripView && !canZoom)} onClick={toggleFilmstripZoom}>
                          {filmstripView ? 'Show full timeline' : 'Zoom to selection'}
                        </button>
                      </div>
                      <details>
                        <summary className="w-fit cursor-pointer py-2 text-[11px] font-medium text-text-secondary hover:text-text-primary">Exact times</summary>
                        {exactTimes}
                      </details>
                    </div>
                  ) : exactTimes}
                  {!rangeValid && <p role="alert" className="text-[10px] text-red-300">Choose an in and out time inside the source, with at least 0.05 seconds selected (or the full source if it is shorter).</p>}
                </div>
              </div>

              <fieldset className="rounded-xl border border-border bg-bg-tertiary p-3 sm:p-4" disabled={importing}>
                <legend className="px-1 text-[12px] font-semibold text-text-primary">Import mode</legend>
                <div className="grid gap-2 sm:grid-cols-3">
                  {availableModes.map(option => (
                    <button key={option.value} type="button" role="radio" aria-checked={selectedMode === option.value}
                      onClick={() => { if (option.value !== selectedMode) { pausePreview(); setMode(option.value) } }}
                      className={`flex min-h-12 items-center gap-2 rounded-lg border px-3 text-left transition-colors ${selectedMode === option.value ? 'border-accent-blue/60 bg-accent-blue/10 text-accent-blue' : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover'}`}>
                      <span className={`grid h-5 w-5 shrink-0 place-items-center rounded-full border ${selectedMode === option.value ? 'border-accent-blue bg-accent-blue text-white' : 'border-border'}`}>{selectedMode === option.value && <Check size={12} />}</span>
                      <span className="min-w-0"><span className="block text-[11px] font-semibold">{option.label}</span><span className="block text-[9px] text-text-muted">{option.detail}</span></span>
                    </button>
                  ))}
                </div>
                {selectedMode === 'video_audio' && inspection.preview_has_audio === false && !inspection.audio_preview_url && (
                  <p className="mt-2 text-[10px] text-text-muted">The source audio will be imported, though this preview may be silent.</p>
                )}
              </fieldset>

              {isVideoPreview && (
                <div className="space-y-3 rounded-xl border border-border bg-bg-tertiary p-3 sm:p-4">
                  {resolutionOptions.length > 0 && (
                    <label className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-semibold text-text-primary">
                      Save resolution
                      <select value={resolution} onChange={event => setResolution(event.target.value as WebMediaResolution)}
                        disabled={importing || resolutionOptions.length === 1}
                        className="min-h-10 max-w-full rounded-lg border border-border bg-bg-secondary px-2.5 text-base text-text-primary outline-none focus:border-accent-blue/60 disabled:opacity-60 sm:text-xs">
                        {resolutionOptions.map(option => (
                          <option key={option.id} value={option.id}>
                            {option.id === 'source' ? 'Source' : option.id} · {option.width} × {option.height}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  <label className="flex min-h-9 cursor-pointer items-center gap-2 text-[12px] font-medium text-text-primary">
                    <input type="checkbox" checked={saveCharacter} onChange={event => setSaveCharacter(event.target.checked)}
                      disabled={importing} className="size-4 shrink-0 accent-accent-blue" />
                    Save as a character reference
                  </label>
                  {saveCharacter && (
                    <div className="space-y-2">
                      <label className="block space-y-1 text-[11px] font-medium text-text-secondary">
                        Character name
                        <input type="text" value={characterName} onChange={event => setCharacterName(event.target.value)}
                          maxLength={120} placeholder="Name this character" disabled={importing} required
                          className="h-10 w-full rounded-lg border border-border bg-bg-secondary px-3 text-base text-text-primary outline-none focus:border-accent-blue/60 sm:text-[13px]" />
                      </label>
                      {!characterDurationValid && <p role="alert" className="text-[10px] text-red-300">Choose at least 2 seconds to save a character reference.</p>}
                      {selectedMode === 'video_audio' && <label className="flex min-h-8 cursor-pointer items-center gap-2 text-[11px] text-text-secondary">
                        <input type="checkbox" checked={useClipVoice} onChange={event => setUseClipVoice(event.target.checked)}
                          disabled={importing} className="size-4 shrink-0 accent-accent-blue" />
                        Save clip audio as the character’s voice
                      </label>}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {error && <p role="alert" className="rounded-lg border border-red-500/25 bg-red-500/10 px-3 py-2 text-[11px] text-red-200">{error}</p>}
        </div>

        <footer className="flex shrink-0 flex-col-reverse gap-2 border-t border-border p-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <p className="text-center text-[10px] text-text-muted sm:text-left">Save to {workspace} workspace</p>
          <div className={`grid grid-cols-2 gap-2 sm:flex ${secondaryAction ? 'w-full sm:w-auto' : ''}`}>
            <button type="button" onClick={closeDialog} disabled={importing}
              className="min-h-10 rounded-lg border border-border px-3 text-[11px] font-medium text-text-secondary hover:bg-bg-hover disabled:opacity-40">Cancel</button>
            <button type="button" onClick={() => void saveSelection(action)} disabled={!canImport}
              className={`min-h-10 rounded-lg px-3 text-xs font-semibold disabled:cursor-not-allowed disabled:opacity-40 ${secondaryAction ? 'border border-accent-blue/35 bg-accent-blue/10 text-accent-blue hover:bg-accent-blue/15' : 'bg-cta text-white'}`}>
              {importing ? <span className="inline-flex items-center gap-1.5"><Loader2 size={12} className="animate-spin" /> Importing…</span> : action.label}
            </button>
            {secondaryAction && <button type="button" onClick={() => void saveSelection(secondaryAction)} disabled={!canImport}
              className="col-span-2 min-h-10 rounded-lg bg-cta px-4 text-xs font-semibold text-white hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-40 sm:col-span-1">
              {importing ? 'Importing…' : secondaryAction.label}
            </button>}
          </div>
        </footer>
      </section>
    </div>, document.body,
  )
}
