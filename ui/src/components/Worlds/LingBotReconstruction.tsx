import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, Download, Loader2, X } from 'lucide-react'
import * as generationApi from '../../api/client'
import { MediaUrlImportButton } from '../shared/MediaUrlImportButton'

const MODEL_TYPE = 'lingbot_map2'
const SUBMISSION_KEY = 'maestro.worlds.lingbot-submission.v1'
const MAX_PHOTO_BYTES = 32 * 1024 * 1024
const MAX_VIDEO_BYTES = 500 * 1024 * 1024
const MAX_PHOTOS = 64
const NO_RECEIPT_TIMEOUT_MS = 30_000

type UploadedInput = {
  name: string
  path: string
  frameCount?: number
}

type SavedSubmission = {
  clientSubmissionId: string
  jobId?: string
  startedAt: number
}

function readSubmission(): SavedSubmission | null {
  try {
    const value = JSON.parse(window.localStorage.getItem(SUBMISSION_KEY) || 'null') as SavedSubmission | null
    return value && typeof value.clientSubmissionId === 'string'
      ? { ...value, startedAt: Number(value.startedAt) || Date.now() }
      : null
  } catch {
    return null
  }
}

function saveSubmission(value: SavedSubmission): void {
  window.localStorage.setItem(SUBMISSION_KEY, JSON.stringify(value))
}

function isTerminal(status: generationApi.ApiJobStatus['status']): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled'
}

export function LingBotReconstruction() {
  const [photos, setPhotos] = useState<UploadedInput[]>([])
  const [video, setVideo] = useState<UploadedInput | null>(null)
  const [assetName, setAssetName] = useState('')
  const [acknowledged, setAcknowledged] = useState(false)
  const [exportDepth, setExportDepth] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const [hardwareLoading, setHardwareLoading] = useState(true)
  const [hardwareMissing, setHardwareMissing] = useState<string[]>([])
  const [hardwareError, setHardwareError] = useState<string | null>(null)
  const [modelDownloaded, setModelDownloaded] = useState(false)
  const [submission, setSubmission] = useState<SavedSubmission | null>(readSubmission)
  const [status, setStatus] = useState<generationApi.ApiJobStatus | null>(null)
  const [recoveryTimedOut, setRecoveryTimedOut] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const pollLock = useRef(false)

  const checkHardware = useCallback(async () => {
    setHardwareLoading(true)
    setHardwareError(null)
    try {
      const response = await generationApi.fetchModels()
      const model = response.models.find(candidate => candidate.model_type === MODEL_TYPE)
      if (!model) throw new Error('LingBot-Map 2 is not registered in this Maestro session.')
      setHardwareMissing(model.hardware_requirements_unmet || [])
      setModelDownloaded(model.is_downloaded === true)
    } catch (reason) {
      setHardwareError(reason instanceof Error ? reason.message : 'Could not verify LingBot hardware requirements.')
    } finally {
      setHardwareLoading(false)
    }
  }, [])

  useEffect(() => { void checkHardware() }, [checkHardware])

  useEffect(() => {
    if (!submission) return
    let active = true
    let terminal = false
    let noReceiptTimedOut = false
    const poll = async () => {
      if (pollLock.current || terminal || noReceiptTimedOut) return
      if (!submission.jobId && Date.now() - submission.startedAt >= NO_RECEIPT_TIMEOUT_MS) {
        noReceiptTimedOut = true
        setRecoveryTimedOut(true)
        return
      }
      pollLock.current = true
      try {
        const latest = submission.jobId
          ? await generationApi.fetchJobStatus(submission.jobId)
          : await generationApi.fetchJobBySubmission(submission.clientSubmissionId)
        if (!active || !latest) return
        setStatus(latest)
        terminal = isTerminal(latest.status)
        if (latest.job_id !== submission.jobId) {
          const updated = { ...submission, jobId: latest.job_id }
          saveSubmission(updated)
          setSubmission(updated)
        }
      } catch (reason) {
        if (active) setError(reason instanceof Error ? reason.message : 'Could not read the reconstruction job status.')
      } finally {
        pollLock.current = false
      }
    }
    void poll()
    const timer = window.setInterval(() => { void poll() }, 2500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [submission])

  const jobActive = Boolean(submission && (!status || !isTerminal(status.status)) && !recoveryTimedOut)
  const busy = uploading || submitting || cancelling || jobActive
  const hasUnresolvedSubmission = Boolean(submission && (!status || !isTerminal(status.status)))
  const canSubmit = acknowledged && !hardwareLoading && !hardwareError && hardwareMissing.length === 0
    && modelDownloaded
    && !busy && !hasUnresolvedSubmission && (photos.length >= 8 || Boolean(video))

  const addPhotos = async (files: File[]) => {
    if (!files.length) return
    if (photos.length + files.length > MAX_PHOTOS) {
      setError(`Choose at most ${MAX_PHOTOS} ordered photos.`)
      return
    }
    const oversized = files.find(file => file.size <= 0 || file.size > MAX_PHOTO_BYTES)
    if (oversized) {
      setError('Each photo must be smaller than 32 MiB.')
      return
    }
    setUploading(true)
    setError(null)
    try {
      const uploaded = await Promise.all(files.map(async file => {
        const result = await generationApi.uploadImage(file)
        return { name: file.name, path: result.path }
      }))
      setPhotos(current => [...current, ...uploaded])
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not upload the selected photos.')
    } finally {
      setUploading(false)
    }
  }

  const addVideo = async (file?: File) => {
    if (!file) return
    if (file.size <= 0 || file.size > MAX_VIDEO_BYTES) {
      setError('The reference video must be smaller than 500 MiB.')
      return
    }
    setUploading(true)
    setError(null)
    try {
      const result = await generationApi.uploadImage(file)
      if (result.frame_count && result.frame_count < 8) {
        throw new Error('The reference video must contain at least eight frames.')
      }
      setVideo({ name: file.name, path: result.path, frameCount: result.frame_count })
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not upload the reference video.')
    } finally {
      setUploading(false)
    }
  }

  const movePhoto = (index: number, offset: -1 | 1) => {
    setPhotos(current => {
      const target = index + offset
      if (target < 0 || target >= current.length) return current
      const next = [...current]
      ;[next[index], next[target]] = [next[target], next[index]]
      return next
    })
  }

  const startReconstruction = async () => {
    if (!canSubmit) return
    const clientSubmissionId = window.crypto?.randomUUID?.()
      || `${Date.now()}-${Math.random().toString(16).slice(2)}`
    const next: SavedSubmission = { clientSubmissionId, startedAt: Date.now() }
    saveSubmission(next)
    setSubmission(next)
    setStatus(null)
    setRecoveryTimedOut(false)
    setError(null)
    setSubmitting(true)
    try {
      const videoPromptType = `${photos.length ? 'I' : ''}${video ? 'V' : ''}`
      const response = await generationApi.submitGeneration({
        model_type: MODEL_TYPE,
        prompt: assetName.trim() || 'LingBot-Map 2 scene reconstruction',
        generation_mode: 'image',
        image_mode: 1,
        resolution: '1024x1024',
        num_inference_steps: 4,
        guidance_scale: 1,
        video_length: 1,
        repeat_generation: 1,
        seed: -1,
        negative_prompt: '',
        settings_version: 2.52,
        video_prompt_type: videoPromptType,
        image_refs: photos.map(photo => photo.path),
        ...(video ? { video_guide: video.path } : {}),
        custom_settings: {
          acknowledge_lingbot_noncommercial: true,
          max_frames: 32,
          max_points: 1_000_000,
          confidence: 1.5,
          export_depth: exportDepth ? 1 : 0,
        },
        _client_submission_id: clientSubmissionId,
      })
      const updated = { ...next, jobId: response.job_id }
      saveSubmission(updated)
      setSubmission(updated)
    } catch (reason) {
      // Keep the saved submission ID and reconcile by GET. Never repeat POST
      // after an ambiguous response, which could start a duplicate render.
      if (reason instanceof generationApi.GenerationSubmissionError
        && reason.status >= 400 && reason.status < 500) {
        window.localStorage.removeItem(SUBMISSION_KEY)
        setSubmission(null)
        setStatus(null)
        setRecoveryTimedOut(false)
        setError(reason.message)
      } else {
        setError(reason instanceof Error ? reason.message : 'Submission status is unknown; checking the saved request ID.')
      }
    } finally {
      setSubmitting(false)
    }
  }

  const cancelReconstruction = async () => {
    if (!submission?.jobId || !jobActive || cancelling) return
    setCancelling(true)
    setError(null)
    try {
      await generationApi.cancelJob(submission.jobId)
      setError('Cancellation requested. Waiting for the final job status…')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not request cancellation.')
    } finally {
      setCancelling(false)
    }
  }

  const checkAgain = () => {
    if (!submission) return
    const updated = { ...submission, startedAt: Date.now() }
    saveSubmission(updated)
    setSubmission(updated)
    setStatus(null)
    setRecoveryTimedOut(false)
    setError(null)
  }

  const forgetTracking = () => {
    window.localStorage.removeItem(SUBMISSION_KEY)
    setSubmission(null)
    setStatus(null)
    setRecoveryTimedOut(false)
    setError('Tracking was cleared. If the server accepted the request, that job may still continue.')
  }

  const report = status?.reconstruction_report

  return (
    <section className="mt-5 border-t border-border pt-3" aria-labelledby="lingbot-title">
      <h3 id="lingbot-title" className="text-xs font-semibold text-text-primary">Reconstruct a scene</h3>
      <p className="mt-1 text-[10px] leading-relaxed text-text-muted">LingBot-Map 2 turns an ordered camera pass into a 3D Gaussian splat, point cloud and camera poses. Use at least eight photos or a video with eight or more frames.</p>

      <label htmlFor="lingbot-asset-name" className="mb-1.5 mt-3 block text-[10px] font-medium text-text-secondary">Scene name (optional)</label>
      <input id="lingbot-asset-name" value={assetName} onChange={event => setAssetName(event.target.value)} disabled={busy} maxLength={120} placeholder="Scene name" className="w-full rounded-md border border-border bg-bg-secondary px-2 py-1.5 text-xs text-text-primary outline-none placeholder:text-text-muted focus:border-accent-blue disabled:opacity-50" />

      <div className="mt-3 space-y-2 rounded-lg border border-border bg-bg-secondary p-2.5">
        <label htmlFor="lingbot-photos" className="block text-[10px] font-medium text-text-secondary">Ordered photos</label>
        <input id="lingbot-photos" aria-label="Ordered LingBot scene photos" type="file" multiple accept="image/jpeg,image/png,image/webp" disabled={busy || photos.length >= MAX_PHOTOS} onChange={event => { void addPhotos(Array.from(event.currentTarget.files || [])); event.currentTarget.value = '' }} className="block w-full text-[10px] text-text-secondary file:mr-2 file:rounded file:border-0 file:bg-bg-primary file:px-2 file:py-1 file:text-text-primary" />
        {photos.length > 0 && <ol className="max-h-36 space-y-1 overflow-y-auto text-[10px] text-text-muted">
          {photos.map((photo, index) => <li key={`${photo.path}-${index}`} className="flex min-w-0 items-center gap-1">
            <span className="w-5 shrink-0 text-right">{index + 1}.</span>
            <span className="min-w-0 flex-1 truncate" title={photo.name}>{photo.name}</span>
            <button type="button" aria-label={`Move ${photo.name} up`} title="Move up" disabled={busy || index === 0} onClick={() => movePhoto(index, -1)} className="rounded p-1 text-text-secondary hover:text-text-primary disabled:opacity-35"><ArrowUp size={12} /></button>
            <button type="button" aria-label={`Move ${photo.name} down`} title="Move down" disabled={busy || index === photos.length - 1} onClick={() => movePhoto(index, 1)} className="rounded p-1 text-text-secondary hover:text-text-primary disabled:opacity-35"><ArrowDown size={12} /></button>
            <button type="button" aria-label={`Remove ${photo.name}`} title="Remove" disabled={busy} onClick={() => setPhotos(current => current.filter((_, itemIndex) => itemIndex !== index))} className="rounded p-1 text-text-secondary hover:text-red-400 disabled:opacity-35"><X size={12} /></button>
          </li>)}
        </ol>}

        <label htmlFor="lingbot-video" className="block pt-1 text-[10px] font-medium text-text-secondary">Optional reference video</label>
        <div className="flex min-w-0 items-center gap-2">
          <input id="lingbot-video" aria-label="LingBot reference video" type="file" accept="video/*" disabled={busy} onChange={event => { void addVideo(event.currentTarget.files?.[0]); event.currentTarget.value = '' }} className="block min-w-0 w-full flex-1 text-[10px] text-text-secondary file:mr-2 file:rounded file:border-0 file:bg-bg-primary file:px-2 file:py-1 file:text-text-primary" />
          <MediaUrlImportButton label="LingBot reference video" kind="video" disabled={busy} onFile={file => addVideo(file)} />
        </div>
        {video && <div className="flex items-center gap-1 text-[10px] text-text-muted">
          <span className="min-w-0 flex-1 truncate" title={video.name}>{video.name}{video.frameCount ? ` · ${video.frameCount} frames` : ''}</span>
          <button type="button" aria-label="Remove LingBot reference video" disabled={busy} onClick={() => setVideo(null)} className="rounded p-1 text-text-secondary hover:text-red-400 disabled:opacity-35"><X size={12} /></button>
        </div>}
        <label className="flex cursor-pointer items-center gap-1.5 pt-1 text-[10px] text-text-secondary">
          <input type="checkbox" checked={exportDepth} disabled={busy} onChange={event => setExportDepth(event.target.checked)} />
          Include per-view depth and confidence maps
        </label>
        {uploading && <p className="text-[10px] text-text-muted">Uploading reconstruction input…</p>}
      </div>

      <div className="mt-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-[10px] leading-relaxed text-text-secondary">
        <p>LingBot-Map 2.0 and included DINOv3 components are provided for non-commercial use under CC BY-NC 4.0 and the bundled third-party notices.</p>
        <a className="mt-1 inline-block underline underline-offset-2 hover:text-text-primary" href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" rel="noreferrer">Read CC BY-NC 4.0</a>
        <label className="mt-2 flex cursor-pointer items-start gap-1.5 text-text-primary">
          <input className="mt-0.5" type="checkbox" checked={acknowledged} disabled={busy} onChange={event => setAcknowledged(event.target.checked)} />
          I acknowledge these terms and will use this model only under its non-commercial license.
        </label>
      </div>

      <div className="mt-2 text-[10px] leading-relaxed" aria-live="polite">
        {hardwareLoading && <p className="text-text-muted">Checking this workstation against LingBot’s hardware minimums…</p>}
        {hardwareError && <div className="text-chip-red"><p>{hardwareError}</p><button type="button" onClick={() => void checkHardware()} className="mt-1 underline underline-offset-2">Retry hardware check</button></div>}
        {hardwareMissing.length > 0 && <div role="alert" className="text-chip-red"><p>This workstation does not meet LingBot-Map 2’s hardware minimums:</p><ul className="mt-1 list-disc pl-4">{hardwareMissing.map(item => <li key={item}>{item}</li>)}</ul></div>}
        {!hardwareLoading && !hardwareError && hardwareMissing.length === 0 && !modelDownloaded && <p className="text-text-muted">Install the official LingBot-Map 2 checkpoint in Model Manager before starting a reconstruction.</p>}
      </div>

      {error && <p role="alert" className="mt-2 text-[10px] text-chip-red">{error}</p>}
      {submission && <div className="mt-2 rounded-lg border border-border bg-bg-secondary p-2.5" aria-live="polite">
        <div className="flex items-center gap-1.5 text-[10px] font-medium text-text-primary">
          {jobActive && <Loader2 size={12} className="animate-spin" />}
          {submitting ? 'Submitting reconstruction…' : status?.status ? `Job ${status.status}` : 'Checking submission status…'}
          {typeof status?.progress === 'number' && jobActive && <span className="ml-auto text-text-muted">{Math.round(status.progress)}%</span>}
        </div>
        {jobActive && status && <div className="mt-1 h-1 overflow-hidden rounded bg-bg-primary"><div className="h-full bg-accent-blue transition-all" style={{ width: `${Math.max(0, Math.min(100, status.progress || 0))}%` }} /></div>}
        {jobActive && status?.message && <p className="mt-1 text-[10px] text-text-muted">{status.message}</p>}
        {jobActive && submission.jobId && <button type="button" onClick={() => void cancelReconstruction()} disabled={cancelling} className="mt-2 rounded border border-border px-2 py-1 text-[10px] text-text-secondary hover:text-text-primary disabled:opacity-45">{cancelling ? 'Cancelling…' : 'Cancel reconstruction'}</button>}
        {status?.status === 'failed' && <p className="mt-1 text-[10px] text-chip-red">{status.error || status.message || 'Reconstruction failed.'}</p>}
        {status?.status === 'cancelled' && <p className="mt-1 text-[10px] text-text-muted">Reconstruction was cancelled.</p>}
        {status?.status === 'completed' && report && <div className="mt-2 space-y-2">
          <img className="max-h-48 w-full rounded border border-border bg-black object-contain" src={report.preview_url} alt="LingBot reconstructed scene preview" />
          <a href={report.archive_url} download={report.archive_filename} className="flex items-center justify-center gap-1.5 rounded-md border border-border bg-bg-primary px-2 py-2 text-[10px] text-text-secondary hover:text-text-primary"><Download size={12} /> Download {report.archive_filename}</a>
          <p className="text-[10px] leading-relaxed text-text-muted">The archive contains the Gaussian splat, coloured point cloud, camera poses and requested depth data. Scene scale is relative.</p>
        </div>}
        {status?.status === 'completed' && !report && <p className="mt-1 text-[10px] text-text-muted">The preview completed, but no validated reconstruction archive was attached.</p>}
        {recoveryTimedOut && !status && <div className="mt-2 border-t border-border pt-2 text-[10px] text-text-secondary">
          <p>No job receipt appeared within 30 seconds. The request was not submitted again.</p>
          <div className="mt-1 flex flex-wrap gap-2">
            <button type="button" onClick={checkAgain} className="underline underline-offset-2">Check again</button>
            <button type="button" onClick={forgetTracking} className="underline underline-offset-2">Forget tracking</button>
          </div>
        </div>}
      </div>}

      <button type="button" onClick={() => void startReconstruction()} disabled={!canSubmit} className="mt-2 w-full rounded-lg bg-accent-blue px-3 py-2 text-xs font-medium text-white hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-45">
        {busy ? <span className="inline-flex items-center gap-1.5"><Loader2 size={13} className="animate-spin" /> {submitting ? 'Submitting…' : status?.status || 'Working…'}</span> : 'Reconstruct scene'}
      </button>
    </section>
  )
}
