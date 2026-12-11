import { useState } from 'react'
import { useStore } from '../../stores/useStore'
import * as api from '../../api/client'
import { MediaFinishingControls } from './MediaFinishingControls'
import { dlssSpatialOptions, trackMediaFlowJobs, useDlssAvailability } from '../../lib/mediaFlow'
import { relayvsrOptions } from '../../lib/flashvsr'
import { MediaUrlImportButton } from '../shared/MediaUrlImportButton'
import {
  isKandinskyImageSrMethod,
  isKandinskySrMethod,
  isKandinskyVideoSrMethod,
  kandinskyImageSrOptions,
  kandinskyVideoSrOptions,
  normalizeKandinskyCreativity,
} from '../../lib/kandinskySr'

export function MediaFlowPanel({ image = false }: { image?: boolean }) {
  const dlss = useDlssAvailability()
  const [files, setFiles] = useState<Array<{ path: string; name: string }>>([])
  const [spatial, setSpatial] = useState(image ? 'dlss5*1' : '')
  const [temporal, setTemporal] = useState(image ? '' : 'rife2')
  const [options, setOptions] = useState<Record<string, unknown>>({})
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const outputs = useStore(state => state.outputs)
  const selected = useStore(state => state.selectedOutput)
  const current = outputs[selected]
  const kandinskyImageMethod = isKandinskyImageSrMethod(spatial)
  const kandinskyVideoMethod = isKandinskyVideoSrMethod(spatial)
  const kandinskyMethod = isKandinskySrMethod(spatial)
  const kandinskyCreativity = normalizeKandinskyCreativity(options.kandinsky_creativity)
  const addFiles = async (selectedFiles: File[]) => {
    if (!selectedFiles.length) return
    setBusy(true)
    setMessage('')
    try {
      if (files.length + selectedFiles.length > 256) throw new Error('A batch can contain up to 256 files.')
      for (const file of selectedFiles) {
        const result = await api.uploadImage(file)
        setFiles(previous => [...previous, { path: result.path, name: file.name }])
      }
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Upload failed') }
    finally { setBusy(false) }
  }
  const run = async () => {
    setBusy(true)
    setMessage('')
    try {
      const flowOptions = { ...options }
      delete flowOptions.kandinsky_creativity
      const response = await fetch('/api/v1/media-flow', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ files, spatial_upsampling: spatial,
          temporal_upsampling: image || kandinskyVideoMethod ? '' : temporal,
          ...flowOptions,
          ...(kandinskyImageMethod ? { kandinsky_creativity: kandinskyCreativity } : {}),
          workspace: useStore.getState().activeWorkspace }) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not queue Media Flow')
      trackMediaFlowJobs(result.job_ids)
      setMessage(`Queued ${result.job_ids.length} files. Progress and cancellation are in the job queue.`)
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not start Media Flow') }
    finally { setBusy(false) }
  }
  return <details className="border-t border-border pt-3 text-xs">
    <summary className="cursor-pointer text-text-primary font-medium">Media Flow — batch processing</summary>
    <div className="space-y-3 mt-3">
      <p className="text-text-muted">Process a collection with the same settings. Each result is saved as a new file; video audio is retained.</p>
      <div className="flex min-w-0 items-center gap-2">
        <input type="file" multiple accept={image ? 'image/*' : 'video/*'} disabled={busy}
          onChange={event => { void addFiles(Array.from(event.target.files || [])); event.target.value = '' }} className="min-w-0 w-full flex-1 text-xs" />
        {!image && <MediaUrlImportButton label="Media Flow video" kind="video" disabled={busy} onFile={file => addFiles([file])} />}
      </div>
      {!image && <button className="text-accent-blue disabled:opacity-40" disabled={!current || current.type !== 'video' || busy}
        onClick={() => { if (current) setFiles(previous => [...previous, { path: current.name, name: current.name }]) }}>Add selected gallery video</button>}
      {files.length > 0 && <div className="max-h-40 overflow-y-auto space-y-1">
        {files.map((file, index) => <div className="flex gap-2" key={`${file.path}-${index}`}>
          <span className="truncate flex-1">{file.name}</span>
          <button aria-label={`Remove ${file.name}`} disabled={busy} onClick={() => setFiles(previous => previous.filter((_, i) => i !== index))}>×</button>
        </div>)}
      </div>}
      <label className="block">Neural Rendering / spatial scaling
        <select className="w-full bg-bg-tertiary border border-border rounded-lg p-2" value={spatial} onChange={event => setSpatial(event.target.value)}>
          {!image && <option value="">Original resolution</option>}
          {dlssSpatialOptions.map(option => <option key={option.value} value={option.value} disabled={dlss.disabled(option.value)}>{dlss.label(option.value, option.label)}</option>)}
          {relayvsrOptions.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
          <optgroup label="Kandinsky SR">
            {(image ? kandinskyImageSrOptions : kandinskyVideoSrOptions).map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
          </optgroup>
          {[1.5, 2, 3, 4].map(scale => <option key={scale} value={`lanczos${scale}`}>Lanczos ×{scale}</option>)}
        </select>
      </label>
      {kandinskyImageMethod && <label className="block space-y-1">
        <span className="flex items-center justify-between text-text-muted">Creativity <span className="text-text-secondary">{kandinskyCreativity}</span></span>
        <input type="range" min={0} max={8} step={1} value={kandinskyCreativity}
          onChange={event => setOptions(previous => ({ ...previous, kandinsky_creativity: Number(event.target.value) }))}
          className="w-full" />
      </label>}
      {kandinskyMethod
        ? <p className="text-[11px] text-text-muted">Kandinsky model weights download the first time you run them.{kandinskyVideoMethod ? ' Video uses two fixed steps and does not need a prompt.' : ''}</p>
        : <MediaFinishingControls spatial={spatial} temporal={temporal} onTemporal={setTemporal}
          options={options} onOptions={setOptions} image={image} />}
      <button disabled={busy || !files.length || (!spatial && !temporal)} onClick={() => void run()}
        className="w-full rounded-lg bg-cta p-2 text-white disabled:opacity-40">{busy ? 'Preparing…' : `Queue ${files.length} files`}</button>
      {message && <p className="text-text-secondary break-words">{message}</p>}
    </div>
  </details>
}
