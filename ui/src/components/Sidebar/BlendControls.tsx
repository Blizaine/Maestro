import { useState, useRef, useCallback, useEffect } from 'react'
import { X, Film, ArrowRight } from 'lucide-react'
import { useStore } from '../../stores/useStore'
import { webMediaSource, type WebMediaAsset } from '../../api/webMedia'
import * as api from '../../api/client'
import { GalleryInput } from '../shared/GalleryInput'
import { MediaUrlImportButton } from '../shared/MediaUrlImportButton'
import { loadMediaInput } from '../../lib/mediaInput'

function ClipDropZone({ label, file, url, duration, onUpload, importLabel, onImport, onClear }: {
  label: string
  file: File | null
  url: string
  duration: number
  onUpload: (file: File) => void
  importLabel: string
  onImport: (asset: WebMediaAsset) => void | boolean | Promise<void | boolean>
  onClear: () => void
}) {
  const fileRef = useRef<HTMLInputElement>(null)

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    const f = e.dataTransfer.files[0]
    if (f && (f.type.startsWith('video/') || f.type.startsWith('image/'))) onUpload(f)
  }, [onUpload])

  if (file) {
    return (
      <div className="flex min-w-0 flex-1 items-center gap-1.5">
        <div className="relative min-w-0 flex-1 overflow-hidden rounded-lg border border-border">
          {file.type.startsWith('video/')
            ? <video src={url} className="w-full h-16 object-cover" muted />
            : <img src={url} className="w-full h-16 object-cover" alt="" />
          }
          <button
            onClick={onClear}
            className="absolute top-0.5 right-0.5 p-0.5 rounded-full bg-black/60 text-white hover:bg-red-600 transition-colors"
          >
            <X size={10} />
          </button>
          <div className="absolute bottom-0.5 left-0.5 text-[8px] bg-black/60 text-white px-1 py-0.5 rounded">
            {label}{duration > 0 ? ` ${duration.toFixed(1)}s` : ''}
          </div>
        </div>
        <MediaUrlImportButton label={importLabel} kind="video" onAsset={onImport} />
      </div>
    )
  }

  return (
    <div className="flex min-w-0 flex-1 items-center gap-1.5">
      <div
        onDragOver={e => e.preventDefault()}
        onDrop={handleDrop}
        onClick={() => fileRef.current?.click()}
        className="min-w-0 flex-1 cursor-pointer rounded-lg border-2 border-dashed border-border p-3 text-center transition-colors hover:border-accent-blue"
      >
        <Film size={14} className="mx-auto mb-1 text-text-muted" />
        <p className="text-[10px] text-text-secondary">{label}</p>
        <input
          ref={fileRef}
          type="file"
          accept="video/*,image/*"
          className="hidden"
          onChange={e => { const f = e.target.files?.[0]; if (f) onUpload(f) }}
        />
      </div>
      <MediaUrlImportButton label={importLabel} kind="video" onAsset={onImport} />
    </div>
  )
}

export function BlendControls() {
  const blendClipA = useStore(s => s.blendClipA)
  const blendClipAUrl = useStore(s => s.blendClipAUrl)
  const blendClipADuration = useStore(s => s.blendClipADuration)
  const blendClipB = useStore(s => s.blendClipB)
  const blendClipBUrl = useStore(s => s.blendClipBUrl)
  const blendClipBDuration = useStore(s => s.blendClipBDuration)
  const setBlendClipA = useStore(s => s.setBlendClipA)
  const setBlendClipB = useStore(s => s.setBlendClipB)
  const clearBlendClipA = useStore(s => s.clearBlendClipA)
  const clearBlendClipB = useStore(s => s.clearBlendClipB)
  const transitionSec = useStore(s => s.blendTransitionSec)
  const setTransitionSec = useStore(s => s.setBlendTransitionSec)
  const blendMode = useStore(s => s.blendMode)
  const setBlendMode = useStore(s => s.setBlendMode)
  const overlapSec = useStore(s => s.blendOverlapSec)
  const setOverlapSec = useStore(s => s.setBlendOverlapSec)
  const motionPrefixSec = useStore(s => s.blendMotionPrefixSec)
  const setMotionPrefixSec = useStore(s => s.setBlendMotionPrefixSec)
  const motionSuffixSec = useStore(s => s.blendMotionSuffixSec)
  const setMotionSuffixSec = useStore(s => s.setBlendMotionSuffixSec)
  const anchorStrength = useStore(s => s.blendAnchorStrength)
  const setAnchorStrength = useStore(s => s.setBlendAnchorStrength)
  const ensureTransitionLoraForBlend = useStore(s => s.ensureTransitionLoraForBlend)

  // On blend mode mount, make sure the LTX-2.3 transition LoRA is installed
  // and active. Idempotent — fires once per mount; the helper itself no-ops
  // if the LoRA is already installed + activated.
  useEffect(() => {
    void ensureTransitionLoraForBlend()
  }, [ensureTransitionLoraForBlend])

  const [error, setError] = useState<string | null>(null)

  const uploadClip = useCallback(async (media: File | WebMediaAsset, target: 'A' | 'B') => {
    setError(null)
    try {
      if (media instanceof File) {
        const result = await api.uploadImage(media)
        const { url, duration } = await loadMediaInput(media)
        if (target === 'A') setBlendClipA(media, result.path, url, duration)
        else setBlendClipB(media, result.path, url, duration)
      } else {
        const source = webMediaSource(media)
        const file = new File([], source.filename, { type: 'video/mp4' })
        if (target === 'A') setBlendClipA(file, source.path, source.url, source.duration_seconds)
        else setBlendClipB(file, source.path, source.url, source.duration_seconds)
      }
    } catch {
      setError('Failed to upload')
      return false
    }
  }, [setBlendClipA, setBlendClipB])

  const bothLoaded = !!blendClipA && !!blendClipB

  return (
    <div className="space-y-3">
      <GalleryInput kind="video" label="Blend clip A" onFile={file => uploadClip(file, 'A')} />
      <GalleryInput kind="image" label="Blend clip A" onFile={file => uploadClip(file, 'A')}
        getImages={() => blendClipA?.type.startsWith('image/') ? [blendClipA] : []} />
      <GalleryInput kind="video" label="Blend clip B" onFile={file => uploadClip(file, 'B')} />
      <GalleryInput kind="image" label="Blend clip B" onFile={file => uploadClip(file, 'B')}
        getImages={() => blendClipB?.type.startsWith('image/') ? [blendClipB] : []} />
      {/* Overlap / Insert toggle — first choice, above the clip drop zones */}
      <div>
        <div className="flex bg-bg-tertiary rounded-lg p-0.5 border border-border">
          <button
            onClick={() => setBlendMode('overlap')}
            className={`flex-1 text-[10px] py-1.5 rounded-md transition-all ${
              blendMode === 'overlap' ? 'bg-bg-active text-text-primary' : 'text-text-secondary hover:text-text-primary'
            }`}
          >
            Overlap
          </button>
          <button
            onClick={() => setBlendMode('insert')}
            className={`flex-1 text-[10px] py-1.5 rounded-md transition-all ${
              blendMode === 'insert' ? 'bg-bg-active text-text-primary' : 'text-text-secondary hover:text-text-primary'
            }`}
          >
            Insert
          </button>
        </div>
        <p className="text-[9px] text-text-muted mt-1">
          {blendMode === 'insert'
            ? 'Adds new footage between clips. Total duration increases.'
            : 'Replaces the end of A and start of B with a generated transition. Total duration stays the same.'}
        </p>
      </div>

      {/* Clip A → Arrow → Clip B */}
      <div className="flex items-center gap-1.5">
        <ClipDropZone
          label="Clip A"
          file={blendClipA}
          url={blendClipAUrl}
          duration={blendClipADuration}
          onUpload={f => uploadClip(f, 'A')}
          importLabel="Blend clip A"
          onImport={asset => uploadClip(asset, 'A')}
          onClear={clearBlendClipA}
        />
        <ArrowRight size={16} className="text-text-muted shrink-0" />
        <ClipDropZone
          label="Clip B"
          file={blendClipB}
          url={blendClipBUrl}
          duration={blendClipBDuration}
          onUpload={f => uploadClip(f, 'B')}
          importLabel="Blend clip B"
          onImport={asset => uploadClip(asset, 'B')}
          onClear={clearBlendClipB}
        />
      </div>

      {error && <p className="text-[10px] text-red-400">{error}</p>}

      {/* Transition duration (Insert mode) */}
      {blendMode === 'insert' && (
        <div>
          <div className="flex items-center justify-between mb-1">
            <label className="text-[10px] text-text-muted">Transition Duration</label>
            <span className="text-[10px] text-text-secondary">{transitionSec}s</span>
          </div>
          <input
            type="range"
            min={2} max={10} step={1}
            value={transitionSec}
            onChange={e => setTransitionSec(parseInt(e.target.value))}
            className="w-full"
          />
        </div>
      )}

      {/* Overlap duration (Overlap mode) */}
      {blendMode === 'overlap' && (
        <div>
          <div className="flex items-center justify-between mb-1">
            <label className="text-[10px] text-text-muted">Overlap Duration</label>
            <span className="text-[10px] text-text-secondary">{overlapSec}s</span>
          </div>
          <input
            type="range"
            min={1} max={Math.min(8, Math.floor(Math.min(blendClipADuration || 99, blendClipBDuration || 99) / 2))}
            step={1}
            value={overlapSec}
            onChange={e => setOverlapSec(parseInt(e.target.value))}
            className="w-full"
          />
          <p className="text-[9px] text-text-muted mt-0.5">
            Trims {overlapSec}s from the end of A and start of B, generates a {overlapSec}s replacement.
          </p>
        </div>
      )}

      {/* Motion continuity + anchor strength (Overlap mode only) */}
      {bothLoaded && blendMode === 'overlap' && (
        <div className="space-y-2">
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[10px] text-text-muted">Motion Prefix</label>
              <span className="text-[10px] text-text-secondary">{motionPrefixSec.toFixed(1)}s</span>
            </div>
            <input
              type="range"
              min={0} max={Math.min(3, Math.floor(overlapSec * 0.7))} step={0.5}
              value={motionPrefixSec}
              onChange={e => setMotionPrefixSec(parseFloat(e.target.value))}
              className="w-full"
            />
            <p className="text-[9px] text-text-muted mt-0.5">
              {motionPrefixSec === 0
                ? 'Pure start+end mode — no motion carried from Clip A'
                : `First ${motionPrefixSec.toFixed(1)}s of blend replays Clip A's tail so rotation/pan carries through`}
            </p>
          </div>
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[10px] text-text-muted">Motion Suffix</label>
              <span className="text-[10px] text-text-secondary">{motionSuffixSec.toFixed(1)}s</span>
            </div>
            <input
              type="range"
              min={0} max={Math.min(3, Math.floor(overlapSec * 0.7))} step={0.5}
              value={motionSuffixSec}
              onChange={e => setMotionSuffixSec(parseFloat(e.target.value))}
              className="w-full"
            />
            <p className="text-[9px] text-text-muted mt-0.5">
              {motionSuffixSec === 0
                ? 'Single end-frame anchor — model may slow-mo into the landing'
                : `Last ${motionSuffixSec.toFixed(1)}s of blend previews Clip B's head so motion lands at real speed`}
            </p>
          </div>
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-[10px] text-text-muted">Anchor Strength</label>
              <span className="text-[10px] text-text-secondary">{anchorStrength.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.3} max={1.0} step={0.05}
              value={anchorStrength}
              onChange={e => setAnchorStrength(parseFloat(e.target.value))}
              className="w-full"
            />
            <p className="text-[9px] text-text-muted mt-0.5">
              Higher = tighter lock to Clip A/B endpoints (may crossfade).
              Lower = AI invents more motion between them (may drift).
              Start at 0.7.
            </p>
          </div>
        </div>
      )}

      {bothLoaded && (
        <div className="text-[10px] text-text-muted text-center bg-bg-tertiary rounded-lg px-2 py-1.5 border border-border/50">
          {blendMode === 'insert'
            ? `Output: Clip A + ${transitionSec}s transition + Clip B`
            : `Output: Clip A (−${overlapSec}s) + ${overlapSec}s transition + Clip B (−${overlapSec}s)`
          }
        </div>
      )}

      {!bothLoaded && (blendClipA || blendClipB) && (
        <p className="text-[10px] text-indicator-warning text-center">Add both clips to enable blending</p>
      )}
    </div>
  )
}
