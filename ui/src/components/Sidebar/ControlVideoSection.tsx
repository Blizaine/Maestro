import { MediaUrlImportButton } from '../shared/MediaUrlImportButton'
import { webMediaSource, type WebMediaAsset } from '../../api/webMedia'
import { useState } from 'react'
import { useStore } from '../../stores/useStore'
import { ChoiceControl } from '../shared/ChoiceControl'
import { FileUploadZone } from '../shared/FileUploadZone'
import * as api from '../../api/client'
import { GalleryInput } from '../shared/GalleryInput'

// Control-media guide: the video/image "process" selector (depth / pose / etc.)
// plus the control-media upload.
//
// Frame INJECTION (image_refs + frames_positions, gated on the KFI process) has
// moved to InputsPanel, which is now the single owner of those params. When the
// user switches the process away from KFI here, we clear the inject params so
// they don't ride along to generation.
export function ControlVideoSection({ galleryOnly = false }: { galleryOnly?: boolean }) {
  const modelOptions = useStore(s => s.modelOptions)
  const params = useStore(s => s.params)
  const setParam = useStore(s => s.setParam)
  const generationMode = useStore(s => s.generationMode)
  const imageWorkflow = useStore(s => s.studioImageWorkflow)
  const [guideFilename, setGuideFilename] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)

  if (!modelOptions) return null

  const config = modelOptions.guide_preprocessing ||
    (!modelOptions.guide_preprocessing ? modelOptions.guide_custom_choices : null)
  if (!config) return null

  const isImageMode = generationMode === 'image'
  // Masked image workflows own their source/mask below the model selector.
  if (isImageMode && imageWorkflow !== 'generate') return null
  const guideKey = isImageMode ? 'image_guide' : 'video_guide'
  const mediaType = isImageMode ? 'Image' : 'Video'
  const label = modelOptions.guide_preprocessing ? `Control ${mediaType} Process` : `${mediaType} Process`
  // Strip ONLY a trailing "T" — the temporal-alignment flag the extend path
  // appends at gen time (e.g. "KFIT" vs "KFI"). Do NOT strip every "T":
  // LTX-2's union-control values use "T" internally for depth_temporal
  // ("Transfer Depth (Temporal)"=TVG, "Motion + Temporal Depth"=PTVG,
  // "Temporal Depth + Edges"=TEVG). A global strip mapped PTVG→PVG, snapping
  // the <select> back to "Transfer Human Motion" so those options couldn't be
  // picked. The flag is only ever appended trailing and only when no other
  // "T" is present, so /T$/ removes the flag without touching the process.
  const currentValue = isImageMode
    ? String(params.video_prompt_type || '').replace(/[KIA]/g, '')
    : (params.video_prompt_type || config.default || '').replace(/T$/, '')

  const isFramesInjection = currentValue.includes('KFI')
  const showUpload = !isFramesInjection && modelOptions.guide_preprocessing != null && currentValue !== ''
  const restoredGuideFilename = guideFilename || (
    typeof params[guideKey] === 'string' && params[guideKey]
      ? String(params[guideKey]).replace(/\\/g, '/').split('/').pop() || null
      : null
  )

  const handleUpload = async (file: File | WebMediaAsset) => {
    setUploading(true)
    try {
      const result = file instanceof File ? await api.uploadImage(file) : webMediaSource(file)
      setParam(guideKey, result.path)
      setGuideFilename(file.name)
    } catch (e) {
      console.error('Upload failed:', e)
      return false
    } finally {
      setUploading(false)
    }
  }

  // The Advanced popup unmounts when the gallery is clicked. Keep its active
  // control input registered in the sidecar so the gallery can still use it.
  const audioSources = modelOptions.audio_prompt_type_sources
  const sourceValues = audioSources?.choices?.map(([, value]) => value) ?? audioSources?.selection ?? []
  const framesOwnControl = generationMode === 'video' && [0, 3].includes(Number(params.image_mode))
    && sourceValues.includes('K')
  if (galleryOnly && framesOwnControl) return null
  if (galleryOnly) return showUpload ? (
    <GalleryInput kind={isImageMode ? 'image' : 'video'} label={`control ${mediaType.toLowerCase()}`}
      getImages={() => isImageMode && restoredGuideFilename ? [{url: api.getFileUrl(restoredGuideFilename), name: restoredGuideFilename}] : []}
      onFile={handleUpload} disabledReason={uploading ? 'Uploading control media…' : undefined} />
  ) : null

  return (
    <div className="space-y-3">
      <ChoiceControl
        config={config}
        value={currentValue}
        onChange={val => {
          const references = isImageMode ? String(params.video_prompt_type || '').replace(/[^KI]/g, '') : ''
          setParam('video_prompt_type', val + references)
          // Leaving frame-injection mode drops the inject params InputsPanel owns.
          if (!isImageMode && !val.includes('KFI')) {
            setParam('image_refs', undefined)
            setParam('frames_positions', undefined)
          }
          if (!val) {
            setParam(guideKey, undefined)
            setGuideFilename(null)
          }
        }}
        label={label}
      />

      {/* Standard control media upload */}
      {showUpload && (
        <div>
          <label className="text-[11px] text-text-muted uppercase tracking-wider mb-1.5 block">
            Control {mediaType}
          </label>
          <FileUploadZone
            label={uploading ? 'Uploading...' : isImageMode ? 'Drop control image (.png, .jpg, .webp)' : 'Drop control video (.mp4, .webm)'}
            accept={isImageMode ? '.png,.jpg,.jpeg,.webp,.bmp' : '.mp4,.webm,.avi,.mov'}
            filename={restoredGuideFilename}
            urlImport={!isImageMode && <MediaUrlImportButton kind="video" label="control video" disabled={uploading} onAsset={handleUpload} />}
            videoUrl={!isImageMode && restoredGuideFilename ? api.getFileUrl(restoredGuideFilename) : undefined}
            onFile={handleUpload}
            onClear={() => {
              setParam(guideKey, undefined)
              setGuideFilename(null)
            }}
          />
        </div>
      )}
    </div>
  )
}
