import { useState, useRef, useCallback } from 'react'
import { X, Film } from 'lucide-react'
import { useStore } from '../../stores/useStore'
import { webMediaSource, type WebMediaAsset } from '../../api/webMedia'
import * as api from '../../api/client'
import { MediaUrlImportButton } from '../shared/MediaUrlImportButton'
import { VideoInputPreview } from '../shared/VideoInputPreview'

export function ContinueVideoSection() {
  const continueVideo = useStore(s => s.continueVideo)
  const continueVideoPath = useStore(s => s.continueVideoPath)
  const continueVideoUrl = useStore(s => s.continueVideoUrl)
  const continueVideoDuration = useStore(s => s.continueVideoDuration)
  const setContinueVideo = useStore(s => s.setContinueVideo)
  const clearContinueVideo = useStore(s => s.clearContinueVideo)
  const inputVideoStrength = useStore(s => s.params.input_video_strength ?? 1.0)
  const setParam = useStore(s => s.setParam)
  const previewUrl = continueVideoUrl.startsWith('/api/v1/file/')
    ? continueVideoUrl
    : continueVideoPath
    ? continueVideoPath.includes('/api/v1/file/') || continueVideoPath.includes('/api/v1/uploads/')
      ? continueVideoPath
      : api.getFileUrl(continueVideoPath.replace(/\\/g, '/').split('/').pop() || continueVideoPath)
    : continueVideoUrl

  const [error, setError] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)

  const handleUpload = useCallback(async (media: File | WebMediaAsset) => {
    setError(null)
    setUploading(true)
    if (!(media instanceof File)) {
      try {
        if (media.type !== 'video') {
          setError('Please import a video file')
          return false
        }
        const source = webMediaSource(media)
        const file = new File([], source.filename, { type: 'video/mp4' })
        setContinueVideo(file, source.path, source.url, source.duration_seconds)
      } catch {
        setError('Failed to import video')
        return false
      } finally {
        setUploading(false)
      }
      return
    }
    const file = media
    if (!file.type.startsWith('video/')) {
      setError('Please upload a video file')
      setUploading(false)
      return
    }
    try {
      const result = await api.uploadImage(file)
      const url = URL.createObjectURL(file)
      const video = document.createElement('video')
      video.src = url
      video.onloadedmetadata = () => {
        const duration = video.duration && isFinite(video.duration) ? video.duration : 0
        setContinueVideo(file, result.path, url, duration)
        setUploading(false)
      }
      video.onerror = () => {
        setError('Could not read video metadata')
        setUploading(false)
      }
    } catch {
      setError('Failed to upload video')
      setUploading(false)
    }
  }, [setContinueVideo])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    const file = e.dataTransfer.files[0]
    if (file) handleUpload(file)
  }, [handleUpload])

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <label className="text-[11px] text-text-muted uppercase tracking-wider">Source Video to Extend</label>
        <MediaUrlImportButton label="video to extend" kind="video" disabled={uploading} onAsset={handleUpload} />
      </div>

      {!continueVideo ? (
        <div
          onDragOver={e => e.preventDefault()}
          onDrop={handleDrop}
          onClick={() => fileRef.current?.click()}
          className={`border-2 border-dashed border-border rounded-lg p-4 text-center cursor-pointer hover:border-accent-blue transition-colors ${
            uploading ? 'opacity-50 pointer-events-none' : ''
          }`}
        >
          <Film size={20} className="mx-auto mb-1.5 text-text-muted" />
          <p className="text-xs text-text-secondary">
            {uploading ? 'Uploading...' : 'Drop a video to continue from'}
          </p>
          <p className="text-[10px] text-text-muted mt-0.5">or click to browse</p>
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={e => { const f = e.target.files?.[0]; if (f) handleUpload(f) }}
          />
        </div>
      ) : (
        <div className="relative rounded-lg overflow-hidden border border-border">
          {previewUrl && (
            <VideoInputPreview
              src={previewUrl}
              alt="Source video preview"
              className="w-full h-20 object-cover"
            />
          )}
          <button
            onClick={clearContinueVideo}
            className="absolute top-1 right-1 p-1 rounded-full bg-black/60 text-white hover:bg-red-600 transition-colors"
          >
            <X size={12} />
          </button>
          <div className="absolute bottom-1 left-1 flex gap-1.5">
            {continueVideoDuration > 0 && (
              <span className="text-[9px] bg-black/60 text-white px-1.5 py-0.5 rounded">
                {continueVideoDuration.toFixed(1)}s
              </span>
            )}
          </div>
        </div>
      )}

      {error && <p className="text-[10px] text-red-400">{error}</p>}

      {/* Source video strength slider */}
      {continueVideo && (
        <div>
          <div className="flex items-center justify-between mb-1">
            <label className="text-[10px] text-text-muted">Source Video Strength</label>
            <span className="text-[10px] text-text-secondary">{(inputVideoStrength as number).toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0} max={1} step={0.05}
            value={inputVideoStrength as number}
            onChange={e => setParam('input_video_strength', parseFloat(e.target.value))}
            className="w-full"
          />
          <p className="text-[9px] text-text-muted mt-0.5">
            1.0 = seamless continuation. Lower values give the model more creative freedom.
          </p>
        </div>
      )}

      {continueVideo && (
        <p className="text-[10px] text-text-muted text-center">
          New content will be appended after the source video
        </p>
      )}
    </div>
  )
}
