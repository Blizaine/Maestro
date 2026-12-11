import type { EditorAsset, SavedOmniCharacter } from '../types'

export type WebMediaResolution = 'source' | '1080p' | '720p' | '540p' | '480p' | '360p'

export interface WebMediaResolutionOption {
  id: WebMediaResolution
  width: number
  height: number
}

export interface WebMediaInspection {
  id: string
  title: string
  provider: 'direct' | 'youtube' | 'x' | 'tiktok' | 'vimeo' | 'instagram' | 'upload'
  duration: number
  start_time: number
  has_video: boolean
  has_audio: boolean
  preview_url: string
  audio_preview_url?: string | null
  preview_has_audio?: boolean
  video_resolutions?: WebMediaResolutionOption[]
}

export interface WebMediaTikTokPreview {
  code: 'tiktok_embed_only'
  provider: 'tiktok'
  post_id: string
  title: string
  post_url: string
  message: string
}

export type WebMediaKind = 'audio' | 'video' | 'any'

export interface WebMediaAsset extends EditorAsset {
  source_path: string
}

export type WebMediaImportMode = 'video_audio' | 'video_only' | 'audio_only'

async function readErrorDetail(response: Response): Promise<unknown> {
  const body = await response.json().catch(() => null) as { detail?: unknown } | null
  return body?.detail
}

function detailError(detail: unknown, fallback: string): Error {
  return new Error(typeof detail === 'string' && detail.trim() ? detail : fallback)
}

async function responseError(response: Response, fallback: string): Promise<Error> {
  return detailError(await readErrorDetail(response), fallback)
}

function isTikTokPreview(detail: unknown): detail is WebMediaTikTokPreview {
  if (!detail || typeof detail !== 'object') return false
  const preview = detail as Partial<WebMediaTikTokPreview>
  return preview.code === 'tiktok_embed_only'
    && preview.provider === 'tiktok'
    && typeof preview.post_id === 'string' && /^[0-9]{6,20}$/.test(preview.post_id)
    && typeof preview.title === 'string'
    && typeof preview.post_url === 'string' && /^https:\/\/(?:www|vm|vt)\.tiktok\.com\//.test(preview.post_url)
    && typeof preview.message === 'string'
}

export async function inspectWebMedia(url: string, signal?: AbortSignal): Promise<WebMediaInspection | WebMediaTikTokPreview> {
  const response = await fetch('/api/v1/editor/media/from-url', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
    signal,
  })
  if (response.ok) return response.json()
  const detail = await readErrorDetail(response)
  if (response.status === 400 && isTikTokPreview(detail)) return detail
  throw detailError(detail, 'Could not inspect this media link.')
}

export async function inspectUploadedWebMedia(file: File, signal?: AbortSignal): Promise<WebMediaInspection> {
  const body = new FormData()
  body.append('file', file)
  const response = await fetch('/api/v1/editor/media/from-url/upload', { method: 'POST', body, signal })
  if (!response.ok) throw await responseError(response, 'Could not prepare the uploaded file.')
  return response.json()
}

export async function importWebMedia(
  inspectionId: string,
  params: {
    workspace: string
    start_time: number
    end_time: number
    mode: WebMediaImportMode
    resolution?: WebMediaResolution
  },
): Promise<WebMediaAsset> {
  const response = await fetch(`/api/v1/editor/media/from-url/${encodeURIComponent(inspectionId)}/import`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!response.ok) throw await responseError(response, 'Could not import this media selection.')
  return response.json()
}

export async function saveWebMediaCharacter(
  inspectionId: string,
  params: { clip_id: string; name: string; use_video_voice: boolean },
): Promise<SavedOmniCharacter> {
  const response = await fetch(`/api/v1/editor/media/from-url/${encodeURIComponent(inspectionId)}/character`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!response.ok) throw await responseError(response, 'Could not save this character reference.')
  return response.json()
}

export async function releaseWebMediaInspection(inspectionId: string): Promise<void> {
  const response = await fetch(`/api/v1/editor/media/from-url/${encodeURIComponent(inspectionId)}`, {
    method: 'DELETE',
  })
  if (!response.ok) throw await responseError(response, 'Could not release the temporary media preview.')
}

/** Hand off already-imported media where the native input needs a server path. */
export function webMediaSource(asset: WebMediaAsset) {
  if (!asset.source_path) throw new Error('Maestro did not return the path for the imported clip.')
  return {
    path: asset.source_path,
    filename: asset.name,
    url: asset.url,
    fps: asset.fps,
    frame_count: Math.round(asset.duration * asset.fps),
    duration_seconds: asset.duration,
    has_audio: asset.has_audio,
  }
}

/** Supply a File to an input that processes local media in the browser. */
export async function webMediaFile(asset: WebMediaAsset): Promise<File> {
  const response = await fetch(asset.url)
  if (!response.ok) throw await responseError(response, 'Could not read the imported clip.')
  const blob = await response.blob()
  return new File([blob], asset.name, { type: asset.type === 'video' ? 'video/mp4' : 'audio/wav' })
}
