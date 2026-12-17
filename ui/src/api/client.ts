import type { DirectorModelCompatibility, EditorOperationCreateRequest, EditorOperationRecord, EditorOperationTransitionRequest, GenerationPreview, GenerationPreviewSupport, H3WindowPlan, LTXWindowPlan, MiniMaxH3Reference, ProductionPlan, SavedOmniCharacter, ScailResolutionProfile } from '../types'
import type { KreaIdentitySettings } from '../lib/kreaIdentityControls'
import { getJson } from './readRequest'

const BASE = ''  // same origin in production; Vite proxy handles /api in dev

export interface ApiModel {
  model_type: string
  name: string
  description?: string
  selector_help?: string
  lora_compatibility_note?: string
  family: string
  architecture: string
  is_i2v: boolean
  is_t2v: boolean
  guidance_max_phases: number
  fps: number
  supports_end_frame?: boolean
  /** Legacy broad flag: accepts input audio OR generates output audio. */
  supports_audio?: boolean
  supports_audio_input?: boolean
  generates_audio?: boolean
  supports_ref_images?: boolean
  /** Native preview decoders supported by this model, when reported by the backend. */
  preview_support?: GenerationPreviewSupport
  /** Per-workflow eligibility computed by the Director backend. */
  director?: DirectorModelCompatibility
  is_downloaded?: boolean
  /** Server-computed hard hardware requirements that this workstation misses. */
  hardware_requirements_unmet?: string[]
  // True when the model JSON declares `"nsfw_only": true` in its
  // model block. The UI hides it from selectors and the visibility
  // settings unless servicesConfig.nsfw_mode is enabled.
  nsfw_only?: boolean
}

export interface ApiFamily {
  id: string
  label: string
  order: number
}

export class GenerationSubmissionError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
    this.name = 'GenerationSubmissionError'
  }
}

export interface ApiResolution {
  label: string
  value: string
}

export interface ApiOutput {
  id?: string
  path?: string
  name: string
  type: 'video' | 'image' | 'audio'
  mode: string | null
  favorite?: boolean
  size: number
  created_at: number
  /** True once the authoritative .meta.json sidecar has been published. */
  metadata_ready?: boolean
  /** Sidecar mtime; changes when final metadata replaces an in-progress view. */
  metadata_updated_at?: number | null
  url: string
  workspace?: string
  /** Edit-mode sub-classification (retake / inpaint / outpaint / restyle /
   *  edit_anything). Field added as a recovery stub after a git
   *  filter-repo reset wiped the original Stream C/D work that
   *  introduced it. Optional so the type compiles even when the
   *  backend hasn't been updated to emit this yet. */
  edit_sub_mode?: string | null
  director_group?: { pipeline_id: string; clip_count: number } | null
  director_pipeline_id?: string | null
  director_clip_index?: number | null
}

export interface ApiJobStatus {
  generation_details?: import('../types').GenerationDetails | null
  enhancement?: import('../types').PromptEnhancementRecord | null
  job_id: string
  /** Stable browser-generated identity used to recover an accepted submit. */
  client_submission_id?: string | null
  /** Exact Editor round-trip owner, when this is an Editor-linked job. */
  editor_operation_id?: string | null
  /** Direct submits remain visible while queued for deferred AI planning. */
  show_in_gallery?: boolean
  /** Owning Director pipeline; null for ordinary Studio jobs. */
  director_pipeline_id?: string | null
  /** True for repair/rerun operations that should keep their own job card. */
  director_detached_operation?: boolean
  kind?: 'generation' | 'editor_export' | string
  status: 'held' | 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  step: number
  total_steps: number
  /** Average time per completed denoising step in the active pass. */
  seconds_per_step?: number | null
  phase: string
  message: string
  output_files: string[]
  /** Optional finishing failed after the original generation was saved. */
  finishing_warnings?: string[]
  /** Small job-specific preview; absent on older backends. */
  preview?: GenerationPreview | null
  preview_notice?: string | null
  audio_preview?: import('../types').LiveAudioPreview | null
  /** Trusted LingBot scene outputs, exposed after its archive is validated. */
  reconstruction_report?: {
    preview_url: string
    archive_url: string
    archive_filename: string
  } | null
  viggle_preparation?: import('../types').VigglePreparedFrame | null
  error: string | null
  /** Present only on failed jobs that look like CUDA OOMs.
   *  See `OomInfo` in types/index.ts. */
  oom_info?: import('../types').OomInfo | null
  /** Adaptive video-generation ETA. Values are absent for non-video jobs. */
  current_clip?: number
  total_clips?: number
  current_window?: number
  total_windows?: number
  window_eta_seconds?: number | null
  clip_eta_seconds?: number | null
  generation_eta_seconds?: number | null
  project_eta_seconds?: number | null
  window_completion_at?: number | null
  clip_completion_at?: number | null
  generation_completion_at?: number | null
  project_completion_at?: number | null
  eta_confidence?: 'calibrating' | 'low' | 'medium' | 'high'
  eta_basis?: 'waiting-for-first-clip' | 'historical' | 'historical-adaptive' | 'live-adaptive' | 'live-cache-aware'
  eta_history_samples?: number
  eta_history_match?: 'exact' | 'family' | null
  /** Produced after a queued automatic planner obtains the generation slot. */
  h3_window_plan?: H3WindowPlan | null
  ltx_window_plan?: LTXWindowPlan | null
}

// --- Models & Families ---

export async function fetchModels(): Promise<{ families: ApiFamily[]; models: ApiModel[] }> {
  return getJson(`${BASE}/api/v1/models`, 'Failed to fetch models')
}

export interface ModelVisibilitySettings {
  configured: boolean
  enabled_models: string[]
  mode_overrides?: import('../lib/modelVisibility').ModelVisibilityOverrides
  initialized_mature_models: string[]
  defaults_version: number
}

export async function fetchModelVisibility(): Promise<ModelVisibilitySettings> {
  return getJson(`${BASE}/api/v1/model-visibility`, 'Failed to fetch model visibility')
}

export async function updateModelVisibility(params: {
  enabled_models: string[]
  mode_overrides?: import('../lib/modelVisibility').ModelVisibilityOverrides
  initialized_mature_models: string[]
  defaults_version: number
}): Promise<ModelVisibilitySettings> {
  const res = await fetch(`${BASE}/api/v1/model-visibility`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error('Failed to save model visibility')
  return res.json()
}

// Re-scan defaults/ + finetunes/ on the server so a newly-imported checkpoint
// appears in the model list without a restart. Returns model_types that appeared.
export async function reloadModels(): Promise<{ status: string; model_count: number; added: string[] }> {
  const res = await fetch(`${BASE}/api/v1/models/reload`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to reload models')
  return res.json()
}

export interface ModelDeleteAffectedModel {
  model_type: string
  name: string
  shared_bytes: number
  files: string[]
}

export interface ModelDeletePreview {
  model_type: string
  name: string
  files: { file_id?: string; filename: string; size_bytes: number }[]
  deletable_bytes: number
  skipped_linked: string[]
  affected_models: ModelDeleteAffectedModel[]
  delete_scope: string
  preview_token: string
  can_delete: boolean
  blocked_files: { path: string; reason: string }[]
}

export interface ModelDeleteConfirmation {
  preview_token: string
  acknowledge_shared: true
  expected_affected_models: string[]
}

export interface ModelDeleteResult {
  deleted: string[]
  model_type: string
  freed_bytes?: number
  skipped_linked?: string[]
  /** Present with HTTP 207 when some files could not be removed. */
  errors?: string[]
}

export async function fetchModelDeletePreview(modelType: string): Promise<ModelDeletePreview> {
  const res = await fetch(`${BASE}/api/v1/models/${encodeURIComponent(modelType)}/delete-preview`)
  if (!res.ok) {
    const error = await res.json().catch(() => ({})) as { detail?: string; error?: string }
    throw new Error(error.detail || error.error || `Failed to preview model deletion (${res.status})`)
  }
  return res.json()
}

export async function deleteModel(
  modelType: string,
  confirmation: ModelDeleteConfirmation,
): Promise<ModelDeleteResult> {
  const res = await fetch(`${BASE}/api/v1/models/${encodeURIComponent(modelType)}`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(confirmation),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({})) as { detail?: string; error?: string }
    throw new Error(error.detail || error.error || `Failed to delete model (${res.status})`)
  }
  return res.json()
}

export type ModelDownloadStatus = 'downloading' | 'cancelling' | 'cancelled' | 'completed' | 'failed'

export interface ModelDownloadSnapshot {
  status: ModelDownloadStatus
  error: string | null
  /** Opaque backend cancellation token. Absent on older backends. */
  cancel_id?: string | null
  /** Only true when the current transfer can be interrupted safely. */
  cancellable?: boolean
}

export async function downloadModel(modelType: string): Promise<{ status: ModelDownloadStatus; model_type: string }> {
  const res = await fetch(`${BASE}/api/v1/models/${encodeURIComponent(modelType)}/download`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to start model download')
  return res.json()
}

export async function cancelModelDownload(modelType: string): Promise<{
  status: 'cancelling' | 'cancelled' | 'completed' | 'failed'
  model_type: string
}> {
  const res = await fetch(`${BASE}/api/v1/models/${encodeURIComponent(modelType)}/download/cancel`, { method: 'POST' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to cancel model download' }))
    throw new Error(err?.detail || err?.error || 'Failed to cancel model download')
  }
  return res.json()
}

export async function fetchModelDownloads(): Promise<{ downloads: Record<string, ModelDownloadSnapshot> }> {
  const res = await fetch(`${BASE}/api/v1/models/downloads/status`)
  if (!res.ok) throw new Error('Failed to fetch model download status')
  return res.json()
}

// --- Resolutions ---

export async function fetchResolutions(): Promise<ApiResolution[]> {
  const res = await fetch(`${BASE}/api/v1/resolutions`)
  if (!res.ok) throw new Error('Failed to fetch resolutions')
  const data = await res.json()
  return data.resolutions
}

// --- Model Defaults ---

export async function fetchDefaults(modelType: string): Promise<Record<string, unknown>> {
  return getJson(`${BASE}/api/v1/defaults/${encodeURIComponent(modelType)}`, `Failed to fetch defaults for ${modelType}`)
}

// --- Generation ---

export async function submitGeneration(
  params: Record<string, unknown>,
  holdForQueue = false,
): Promise<{
  job_id: string
  status: ApiJobStatus['status']
  h3_window_plan?: H3WindowPlan
  ltx_window_plan?: LTXWindowPlan
  editor_operation_id?: string | null
}> {
  const res = await fetch(`${BASE}/api/v1/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      ...params,
      _queue_mode: holdForQueue ? 'held' : 'now',
    }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Generation failed' }))
    throw new GenerationSubmissionError(err.detail || 'Generation failed', res.status)
  }
  return res.json()
}

export async function planH3Windows(params: {
  retry_plan?: H3WindowPlan
  prompt: string
  model_type: string
  resolution: string
  total_frames: number
  /** Active adapters stay keyed by their on-disk filename through planning. */
  activated_loras?: string[]
  window_frames: number
  overlap_frames: number
  discard_frames: number
  minimax_h3_multi_window?: boolean
  custom_settings?: Record<string, unknown>
  sliding_window_memory_override?: boolean
  minimax_h3_extended_duration?: boolean
  audio_guide?: string
  audio_frame_offset?: number
  audio_prompt_type?: string
  source_audio_transcript_in_prompt?: boolean
  source_audio_transcript_for_enhancement?: boolean
  has_start_image?: boolean
  has_end_image?: boolean
  image_paths?: string[]
  injected_keyframes?: Array<{ path: string; position: string }>
  camera_coverage?: 'auto' | 'continuous' | 'multi_shot'
  planning_style?: 'faithful' | 'creative' | 'adaptive'
}): Promise<H3WindowPlan> {
  const res = await fetch(`${BASE}/api/v1/llm/plan-h3-windows`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'H3 window planning failed' }))
    throw Object.assign(new Error(err.detail || 'H3 window planning failed'), {
      draft_history_id: res.headers.get('X-Maestro-Draft-History') || undefined,
    })
  }
  return res.json()
}

export interface H3WindowOverrideSettings {
  overrides: Record<string, number>
}

export async function fetchH3WindowOverrides(): Promise<H3WindowOverrideSettings> {
  return getJson(`${BASE}/api/v1/h3-window-overrides`, 'Failed to fetch H3 window overrides')
}

export async function updateH3WindowOverrides(
  overrides: Record<string, number>,
): Promise<H3WindowOverrideSettings> {
  const res = await fetch(`${BASE}/api/v1/h3-window-overrides`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ overrides }),
  })
  if (!res.ok) throw new Error('Failed to save H3 window overrides')
  return res.json()
}

export interface StudioPreferenceSettings {
  configured: boolean
  generation_mode?: 'image' | 'video' | 'audio' | 'avatar'
  studio_video_workflow?: string
  studio_image_workflow?: string
  audio_sub_mode?: 'speech' | 'music' | 'sfx' | 'mixer' | 'revoice'
  selected_model_per_mode?: Record<string, string>
  selected_model_per_audio_sub_mode?: Record<string, string>
  inference_steps_per_model?: Record<string, number>
  krea_identity_settings_per_model?: Record<string, KreaIdentitySettings>
  enhance_on_generation_default?: boolean
  director_music_clip_seconds?: number | null
  director_max_shot_frames_per_model?: Record<string, number>
  music_defaults_version?: number
  director_music_model?: string
  h3_optimizations?: {
    override_attention?: '' | 'sol' | 'sla' | 'veda' | 'sdpa' | 'sage2'
    skip_steps_cache_type?: '' | 'first_block'
    skip_steps_multiplier?: number
    skip_steps_start_step_perc?: number
  }
}

export type StudioPreferenceUpdate = Omit<StudioPreferenceSettings, 'configured'>

export async function fetchStudioPreferences(): Promise<StudioPreferenceSettings> {
  return getJson(`${BASE}/api/v1/studio-preferences`, 'Failed to fetch Studio preferences')
}

export async function updateStudioPreferences(
  preferences: StudioPreferenceUpdate,
): Promise<StudioPreferenceSettings> {
  const res = await fetch(`${BASE}/api/v1/studio-preferences`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(preferences),
  })
  if (!res.ok) throw new Error('Failed to save Studio preferences')
  return res.json()
}

export async function planH3Sequence(params: {
  retry_plan?: H3WindowPlan
  prompt: string
  model_type: string
  resolution: string
  total_frames: number
  references: MiniMaxH3Reference[]
  /** Active adapters stay keyed by their on-disk filename through planning. */
  activated_loras?: string[]
  sequence_clip_frames?: number
  sequence_memory_override?: boolean
  minimax_h3_extended_duration?: boolean
  overlap_frames?: number
  sequence_continuity?: boolean
  audio_guide?: string
  audio_frame_offset?: number
  audio_prompt_type?: string
  source_audio_transcript_in_prompt?: boolean
  source_audio_transcript_for_enhancement?: boolean
  camera_coverage?: 'auto' | 'continuous' | 'multi_shot'
  planning_style?: 'faithful' | 'creative' | 'adaptive'
}): Promise<H3WindowPlan> {
  const res = await fetch(`${BASE}/api/v1/llm/plan-h3-sequence`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'H3 sequence planning failed' }))
    throw Object.assign(new Error(err.detail || 'H3 sequence planning failed'), {
      draft_history_id: res.headers.get('X-Maestro-Draft-History') || undefined,
    })
  }
  return res.json()
}

export async function fetchJobStatus(jobId: string): Promise<ApiJobStatus> {
  const res = await fetch(`${BASE}/api/v1/status/${encodeURIComponent(jobId)}`)
  if (!res.ok) throw new Error('Failed to fetch job status')
  return res.json()
}

export async function fetchJobBySubmission(clientId: string): Promise<ApiJobStatus | null> {
  const response = await fetch(`${BASE}/api/v1/jobs/by-submission/${encodeURIComponent(clientId)}`)
  if (response.status === 404) return null
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Could not recover the submission receipt.' }))
    throw new Error(error.detail || 'Could not recover the submission receipt.')
  }
  return response.json()
}

// --- Music: LLM song writer (Music mode Simple) ---

export async function writeSong(params: {
  description: string
  instrumental?: boolean
  duration_seconds?: number
  seed?: number
  reference_image_path?: string
  model_type?: string
}): Promise<{ style: string; lyrics: string; raw: string }> {
  const res = await fetch(`${BASE}/api/v1/llm/write-song`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Song writing failed' }))
    throw new Error(err.detail || 'Song writing failed')
  }
  return res.json()
}

// Director Music Video: generate a music track (writes the song first if only
// a description is given) and return the ABSOLUTE audio path so it can flow
// straight into the existing analyze → plan-structure → pipeline chain.
export async function generateMusic(params: {
  description?: string
  style?: string
  lyrics?: string
  instrumental?: boolean
  duration_seconds?: number
  reference_image_path?: string
  model_type?: string
  seed?: number
  workspace?: string
  progress_id?: string
}): Promise<{ audio_path: string; filename: string; style: string; lyrics: string; job_id?: string | null }> {
  const res = await fetch(`${BASE}/api/v1/director/generate-music`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Music generation failed' }))
    throw new Error(err.detail || 'Music generation failed')
  }
  return res.json()
}

// --- Tools: standalone post-processing on an existing clip ---

export async function submitToolUpscale(params: {
  /** `video_path` remains accepted by older backends; new callers use media_path. */
  video_path?: string
  media_path?: string
  media_type?: 'image' | 'video'
  method?: string
  seed?: number
  workspace?: string
  dlss_intensity?: number
  dlss_depth?: string
  dlss_motion?: string
  temporal_upsampling?: string
  custom_settings?: Record<string, unknown>
  _editor_operation_id?: string
  _client_submission_id?: string
}): Promise<{ job_id: string }> {
  const res = await fetch(`${BASE}/api/v1/tools/upscale`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Upscale failed' }))
    throw new Error(err.detail || 'Upscale failed')
  }
  return res.json()
}

export async function submitToolFilmGrain(params: {
  video_path: string
  intensity: number
  saturation: number
  workspace?: string
  _editor_operation_id?: string
  _client_submission_id?: string
}): Promise<{ job_id: string }> {
  const res = await fetch(`${BASE}/api/v1/tools/film-grain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Film grain failed' }))
    throw new Error(err.detail || 'Film grain failed')
  }
  return res.json()
}

export async function submitToolRevoice(params: {
  video_path: string
  voice_ref_paths: string[]
  mode?: 'single' | 'two'
  singing?: boolean
  diffusion_steps?: number
  cfg_rate?: number
  workspace?: string
  _editor_operation_id?: string
  _client_submission_id?: string
}): Promise<{ job_id: string }> {
  const res = await fetch(`${BASE}/api/v1/tools/revoice`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Revoice failed' }))
    throw new Error(err.detail || 'Revoice failed')
  }
  return res.json()
}

// --- Workspaces ---

/** An output folder. Sub-folders are full paths: "ClientA/Shoot-1". */
export interface Workspace {
  name: string
  path: string
  file_count?: number
  /** Parent workspace name ("default" for top-level folders, null for default). */
  parent?: string | null
  /** 0 for default, 1 for top-level folders, 2 for their sub-folders… */
  depth?: number
  /** Folder's own name (the last path segment). */
  label?: string
  /** Maestro-managed folder (Worlds): listed, but not renamed, moved or nested into. */
  reserved?: boolean
}

export interface WorkspaceRelocation {
  name: string
  new_name: string
  active: string
  references_updated: number
}

async function workspaceRequest<T>(url: string, init: RequestInit, fallback: string): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: fallback }))
    throw new Error(typeof err.detail === 'string' && err.detail ? err.detail : fallback)
  }
  return res.json().catch(() => ({}) as T)
}

const jsonBody = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export async function fetchWorkspaces(): Promise<{ workspaces: Workspace[]; active: string }> {
  return getJson(`${BASE}/api/v1/workspaces`, 'Failed to fetch workspaces')
}

export async function setActiveWorkspace(name: string): Promise<void> {
  await workspaceRequest(`${BASE}/api/v1/workspaces/active`, jsonBody('PUT', { name }), 'Failed to switch workspace')
}

/** Create a workspace; with `parent`, a sub-folder inside it. Returns the full name. */
export async function createWorkspace(name: string, parent?: string): Promise<{ name: string }> {
  return workspaceRequest(
    `${BASE}/api/v1/workspaces`,
    jsonBody('POST', parent && parent !== 'default' ? { name, parent } : { name }),
    'Failed to create workspace',
  )
}

/** Rename a folder in place (`newName` is the new folder name, not a path). */
export async function renameWorkspace(name: string, newName: string): Promise<WorkspaceRelocation> {
  return workspaceRequest(`${BASE}/api/v1/workspaces/rename`, jsonBody('POST', { name, new_name: newName }), 'Failed to rename workspace')
}

/** Move a folder into `parent` ("default" = top level). */
export async function moveWorkspace(name: string, parent: string): Promise<WorkspaceRelocation> {
  return workspaceRequest(`${BASE}/api/v1/workspaces/move`, jsonBody('POST', { name, parent }), 'Failed to move workspace')
}

export async function deleteWorkspace(name: string): Promise<{ switched_to_default: boolean; switched_to?: string | null; files_deleted: number }> {
  // Sub-folder names keep their "/" separators as path segments.
  const path = name.split('/').map(encodeURIComponent).join('/')
  return workspaceRequest(`${BASE}/api/v1/workspaces/${path}`, { method: 'DELETE' }, 'Failed to delete workspace')
}

// --- Editor projects ---

export async function fetchEditorProjects(workspace?: string): Promise<{
  projects: import('../types').EditorProjectSummary[]
}> {
  const params = new URLSearchParams()
  if (workspace) params.set('workspace', workspace)
  const query = params.toString()
  const res = await fetch(`${BASE}/api/v1/editor/projects${query ? `?${query}` : ''}`, {
    cache: 'no-store',
  })
  if (!res.ok) throw new Error('Failed to load Editor projects')
  return res.json()
}

export async function createEditorProject(params: {
  workspace?: string
  name?: string
  canvas?: Partial<import('../types').EditorCanvas>
  project?: import('../types').EditorProject
}): Promise<import('../types').EditorProject> {
  const res = await fetch(`${BASE}/api/v1/editor/projects`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Project creation failed' }))
    throw new Error(error.detail || 'Project creation failed')
  }
  return res.json()
}

export async function fetchEditorProject(
  projectId: string,
  workspace?: string,
): Promise<import('../types').EditorProject> {
  const params = new URLSearchParams()
  if (workspace) params.set('workspace', workspace)
  const query = params.toString()
  const res = await fetch(
    `${BASE}/api/v1/editor/projects/${encodeURIComponent(projectId)}${query ? `?${query}` : ''}`,
    { cache: 'no-store' },
  )
  if (!res.ok) throw new Error('Editor project not found')
  return res.json()
}

export async function saveEditorProject(
  project: import('../types').EditorProject,
): Promise<import('../types').EditorProject> {
  const res = await fetch(`${BASE}/api/v1/editor/projects/${encodeURIComponent(project.id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace: project.workspace, project }),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Project save failed' }))
    if (res.status === 409) throw new Error('This project changed on another device. Your edits are still here. Save a new version to keep them, or reopen the project to load the newer version.')
    throw new Error(error.detail || 'Project save failed')
  }
  return res.json()
}

export async function deleteEditorProject(projectId: string, workspace?: string): Promise<void> {
  const params = new URLSearchParams()
  if (workspace) params.set('workspace', workspace)
  const query = params.toString()
  const res = await fetch(
    `${BASE}/api/v1/editor/projects/${encodeURIComponent(projectId)}${query ? `?${query}` : ''}`,
    { method: 'DELETE' },
  )
  if (!res.ok) throw new Error('Failed to delete Editor project')
}

export async function createEditorOperation(
  params: EditorOperationCreateRequest,
): Promise<EditorOperationRecord> {
  const res = await fetch(`${BASE}/api/v1/editor/operations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Could not create Editor AI operation' }))
    throw new Error(error.detail || 'Could not create Editor AI operation')
  }
  return res.json()
}

export async function fetchEditorOperation(operationId: string): Promise<EditorOperationRecord> {
  const res = await fetch(`${BASE}/api/v1/editor/operations/${encodeURIComponent(operationId)}`, {
    cache: 'no-store',
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Could not recover Editor AI operation' }))
    throw new Error(error.detail || 'Could not recover Editor AI operation')
  }
  return res.json()
}

export async function transitionEditorOperation(
  operationId: string,
  params: EditorOperationTransitionRequest,
): Promise<EditorOperationRecord> {
  const res = await fetch(`${BASE}/api/v1/editor/operations/${encodeURIComponent(operationId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Could not update Editor AI operation' }))
    throw new Error(error.detail || 'Could not update Editor AI operation')
  }
  return res.json()
}

export async function probeEditorMedia(
  asset: Pick<import('../types').EditorAsset, 'name' | 'origin' | 'path' | 'workspace'>,
  workspace?: string,
  signal?: AbortSignal,
): Promise<import('../types').EditorMediaProbe> {
  const res = await fetch(`${BASE}/api/v1/editor/media/probe`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace, asset }),
    signal,
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Unable to inspect media' }))
    throw new Error(error.detail || 'Unable to inspect media')
  }
  return res.json()
}

export async function fetchEditorMediaStatus(
  project: import('../types').EditorProject,
): Promise<{ assets: import('../types').EditorMediaStatus[] }> {
  const res = await fetch(`${BASE}/api/v1/editor/media/status`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace: project.workspace, project }),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Unable to verify Editor media' }))
    throw new Error(error.detail || 'Unable to verify Editor media')
  }
  return res.json()
}

export async function fetchEditorMediaPreview(
  asset: import('../types').EditorAsset,
  workspace: string,
  includeProxy = false,
  proxyProfile: 'auto' | 'mobile' = 'auto',
  signal?: AbortSignal,
): Promise<import('../types').EditorMediaPreview> {
  const res = await fetch(`${BASE}/api/v1/editor/media/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace, asset, include_proxy: includeProxy, proxy_profile: proxyProfile }),
    signal,
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Unable to prepare Editor preview' }))
    throw new Error(error.detail || 'Unable to prepare Editor preview')
  }
  return res.json()
}

export async function previewEditorGraphic(params: {
  graphic: import('../types').EditorGraphic
  width: number
  height: number
  assets: Record<string, import('../types').EditorAsset>
  workspace: string
}, signal?: AbortSignal): Promise<Blob> {
  const res = await fetch(`${BASE}/api/v1/editor/graphics/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Unable to render this graphic overlay' }))
    throw new Error(error.detail || error.error || 'Unable to render this graphic overlay')
  }
  const blob = await res.blob()
  if (!blob.size) throw new Error('The graphic preview was empty. Check the layout and try again.')
  return blob
}

/** Create a separate excerpt; the gallery original is never modified. */
export async function trimGalleryMedia(
  asset: Pick<import('../types').EditorAsset, 'name' | 'origin' | 'workspace'>,
  startTime: number,
  endTime: number,
): Promise<{ filename: string; media_type: 'audio' | 'video'; mime_type: string; duration: number }> {
  const res = await fetch(`${BASE}/api/v1/media/trim`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ asset, start_time: startTime, end_time: endTime }),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Unable to trim this clip' }))
    throw new Error(error.detail || 'Unable to trim this clip')
  }
  return res.json()
}

export async function fetchEditorExportCapabilities(): Promise<import('../types').EditorExportCapabilities> {
  const res = await fetch(`${BASE}/api/v1/editor/export/capabilities`)
  if (!res.ok) throw new Error('Unable to inspect export encoders')
  return res.json()
}

export async function exportEditorProject(
  project: import('../types').EditorProject,
  mode: 'now' | 'queue' = 'now',
  options?: { itemIds: string[]; format: 'prores4444' },
): Promise<{ job_id: string; status: ApiJobStatus['status']; revision?: number }> {
  const res = await fetch(`${BASE}/api/v1/editor/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      workspace: project.workspace,
      project,
      queue_mode: mode === 'queue' ? 'held' : 'now',
      ...(options ? { item_ids: options.itemIds, format: options.format } : {}),
    }),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Editor export failed to start' }))
    throw new Error(error.detail || 'Editor export failed to start')
  }
  return res.json()
}

// --- Job Management ---

export async function cancelJob(jobId: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/cancel/${encodeURIComponent(jobId)}`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to cancel job')
}

export async function keepLiveAudioTake(jobId: string): Promise<void> {
  const response = await fetch(`${BASE}/api/v1/jobs/${encodeURIComponent(jobId)}/keep-audio-preview`, { method: 'POST' })
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(error?.detail || 'Could not save the unfinished take.')
  }
}

export async function dismissJob(jobId: string): Promise<void> {
  const response = await fetch(`${BASE}/api/v1/jobs/${encodeURIComponent(jobId)}`, {method: 'DELETE'})
  if (!response.ok) throw new Error('Could not dismiss the saved job')
}

export async function startStudioQueue(): Promise<{
  status: 'started' | 'idle'
  job_ids: string[]
  released: number
}> {
  const res = await fetch(`${BASE}/api/v1/jobs/queue/start`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to start Studio queue')
  return res.json()
}

export async function fetchActiveJobs(): Promise<{ jobs: Array<ApiJobStatus & {
  created_at: number
  client_submission_id?: string | null
  show_in_gallery?: boolean
  h3_window_plan?: H3WindowPlan | null
}> }> {
  const res = await fetch(`${BASE}/api/v1/jobs`)
  if (!res.ok) throw new Error('Failed to fetch jobs')
  return res.json()
}

// --- Move to Workspace ---

export async function moveOutput(name: string, workspace: string, sourceWorkspace?: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/outputs/${encodeURIComponent(name)}/move${workspaceQuery(sourceWorkspace)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Move failed' }))
    throw new Error(err.detail || 'Move failed')
  }
}

// --- Favorites ---

export async function toggleFavorite(name: string, workspace?: string): Promise<{ name: string; favorite: boolean }> {
  const res = await fetch(`${BASE}/api/v1/favorites/${encodeURIComponent(name)}${workspaceQuery(workspace)}`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to toggle favorite')
  return res.json()
}

// --- Outputs ---

export async function fetchOutputs(limit = 0, offset = 0, opts?: { favoritesOnly?: boolean; multiclipOnly?: boolean; search?: string; workspace?: string; mediaFilter?: string; cursor?: string; groupDirectorClips?: boolean; directorPipelineId?: string }): Promise<{ outputs: ApiOutput[]; total: number; next_cursor?: string | null }> {
  const params = new URLSearchParams()
  if (limit > 0) params.set('limit', String(limit))
  if (!opts?.cursor && (offset > 0 || opts?.directorPipelineId)) params.set('offset', String(offset))
  if (opts?.favoritesOnly) params.set('favorites_only', 'true')
  if (opts?.multiclipOnly) params.set('multiclip_only', 'true')
  if (opts?.search) params.set('search', opts.search)
  // "__uploads__" browses the uploads folder (virtual Uploads view)
  if (opts?.workspace) params.set('workspace', opts.workspace)
  if (opts?.mediaFilter) params.set('media_filter', opts.mediaFilter)
  if (opts?.cursor) params.set('cursor', opts.cursor)
  if (opts?.groupDirectorClips) params.set('group_director_clips', 'true')
  if (opts?.directorPipelineId) params.set('director_pipeline_id', opts.directorPipelineId)
  const qs = params.toString()
  const res = await fetch(`${BASE}/api/v1/outputs${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error('Failed to fetch outputs')
  const data = await res.json()
  return { outputs: data.outputs, total: data.total ?? data.outputs.length, next_cursor: data.next_cursor }
}

/** Fetch all independent Director shot takes in backend clip-index order. */
export async function fetchDirectorPipelineClips(pipelineId: string, workspace?: string): Promise<ApiOutput[]> {
  const outputs: ApiOutput[] = []
  const seenOutputs = new Set<string>()
  const seenCursors = new Set<string>()
  let offset = 0
  let total = Number.POSITIVE_INFINITY
  let cursor: string | undefined
  let pageCount = 0
  while (outputs.length < total && pageCount < 1000) {
    const page = await fetchOutputs(100, offset, { workspace, directorPipelineId: pipelineId, cursor })
    total = page.total
    if (page.outputs.length === 0) break
    pageCount += 1
    let added = 0
    for (const output of page.outputs) {
      const key = output.id || `${output.workspace || workspace || 'default'}/${output.name}`
      if (seenOutputs.has(key)) continue
      seenOutputs.add(key)
      outputs.push(output)
      added += 1
    }
    if (added === 0) break
    if (page.next_cursor) {
      if (seenCursors.has(page.next_cursor)) break
      seenCursors.add(page.next_cursor)
      cursor = page.next_cursor
    } else {
      cursor = undefined
      offset += page.outputs.length
    }
  }
  return outputs.sort((left, right) => {
    if (left.director_clip_index == null) return right.director_clip_index == null ? 0 : 1
    if (right.director_clip_index == null) return -1
    return left.director_clip_index - right.director_clip_index
      || right.created_at - left.created_at
  })
}

function workspaceQuery(workspace?: string): string {
  return workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''
}

export function getFileUrl(filename: string, workspace?: string): string {
  // Preserve path separators for Director-owned assets such as
  // `_director_assets/<project>/<file>`. Encoding the entire value turns `/`
  // into `%2F`, which some ASGI/proxy combinations reject before FastAPI's
  // `{filename:path}` route can see it.
  const safePath = filename
    .replace(/\\/g, '/')
    .split('/')
    .filter(part => part.length > 0)
    .map(part => encodeURIComponent(part))
    .join('/')
  const query = workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''
  return `${BASE}/api/v1/file/${safePath}${query}`
}

export function getUploadUrl(filename: string): string {
  return `${BASE}/api/v1/uploads/${encodeURIComponent(filename)}`
}

export async function fetchOutputMetadata(name: string, workspace?: string): Promise<import('../types').OutputMetadata> {
  // Retry with a per-attempt timeout. On a slow/high-latency link (e.g. the user
  // is remote over VPN) the request can stall long enough that a single attempt
  // hangs or is dropped by an intermediary; the old single-shot fetch then left
  // the caller with no metadata and the "Load Settings" button a silent no-op.
  const url = `${BASE}/api/v1/outputs/${encodeURIComponent(name)}/metadata${workspaceQuery(workspace)}`
  const ATTEMPTS = 3
  const PER_ATTEMPT_MS = 30000  // generous: the server may read embedded video metadata to recover a seed
  let lastErr: unknown = null
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), PER_ATTEMPT_MS)
    try {
      // Generation media may expose embedded metadata before its authoritative
      // sidecar is published. Never let the browser reuse that transient GET
      // after the output list reports the completed sidecar.
      const res = await fetch(url, { signal: controller.signal, cache: 'no-store' })
      if (!res.ok) return { source: 'none', params: null }
      return await res.json()
    } catch (e) {
      lastErr = e
      // Diagnostic: AbortError = our per-attempt timeout fired (link too slow);
      // TypeError = network failure / dropped connection. Helps pinpoint a
      // "Load Settings does nothing over VPN" report.
      console.warn(`[LoadSettings] fetchOutputMetadata attempt ${attempt + 1}/${ATTEMPTS} failed:`,
                   (e as { name?: string })?.name || e)
      if (attempt < ATTEMPTS - 1) {
        await new Promise(r => setTimeout(r, 400 * (attempt + 1)))  // brief backoff before retry
      }
    } finally {
      clearTimeout(timer)
    }
  }
  throw lastErr  // all attempts failed — loadOutputMetadata's catch sets meta null
}

export async function deleteOutput(name: string, workspace?: string): Promise<void> {
  const isUpload = workspace === '__uploads__'
  const endpoint = isUpload
    ? `${BASE}/api/v1/uploads/${encodeURIComponent(name)}`
    : `${BASE}/api/v1/outputs/${encodeURIComponent(name)}${workspaceQuery(workspace)}`
  const res = await fetch(endpoint, { method: 'DELETE' })
  if (!res.ok) {
    const error = await res.json().catch(() => null) as { detail?: unknown } | null
    const detail = typeof error?.detail === 'string' ? error.detail : null
    throw new Error(detail || `Failed to delete ${isUpload ? 'upload' : 'output'}`)
  }
}

export async function rejoinClips(groupId: string, audioFile?: string, workspace?: string): Promise<{ filename: string; clip_count: number }> {
  const res = await fetch(`${BASE}/api/v1/outputs/rejoin`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ group_id: groupId, audio_file: audioFile, workspace }),
  })
  if (!res.ok) throw new Error('Failed to rejoin clips')
  return res.json()
}

export async function fetchGroupClips(groupId: string, workspace?: string): Promise<{ group_id: string; clips: Array<{ filename: string; index: number; total: number; prompt: string }> }> {
  const res = await fetch(`${BASE}/api/v1/outputs/group/${encodeURIComponent(groupId)}${workspaceQuery(workspace)}`)
  if (!res.ok) throw new Error('Failed to fetch group clips')
  return res.json()
}

// --- Director Pipeline ---

export interface PipelineStatus {
  id: string
  status: 'running' | 'paused' | 'completed' | 'failed' | 'cancelled'
  phase: 'resuming' | 'planning' | 'polishing_prompts' | 'generating_images' | 'preparing_video' | 'generating_video' | 'post_processing' | 'completed' | 'failed' | 'cancelled'
  auto_mode: boolean
  progress: {
    current: number
    total: number
    message: string
    step: number
    total_steps: number
    /** One-based active video clip and total native clips/windows. */
    current_clip?: number
    total_clips?: number
    /** Adaptive remaining-time estimates, recalibrated from live sampler steps. */
    clip_eta_seconds?: number | null
    project_eta_seconds?: number | null
    clip_completion_at?: number | null
    project_completion_at?: number | null
    eta_confidence?: 'calibrating' | 'low' | 'medium' | 'high'
    eta_basis?: 'waiting-for-first-clip' | 'historical' | 'historical-adaptive' | 'live-adaptive' | 'live-cache-aware'
    eta_history_samples?: number
    eta_history_match?: 'exact' | 'family' | null
    clip_estimates?: Array<{
      clip: number
      status: 'completed' | 'current' | 'pending'
      seconds: number | null
    }>
  }
  clip_plans: Array<{ video_prompt: string; image_prompt: string }>
  /** Model-adapted native timeline. This can contain more, shorter clips than
   *  the initial music-analysis timeline (for example MiniMax H3's 14.4s cap). */
  planned_clips?: import('../types').PlannedClip[]
  clip_images: string[]
  output_files: string[]
  error: string | null
  /** Present only on failed pipelines that look like CUDA OOMs.
   *  See `OomInfo` in types/index.ts. */
  oom_info?: import('../types').OomInfo | null
  pause_reason: string | null
  llm_streaming: boolean
  recovered_from_disk?: boolean
  /** Non-fatal warnings raised during the run — currently used for
   *  architecture-mismatch advisories when image LoRAs are dropped
   *  because they were trained for a different Flux variant than the
   *  active model (e.g. Flux 2 Dev LoRA on Klein 9B). The chat renders
   *  these inline so users see why some selected LoRAs weren't applied. */
  lora_warnings?: string[]
}

export async function startPipeline(params: Record<string, unknown>): Promise<{ pipeline_id: string }> {
  const res = await fetch(`${BASE}/api/v1/director/pipeline/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to start pipeline' }))
    throw new Error(err.detail || err.error || 'Failed to start pipeline')
  }
  return res.json()
}

export async function fetchPipelineStatus(pid: string): Promise<PipelineStatus> {
  const res = await fetch(`${BASE}/api/v1/director/pipeline/${encodeURIComponent(pid)}`, {
    cache: 'no-store',
  })
  if (!res.ok) throw new Error('Failed to fetch pipeline status')
  return res.json()
}

export async function continuePipeline(pid: string, updates?: { clip_plans?: Array<{ video_prompt: string; image_prompt: string }> }): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/pipeline/${encodeURIComponent(pid)}/continue`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(updates || {}),
  })
  if (!res.ok) throw new Error('Failed to continue pipeline')
}

export async function stopPipeline(pid: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/pipeline/${encodeURIComponent(pid)}/stop`, {
    method: 'POST',
  })
  if (!res.ok) throw new Error('Failed to stop pipeline')
}

export async function fetchDirectorQueue(): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue`, { cache: 'no-store' })
  if (!res.ok) throw new Error('Failed to load Director queue')
  return res.json()
}

export async function enqueueDirectorPipeline(
  params: Record<string, unknown>,
): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ params }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Failed to queue Director project' }))
    throw new Error(body.detail || 'Failed to queue Director project')
  }
  return res.json()
}

export async function startDirectorQueue(): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue/start`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to start Director queue')
  return res.json()
}

export async function pauseDirectorQueue(): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue/pause`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to pause Director queue')
  return res.json()
}

export async function fetchDirectorQueueEntry(
  entryId: string,
): Promise<import('../types').DirectorQueueEntryDetail> {
  const res = await fetch(`${BASE}/api/v1/director/queue/${encodeURIComponent(entryId)}`, {
    cache: 'no-store',
  })
  if (!res.ok) throw new Error('Director queue entry not found')
  return res.json()
}

export async function updateDirectorQueueEntry(
  entryId: string,
  params: Record<string, unknown>,
): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue/${encodeURIComponent(entryId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ params }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Failed to update queued project' }))
    throw new Error(body.detail || 'Failed to update queued project')
  }
  return res.json()
}

export async function deleteDirectorQueueEntry(entryId: string, completedOnly = false): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/queue/${encodeURIComponent(entryId)}${completedOnly ? '?completed_only=true' : ''}`, {
    method: 'DELETE',
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Failed to remove queue entry' }))
    throw new Error(body.detail || 'Failed to remove queue entry')
  }
}

export async function reorderDirectorQueue(
  entryIds: string[],
): Promise<import('../types').DirectorQueueState> {
  const res = await fetch(`${BASE}/api/v1/director/queue/reorder`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ entry_ids: entryIds }),
  })
  if (!res.ok) throw new Error('Failed to reorder Director queue')
  return res.json()
}

export async function resumePipeline(pid: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/pipeline/${encodeURIComponent(pid)}/resume`, {
    method: 'POST',
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: 'Failed to resume pipeline' }))
    throw new Error(body.detail || 'Failed to resume pipeline')
  }
}

// ── Recipes ──────────────────────────────────────────────────────────────

export interface RecipeLora {
  filename: string
  multiplier: string | number
  source_url?: string
  version_name?: string
  size_mb?: number
}

export type RecipeWorkflowStepType =
  | 'prepare_prompt' | 'configure' | 'verify_requirements' | 'generate' | 'review' | 'iterate'

export interface RecipeWorkflowStep {
  type: RecipeWorkflowStepType
  title: string
  instruction: string
  setting?: string
  value?: string | number | boolean | null
}

export interface RecipeCard {
  id: string
  name: string
  description: string
  mode: string
  model_type: string
  lora_count: number
  prompt_example: string
  nsfw: boolean
  source: 'bundled' | 'user'
  thumbnail_url: string | null
  preview_url: string | null
}

export interface Recipe extends RecipeCard {
  loras: RecipeLora[]
  params: Record<string, unknown>
  requirements: string[]
  model_guidance: string
  prompt_guidance: string
  workflow_guidance: string
  workflow_steps: RecipeWorkflowStep[]
}

export async function fetchRecipes(): Promise<{ recipes: RecipeCard[] }> {
  const res = await fetch(`${BASE}/api/v1/recipes`)
  if (!res.ok) throw new Error('Failed to load recipes')
  return res.json()
}

export async function fetchRecipe(id: string): Promise<Recipe> {
  const res = await fetch(`${BASE}/api/v1/recipes/${encodeURIComponent(id)}`)
  if (!res.ok) throw new Error('Recipe not found')
  return res.json()
}

export async function saveRecipeFromOutput(body: {
  output_name: string; name: string; description?: string; nsfw?: boolean; workspace?: string
}): Promise<RecipeCard> {
  const res = await fetch(`${BASE}/api/v1/recipes/save-from-output`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Save failed' }))
    throw new Error(err.detail || 'Save failed')
  }
  return res.json()
}

export async function importRecipe(recipe: Record<string, unknown>): Promise<RecipeCard> {
  const res = await fetch(`${BASE}/api/v1/recipes/import`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(recipe),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Import failed' }))
    throw new Error(err.detail || 'Import failed')
  }
  return res.json()
}

export async function deleteRecipe(id: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/recipes/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Delete failed' }))
    throw new Error(err.detail || 'Delete failed')
  }
}

// ── System preflight ─────────────────────────────────────────────────────

export interface PreflightCheck {
  id: string
  level: 'error' | 'warn'
  message: string
}

export async function fetchPreflight(): Promise<{ ok: boolean; checks: PreflightCheck[] }> {
  const res = await fetch(`${BASE}/api/v1/system/preflight`)
  if (!res.ok) throw new Error('preflight failed')
  return res.json()
}

// ── Director Pipeline Dashboard ──────────────────────────────────────────

export async function fetchPipelineList(): Promise<{ pipelines: import('../types').PipelineListItem[] }> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines`, { cache: 'no-store' })
  if (!res.ok) throw new Error('Failed to fetch pipelines')
  return res.json()
}

export async function fetchSavedPipeline(pid: string): Promise<import('../types').SavedPipelineState> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}`, {
    cache: 'no-store',
  })
  if (!res.ok) throw new Error('Pipeline not found')
  return res.json()
}

export async function tagPipelineClip(pid: string, clipIndex: number, tag: string | null): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/clips/${clipIndex}/tag`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tag }),
  })
  if (!res.ok) throw new Error('Failed to tag clip')
}

export async function updateClipPrompt(pid: string, clipIndex: number, update: {
  image_prompt?: string
  video_prompt?: string
  window_prompts?: string[]
  shot_reference_cast?: string[] | null
}): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/clips/${clipIndex}/prompt`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(update),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Failed to save prompt' }))
    throw new Error(err.error || err.detail || 'Failed to save prompt')
  }
}

export async function startPipelineRepair(pid: string): Promise<{
  pipeline_id: string
  repair: import('../types').PipelineRepairState
}> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/repair`, {
    method: 'POST',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Repair failed to start' }))
    throw new Error(err.error || err.detail || 'Repair failed to start')
  }
  return res.json()
}

export async function cancelPipelineRepair(pid: string): Promise<{
  pipeline_id: string
  repair: import('../types').PipelineRepairState
}> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/repair/cancel`, {
    method: 'POST',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Repair cancel failed' }))
    throw new Error(err.error || err.detail || 'Repair cancel failed')
  }
  return res.json()
}

export async function rerunClipImage(pid: string, clipIndex: number, prompt?: string): Promise<{ filename: string; clip_index: number }> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/clips/${clipIndex}/rerun-image`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: prompt || undefined }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Re-run failed' }))
    throw new Error(err.error || 'Re-run image failed')
  }
  return res.json()
}

export async function rerunClipVideo(pid: string, clipIndex: number, prompt?: string): Promise<{ filename: string; clip_index: number }> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/clips/${clipIndex}/rerun-video`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: prompt || undefined }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Re-run failed' }))
    throw new Error(err.error || 'Re-run video failed')
  }
  return res.json()
}

export async function rejoinPipeline(pid: string): Promise<{ filename: string }> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}/rejoin`, {
    method: 'POST',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Rejoin failed' }))
    throw new Error(err.error || 'Rejoin failed')
  }
  return res.json()
}

export async function deletePipeline(pid: string): Promise<{ media_deleted: number; media_deferred: number }> {
  const res = await fetch(`${BASE}/api/v1/director/pipelines/${encodeURIComponent(pid)}`, { method: 'DELETE' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Delete failed' }))
    throw new Error(err.detail || 'Delete failed')
  }
  return res.json()
}

// --- Director v2 ---

export interface DirectorTimelineOptions {
  director_music_clip_seconds?: number | null
  video_model?: string
  image_model?: string
  video_params?: Record<string, unknown>
  director_max_shot_frames?: number
  director_resolution_preset?: string
  director_aspect_ratio?: string
  audio_path?: string
}

export interface DirectorMusicClipLimits {
  fps: number
  frames_minimum: number
  frame_step: number
  hard_max_frames: number
  recommended_frames: number
  max_frames: number
  max_seconds: number
  recommended_seconds: number
  auto: boolean
  recommendation_basis?: 'tested' | 'reported' | 'estimated' | 'conservative'
  recommendation_note?: string | null
  recommendation_version?: string | number | null
}

export async function fetchDirectorMusicClipLimits(params: DirectorTimelineOptions): Promise<DirectorMusicClipLimits> {
  const response = await fetch(`${BASE}/api/v1/director/music-clip-limits`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(params),
  })
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(error.detail || 'Could not determine the clip length for this model')
  }
  return response.json()
}

export interface DirectorV2PlanRequest extends DirectorTimelineOptions {
  skill_type: string
  /** Let lyrics influence music-video scenes and story; timing/lip-sync are separate. */
  use_lyrics_context?: boolean
  scene_description?: string
  story_description?: string
  clips?: unknown[]
  lyrics?: unknown[]
  bpm?: number
  reference_image_path?: string
  speaker_mappings?: Record<string, unknown>
  characters?: Array<{ name: string; description: string }>
  audio_path?: string
  target_duration?: number
  target_scenes?: number
  narrative_mode?: boolean
  fps?: number
  frames_steps?: number
  frames_minimum?: number
  concept?: string
  visual_style?: string
  platform?: string
  style?: string
  prompt_type?: string
  director_flags?: Record<string, boolean>
}

export interface DirectorV2PlanResponse {
  clip_plans: import('../types').ClipPlan[]
  planned_clips?: import('../types').PlannedClip[]
  production_plan: ProductionPlan
  skill_type: string
}

export async function directorV2Plan(params: DirectorV2PlanRequest): Promise<DirectorV2PlanResponse> {
  const res = await fetch(`${BASE}/api/v1/director/v2/plan`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Plan failed' }))
    throw new Error(err.detail || 'Director v2 plan failed')
  }
  return res.json()
}

// --- Presets ---

export interface GenerationPreset {
  id: string
  builtin?: boolean
  name: string
  mode: string
  model_type: string
  prompt: string
  activated_loras: string[]
  loras_multipliers: string
  lora_weights: Record<string, number[]>
  params: Record<string, unknown>
  created_at: number
}

export async function fetchPresets(): Promise<{ presets: GenerationPreset[] }> {
  const res = await fetch(`${BASE}/api/v1/presets`)
  if (!res.ok) throw new Error('Failed to fetch presets')
  return res.json()
}

export async function createPreset(preset: Omit<GenerationPreset, 'id' | 'created_at'>): Promise<GenerationPreset> {
  const res = await fetch(`${BASE}/api/v1/presets`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(preset),
  })
  if (!res.ok) throw new Error('Failed to create preset')
  return res.json()
}

export async function deletePreset(id: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/presets/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!res.ok) throw new Error('Failed to delete preset')
}

// --- LoRAs ---

export async function fetchLoras(modelType: string): Promise<{ loras: string[]; guidance_max_phases: number }> {
  return getJson(`${BASE}/api/v1/loras/${encodeURIComponent(modelType)}`, 'Failed to fetch loras')
}

// --- Model Options ---

export async function fetchModelOptions(modelType: string): Promise<import('../types').ModelOptions> {
  return getJson(`${BASE}/api/v1/model-options/${encodeURIComponent(modelType)}`, 'Failed to fetch model options')
}

// --- Retake ---

export async function submitRetake(params: {
  video_path: string; start_time: number; end_time: number;
  prompt: string; model_type: string;
  negative_prompt?: string; seed?: number; guidance_scale?: number;
  num_inference_steps?: number; retake_strength?: number; workspace?: string;
  retake_engine?: string; regenerate_audio?: boolean; resolution?: string;
  activated_loras?: string[]; loras_multipliers?: string;
  _editor_operation_id?: string; _client_submission_id?: string;
}): Promise<{ job_id: string; status: string; retake_frames: string }> {
  const res = await fetch(`${BASE}/api/v1/retake`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Retake failed' }))
    throw new Error(err.detail || 'Retake failed')
  }
  return res.json()
}

// --- Inpaint ---

export async function segmentPreview(params: {
  video_path: string; text: string; frame_index?: number;
  start_time?: number; end_time?: number;
  full_video?: boolean; invert_mask?: boolean;
}): Promise<{ mask_preview: string; target: string; frame_index: number; masks_path?: string; prompt?: string; negative_prompt?: string }> {
  const res = await fetch(`${BASE}/api/v1/segment/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Segmentation failed' }))
    throw new Error(err.detail || 'Segmentation failed')
  }
  return res.json()
}

export async function submitInpaint(params: {
  video_path: string; description: string;
  sam_target?: string; invert_mask?: boolean;
  start_time?: number; end_time?: number;
  model_type: string; retake_strength?: number; resolution?: string;
  activated_loras?: string[]; loras_multipliers?: string;
  seed?: number; guidance_scale?: number;
  num_inference_steps?: number; negative_prompt?: string;
  mask_padding?: number; workspace?: string;
  masks_path?: string; stage2_steps?: number;
}): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${BASE}/api/v1/inpaint`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Inpaint failed' }))
    throw new Error(err.detail || 'Inpaint failed')
  }
  return res.json()
}

// --- Edit Anything ---
//
// Prompt-driven video edit using the Alissonerdx Edit Anything LoRA
// (https://huggingface.co/Alissonerdx/LTX-LoRAs). No mask required —
// the LoRA interprets Add/Remove/Replace/Style prompts directly.

export async function submitEditAnything(params: {
  video_path: string;
  prompt: string;
  model_type: string;
  start_time?: number;
  end_time?: number;
  /** LoRA strength (default 1.0, try 1.2 if edit is too weak). */
  lora_strength?: number;
  /** Retake strength — how much of the source latent structure is kept.
   *  Default 1.0 (full regen). Lower (0.5-0.8) preserves more of the
   *  original composition. */
  retake_strength?: number;
  negative_prompt?: string;
  seed?: number;
  guidance_scale?: number;
  num_inference_steps?: number;
  activated_loras?: string[];
  loras_multipliers?: string;
  workspace?: string;
  _editor_operation_id?: string;
  _client_submission_id?: string;
}): Promise<{
  job_id: string;
  status: string;
  edit_range?: string;
  lora_filename?: string;
}> {
  const res = await fetch(`${BASE}/api/v1/edit-anything`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Edit Anything failed' }))
    throw new Error(err.detail || 'Edit Anything failed')
  }
  return res.json()
}

// --- Repaint (SCAIL-2 Animate: edited first frame + source motion) ---

export interface RepaintRegionRequest {
  id?: string;
  /** Person/object phrase to track through the source video. */
  source: string;
  /** Corresponding person/object phrase in the edited first frame. */
  target: string;
}

export async function submitRepaint(params: {
  video_path: string;
  target_frame_path: string;
  region_mappings?: RepaintRegionRequest[];
  prompt?: string;
  start_time?: number;
  end_time?: number;
  model_type?: string;
  negative_prompt?: string;
  seed?: number;
  num_inference_steps?: number;
  /** SCAIL-2 HQ only. Fast is CFG-distilled and stays at 1. */
  guidance_scale?: number;
  resolution_profile?: ScailResolutionProfile;
  activated_loras?: string[];
  loras_multipliers?: string;
  workspace?: string;
  _editor_operation_id?: string;
  _client_submission_id?: string;
}): Promise<{
  job_id: string;
  status: string;
  frames?: number;
  region_count?: number;
  resolution_profile?: ScailResolutionProfile;
  resolution?: string;
  sliding_window_size?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
}> {
  const res = await fetch(`${BASE}/api/v1/repaint`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Repaint failed' }))
    throw new Error(err.detail || 'Repaint failed')
  }
  return res.json()
}

export async function repaintPreview(params: {
  video_path: string;
  target_frame_path: string;
  region_mappings: RepaintRegionRequest[];
  time?: number;
  workspace?: string;
}): Promise<{
  found: boolean;
  frame_index: number;
  source_preview: string;
  target_preview: string;
  mapping_results: Array<{
    mapping_index: number;
    source: string;
    target: string;
    source_found: boolean;
    target_found: boolean;
    color: number[];
  }>;
}> {
  const res = await fetch(`${BASE}/api/v1/repaint/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Repaint preview failed' }))
    throw new Error(err.detail || 'Repaint preview failed')
  }
  return res.json()
}

// --- Recast (SCAIL-2 Replace: swap a person for a reference character) ---

export async function submitRecast(params: {
  video_path: string;
  ref_image_path?: string;
  /** Same-character views for the legacy single-mapping request. */
  additional_ref_image_paths?: string[];
  /** Deterministic source-person → replacement-reference assignments. */
  character_mappings?: Array<{
    id?: string;
    target: string;
    ref_image_path: string;
    additional_ref_image_paths?: string[];
    reference_aligned_to_source?: boolean;
  }>;
  /** Who to replace, as a SAM3 keyword ("woman", "man in red"). */
  target?: string;
  /** Number of matching people to track and replace (1-5). */
  person_count?: number;
  /** The reference is an edited copy of the selected source first frame. */
  reference_aligned_to_source?: boolean;
  /** Preserve original subject identity while neutralizing reference scenery. */
  isolate_reference?: boolean;
  /** Derive a tighter same-character identity view when none is supplied. */
  auto_face_detail?: boolean;
  /** Rewrite and append Maestro's identity/scene continuity guidance. */
  enhance_prompt?: boolean;
  /** Strict post-composite fallback; may create visible lighting/color seams. */
  protect_bystanders?: boolean;
  /** Experimental: preserve other visible identities with native SCAIL-2 color correspondence. */
  preserve_bystanders?: boolean;
  /** Apply the official SCAIL-2 replacement Relighting LoRA. */
  use_relighting?: boolean;
  /** Spatial quality only; does not select a model or change its step schedule. */
  resolution_profile?: ScailResolutionProfile;
  /** Optional scene/character description — a good one helps identity. */
  prompt?: string;
  start_time?: number;
  end_time?: number;
  model_type?: string;
  negative_prompt?: string;
  seed?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  activated_loras?: string[];
  loras_multipliers?: string;
  workspace?: string;
  _editor_operation_id?: string;
  _client_submission_id?: string;
}): Promise<{
  job_id: string;
  status: string;
  frames?: number;
  target?: string;
  person_count?: number;
  resolution_profile?: ScailResolutionProfile;
  resolution?: string;
  sliding_window_size?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
}> {
  const res = await fetch(`${BASE}/api/v1/recast`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Recast failed' }))
    throw new Error(err.detail || 'Recast failed')
  }
  return res.json()
}

export async function recastPreview(params: {
  video_path: string;
  target?: string;
  person_count?: number;
  ref_image_path?: string;
  additional_ref_image_paths?: string[];
  character_mappings?: Array<{
    id?: string;
    target: string;
    ref_image_path?: string;
    additional_ref_image_paths?: string[];
    reference_aligned_to_source?: boolean;
  }>;
  isolate_reference?: boolean;
  auto_face_detail?: boolean;
  resolution_profile?: ScailResolutionProfile;
  time?: number;
  end_time?: number;
  workspace?: string;
}): Promise<{
  found: boolean;
  matched_people: number;
  requested_people: number;
  frame_index: number;
  time_seconds?: number;
  timeline_start_seconds?: number;
  timeline_end_seconds?: number;
  sampled_frame_count?: number;
  preview: string;
  resolution_profile?: ScailResolutionProfile;
  output_resolution?: number[];
  mapping_results?: Array<{
    mapping_index: number;
    target: string;
    found: boolean;
    color: number[];
    overlap_fraction: number;
    first_frame_index?: number | null;
    first_time_seconds?: number | null;
    anchor_frame_index?: number | null;
    anchor_time_seconds?: number | null;
  }>;
  reference_previews?: Array<{
    mapping_index: number;
    view_index: number;
    kind: 'primary' | 'additional' | 'auto_face_detail';
    mask_source: string;
    source_size: number[];
    prepared_size: number[];
    crop_box?: number[];
    detail_size?: number[];
    detail_source?: string;
    prepared_image: string;
    clip_identity_image?: string;
    semantic_mask: string;
  }>;
}> {
  const res = await fetch(`${BASE}/api/v1/recast/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Preview failed' }))
    throw new Error(err.detail || 'Preview failed')
  }
  return res.json()
}

// --- Outpaint ---

export async function submitOutpaint(params: {
  video_path: string; prompt: string; model_type: string;
  pad_top?: number; pad_bottom?: number; pad_left?: number; pad_right?: number;
  outpaint_aspect?: 'source' | '16:9' | '9:16' | '1:1' | '4:3' | '3:4';
  resolution_preset?: 'auto' | '480p' | '540p' | '720p' | '1080p';
  source_preservation?: number;
  outpaint_lora_strength?: number;
  mask_preserving_outpaint?: boolean;
  num_inference_steps?: number;
  guidance_scale?: number;
  negative_prompt?: string;
  seed?: number;
  activated_loras?: string[]; loras_multipliers?: string;
  workspace?: string;
  // Recovery stubs — these fields were added by the Stream C/D outpaint
  // refinement work that got wiped by the git filter-repo reset. The
  // backend should already accept them (handler is server-side); these
  // signature additions just stop the TS build from complaining.
  preserve_source_audio?: boolean;
  lock_source_pixels?: boolean;
  trim_window_smear?: boolean;
  sliding_window_size?: number;
  sliding_window_overlap?: number;
  start_time?: number;
  end_time?: number;
  _editor_operation_id?: string;
  _client_submission_id?: string;
}): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${BASE}/api/v1/outpaint`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Outpaint failed' }))
    throw new Error(err.detail || 'Outpaint failed')
  }
  return res.json()
}

// --- Blend ---

export async function submitBlend(params: {
  clip_a_path: string; clip_b_path: string;
  prompt?: string;
  model_type: string;
  blend_mode?: 'insert' | 'overlap'; overlap_sec?: number;
  seed?: number; activated_loras?: string[]; loras_multipliers?: string;
  workspace?: string;
  // Studio params inherited by the blend (progressive_pipeline,
  // num_inference_steps, guidance_scale, negative_prompt, etc.). Blend-
  // specific fields are overridden server-side.
  base_params?: Record<string, unknown>;
  // Blend-specific tuning overrides (take precedence over base_params)
  /** Seconds of A's overlap-zone start used as video_source for motion
   *  continuity (VE mode). 0 = pure SE. Default 1.0. */
  motion_prefix_sec?: number;
  /** Seconds of B's overlap-zone end used as video_end for motion continuity
   *  on the B side (via _append_suffix_entries in ltx2.py). 0 = single
   *  image_end anchor. Default 1.0. */
  motion_suffix_sec?: number;
  /** Strength of the VE anchor locks (video_source + image_end).
   *  1.0 = hard lock → averaging → crossfade. 0.5-0.8 = model invents
   *  motion between anchors. Default 1.0 server-side. */
  input_video_strength?: number;
  anchor_frames?: number;
  injection_strength?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  negative_prompt?: string;
  /** @deprecated no longer used; kept for back-compat with existing call sites */
  transition_sec?: number;
  /** @deprecated bell-curve weighting is applied automatically */
  strength_a?: number;
  /** @deprecated bell-curve weighting is applied automatically */
  strength_b?: number;
  /** @deprecated superseded by anchor_frames; kept for back-compat */
  denoise_strength?: number;
}): Promise<{ job_id: string; status: string; overlap_sec?: number; frames?: number }> {
  const res = await fetch(`${BASE}/api/v1/blend`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Blend failed' }))
    throw new Error(err.detail || 'Blend failed')
  }
  return res.json()
}

/** SAM (Inpaint) service status. Status values:
 *   ready / available — service running, model loaded or loading
 *   installed         — env installed but service not started; will
 *                        auto-start on demand
 *   not_installed     — SAM env doesn't exist; user must run
 *                        "Install Inpaint Support (SAM 3.1)" from the
 *                        Pinokio menu before Inpaint will work
 *   unavailable       — generic failure (service unhealthy, network)
 */
export async function samServiceStatus(): Promise<{
  status: string
  model_loaded: boolean
  error?: string
}> {
  const res = await fetch(`${BASE}/api/v1/sam/status`)
  if (!res.ok) return { status: 'unavailable', model_loaded: false }
  return res.json()
}

// --- Audio Mix ---

export async function mixAudio(tracks: {
  path: string
  filename?: string
  start_time: number
  volume: number
  duration_seconds?: number | null
}[], workspace?: string): Promise<{ filename: string; path: string }> {
  const res = await fetch(`${BASE}/api/v1/audio/mix`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tracks, workspace }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Mix failed' }))
    throw new Error(err.detail || 'Mix failed')
  }
  return res.json()
}

// --- Upload ---

export async function fetchViggleSourceInfo(videoPath: string, workspace: string, signal?: AbortSignal): Promise<{
  duration_seconds: number
}> {
  const res = await fetch(`${BASE}/api/v1/viggle/source-info`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({video_path: videoPath, workspace}), signal,
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({detail: 'Could not inspect the control video.'}))
    throw new Error(error.detail || 'Could not inspect the control video.')
  }
  return res.json()
}

export async function uploadImage(file: File, options?: { reuseIdentical?: boolean }): Promise<{
  filename: string
  path: string
  url: string
  fps?: number
  frame_count?: number
  duration_seconds?: number
  has_audio?: boolean
}> {
  const form = new FormData()
  form.append('file', file)
  const query = options?.reuseIdentical ? '?reuse_identical=true' : ''
  const res = await fetch(`${BASE}/api/v1/upload${query}`, {
    method: 'POST',
    body: form,
  })
  if (!res.ok) throw new Error('Upload failed')
  return res.json()
}

// --- System Config ---

export async function fetchSystemConfig(): Promise<import('../types').SystemConfig> {
  return getJson(`${BASE}/api/v1/system-config`, 'Failed to fetch system config')
}

export async function clearTritonCache(): Promise<void> {
  const response = await fetch(`${BASE}/api/v1/system-config/clear-triton-cache`, { method: 'POST' })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not clear the Triton cache')
  }
}

export async function scanModelFolders(): Promise<{ candidates: import('../types').ModelFolderCandidate[] }> {
  const res = await fetch(`${BASE}/api/v1/model-folders/scan`)
  if (!res.ok) throw new Error('Failed to scan for model folders')
  return res.json()
}

export async function updateSystemConfig(
  partial: Partial<import('../types').SystemConfig>
): Promise<{ status: string; updated: Record<string, unknown> } & Pick<import('../types').SystemConfig,
  'vram_allocator_active' | 'vram_allocator_restart_required' | 'vram_allocator_fallback_reason' | 'vram_allocator_cli_override' |
  'ram_allocator_active' | 'ram_allocator_restart_required' | 'ram_allocator_fallback_reason' | 'ram_allocator_cli_override'>> {
  const res = await fetch(`${BASE}/api/v1/system-config`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(partial),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Update failed' }))
    throw new Error(err.detail || 'Update failed')
  }
  return res.json()
}

export async function fetchCharacters(): Promise<SavedOmniCharacter[]> {
  const res = await fetch(`${BASE}/api/v1/characters`)
  if (!res.ok) throw new Error('Failed to load saved characters')
  const data = await res.json()
  return Array.isArray(data.characters) ? data.characters : []
}

export async function submitFaceRefiner(params: {
  video_path: string; workspace: string; options: import('../types').FaceRefinerOptions
  analyze_only?: boolean; analysis_id?: string; assignments?: import('../types').FaceRefinerAssignment[]
}): Promise<{ job_id: string; analysis_id: string | null }> {
  const response = await fetch(`${BASE}/api/v1/tools/face-refiner`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params),
  })
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(error.detail || 'Could not start Face Refiner')
  }
  return response.json()
}

export async function fetchFaceAnalysis(id: string): Promise<import('../types').FaceRefinerAnalysis> {
  const response = await fetch(`${BASE}/api/v1/face-refiner/analyses/${encodeURIComponent(id)}`)
  if (!response.ok) throw new Error('Face analysis is unavailable. Detect faces again.')
  return response.json()
}

export async function createCharacter(params: {
  name: string
  visual_path: string
  visual_type: 'image' | 'video'
  voice_path?: string
  use_video_voice?: boolean
}): Promise<SavedOmniCharacter> {
  const res = await fetch(`${BASE}/api/v1/characters`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Character save failed' }))
    throw new Error(error.detail || 'Character save failed')
  }
  return res.json()
}

export async function deleteCharacter(characterId: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/characters/${encodeURIComponent(characterId)}`, {
    method: 'DELETE',
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Character delete failed' }))
    throw new Error(error.detail || 'Character delete failed')
  }
}

export interface CharacterTransferResult {
  character: SavedOmniCharacter
  filename?: string
  url?: string
}

async function characterRequest(path: string, init?: RequestInit) {
  const response = await fetch(`${BASE}${path}`, init)
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail || data.error || 'Character request failed')
  return data
}

async function waitForCharacterTransfer(job: { id: string }, onProgress?: (message: string) => void): Promise<CharacterTransferResult> {
  for (;;) {
    const status = await characterRequest(`/api/v1/character-transfers/${encodeURIComponent(job.id)}`)
    onProgress?.(status.message || 'Preparing character…')
    if (status.status === 'failed') throw new Error(status.error || 'Character transfer failed')
    if (status.status === 'completed') {
      window.dispatchEvent(new Event('maestro-characters-changed'))
      return status.result
    }
    await new Promise(resolve => setTimeout(resolve, 1000))
  }
}

export async function importCharacterFile(file: File, onProgress?: (message: string) => void, metadataFile?: File): Promise<SavedOmniCharacter> {
  const form = new FormData()
  form.append('file', file)
  if (metadataFile) form.append('metadata_file', metadataFile)
  const job = await characterRequest('/api/v1/characters/import', { method: 'POST', body: form })
  return (await waitForCharacterTransfer(job, onProgress)).character
}

export async function exportCharacter(characterId: string, onProgress?: (message: string) => void): Promise<CharacterTransferResult> {
  const job = await characterRequest(`/api/v1/characters/${encodeURIComponent(characterId)}/export`, { method: 'POST' })
  return waitForCharacterTransfer(job, onProgress)
}

export async function findCharacterFiles(url: string): Promise<{ files: string[] }> {
  return characterRequest(`/api/v1/characters/remote-files?url=${encodeURIComponent(url)}`)
}

export async function importCharacterUrl(url: string, filename: string, onProgress?: (message: string) => void): Promise<SavedOmniCharacter> {
  const job = await characterRequest('/api/v1/characters/import-url', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url, filename }),
  })
  return (await waitForCharacterTransfer(job, onProgress)).character
}

export async function attachCharacterVoice(characterId: string, voicePath: string): Promise<SavedOmniCharacter> {
  const character = await characterRequest(`/api/v1/characters/${encodeURIComponent(characterId)}/voice`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ voice_path: voicePath }),
  })
  window.dispatchEvent(new Event('maestro-characters-changed'))
  return character
}

export async function recoverCharacterImages(characterId: string, onProgress?: (message: string) => void, force = false): Promise<SavedOmniCharacter> {
  const job = await characterRequest(`/api/v1/characters/${encodeURIComponent(characterId)}/images/recover?force=${force}`, { method: 'POST' })
  return (await waitForCharacterTransfer(job, onProgress)).character
}

export async function selectCharacterImages(characterId: string, selectedIds: string[], coverId: string): Promise<SavedOmniCharacter> {
  const character = await characterRequest(`/api/v1/characters/${encodeURIComponent(characterId)}/images`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ selected_ids: selectedIds, cover_id: coverId }),
  })
  window.dispatchEvent(new Event('maestro-characters-changed'))
  return character
}

export function characterImagesDownloadUrl(characterId: string): string {
  return `${BASE}/api/v1/characters/${encodeURIComponent(characterId)}/images.zip`
}

export async function characterImageFile(character: SavedOmniCharacter, image: {id: string; url: string}): Promise<File> {
  const response = await fetch(image.url)
  if (!response.ok) throw new Error('The character image is missing. Recover its images again.')
  const blob = await response.blob()
  return new File([blob], `${character.name.replace(/[^\p{L}\p{N}_-]+/gu, '_')}_${image.id}.png`, {type: 'image/png'})
}

export async function testHostNotificationSound(
  volume?: number,
): Promise<{ status: string; volume: number }> {
  const res = await fetch(`${BASE}/api/v1/notification-sound/test`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(volume == null ? {} : { volume }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Sound test failed' }))
    throw new Error(err.detail || 'Sound test failed')
  }
  return res.json()
}

export async function fetchWebPushStatus(): Promise<import('../types').WebPushStatus> {
  const res = await fetch(`${BASE}/api/v1/notifications/push/status`)
  if (!res.ok) throw new Error('Failed to read background notification status')
  return res.json()
}

export async function subscribeWebPush(
  subscription: PushSubscriptionJSON,
  preferences: Record<string, boolean>,
  origin: string,
  label: string,
): Promise<import('../types').WebPushMutationResult> {
  const res = await fetch(`${BASE}/api/v1/notifications/push/subscribe`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ subscription, preferences, origin, label }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Background notification setup failed' }))
    throw new Error(err.detail || 'Background notification setup failed')
  }
  return res.json()
}

export async function unsubscribeWebPush(
  endpoint: string,
): Promise<import('../types').WebPushMutationResult> {
  const res = await fetch(`${BASE}/api/v1/notifications/push/subscribe`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ endpoint }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Background notification removal failed' }))
    throw new Error(err.detail || 'Background notification removal failed')
  }
  return res.json()
}

export async function testWebPush(endpoint: string): Promise<{
  status: string
  attempted: number
  delivered: number
  removed: number
}> {
  const res = await fetch(`${BASE}/api/v1/notifications/push/test`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ endpoint }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Background notification test failed' }))
    throw new Error(err.detail || 'Background notification test failed')
  }
  return res.json()
}

export async function fetchTailscaleRemoteAccessStatus(): Promise<import('../types').TailscaleRemoteAccessStatus> {
  const res = await fetch(`${BASE}/api/v1/remote-access/tailscale/status`)
  if (!res.ok) throw new Error('Failed to read Tailscale status')
  return res.json()
}

export async function enableTailscaleRemoteAccess(): Promise<import('../types').TailscaleRemoteAccessStatus> {
  const res = await fetch(`${BASE}/api/v1/remote-access/tailscale/enable`, { method: 'POST' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Tailscale setup failed' }))
    throw new Error(err.detail || 'Tailscale setup failed')
  }
  return res.json()
}

export async function disableTailscaleRemoteAccess(): Promise<import('../types').TailscaleRemoteAccessStatus> {
  const res = await fetch(`${BASE}/api/v1/remote-access/tailscale/disable`, { method: 'POST' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Could not disable Tailscale access' }))
    throw new Error(err.detail || 'Could not disable Tailscale access')
  }
  return res.json()
}

// --- Performance Auto-Tune ---

/** Read the user's current hardware + the auto-tune recommendation
 *  for it. Backs the AutoPerformanceCard readout. Always succeeds —
 *  on systems without CUDA, the response includes a "no GPU detected"
 *  recommendation rather than a 500. */
export async function fetchSystemDetect(): Promise<import('../types').SystemDetectResponse> {
  const res = await fetch(`${BASE}/api/v1/system-detect`)
  if (!res.ok) throw new Error('Failed to fetch hardware detection')
  return res.json()
}

/** Live CPU / RAM / GPU + loaded-model telemetry for the hardware
 *  status indicators. Cheap enough to poll every ~2s. */
export async function fetchSystemStats(): Promise<import('../types').SystemStats> {
  const res = await fetch(`${BASE}/api/v1/system-stats`)
  if (!res.ok) throw new Error('Failed to fetch system stats')
  return res.json()
}

/** Manually unload the resident generation model (and LLM) to free
 *  VRAM/RAM. Models stay loaded between generations by design; this is
 *  the explicit opt-out. 409s when a generation or Director run is
 *  active. Returns which models were released. */
export async function releaseModels(): Promise<{ released: string[] }> {
  const res = await fetch(`${BASE}/api/v1/system/release-model`, { method: 'POST' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Unload failed' }))
    throw new Error(err.detail || 'Unload failed')
  }
  return res.json()
}

/** Apply the recommended settings to wgp_config.json. Used by both
 *  the "Re-detect" button (refreshes after hardware change) and the
 *  auto-tune toggle going from off → on. Server-side this is a single
 *  call: re-runs detection, writes recommendation, sets
 *  services.auto_performance=true, applies runtime side effects. */
export async function applySystemDetect(): Promise<import('../types').SystemDetectApplyResponse> {
  const res = await fetch(`${BASE}/api/v1/system-detect/apply`, {
    method: 'POST',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Apply failed' }))
    throw new Error(err.detail || 'Apply failed')
  }
  return res.json()
}

// --- Services Config ---

export async function fetchServicesConfig(): Promise<import('../types').ServicesConfig> {
  return getJson(`${BASE}/api/v1/services-config`, 'Failed to fetch services config')
}

export async function updateServicesConfig(
  partial: Partial<import('../types').ServicesConfig>
): Promise<{ status: string; updated: Record<string, unknown> }> {
  const res = await fetch(`${BASE}/api/v1/services-config`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(partial),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Update failed' }))
    throw new Error(err.detail || 'Update failed')
  }
  return res.json()
}

// --- LLM Service ---

export async function fetchLlmStatus(): Promise<import('../types').LlmStatus> {
  return getJson(`${BASE}/api/v1/llm/status`, 'Failed to fetch LLM status')
}

export async function loadLlm(
  params?: { model_id?: string; device?: string }
): Promise<import('../types').LlmStatus & { status: string }> {
  const res = await fetch(`${BASE}/api/v1/llm/load`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params || {}),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Load failed' }))
    throw new Error(err.detail || 'Load failed')
  }
  return res.json()
}

export async function unloadLlm(): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/llm/unload`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to unload LLM')
}

export interface RemoteLoadedModel {
  instance_id: string
  model_key: string
  display_name: string
}

export async function resetPerformanceLearning(): Promise<{ status: string }> {
  const res = await fetch(`${BASE}/api/v1/system-detect/reset-learning`, { method: 'POST' })
  if (!res.ok) throw new Error('Could not clear local comparisons')
  return res.json()
}

export interface RemoteLoadedModels {
  server_url: string
  instances: RemoteLoadedModel[]
}

async function remoteManagementResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const error = await res.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'LM Studio model management failed')
  }
  return res.json()
}

export async function fetchRemoteLoadedModels(): Promise<RemoteLoadedModels> {
  return remoteManagementResponse(await fetch(`${BASE}/api/v1/llm/remote/loaded-models`))
}

export async function unloadRemoteModel(params: {
  instance_id: string
  server_url: string
}): Promise<{ status: 'unloaded' | 'not_loaded' }> {
  return remoteManagementResponse(await fetch(`${BASE}/api/v1/llm/remote/unload`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  }))
}

export async function fetchLlmModels(): Promise<{ models: import('../types').LlmModelOption[] }> {
  return getJson(`${BASE}/api/v1/llm/models`, 'Failed to fetch LLM models')
}

export async function planAnimatedTitle(params: {
  brief: string; style_hint: string; frames: number; background: string; fps?: number; native_h3?: boolean
}): Promise<{
  plan: import('../editor/editorAnimatedTitles').TitleCreativePlan | null
  warnings: string[]; raw_draft: string; review_required: boolean; draft_history_id?: string
}> {
  const response = await fetch(`${BASE}/api/v1/llm/plan-title`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params),
  })
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Title planning failed.' }))
    throw Object.assign(new Error(error.detail || 'Title planning failed.'), {
      draft_history_id: response.headers.get('X-Maestro-Draft-History') || undefined,
    })
  }
  return response.json()
}

export async function llmEnhancePrompt(params: {
  prompt: string
  mode?: string
  model_type?: string
  resolution?: string
  temperature?: number
  image_path?: string
  image_paths?: string[]
  duration_seconds?: number
  window_count?: number
  window_size_seconds?: number
  window_overlap_seconds?: number
  window_discard_seconds?: number
  activated_loras?: string[]
  tts_enhance_mode?: string
  tts_writer_instructions?: string
  tts_target_minutes?: number
  tts_voice_count?: number
  max_new_tokens?: number
  reference_context?: string
  minimax_h3_references?: MiniMaxH3Reference[]
  audio_guide?: string
  audio_frame_offset?: number
  audio_prompt_type?: string
  source_audio_transcript_in_prompt?: boolean
  source_audio_transcript_for_enhancement?: boolean
  planning_style?: 'faithful' | 'creative' | 'adaptive'
}): Promise<{
  original: string
  enhanced: string
  warnings?: string[]
  draft_history_id?: string
}> {
  const res = await fetch(`${BASE}/api/v1/llm/enhance-prompt`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Enhancement failed' }))
    throw Object.assign(new Error(err.detail || 'Enhancement failed'), {
      draft_history_id: res.headers.get('X-Maestro-Draft-History') || undefined,
    })
  }
  return res.json()
}

// --- Audio Analysis ---

export async function uploadAudio(file: File): Promise<{
  filename: string
  path: string
  url: string
  duration_seconds?: number | null
}> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/api/v1/upload-audio`, {
    method: 'POST',
    body: form,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Upload failed' }))
    throw new Error(err.detail || 'Audio upload failed')
  }
  return res.json()
}

export async function analyzeAudio(params: {
  audio_path: string
  transcribe?: boolean
  extract_vocals?: boolean
  /** Expected number of singers for Music Video diarization. */
  expected_singers?: number
  /** Known written lyrics (generated tracks) — seeds Whisper so the
   *  transcription snaps to the real words instead of mishearing
   *  sung vocals. Omit for uploads/unknown tracks. */
  lyrics_hint?: string
}): Promise<import('../types').AudioAnalysisResult> {
  const res = await fetch(`${BASE}/api/v1/audio/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Analysis failed' }))
    throw new Error(err.detail || 'Audio analysis failed')
  }
  return res.json()
}

/** Read live progress of the in-flight audio analyze call. Backed by
 *  audio_analysis._PROGRESS — updated at each phase boundary in the
 *  synchronous analyze() call. Polled by the Director sidebar to
 *  show "Loading transcription model (first use downloads ~300MB)..."
 *  vs "Transcribing audio..." instead of a single "Analyzing audio..."
 *  message for the entire 1-5 minute first-run wait. Returns empty
 *  step/detail when no analyze is in flight. */
export async function fetchAudioAnalyzeStatus(): Promise<{ step: string; detail: string }> {
  const res = await fetch(`${BASE}/api/v1/audio/analyze/status`)
  if (!res.ok) return { step: '', detail: '' }
  return res.json()
}

export async function suggestAudioClips(params: {
  analysis: import('../types').AudioAnalysisResult
  clip_duration: number
  total_duration?: number
}): Promise<{ clips: import('../types').SuggestedClip[] }> {
  const res = await fetch(`${BASE}/api/v1/audio/suggest-clips`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Clip suggestion failed' }))
    throw new Error(err.detail || 'Clip suggestion failed')
  }
  return res.json()
}

// --- Director ---

export async function planAnglePrompts(params: {
  style_prompt: string
  num_angles?: number
}): Promise<{ prompts: string[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-angle-prompts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Angle prompt planning failed' }))
    throw new Error(err.detail || 'Angle prompt planning failed')
  }
  return res.json()
}

export async function planClipPrompts(params: {
  clips: import('../types').SuggestedClip[]
  style_prompt: string
  lyrics?: import('../types').LyricSegment[]
  use_lyrics_context?: boolean
  bpm: number
}): Promise<{ prompts: string[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-prompts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Prompt planning failed' }))
    throw new Error(err.detail || 'Prompt planning failed')
  }
  return res.json()
}

export async function planClipStructure(params: DirectorTimelineOptions & {
  analysis: import('../types').AudioAnalysisResult
  energy_bias?: number | null
  fps?: number
  frames_steps?: number
  frames_minimum?: number
  total_duration?: number
  /** The Director's VIDEO model — the backend resolves fps/frame params
   *  from its model def. The fps/frames_* fields above reflect the
   *  Studio-selected model (possibly a music model) and are only a
   *  fallback when this is absent. */
  video_model?: string
}): Promise<{ clips: import('../types').PlannedClip[] }> {
  const res = await fetch(`${BASE}/api/v1/audio/plan-structure`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Structure planning failed' }))
    throw new Error(err.detail || 'Structure planning failed')
  }
  return res.json()
}

export async function classifySections(params: {
  analysis: import('../types').AudioAnalysisResult
}): Promise<{
  sections: import('../types').AudioSection[]
  song_structure: { label: string; display_label: string; start: number }[]
  method: 'llm' | 'heuristic'
}> {
  const res = await fetch(`${BASE}/api/v1/director/classify-sections`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Classification failed' }))
    throw new Error(err.detail || 'Section classification failed')
  }
  return res.json()
}

export async function planClipPromptsAndImages(params: DirectorTimelineOptions & {
  clips: import('../types').PlannedClip[]
  scene_description: string
  lyrics?: import('../types').LyricSegment[]
  use_lyrics_context?: boolean
  bpm: number
  reference_image_path?: string | null
  speaker_mappings?: Record<string, { name: string; role: string }>
  prompt_type?: 'image' | 'video' | 'both'
  existing_image_prompts?: string[]
}): Promise<{ clip_plans: import('../types').ClipPlan[]; planned_clips?: import('../types').PlannedClip[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-prompts-and-images`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Prompt and image planning failed' }))
    throw new Error(err.detail || 'Prompt and image planning failed')
  }
  return res.json()
}

// --- Short Film Director ---

export async function planDialogueScenes(params: {
  analysis: import('../types').AudioAnalysisResult
  pacing_bias?: number
  fps?: number
  frames_steps?: number
  frames_minimum?: number
}): Promise<{ clips: import('../types').PlannedClip[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-dialogue-scenes`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Dialogue scene planning failed' }))
    throw new Error(err.detail || 'Dialogue scene planning failed')
  }
  return res.json()
}

export async function planShortFilmPrompts(params: {
  clips: import('../types').PlannedClip[]
  scene_description: string
  lyrics?: import('../types').LyricSegment[]
  reference_image_path?: string | null
  speaker_mappings?: Record<string, { name: string; role: string }>
  characters?: { name: string; description: string }[]
  prompt_type?: 'image' | 'video' | 'both'
  existing_image_prompts?: string[]
}): Promise<{ clip_plans: import('../types').ClipPlan[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-short-film-prompts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Short film prompt planning failed' }))
    throw new Error(err.detail || 'Short film prompt planning failed')
  }
  return res.json()
}

export async function getLlmStreamStatus(): Promise<{ text: string; done: boolean }> {
  const res = await fetch(`${BASE}/api/v1/llm/stream-status`)
  if (!res.ok) return { text: '', done: true }
  return res.json()
}

export async function planShortFilmScript(params: {
  story_description: string
  characters?: { name: string; description: string }[]
  reference_image_path?: string | null
  target_duration?: number
  target_scenes?: number
  narrative_mode?: boolean
  fps?: number
  frames_steps?: number
  frames_minimum?: number
}): Promise<{ clips: import('../types').PlannedClip[]; clip_plans: import('../types').ClipPlan[] }> {
  const res = await fetch(`${BASE}/api/v1/director/plan-short-film-script`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Story planning failed' }))
    throw new Error(err.detail || 'Story planning failed')
  }
  return res.json()
}

// --- CivitAI Browser ---

export async function fetchLoraDirectories(): Promise<{ directories: string[] }> {
  const res = await fetch(`${BASE}/api/v1/loras/directories`)
  if (!res.ok) throw new Error('Failed to fetch LoRA directories')
  return res.json()
}

export interface CivitAIModelFilter {
  label: string
  civitai_base: string
  search_query?: string
  default_dir?: string
  media?: 'video' | 'image' | 'audio'
  lora?: boolean
  checkpoint?: boolean
}

export interface CivitAIModelContext {
  model_type: string
  architecture: string
  name: string
  lora_bases: string[]
  checkpoint_bases: string[]
}

export async function fetchCivitAIModelFilters(modelType?: string): Promise<{
  filters: CivitAIModelFilter[]
  context?: CivitAIModelContext
}> {
  const query = modelType ? `?model_type=${encodeURIComponent(modelType)}` : ''
  const res = await fetch(`${BASE}/api/v1/civitai/base-models${query}`)
  if (!res.ok) throw new Error('Failed to fetch model filters')
  return res.json()
}

export interface CheckpointArchitecture {
  architecture: string
  target_id?: string
  allow_auto_quantize?: boolean
  name: string
  family: string
  template_model_type: string
}

export interface H3CheckpointInspection {
  supported: boolean
  status: 'verified' | 'needs_selection' | 'blocked'
  reason: string | null
  architectures: CheckpointArchitecture[]
  suggested_architecture?: string | null
  profile?: {
    sampling_profile?: string
    native_workflow?: string
    default_steps?: number
    compressed_modulation?: boolean
    quantization_format?: string
    gguf_quant_types?: string[]
    qkv_layout?: string
    needs_selection?: string[]
  }
}

export async function inspectH3Checkpoint(params: {
  model_id: number; version_id: number; file_id: number
  h3_sampling_profile?: string; h3_native_workflow?: string; h3_qkv_layout?: string
}): Promise<H3CheckpointInspection> {
  const res = await fetch(`${BASE}/api/v1/civitai/checkpoint-inspect`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params),
  })
  if (!res.ok) throw new Error('Could not inspect this H3 checkpoint. Restart Maestro after updating and try again.')
  return res.json()
}

// List only architectures verified for the exact CivitAI baseModel, plus an
// unambiguous default and a user-facing reason when import is unsupported.
export async function fetchCheckpointArchitectures(
  baseModel?: string
): Promise<{
  architectures: CheckpointArchitecture[]
  suggested_architecture: string | null
  supported: boolean
  unsupported_reason: string | null
}> {
  const qs = baseModel ? `?base_model=${encodeURIComponent(baseModel)}` : ''
  const res = await fetch(`${BASE}/api/v1/civitai/checkpoint-architectures${qs}`)
  if (!res.ok) throw new Error('Failed to fetch checkpoint architectures')
  return res.json()
}

export interface InstalledCheckpoint {
  model_type: string
  name: string
  architecture: string
  civitai_model_id: number | null
  current_version_id: number | null
  base_model: string
  filename: string
  auto_quantize: boolean
  update_status: 'current' | 'available' | 'unknown' | 'removed'
  latest_version_id: number | null
  latest_published_at: string | null
  latest_changelog: string | null
  preview_url: string | null
}

// List CivitAI-imported checkpoints (registered finetunes) with update status.
export async function fetchInstalledCheckpoints(): Promise<{ checkpoints: InstalledCheckpoint[]; manifest_last_check_at: string | null }> {
  const res = await fetch(`${BASE}/api/v1/checkpoints/installed`)
  if (!res.ok) throw new Error('Failed to fetch installed checkpoints')
  return res.json()
}

// Query CivitAI for newer versions of every imported checkpoint.
export async function checkCheckpointUpdates(force = false): Promise<{ checked: number; updates_available: number; errors: number; skipped: boolean }> {
  const res = await fetch(`${BASE}/api/v1/checkpoints/check-updates?force=${force}`, { method: 'POST' })
  if (!res.ok) throw new Error('Failed to check checkpoint updates')
  return res.json()
}

export async function searchCivitAI(params: {
  query?: string; sort?: string; period?: string
  nsfw?: boolean; types?: string; baseModels?: string
  limit?: number; cursor?: string; compatible_model?: string
}): Promise<import('../types').CivitAISearchResult> {
  const qs = new URLSearchParams()
  if (params.query) qs.set('query', params.query)
  if (params.sort) qs.set('sort', params.sort)
  if (params.period) qs.set('period', params.period)
  if (params.nsfw != null) qs.set('nsfw', String(params.nsfw))
  if (params.types) qs.set('types', params.types)
  if (params.baseModels) qs.set('baseModels', params.baseModels)
  if (params.compatible_model) qs.set('compatible_model', params.compatible_model)
  if (params.limit) qs.set('limit', String(params.limit))
  if (params.cursor) qs.set('cursor', params.cursor)
  const res = await fetch(`${BASE}/api/v1/civitai/search?${qs}`)
  if (!res.ok) {
    // Pull the backend's `detail` if available — it carries the
    // human-readable reason (e.g. "CivitAI is currently in scheduled
    // maintenance") that the proxy synthesises for known states.
    let detail = ''
    try {
      const body = await res.json()
      detail = body?.detail || ''
    } catch { /* non-JSON body */ }
    const err = new Error(detail || `CivitAI search failed (HTTP ${res.status})`)
    ;(err as Error & { status?: number }).status = res.status
    throw err
  }
  return res.json()
}

export async function fetchCivitAIModel(modelId: number): Promise<import('../types').CivitAIModel> {
  const res = await fetch(`${BASE}/api/v1/civitai/model/${modelId}`)
  if (!res.ok) throw new Error('Failed to fetch model details')
  return res.json()
}

export async function startCivitAIDownload(params: {
  download_url: string; filename: string; target_arch: string
  model_id: number; version_id: number; trained_words: string[]
  model_name: string; images: { url: string }[]
  description?: string; version_description?: string; version_name?: string; base_model?: string
  example_prompts?: string[]; tags?: string[]
  nsfw?: boolean; target_dir_name?: string; published_at?: string
  // Checkpoint imports: kind='checkpoint' routes the file into ckpts/ and
  // registers a finetune for target_architecture instead of saving a LoRA.
  // auto_quantize=true sets the finetune to load-time int8 (mmgp).
  kind?: string; target_architecture?: string; target_id?: string; auto_quantize?: boolean
  file_id?: number; h3_sampling_profile?: string; h3_native_workflow?: string; h3_qkv_layout?: string
}): Promise<{ download_id: string }> {
  const res = await fetch(`${BASE}/api/v1/civitai/download`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Download failed' }))
    throw new Error(err.detail || 'Download failed')
  }
  return res.json()
}

export async function fetchCivitAIDownloads(): Promise<{ downloads: import('../types').CivitAIDownload[] }> {
  const res = await fetch(`${BASE}/api/v1/civitai/downloads`)
  if (!res.ok) throw new Error('Failed to fetch downloads')
  return res.json()
}

/** Cancel one server-confirmed cancellable transfer using its opaque token. */
export async function cancelDownload(cancelId: string): Promise<{
  status: 'cancelling' | 'cancelled' | 'completed' | 'failed'
  download_id: string
}> {
  const res = await fetch(`${BASE}/api/v1/downloads/cancel`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ download_id: cancelId }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to cancel download' }))
    throw new Error(err?.detail || err?.error || 'Failed to cancel download')
  }
  return res.json()
}

export async function generateLoraGuide(modelType: string, filename: string): Promise<{ guide: string }> {
  const res = await fetch(`${BASE}/api/v1/loras/generate-guide`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_type: modelType, filename }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Guide generation failed' }))
    throw new Error(err.detail || 'Guide generation failed')
  }
  return res.json()
}

export async function fetchLoraGuide(modelType: string, filename: string): Promise<{ guide: string | null }> {
  const res = await fetch(`${BASE}/api/v1/loras/${encodeURIComponent(modelType)}/${encodeURIComponent(filename)}/guide`)
  if (!res.ok) return { guide: null }
  return res.json()
}

export async function importHuggingFaceLora(url: string, targetDir?: string, filename?: string): Promise<{
  status: string; download_id: string; filename: string; target_dir: string; repo_id?: string; base_model: string
}> {
  const res = await fetch(`${BASE}/api/v1/huggingface/import-lora`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, target_dir: targetDir || '', filename: filename || '' }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: 'Import failed' }))
    throw new Error(err.error || 'Import failed')
  }
  return res.json()
}

export async function startLoraScan(options?: { modelType?: string; force?: boolean }): Promise<{ scan_id: string; total: number }> {
  const body: Record<string, unknown> = {}
  if (options?.modelType) body.model_type = options.modelType
  if (options?.force) body.force = true
  const res = await fetch(`${BASE}/api/v1/loras/scan-and-generate-guides`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Scan failed' }))
    throw new Error(err.detail || 'Scan failed')
  }
  return res.json()
}

export async function fetchLoraScanStatus(scanId: string): Promise<{
  status: string; current: number; total: number; message: string
  results: { filename: string; metadata?: string; guide?: string; error?: string }[]
}> {
  const res = await fetch(`${BASE}/api/v1/loras/scan-status/${scanId}`)
  if (!res.ok) throw new Error('Failed to fetch scan status')
  return res.json()
}

/** Per-LoRA update status. Mirrored from types/index.ts for use in
 *  the API layer without forcing a circular import. */
export type LoraUpdateStatus = 'current' | 'available' | 'unknown' | 'local' | 'removed'

export interface InstalledLora {
  filename: string
  is_acceleration?: boolean
  directory: string
  /** Resolved user-facing name, independent from the on-disk filename. */
  display_name?: string
  display_name_override?: string | null
  suggested_name?: string
  version_label?: string | null
  /** File lives in a linked install's loras folder (read-only), not
   *  Maestro's own. Sidecars/guides for it live in Maestro's mirror. */
  linked?: boolean
  trained_words: string[]
  preview_url: string | null
  civitai_model_id: number | null
  hf_repo_id?: string | null
  has_guide: boolean
  name: string | null
  base_model: string | null
  nsfw: boolean
  /** True when the user manually overrode CivitAI's NSFW classification
   *  via /api/v1/loras/nsfw-override. */
  nsfw_overridden?: boolean
  /** Stable identifier that survives version updates. Format:
   *  `civitai:{modelId}` when the sidecar exposes a CivitAI modelId,
   *  otherwise `local:{filename}`. Used as the persistence key for
   *  per-LoRA settings (weight overrides, activations) so updating a
   *  LoRA from v1.2 → v1.5 carries those settings forward. */
  lora_id: string
  /** Update status from the cached LoRA-update manifest, populated by
   *  the backend on every /api/v1/loras/installed and
   *  /api/v1/loras/{model_type}/details call. The UI uses this to
   *  render badges. */
  update_status?: LoraUpdateStatus
  latest_version_id?: number | null
  current_version_id?: number | null
  latest_published_at?: string | null
  latest_changelog?: string | null
  /** On-disk size of the .safetensors file (null when unreadable). */
  size_bytes?: number | null
  /** When the file arrived: sidecar downloadedAt (CivitAI downloads) or
   *  the weight file's mtime (HF/hand-installed). ISO string. */
  downloaded_at?: string | null
  /** The version's CivitAI release date (publishedAt) — captured at
   *  download time, backfilled for older files by Check Updates. */
  released_at?: string | null
}

export async function fetchInstalledLoras(): Promise<{
  loras: InstalledLora[]
  /** ISO timestamp of the last full CivitAI check that populated the
   *  cached update manifest. UI shows "last checked X minutes ago". */
  manifest_last_check_at?: string | null
}> {
  const res = await fetch(`${BASE}/api/v1/loras/installed`)
  if (!res.ok) throw new Error('Failed to fetch installed LoRAs')
  return res.json()
}

export interface LoraDisplayNameResult {
  filename: string
  lora_id: string
  display_name: string
  display_name_override: string | null
  suggested_name: string
  version_label: string | null
}

export type LoraDisplayNameScope =
  | { modelType: string; directory?: never }
  | { directory: string; modelType?: never }

/** Set a custom LoRA alias, or pass null to return to the automatic name. */
export async function updateLoraDisplayName(
  filename: string,
  displayName: string | null,
  scope: LoraDisplayNameScope,
): Promise<LoraDisplayNameResult> {
  const res = await fetch(`${BASE}/api/v1/loras/display-name`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename,
      display_name: displayName,
      ...('modelType' in scope ? { model_type: scope.modelType } : { directory: scope.directory }),
    }),
  })
  if (!res.ok) {
    const error = await res.json().catch(() => ({})) as { detail?: string; error?: string }
    throw new Error(error.detail || error.error || `Failed to update LoRA display name (${res.status})`)
  }
  return res.json()
}

// --- Storage (duplicates + usage analytics) ---

export interface StorageDuplicate {
  kind: 'checkpoint' | 'lora'
  filename: string
  rel_path: string
  primary_path: string
  size_bytes: number
  linked_path: string
  linked_size_bytes: number
  linked_install: string
}

export interface StorageUsageModel {
  model_type: string
  name: string
  size_bytes: number
  /** Bytes living in the primary (deletable) roots — what deleting frees. */
  primary_bytes: number
  /** Optional explanation when Delete removes only a bounded subset. */
  deletion_scope?: string | null
  /** Display name of the base model whose weights this entry aliases
   *  (finetunes with "URLs": "<base>") — deleting this row frees nothing. */
  alias_of?: string | null
  use_count: number
  last_used: number | null
}

export interface StorageUsageLora {
  filename: string
  directory: string
  linked: boolean
  size_bytes: number
  use_count: number
  last_used: number | null
}

export interface StorageUsage {
  models: StorageUsageModel[]
  /** Globally deduped — per-model sizes overlap on shared weights
   *  (base transformers, text encoders), so summing rows over-counts. */
  models_total_bytes: number
  loras: StorageUsageLora[]
  workspaces: { name: string; file_count: number; size_bytes: number }[]
  scanned_sidecars: number
}

export async function fetchStorageUsage(): Promise<StorageUsage> {
  const res = await fetch(`${BASE}/api/v1/storage/usage`)
  if (!res.ok) throw new Error('Failed to fetch storage usage')
  return res.json()
}

export async function fetchStorageDuplicates(): Promise<{ duplicates: StorageDuplicate[]; conflicts: StorageDuplicate[]; total_reclaimable_bytes: number }> {
  const res = await fetch(`${BASE}/api/v1/storage/duplicates`)
  if (!res.ok) throw new Error('Failed to scan for duplicates')
  return res.json()
}

export async function reclaimDuplicate(path: string): Promise<{ freed_bytes: number }> {
  const res = await fetch(`${BASE}/api/v1/storage/duplicates/reclaim`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Reclaim failed' }))
    throw new Error(err.detail || 'Reclaim failed')
  }
  return res.json()
}

export async function removeLinkedDuplicate(path: string): Promise<{ freed_bytes: number; recycled: boolean }> {
  const res = await fetch(`${BASE}/api/v1/storage/duplicates/remove-linked`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Remove failed' }))
    throw new Error(err.detail || 'Remove failed')
  }
  return res.json()
}

export async function deleteLoraFile(directory: string, filename: string): Promise<{ deleted: string; deferred: boolean }> {
  const params = new URLSearchParams({ directory: directory || '.', filename })
  const res = await fetch(`${BASE}/api/v1/loras/file?${params.toString()}`, { method: 'DELETE' })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to delete LoRA' }))
    throw new Error(err.detail || 'Failed to delete LoRA')
  }
  return res.json()
}

/** Single entry in the cached LoRA-update manifest (one per
 *  civitai-sourced LoRA). The manifest itself is keyed by `lora_id`
 *  (e.g. `civitai:12345`) — see LoraUpdateManifest. */
export interface LoraManifestEntry {
  model_id: number
  current_version_id: number | null
  latest_version_id: number | null
  latest_published_at: string | null
  latest_changelog: string | null
  status: 'current' | 'available' | 'removed' | 'unknown'
  last_checked_at: string
}

export interface LoraUpdateManifest {
  _version: number
  last_full_check_at: string | null
  entries: Record<string, LoraManifestEntry>
}

export interface LoraUpdateCheckResult {
  /** Number of LoRAs with a `civitai:`-style lora_id that the backend
   *  considered for refresh during this call. */
  checked: number
  /** How many of the checked LoRAs have a newer version on CivitAI. */
  updates_available: number
  /** Per-LoRA error messages (network failures, deleted models, etc.).
   *  Empty array on success. */
  errors: string[]
  /** True when the backend skipped the refresh because the cached
   *  manifest is fresh (within the 24h window) and `force` was false.
   *  In that case `checked` and `updates_available` come from cache. */
  skipped: boolean
  /** Why the refresh was skipped, when `skipped: true`. Currently the
   *  only value is "fresh" but kept open for future cases. */
  reason?: string
  /** ISO timestamp of the most recent full check (the one whose data
   *  is reflected in `checked` / `updates_available`). */
  last_full_check_at?: string | null
}

/** Trigger a fresh CivitAI version check across every installed LoRA
 *  with a sidecar `modelId`. Updates the cached manifest the backend
 *  uses to populate per-LoRA `update_status` fields on subsequent
 *  /installed and /{model_type}/details calls.
 *
 *  Honours a 24h staleness window unless `force` is true:
 *    - `checkLoraUpdates(false)` — opportunistic; if the manifest is
 *      <24h old the backend short-circuits and returns the cached
 *      summary with `skipped: true`. Cheap to call on app startup.
 *    - `checkLoraUpdates(true)`  — bypass the window. Use for explicit
 *      "Check now" buttons in the UI; pulls from CivitAI even if a
 *      check happened minutes ago.
 *
 *  Returns the summary the UI shows in a toast. Throws on network/HTTP
 *  failure (call sites typically `.catch()` to keep UI responsive). */
export async function checkLoraUpdates(force = false): Promise<LoraUpdateCheckResult> {
  const url = `${BASE}/api/v1/loras/check-updates${force ? '?force=true' : ''}`
  const res = await fetch(url, { method: 'POST' })
  if (!res.ok) throw new Error(`Failed to check LoRA updates (${res.status})`)
  return res.json()
}

/** Read the cached LoRA-update manifest WITHOUT hitting CivitAI.
 *  Use this on app startup to populate badges immediately, then
 *  optionally call checkLoraUpdates() if the cache is stale. The
 *  manifest schema is documented in launch.py near the constant
 *  LORA_MANIFEST_VERSION. */
export async function fetchLoraUpdateManifest(): Promise<LoraUpdateManifest> {
  const res = await fetch(`${BASE}/api/v1/loras/update-manifest`)
  if (!res.ok) throw new Error('Failed to fetch LoRA update manifest')
  return res.json()
}

export async function fetchLoraDetails(modelType: string): Promise<{
  loras: import('../types').LoraInfo[]
  guidance_max_phases: number
  /** ISO timestamp of the last full CivitAI check that populated the
   *  cached update manifest. UI uses this to render "last checked X
   *  minutes ago" alongside the manual "Check updates" button. */
  manifest_last_check_at?: string | null
}> {
  const res = await fetch(`${BASE}/api/v1/loras/${encodeURIComponent(modelType)}/details`)
  if (!res.ok) throw new Error('Failed to fetch LoRA details')
  return res.json()
}

// --- Active model file downloads (HuggingFace etc.) ---

export interface ActiveDownload {
  file_id: string
  filename: string
  started_at: number
  last_active_at: number
  downloaded_bytes: number
  total_bytes: number | null
  status: 'downloading' | 'stalled' | 'retrying' | 'cancelling' | 'cancelled' | 'done' | 'incomplete'
  /** Opaque backend cancellation token. Absent on older backends. */
  cancel_id?: string | null
  /** Only true when the current transfer can be interrupted safely. */
  cancellable?: boolean
  /** Seconds since the byte counter last advanced. UI uses this to
   *  flag stalled downloads (`> 30` → show "slow / retrying"). */
  seconds_since_progress: number
}

/** Pass the `version` of the last answer as `since` to have the server hold
 *  the request until the downloads change (up to 25 s). Older servers omit
 *  `version` and always answer at once. */
export async function fetchActiveDownloads(
  since?: string,
  signal?: AbortSignal,
): Promise<{ downloads: ActiveDownload[]; version?: string }> {
  const query = since === undefined ? '' : `?since=${encodeURIComponent(since)}`
  const res = await fetch(`${BASE}/api/v1/downloads/active${query}`, { signal })
  if (!res.ok) throw new Error(`Failed to fetch active downloads (${res.status})`)
  return res.json()
}

export async function fetchWriterDrafts(kind: 'director' | 'interactive', id: string): Promise<import('../components/WriterDraftHistory').WriterDraft[]> {
  const route = kind === 'director'
    ? `/api/v1/director/pipeline/${encodeURIComponent(id)}/llm-drafts`
    : `/api/v1/llm/drafts/${encodeURIComponent(id)}`
  const response = await fetch(`${BASE}${route}`)
  if (!response.ok) throw new Error('Could not load saved writer drafts.')
  const data = await response.json()
  return data.drafts || []
}

export async function fetchJobEnhancement(jobId: string): Promise<{
  enhancement: import('../types').PromptEnhancementRecord
  original_params: Record<string, unknown>
  prepared?: { params: Record<string, unknown>; h3_window_plan?: H3WindowPlan; ltx_window_plan?: LTXWindowPlan }
}> {
  const response = await fetch(`${BASE}/api/v1/jobs/${encodeURIComponent(jobId)}/enhancement`)
  if (!response.ok) throw new Error('Could not load this job’s saved prompts.')
  return response.json()
}

export async function retryEnhancedJob(jobId: string, action: 'retry' | 'refresh' | 'as_written' | 'accept_draft' = 'retry') {
  const response = await fetch(`${BASE}/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({action}),
  })
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(error.detail || 'Could not retry this job.')
  }
  return response.json() as Promise<{job_id: string; status: import('../types').GenerationJob['status']}>
}
